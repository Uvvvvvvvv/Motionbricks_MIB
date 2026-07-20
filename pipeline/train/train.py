"""Universal SOMA training entry point.  Supports vqvae / pose / root.

This is a fork of NVIDIA's `scripts/train_<comp>.py` with two changes:
  1. Loads `out/motionbricks_<comp>_soma/version_1/hparams.yaml`
     (SOMA-skeleton config), not the G1 hparams.
  2. Replaces `SyntheticMotionDataset` with `pipeline.data.motion_dataset.MotionDataset`
     (real BONES-SEED preprocessed features).

USAGE
=====
    python -m pipeline.train.train --component vqvae   --max_steps 2000001
    python -m pipeline.train.train --component pose    --max_steps 2000001
    python -m pipeline.train.train --component root    --max_steps 2000001

Smoke test (50k steps to validate config + dataset wiring):

    python -m pipeline.train.train --component vqvae   --max_steps 50000

Override the data folder if you want to train on a smoke subset:

    python -m pipeline.train.train --component vqvae \\
        --max_steps 50000 \\
        --data_folder try_motionbricks/datasets/motionbricks-soma-smoke

DEPENDENCIES
============
- motionbricks (installed editable from CephFS in container)
- pipeline.data.motion_dataset (this repo)
- BONES-SEED preprocessed features under datasets/motionbricks-soma/all
- stats under out/motionbricks_<comp>_soma/version_1/stats/motion/{mean,std}.npy
- skeleton artifacts under out/motionbricks_<comp>_soma/version_1/skeleton/...
"""

import argparse
import copy
import os
import sys
from pathlib import Path

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from torch.utils.data import DataLoader

from motionbricks.helper.pl_util import load_motion_rep

# Our real Dataset + collate
from pipeline.data.motion_dataset import MotionDataset
from motionbricks.data.synthetic_dataset import collate_batch as _synthetic_collate


COMPONENTS = ["vqvae", "pose", "root"]

# skeleton -> output-dir suffix
_SUFFIX_BY_SKELETON = {
    "somaskel77": "_soma",
    "somabody25": "_soma_body",
    "avatar08body23": "_avatar08_body",
    "avatar08full61": "_avatar08_full",
}


def _fmt(v):
    return "n/a" if v is None else f"{v:.4f}"


def _wandb_enabled(args) -> bool:
    if getattr(args, "use_wandb", False):
        return True
    v = os.environ.get("USE_WANDB", "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _resolve_wandb_settings(conf, version_dir, args):
    """Project/entity/run name: CLI > env > hparams loggers section."""
    lg = conf.get("loggers", {}) if conf is not None else {}
    project = (
        args.wandb_project
        or os.environ.get("WANDB_PROJECT")
        or lg.get("wandb_project", "motionbricks")
    )
    entity = (
        args.wandb_entity
        or os.environ.get("WANDB_ENTITY")
        or lg.get("wandb_entity")
        or None
    )
    name = (
        args.wandb_run_name
        or os.environ.get("WANDB_RUN_NAME")
        or lg.get("wandb_run_name")
        or version_dir.name
    )
    return str(project), (str(entity) if entity else None), str(name)


def make_loggers(conf, version_dir, args):
    """CSV always; optional WandbLogger for live charts on wandb.ai."""
    csv_logger = CSVLogger(save_dir=str(version_dir), name="csv_logs")
    if not _wandb_enabled(args):
        return csv_logger
    if not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError(
            "USE_WANDB=1 but WANDB_API_KEY is unset. "
            "Export it or put one line in try_motionbricks/secrets/wandb_api_key"
        )
    project, entity, name = _resolve_wandb_settings(conf, version_dir, args)
    import wandb
    kwargs = dict(
        project=project,
        name=name,
        save_dir=str(version_dir),
        log_model=False,
        settings=wandb.Settings(
            init_timeout=int(os.environ.get("WANDB_INIT_TIMEOUT", "60")),
        ),
    )
    if entity:
        kwargs["entity"] = entity
    group = os.environ.get("WANDB_GROUP") or (
        conf.get("loggers", {}).get("wandb_group") if conf is not None else None
    )
    if group:
        kwargs["group"] = str(group)
    print(f"wandb:           entity={entity or '(default)'} project={project} "
          f"run={name}", flush=True)
    return [csv_logger, WandbLogger(**kwargs)]


class PrintLossCallback(Callback):
    """Print train loss every `log_every` steps and train+val loss at each
    validation, so over-fitting is visible in the (file-based) Taiji logs."""

    def __init__(self, log_every=50):
        self.log_every = max(1, int(log_every))

    @staticmethod
    def _get(metrics, *keys):
        for k in keys:
            if k in metrics:
                try:
                    return float(metrics[k])
                except (TypeError, ValueError):
                    pass
        return None

    @staticmethod
    def _gpu_stats():
        """Best-effort GPU snapshot for train.log (no nvidia-smi subprocess needed)."""
        if not torch.cuda.is_available():
            return ""
        parts = []
        try:
            alloc = torch.cuda.memory_allocated() / (1024 ** 3)
            reserved = torch.cuda.memory_reserved() / (1024 ** 3)
            parts.append(f"mem={alloc:.1f}/{reserved:.1f}GB")
        except Exception:
            pass
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            u = pynvml.nvmlDeviceGetUtilizationRates(h)
            parts.append(f"gpu_util={u.gpu}%")
            parts.append(f"mem_util={u.memory}%")
        except Exception:
            pass
        return ("  " + "  ".join(parts)) if parts else ""

    def on_train_batch_end(self, trainer, pl_module, *a, **k):
        step = trainer.global_step
        if step % self.log_every != 0:
            return
        m = trainer.callback_metrics
        loss = self._get(m, "loss/train_loss_step", "loss/train_loss_epoch", "loss/train_loss")
        recons = self._get(m, "loss/train_l_recons_pose_step", "loss/train_l_recons_pose_epoch")
        commit = self._get(m, "loss/train_l_commit_pose_step", "loss/train_l_commit_pose_epoch")
        tokpred = self._get(m, "loss/train_l_token_pred_step", "loss/train_l_token_pred_epoch")
        ppl = self._get(m, "loss/train_perplexity_pose_step", "loss/train_perplexity_pose_epoch")
        print(f"[train] step={step:>7d}  loss={_fmt(loss)}  recons={_fmt(recons)}"
              f"  commit={_fmt(commit)}  tok_pred={_fmt(tokpred)}  perplexity={_fmt(ppl)}{self._gpu_stats()}", flush=True)

    def on_validation_end(self, trainer, pl_module):
        step = trainer.global_step
        m = trainer.callback_metrics
        val = self._get(m, "loss/val_loss", "loss/val_loss_epoch")
        val_rec = self._get(m, "loss/val_l_recons_pose", "loss/val_l_recons_pose_epoch")
        val_ppl = self._get(m, "loss/val_perplexity_pose", "loss/val_perplexity_pose_epoch")
        train = self._get(m, "loss/train_loss_epoch", "loss/train_loss_step", "loss/train_loss")
        gap = (val - train) if (val is not None and train is not None) else None
        print("=" * 72, flush=True)
        print(f"[ VAL ] step={step:>7d}  val_loss={_fmt(val)}  train_loss={_fmt(train)}"
              f"  gap(val-train)={_fmt(gap)}  val_recons={_fmt(val_rec)}"
              f"  val_perplexity={_fmt(val_ppl)}", flush=True)
        print("=" * 72, flush=True)

# Dev box often uses a long Ceph bind path; Taiji workers typically mount only
# the short prefix.  MotionDataset needs the path that actually contains *.npy.
_CEPH_LONG_PREFIX = "/apdcephfs/share_4502729/apdcephfs_cq11/share_4502729"
_CEPH_SHORT_PREFIX = "/apdcephfs_cq11/share_4502729"


def _folder_has_any_npy(folder: str) -> bool:
    try:
        with os.scandir(folder) as it:
            for ent in it:
                if ent.is_file() and ent.name.endswith(".npy"):
                    return True
    except OSError:
        return False
    return False


def resolve_motion_feature_data_folder(folder: str) -> str:
    """Pick a dataset root that contains .npy clips (Taiji vs dev path aliases)."""
    if _folder_has_any_npy(folder):
        return folder
    if folder.startswith(_CEPH_LONG_PREFIX):
        alt = _CEPH_SHORT_PREFIX + folder[len(_CEPH_LONG_PREFIX) :]
        if _folder_has_any_npy(alt):
            return alt
    elif folder.startswith(_CEPH_SHORT_PREFIX):
        alt = _CEPH_LONG_PREFIX + folder[len(_CEPH_SHORT_PREFIX) :]
        if _folder_has_any_npy(alt):
            return alt
    return folder


def _resolve_repo_paths():
    """Auto-detect try_motionbricks/ root regardless of CephFS prefix."""
    here = Path(__file__).resolve().parent.parent.parent
    return here


def load_hparams(try_motionbricks_root, component, max_steps, suffix="_soma"):
    """Load + resolve SOMA hparams.yaml for a component.

    `suffix` selects the skeleton variant's output dirs: "_soma" (full
    77-joint) or "_soma_body" (body-only: no fingers, no face).
    """
    version_dir = try_motionbricks_root / "out" / f"motionbricks_{component}{suffix}" / "version_1"
    hparams_path = version_dir / "hparams.yaml"
    if not hparams_path.exists():
        _skel_arg = {
            "_soma": "",
            "_soma_body": " --skeleton somabody25",
            "_avatar08_body": " --skeleton avatar08body23",
            "_avatar08_full": " --skeleton avatar08full61",
        }.get(suffix, "")
        raise FileNotFoundError(
            f"hparams not found: {hparams_path}\n"
            "Run `python -m pipeline.tools.generate_soma_hparams"
            + _skel_arg
            + "` first."
        )

    conf = OmegaConf.load(str(hparams_path))

    with open_dict(conf):
        # Resolve relative skeleton/stats folder paths to absolute paths under
        # our try_motionbricks/out/<comp>/version_1/...
        rel_skel = str(conf.skeleton.folder)
        if not os.path.isabs(rel_skel):
            conf.skeleton.folder = str(version_dir / "skeleton")

        rel_stats = str(conf.motion_rep.stats.folder)
        if not os.path.isabs(rel_stats):
            conf.motion_rep.stats.folder = str(version_dir / "stats" / "motion")

        # Resolve VQVAE ckpt path (only relevant for pose model) to absolute
        if hasattr(conf.model.args, "vqvae_model_ckpt_path"):
            vqvae_ckpt = str(conf.model.args.vqvae_model_ckpt_path)
            if not os.path.isabs(vqvae_ckpt):
                conf.model.args.vqvae_model_ckpt_path = str(
                    try_motionbricks_root / vqvae_ckpt
                )

        # ---- single-host overrides (we'll override devices/num_nodes via CLI) ----
        conf.trainer.max_steps = max_steps
        conf.trainer.accelerator = "auto"
        conf.trainer.enable_progress_bar = True
        conf.trainer.log_every_n_steps = 50
        conf.trainer.num_sanity_val_steps = 0

        # Resolve ${trainer.max_steps} in scheduler
        conf.model.scheduler.num_training_steps = max_steps

        # Strip hydra interpolation placeholders that would fail outside hydra-runtime
        conf.id = "soma"
        conf.run_dir = str(try_motionbricks_root / "out" / f"motionbricks_{component}{suffix}" / "runs")
        conf.out_dir = str(try_motionbricks_root / "out" / f"motionbricks_{component}{suffix}")

        conf.data.folder = resolve_motion_feature_data_folder(str(conf.data.folder))

    # Resolve all ${} interpolations once, then re-wrap as DictConfig
    resolved = OmegaConf.to_container(conf, resolve=True)
    return OmegaConf.create(resolved), version_dir


def _global_norm_stats(motion_rep):
    """Extract the 282-dim GLOBAL-rep (mean, std, eps, legacy) that the model
    un-normalizes with, so the dataloader can return ALREADY-normalized motion
    (the exact inverse of model.global_motion_rep.unnormalize()).

    Returns (None, None, 1e-5, False) if stats are unavailable.
    """
    if motion_rep is None:
        return None, None, 1e-5, False
    try:
        g_stats = motion_rep.dual_rep.global_motion_rep.stats
    except AttributeError:
        return None, None, 1e-5, False
    if g_stats is None or not g_stats.is_loaded():
        return None, None, 1e-5, False
    mean = g_stats.mean.detach().cpu().numpy().astype("float32")
    std = g_stats.std.detach().cpu().numpy().astype("float32")
    eps = float(getattr(g_stats, "eps", 1e-5))
    legacy = bool(getattr(g_stats, "legacy", False))
    return mean, std, eps, legacy


def make_dataset(conf, fps, manifest=None, seed=None, lmdb_path=None,
                 motion_rep=None):
    """Build our real-data MotionDataset from the data section of hparams.

    `manifest` (optional) restricts the dataset to a split's clips while still
    reading the feature .npy from `conf.data.folder` (so one feature folder
    backs train/val/test via separate manifests — no per-file symlinks).

    `lmdb_path` (optional) + loading_mode='lmdb' serves features from a single
    memory-mapped LMDB instead of per-clip .npy (shared page cache across ranks).

    `motion_rep` (optional but REQUIRED for correct training): when provided, the
    dataset returns the ALREADY-normalized global motion feature, using the same
    global-rep stats the model un-normalizes with.  The on-disk features are RAW;
    the MotionBricks model consumes normalized motion (is_normalized=True), so
    omitting this leads to a double-un-normalization that corrupts root/height.
    """
    folder = conf.data.folder
    max_seconds = float(conf.data.motion_sampler.max_seconds) \
        if hasattr(conf.data, "motion_sampler") else 30.0
    norm_mean, norm_std, norm_eps, norm_legacy = _global_norm_stats(motion_rep)
    if norm_mean is not None:
        print(f"[make_dataset] normalizing motion with global stats "
              f"(dim={norm_mean.shape[0]}, eps={norm_eps}, legacy={norm_legacy})")
    else:
        print("[make_dataset] WARNING: no global stats -> dataset returns RAW "
              "motion (model expects NORMALIZED; pass motion_rep to fix)")
    return MotionDataset(
        folder=folder,
        max_seconds=max_seconds,
        fps=float(fps),
        loading_mode=getattr(conf.data, "motion_loading_mode", "memmap"),
        randomize_first_heading=False,  # not yet implemented in our minimal dataset
        manifest=manifest,
        seed=seed,
        lmdb_path=lmdb_path,
        norm_mean=norm_mean,
        norm_std=norm_std,
        norm_eps=norm_eps,
        norm_legacy=norm_legacy,
    )


def make_dataloader(conf, dataset, shuffle, batch_size, num_workers):
    """Build the training DataLoader."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=_synthetic_collate,
        persistent_workers=(num_workers > 0),
    )


def build_model(conf, motion_rep, want_val=False):
    """Component-aware model building.  Mirrors NVIDIA's train_<comp>.py logic.

    When `want_val` is True and the model is the VQVAE, swap the hydra
    `_target_` to our `MotionVQVAEModelWithVal` subclass (adds a validation_step
    that reuses the official training_step but logs `loss/val_*`).  All other
    behaviour / weights are the official model's.
    """
    model_conf = copy.deepcopy(conf.model)

    with open_dict(model_conf):
        if want_val and str(model_conf.get("_target_", "")).endswith(
            "motion_vqvae.MotionVQVAEModel"
        ):
            model_conf._target_ = (
                "pipeline.train.vqvae_val_model.MotionVQVAEModelWithVal"
            )
        # pose VQVAE network (frozen, weights loaded from disk by model)
        pose_vqvae_net = None
        if model_conf.get("pose_vqvae_network", None) is not None:
            pose_vqvae_net = instantiate(
                model_conf.pose_vqvae_network,
                motion_rep=motion_rep.dual_rep.local_motion_rep,
            )

        # backbone network (some components have one, some don't —
        # for vqvae the model itself IS the network, no separate backbone)
        backbone_net = None
        if model_conf.get("backbone_network", None) is not None:
            backbone_net = instantiate(
                model_conf.backbone_network,
                motion_rep=motion_rep,
                _recursive_=False,
            )

        # optimizer / scheduler (partial; bound to params at fit-time)
        optimizer_fn = instantiate(model_conf.optimizer)
        scheduler_fn = (instantiate(model_conf.scheduler)
                        if model_conf.get("scheduler", None) is not None else None)

        # build the model itself
        kwargs = dict(
            motion_rep=motion_rep,
            optimizer=optimizer_fn,
            scheduler=scheduler_fn,
            _recursive_=False,
        )
        if pose_vqvae_net is not None:
            kwargs["pose_vqvae_network"] = pose_vqvae_net
        if backbone_net is not None:
            kwargs["backbone_network"] = backbone_net
        # root_vqvae_network is None per hparams
        kwargs["root_vqvae_network"] = None

        model = instantiate(model_conf, **kwargs)

    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--component", required=True, choices=COMPONENTS)
    ap.add_argument("--skeleton", default="somaskel77",
                    choices=["somaskel77", "somabody25",
                             "avatar08body23", "avatar08full61"],
                    help="output-dir + skeleton variant. avatar08body23 = "
                         "Biped body-only (no fingers, out/*_avatar08_body); "
                         "avatar08full61 = Biped WITH fingers (out/*_avatar08_full). "
                         "Must match the hparams from generate_soma_hparams.")
    ap.add_argument("--max_steps", type=int, default=2000001,
                    help="total training steps")
    ap.add_argument("--devices", type=int, default=None,
                    help="GPUs per node (default: from hparams)")
    ap.add_argument("--num_nodes", type=int, default=None,
                    help="total nodes (default: from hparams)")
    ap.add_argument("--batch_size", type=int, default=None,
                    help="per-GPU batch size (default: from hparams)")
    ap.add_argument("--num_workers", type=int, default=None,
                    help="dataloader workers (default: from hparams)")
    ap.add_argument("--lmdb_path", default=None,
                    help="path to a packed features LMDB (see "
                         "pipeline.data.pack_features_lmdb). Use together with "
                         "--loading_mode lmdb.")
    ap.add_argument("--loading_mode", default=None,
                    choices=["memmap", "full", "preload", "lmdb"],
                    help="dataset loading mode. 'preload' loads ALL clips into "
                         "RAM once (best for small corpora; avoids per-step "
                         "CephFS reads). Default: from hparams (memmap).")
    ap.add_argument("--data_folder", default=None,
                    help="override data folder (e.g. for smoke subset)")
    ap.add_argument("--seed", type=int, default=None,
                    help="random seed (default: from hparams)")
    ap.add_argument("--try_motionbricks_root", default=None,
                    help="root of try_motionbricks/ (auto-detected if omitted)")
    ap.add_argument("--train_manifest", default=None,
                    help="MotionDataset manifest for the TRAIN split (clips read "
                         "from conf.data.folder). If omitted, trains on the whole folder.")
    ap.add_argument("--val_manifest", default=None,
                    help="MotionDataset manifest for the VAL split; enables val-loss "
                         "logging (vqvae only). If omitted, no validation.")
    ap.add_argument("--val_check_interval", type=int, default=2000,
                    help="run validation every N training steps")
    ap.add_argument("--ckpt_every", type=int, default=10000,
                    help="save a checkpoint every N training steps")
    ap.add_argument("--limit_val_batches", type=float, default=1.0,
                    help="fraction (or count) of val batches per validation")
    ap.add_argument("--use_wandb", action="store_true",
                    help="also log to Weights & Biases (needs WANDB_API_KEY)")
    ap.add_argument("--wandb_project", default=None,
                    help="wandb project (default: motionbricks or WANDB_PROJECT)")
    ap.add_argument("--wandb_entity", default=None,
                    help="wandb entity/team (default: WANDB_ENTITY)")
    ap.add_argument("--wandb_run_name", default=None,
                    help="wandb run name (default: WANDB_RUN_NAME or hparams)")
    ap.add_argument("--out_suffix", default=None,
                    help="override the output-dir suffix (e.g. '_avatar08_body_notp') "
                         "to read/write a parallel experiment namespace. Default: "
                         "derived from --skeleton.")
    args = ap.parse_args()

    # Path resolution
    try_mb = (Path(args.try_motionbricks_root)
              if args.try_motionbricks_root else _resolve_repo_paths())

    suffix = args.out_suffix or _SUFFIX_BY_SKELETON[args.skeleton]

    print("=" * 79)
    print(f" SOMA training: component = {args.component}  (skeleton={args.skeleton})")
    print("=" * 79)
    print(f"try_motionbricks: {try_mb}")
    print(f"max_steps:        {args.max_steps}")

    conf, version_dir = load_hparams(try_mb, args.component, args.max_steps,
                                     suffix=suffix)

    # CLI overrides
    if args.devices is not None:
        conf.trainer.devices = args.devices
    if args.num_nodes is not None:
        conf.trainer.num_nodes = args.num_nodes
    if args.batch_size is not None:
        conf.dataloader.batch_size = args.batch_size
    if args.num_workers is not None:
        conf.dataloader.num_workers = args.num_workers
    if args.loading_mode is not None:
        with open_dict(conf):
            conf.data.motion_loading_mode = args.loading_mode
    if args.data_folder is not None:
        conf.data.folder = args.data_folder
    if args.seed is not None:
        conf.seed = args.seed

    print(f"trainer.devices:  {conf.trainer.devices}")
    print(f"trainer.num_nodes:{conf.trainer.num_nodes}")
    print(f"batch_size:       {conf.dataloader.batch_size}")
    print(f"num_workers:      {conf.dataloader.num_workers}")
    print(f"loading_mode:     {getattr(conf.data, 'motion_loading_mode', 'memmap')}")
    print(f"data.folder:      {conf.data.folder}")
    print(f"skeleton.folder:  {conf.skeleton.folder}")
    print(f"stats.folder:     {conf.motion_rep.stats.folder}")

    # Reproducibility
    pl.seed_everything(conf.seed)

    # ----------- build motion_rep + model + dataset -----------
    motion_rep = load_motion_rep(conf)
    feat_dim = len(motion_rep.indices['all'])
    print(f"motion_rep:       {type(motion_rep).__name__}, "
          f"skeleton={motion_rep.skeleton.name}, fps={motion_rep.fps}, "
          f"nbjoints={motion_rep.skeleton.nbjoints}, feat_dim={feat_dim}")

    want_val = (args.component == "vqvae" and args.val_manifest is not None)
    model = build_model(conf, motion_rep, want_val=want_val)
    print(f"model:            {type(model).__name__}")
    if hasattr(model, "vqvae_model_loaded"):
        print(f"  vqvae loaded:   {model.vqvae_model_loaded}")

    # ----------- datasets (manifest-based train/val split) -----------
    train_dataset = make_dataset(conf, fps=conf.fps,
                                 manifest=args.train_manifest, seed=conf.seed,
                                 lmdb_path=args.lmdb_path, motion_rep=motion_rep)
    print(f"train_dataset:    {train_dataset!r}")
    train_loader = make_dataloader(
        conf, train_dataset, shuffle=True,
        batch_size=conf.dataloader.batch_size,
        num_workers=conf.dataloader.num_workers,
    )

    val_loader = None
    if want_val:
        val_dataset = make_dataset(conf, fps=conf.fps,
                                   manifest=args.val_manifest, seed=conf.seed,
                                   lmdb_path=args.lmdb_path, motion_rep=motion_rep)
        print(f"val_dataset:      {val_dataset!r}")
        val_loader = make_dataloader(
            conf, val_dataset, shuffle=False,
            batch_size=conf.dataloader.batch_size,
            num_workers=min(4, int(conf.dataloader.num_workers)),
        )

    # ----------- logger + callbacks (train & val loss visible + ckpts) -----------
    ckpt_dir = str(version_dir / "checkpoints")
    logger = make_loggers(conf, version_dir, args)
    callbacks = [
        PrintLossCallback(log_every=conf.trainer.log_every_n_steps),
        ModelCheckpoint(
            dirpath=ckpt_dir,
            filename="model-{step:07d}",
            every_n_train_steps=args.ckpt_every,
            save_top_k=-1,
            save_last=True,
        ),
    ]
    print(f"checkpoints ->    {ckpt_dir}  (every {args.ckpt_every} steps)")
    print(f"csv metrics  ->   {version_dir}/csv_logs/")
    if _wandb_enabled(args):
        proj, ent, rname = _resolve_wandb_settings(conf, version_dir, args)
        ent_s = ent or "(default account)"
        print(f"wandb charts ->   https://wandb.ai/{ent_s}/{proj}/runs  (run={rname})")
    print(f"validation   ->   {'every %d steps' % args.val_check_interval if want_val else 'disabled'}")

    # ----------- trainer -----------
    multi = conf.trainer.num_nodes * conf.trainer.devices > 1
    if want_val:
        val_kwargs = dict(check_val_every_n_epoch=None,
                          val_check_interval=args.val_check_interval,
                          limit_val_batches=args.limit_val_batches,
                          num_sanity_val_steps=2)
    else:
        val_kwargs = dict(num_sanity_val_steps=0)
    trainer = pl.Trainer(
        max_steps=conf.trainer.max_steps,
        devices=conf.trainer.devices,
        num_nodes=conf.trainer.num_nodes,
        accelerator=conf.trainer.accelerator,
        strategy=conf.trainer.strategy if multi else "auto",
        precision=conf.trainer.precision,
        gradient_clip_val=conf.trainer.gradient_clip_val,
        enable_progress_bar=False,
        log_every_n_steps=conf.trainer.log_every_n_steps,
        enable_checkpointing=True,
        logger=logger,
        callbacks=callbacks,
        **val_kwargs,
    )

    print("starting fit ...")
    if val_loader is not None:
        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    else:
        trainer.fit(model, train_dataloaders=train_loader)
    print("training complete.")


if __name__ == "__main__":
    main()
