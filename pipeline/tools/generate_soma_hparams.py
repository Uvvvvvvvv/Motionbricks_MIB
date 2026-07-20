"""Generate SOMA-skeleton hparams.yaml files for vqvae / pose / root.

Loads NVIDIA's G1 hparams.yaml (from the cloned GR00T-WholeBodyControl/motionbricks
repo) and patches:
  - skeleton class & names: G1Skeleton34 / g1skel34  ->  SOMASkel77 / somaskel77
  - skeleton folder + stats folder paths: out/motionbricks_<C>/...  ->  out/motionbricks_<C>_soma/...
  - dataset class: motionbricks.motionlib.data.motion_dataset.MotionDataset  ->  pipeline.data.motion_dataset.MotionDataset
  - collate fn:    motionbricks.motionlib.data.utils.collate_batch          ->  pipeline.data.motion_dataset.collate_batch
  - data folder + name: motionbricks-G1  ->  motionbricks-SOMA
  - data.text_embeddings: null (we don't have text)
  - data text augmentation knobs: disabled
  - VQVAE ckpt path (in pose) -> SOMA path
  - wandb_run / wandb_run_name: motionbricks_<C> -> motionbricks_<C>_soma
  - callback dirpath: same folder rename

We DO NOT modify model dimensions (encoder_state_dim / decoder_state_dim / ...) —
the model code (vqvae.py, pose_backbone.py, root_backbone.py) re-derives these
from the motion_rep at init time, so SOMA's 77-joint feature dim (~691) is
auto-applied.

USAGE
=====
    python -m pipeline.tools.generate_soma_hparams

Outputs:
    try_motionbricks/out/motionbricks_vqvae_soma/version_1/hparams.yaml
    try_motionbricks/out/motionbricks_pose_soma/version_1/hparams.yaml
    try_motionbricks/out/motionbricks_root_soma/version_1/hparams.yaml
"""

import argparse
import re
import sys
from pathlib import Path


COMPONENTS = ["vqvae", "pose", "root"]

# Skeleton variants: which class/name token/dir-suffix/dataset folder each uses.
SKELETON_CHOICES = ("somaskel77", "somabody25", "avatar08body23", "avatar08full61")
_SKELETON_SPEC = {
    # skeleton           (g1skel34->token,  G1Skeleton34->class,                       dir suffix,        dataset subdir)
    "somaskel77":    ("somaskel77",     "pipeline.skeletons.soma.SOMASkel77",     "_soma",          "motionbricks-soma"),
    "somabody25":    ("somabody25",     "pipeline.skeletons.soma.SOMABody25",     "_soma_body",     "motionbricks-soma-body"),
    "avatar08body23": ("avatar08body23", "pipeline.skeletons.avatar08.Avatar08Body23", "_avatar08_body", "motionbricks-avatar08-body"),
    "avatar08full61": ("avatar08full61", "pipeline.skeletons.avatar08.Avatar08Full61", "_avatar08_full", "motionbricks-avatar08-full"),
}

_AVATAR08_HPARAM_PATCHES = [
    # nb_code_per_head = round(2^(log2(nb)/num_heads)) must satisfy
    # nb_code_per_head**num_heads == nb_code; with num_heads=8 and code_dim=256,
    # nb_code=256 (2^8) works; nb_code=512 does not.
    (r"^(\s*)nb_code:\s*\d+\s*$",                    r"\g<1>nb_code: 256"),
    (r"^(\s*)width:\s*\d+\s*$",                      r"\g<1>width: 256"),
    (r"^(\s*)depth:\s*\d+\s*$",                      r"\g<1>depth: 3"),
    (r"^(\s*)lr:\s*[\d.eE+\-]+\s*$",                 r"\g<1>lr: 1.0e-04"),
    (r"^(\s*)num_warmup_steps:\s*\d+\s*$",           r"\g<1>num_warmup_steps: 2000"),
    (r"^(\s*)keyframe_num_warmup_steps:\s*\d+\s*$",  r"\g<1>keyframe_num_warmup_steps: 10000"),
    (r"^(\s*)batch_size:\s*\d+\s*$",                 r"\g<1>batch_size: 256"),
    (r"^(\s*)num_workers:\s*\d+\s*$",                r"\g<1>num_workers: 8"),
    # The pose hparams point at the VQVAE checkpoint to load.  NVIDIA's G1
    # default trains the VQVAE to 2,000,000 steps, but our single-GPU avatar08
    # VQVAE run stops at 100,000 (model-step=0100000.ckpt).  Rewrite the step so
    # pose_model._load_vqvae_models finds a real file instead of silently
    # falling back to RANDOM VQVAE weights.  Keep in sync with MAX_STEPS in
    # taiji_upload_avatar08_train_vqvae/start.sh.
    (r"model-step=\d+\.ckpt",                        r"model-step=0100000.ckpt"),
]

# ~80k+ clip corpora: follows the MotionBricks paper's recommended tokenizer
# config (128-256 tokens/head).  We use 4 heads x 128 codes/head (lower end of
# the range -> better NPSS / temporal coherence).  nb_code = 128^4 = 268435456.
_AVATAR08_BIGDATA_PATCHES = [
    (r"^(\s*)nb_code:\s*\d+\s*$",                    r"\g<1>nb_code: 268435456"),
    (r"^(\s*)width:\s*\d+\s*$",                      r"\g<1>width: 512"),
    (r"^(\s*)depth:\s*\d+\s*$",                      r"\g<1>depth: 6"),
    (r"^(\s*)code_dim:\s*\d+\s*$",                   r"\g<1>code_dim: 256"),
    (r"^(\s*)output_emb_width:\s*\d+\s*$",           r"\g<1>output_emb_width: 256"),
    (r"^(\s*)num_heads:\s*\d+\s*$",                  r"\g<1>num_heads: 4"),
]


def _patch_avatar08_small_data(text):
    """Scale the VQVAE hyperparameters down for the small avatar08 corpus.

    NOTE: the `lr` / `num_warmup_steps` patches deliberately do NOT touch
    `final_lr` / `keyframe_num_warmup_steps` because their key lines don't match
    the anchored `^(\\s*)lr:` / `^(\\s*)num_warmup_steps:` patterns.
    """
    for pat, repl in _AVATAR08_HPARAM_PATCHES:
        text = re.sub(pat, repl, text, flags=re.MULTILINE)
    return text


def _patch_avatar08_bigdata(text):
    """Scale VQVAE for ~80k+ motion clips at literature 'big data' capacity."""
    for pat, repl in _AVATAR08_BIGDATA_PATCHES:
        text = re.sub(pat, repl, text, flags=re.MULTILINE)
    return text


def _patch_vqvae_token_pred_loss(text, coeff=0.1):
    """Enable causal next-token auxiliary loss during Stage-1 VQVAE training."""
    if re.search(r"^\s*token_pred_loss_coeff:\s*", text, flags=re.MULTILINE):
        return re.sub(
            r"^(\s*)token_pred_loss_coeff:\s*[\d.eE+\-]+\s*$",
            rf"\g<1>token_pred_loss_coeff: {coeff}",
            text,
            flags=re.MULTILINE,
        )
    return re.sub(
        r"^(\s*commit_loss_coeff:\s*[\d.eE+\-]+\s*)$",
        rf"\1\n    token_pred_loss_coeff: {coeff}",
        text,
        flags=re.MULTILINE,
        count=1,
    )


def _patch_max_tokens(text, comp, max_tokens):
    """Set pose/root max_tokens for longer MIB windows.

    VQVAE is convolutional and can decode longer token sequences; the hard
    inference cap lives in the pose/root backbones through their position and
    length embeddings, so only those components should be structurally resized.
    """
    if max_tokens is None or comp not in ("pose", "root"):
        return text
    text = re.sub(
        r"^(\s*)max_tokens:\s*\d+\s*$",
        rf"\g<1>max_tokens: {int(max_tokens)}",
        text,
        flags=re.MULTILINE,
    )
    if comp == "root":
        text = re.sub(
            r"^(\s*)max_off_target_tokens_to_sample:\s*\d+\s*$",
            rf"\g<1>max_off_target_tokens_to_sample: {int(max_tokens)}",
            text,
            flags=re.MULTILINE,
        )
    return text


def _patch_text(g1_text, comp, soma_data_folder, motionbricks_repo_path,
                skel_token="somaskel77",
                skel_class="pipeline.skeletons.soma.SOMASkel77",
                suffix="_soma"):
    """Apply string-level patches to G1 hparams.yaml text -> SOMA version.

    String-level patching (rather than yaml load/edit/dump) is used to
    preserve hydra's `${...}` interpolations and the original key
    ordering / comments without round-trip artefacts.

    `skel_token` / `skel_class` / `suffix` select the skeleton variant:
    the full 77-joint SOMA (`somaskel77` / `_soma`) or the body-only 25-joint
    SOMA (`somabody25` / `_soma_body`, no fingers, no face).
    """
    t = g1_text

    # ---- Component-folder paths --------------------------------------
    # `motionbricks_<comp>/version_1/...` -> `motionbricks_<comp><suffix>/version_1/...`
    # This handles skeleton folder, stats folder, checkpoint dirpath, etc.
    for c in COMPONENTS:
        t = re.sub(
            rf"motionbricks_{c}/version_1/",
            f"motionbricks_{c}{suffix}/version_1/",
            t,
        )

    # ---- Skeleton class / name ---------------------------------------
    # base_name: g1skel34   ->  base_name: <skel_token>
    # name:      g1skel34   ->  name:      <skel_token>
    t = re.sub(r"\bg1skel34\b", skel_token, t)
    t = re.sub(
        r"motionbricks\.motionlib\.core\.skeletons\.g1\.G1Skeleton34",
        skel_class,
        t,
    )

    # ---- Dataset class -----------------------------------------------
    t = re.sub(
        r"motionbricks\.motionlib\.data\.motion_dataset\.MotionDataset",
        "pipeline.data.motion_dataset.MotionDataset",
        t,
    )
    # collate fn (different names across G1 hparams; cover both)
    t = re.sub(
        r"motionbricks\.motionlib\.data\.utils\.collate_batch",
        "pipeline.data.motion_dataset.collate_batch",
        t,
    )

    # ---- Data folder / name ------------------------------------------
    # name: motionbricks-G1  ->  motionbricks-SOMA
    t = re.sub(r"\bname:\s*motionbricks-G1\b",
               "name: motionbricks-SOMA", t)
    t = re.sub(r"\bmotionbricks-G1\b", "motionbricks-SOMA", t)

    # data.folder: ../datasets/motionbricks-SOMA  ->  absolute SOMA dataset path
    t = re.sub(
        r"^(\s*)folder:\s*\.\./datasets/motionbricks-SOMA\s*$",
        rf"\1folder: {soma_data_folder}",
        t,
        flags=re.MULTILINE,
    )

    # ---- Disable text-related knobs (we don't have text annotations) -
    t = re.sub(
        r"^(\s*)text_embeddings:\s*[^\n]+$",
        r"\1text_embeddings: null",
        t,
        flags=re.MULTILINE,
    )
    # If pose hparams exists with prob_provide_text_emb, set to 0
    t = re.sub(
        r"(\s*)prob_provide_text_emb:\s*[\d.]+",
        r"\g<1>prob_provide_text_emb: 0.0",
        t,
    )
    # Disable `augment_text` and other text knobs that read JSON files we don't have
    for key in ("augment_text", "use_natural_desc", "use_short_desc",
                "use_technical_desc", "use_nv_overview_desc",
                "timelines_mode"):
        t = re.sub(
            rf"^(\s*){key}:\s*true\s*$",
            rf"\1{key}: false",
            t,
            flags=re.MULTILINE,
        )

    # ---- wandb names -------------------------------------------------
    for c in COMPONENTS:
        t = re.sub(
            rf"\bmotionbricks_{c}\b(?!_soma)",
            f"motionbricks_{c}{suffix}",
            t,
        )

    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent.parent.parent
    ap.add_argument("--motionbricks_repo",
                    default=str(here / "GR00T-WholeBodyControl/motionbricks"),
                    help="path to NVIDIA's motionbricks repo (containing out/)")
    ap.add_argument("--try_motionbricks_root", default=str(here),
                    help="our try_motionbricks/ root (contains out/, datasets/, ...)")
    ap.add_argument("--skeleton", default="somaskel77", choices=SKELETON_CHOICES,
                    help="'somaskel77' (full 77 joints, writes *_soma dirs), "
                         "'somabody25' (SOMA body-only: no fingers/face; writes "
                         "*_soma_body dirs), or 'avatar08body23' (Avatar08 Biped "
                         "body-only: no fingers; writes *_avatar08_body dirs, "
                         "data motionbricks-avatar08-body)")
    ap.add_argument("--data_folder",
                    default=None,
                    help="absolute path to the preprocessed dataset folder "
                         "(default: <try_motionbricks_root>/datasets/"
                         "<motionbricks-soma|-soma-body|-avatar08-body>/all)")
    ap.add_argument("--components", nargs="+", default=COMPONENTS,
                    choices=COMPONENTS)
    ap.add_argument("--avatar08_profile", default="small",
                    choices=["small", "official", "bigdata"],
                    help="Avatar08 hparam scale. 'small' = single-GPU downscale; "
                         "'official' = NVIDIA G1 original; 'bigdata' = ~80k+ "
                         "clips (depth=6, nb_code=16777216, width=512).")
    ap.add_argument("--max_tokens", type=int, default=None,
                    help="override pose/root model.args.max_tokens "
                         "(e.g. 32 for 120-frame pure inserts). VQVAE is not "
                         "changed by this flag.")
    ap.add_argument("--out_suffix", default=None,
                    help="override the output-dir suffix (e.g. '_avatar08_body_notp') "
                         "to write a parallel experiment namespace WITHOUT changing "
                         "the skeleton class or data folder. Default: derived from "
                         "--skeleton.")
    ap.add_argument("--token_pred_coeff", type=float, default=None,
                    help="override VQVAE token_pred_loss_coeff for the bigdata "
                         "profile (e.g. 0 to disable the causal next-token aux "
                         "loss). Default: profile value (0.1).")
    ap.add_argument("--nb_code", type=int, default=None,
                    help="override codebook total nb_code (must equal "
                         "num_heads-th power of per-head codes, e.g. 100000000 "
                         "for 8 heads x 10, or 4294967296 for 4 heads x 256).")
    ap.add_argument("--num_heads", type=int, default=None,
                    help="override quantizer num_heads (must divide code_dim and "
                         "satisfy per_head**num_heads == nb_code).")
    args = ap.parse_args()

    skel_token, skel_class, suffix, data_subdir = _SKELETON_SPEC[args.skeleton]
    if args.out_suffix:
        suffix = args.out_suffix

    nv_out = Path(args.motionbricks_repo) / "out"
    soma_root = Path(args.try_motionbricks_root)

    if args.data_folder is None:
        soma_data_folder = str(soma_root / "datasets" / data_subdir / "all")
    else:
        soma_data_folder = args.data_folder

    # Taiji GPU workers typically mount `/apdcephfs_cq11/...` only; dev boxes may
    # resolve the same tree as `/apdcephfs/share_4502729/apdcephfs_cq11/...`.
    # Always emit the short canonical prefix in YAML so training sees the data.
    _long = "/apdcephfs/share_4502729/apdcephfs_cq11/share_4502729"
    _short = "/apdcephfs_cq11/share_4502729"
    if soma_data_folder.startswith(_long):
        soma_data_folder = _short + soma_data_folder[len(_long) :]

    print(f"NVIDIA G1 hparams source : {nv_out}")
    print(f"SOMA hparams output      : {soma_root}/out/")
    print(f"skeleton                 : {args.skeleton}  (class {skel_class})")
    print(f"output dir suffix        : {suffix}")
    print(f"SOMA data folder         : {soma_data_folder}")
    print(f"components               : {args.components}")
    print()

    for comp in args.components:
        g1_path = nv_out / f"motionbricks_{comp}" / "version_1" / "hparams.yaml"
        soma_path = soma_root / "out" / f"motionbricks_{comp}{suffix}" / "version_1" / "hparams.yaml"

        if not g1_path.exists():
            print(f"[skip] G1 hparams not found for {comp}: {g1_path}")
            continue

        g1_text = g1_path.read_text()
        soma_text = _patch_text(
            g1_text, comp,
            soma_data_folder=soma_data_folder,
            motionbricks_repo_path=str(Path(args.motionbricks_repo).resolve()),
            skel_token=skel_token,
            skel_class=skel_class,
            suffix=suffix,
        )
        # Scale VQVAE hyperparameters for avatar08 corpus size / profile.
        if args.skeleton.startswith("avatar08"):
            if args.avatar08_profile == "small":
                soma_text = _patch_avatar08_small_data(soma_text)
            elif args.avatar08_profile == "bigdata":
                soma_text = _patch_avatar08_bigdata(soma_text)
                if args.nb_code is not None:
                    soma_text = re.sub(
                        r"^(\s*)nb_code:\s*\d+\s*$",
                        rf"\g<1>nb_code: {int(args.nb_code)}",
                        soma_text, flags=re.MULTILINE)
                if args.num_heads is not None:
                    soma_text = re.sub(
                        r"^(\s*)num_heads:\s*\d+\s*$",
                        rf"\g<1>num_heads: {int(args.num_heads)}",
                        soma_text, flags=re.MULTILINE)
        if comp == "vqvae" and args.avatar08_profile == "bigdata":
            tp_coeff = (args.token_pred_coeff
                        if args.token_pred_coeff is not None else 0.1)
            soma_text = _patch_vqvae_token_pred_loss(soma_text, coeff=tp_coeff)
        soma_text = _patch_max_tokens(soma_text, comp, args.max_tokens)

        soma_path.parent.mkdir(parents=True, exist_ok=True)
        soma_path.write_text(soma_text)
        n_lines = len(soma_text.splitlines())
        print(f"[write] {soma_path}  ({n_lines} lines)")

    print()
    print("done. inspect with:")
    for comp in args.components:
        soma_path = soma_root / "out" / f"motionbricks_{comp}{suffix}" / "version_1" / "hparams.yaml"
        print(f"  diff {nv_out}/motionbricks_{comp}/version_1/hparams.yaml \\")
        print(f"       {soma_path}")


if __name__ == "__main__":
    main()
