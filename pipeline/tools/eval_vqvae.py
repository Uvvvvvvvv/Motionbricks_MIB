"""Evaluate a trained VQVAE checkpoint on a held-out split (e.g. test manifest).

Reuses the same forward + loss path as training validation
(`MotionVQVAEModelWithVal.validation_step` -> official `training_step`).

USAGE
=====
    python -m pipeline.tools.eval_vqvae \\
        --skeleton avatar08body23 \\
        --ckpt out/motionbricks_vqvae_avatar08_body/version_1/checkpoints/model-step=0100000.ckpt \\
        --test_manifest datasets/motionbricks-avatar08-body/test.manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pytorch_lightning as pl
import torch
from omegaconf import open_dict

from pipeline.train.train import (
    _SUFFIX_BY_SKELETON,
    _resolve_repo_paths,
    build_model,
    load_hparams,
    make_dataloader,
    make_dataset,
    resolve_motion_feature_data_folder,
)
from motionbricks.helper.pl_util import load_motion_rep


def _fmt(v):
    return "n/a" if v is None else f"{v:.4f}"


def _resolve_manifest_path(path: str, repo_root: Path) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str((repo_root / p).resolve())


def _resolve_ckpt_path(path: str, repo_root: Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = repo_root / p
    p = p.resolve()
    if not p.exists():
        raise FileNotFoundError(f"checkpoint not found: {p}")
    return p


def _collect_val_metrics(trainer: pl.Trainer) -> dict:
    m = trainer.callback_metrics
    keys = [
        "loss/val_loss",
        "loss/val_l_recons_pose",
        "loss/val_l_commit_pose",
        "loss/val_perplexity_pose",
        "loss/val_l_joint_vel",
        "loss/val_l_skate_contact",
        "loss/val_l_recons_pose_local",
        "loss/val_l_recons_pose_global",
        "loss/val_l_recons_root_global",
        "loss/val_l_recons_root_local",
    ]
    out = {}
    for k in keys:
        if k in m:
            v = m[k]
            out[k.replace("loss/val_", "")] = float(v.detach().cpu())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skeleton", default="avatar08body23",
                    choices=["somaskel77", "somabody25",
                             "avatar08body23", "avatar08full61"])
    ap.add_argument("--ckpt", required=True,
                    help="path to Lightning .ckpt (e.g. model-step=0100000.ckpt)")
    ap.add_argument("--test_manifest", required=True,
                    help="MotionDataset manifest JSON for the test split")
    ap.add_argument("--try_motionbricks_root", default=None)
    ap.add_argument("--out_suffix", default=None,
                    help="override output-dir suffix for parallel experiments "
                         "(e.g. _avatar08_body_official_c1e8_notp)")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--loading_mode", default="preload",
                    choices=["memmap", "full", "preload"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--out_json", default=None,
                    help="optional path to write metrics JSON")
    args = ap.parse_args()

    repo = (Path(args.try_motionbricks_root)
            if args.try_motionbricks_root else _resolve_repo_paths())
    suffix = args.out_suffix or _SUFFIX_BY_SKELETON[args.skeleton]
    ckpt_path = _resolve_ckpt_path(args.ckpt, repo)
    test_manifest = _resolve_manifest_path(args.test_manifest, repo)

    print("=" * 72)
    print(" VQVAE evaluation (test split)")
    print("=" * 72)
    print(f"repo:           {repo}")
    print(f"skeleton:       {args.skeleton}")
    print(f"checkpoint:     {ckpt_path}")
    print(f"test_manifest:  {test_manifest}")

    pl.seed_everything(args.seed)

    conf, version_dir = load_hparams(repo, "vqvae", max_steps=100000, suffix=suffix)
    with open_dict(conf):
        conf.data.motion_loading_mode = args.loading_mode
        conf.dataloader.batch_size = args.batch_size
        conf.dataloader.num_workers = args.num_workers
        conf.data.folder = resolve_motion_feature_data_folder(str(conf.data.folder))

    motion_rep = load_motion_rep(conf)
    model = build_model(conf, motion_rep, want_val=True)
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=True)
    if missing or unexpected:
        print(f"[WARN] state_dict mismatch: missing={missing} unexpected={unexpected}",
              file=sys.stderr)

    test_dataset = make_dataset(conf, fps=conf.fps, manifest=test_manifest,
                                seed=args.seed, motion_rep=motion_rep)
    print(f"test_dataset:   {test_dataset!r}")
    test_loader = make_dataloader(
        conf, test_dataset, shuffle=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    accelerator = "gpu" if (args.devices > 0 and torch.cuda.is_available()) else "cpu"
    devices = args.devices if accelerator == "gpu" else 1
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=True,
        num_sanity_val_steps=0,
    )

    print(f"running validate on {len(test_dataset)} clips ...")
    trainer.validate(model, dataloaders=test_loader, ckpt_path=None)

    metrics = _collect_val_metrics(trainer)
    report = {
        "skeleton": args.skeleton,
        "checkpoint": str(ckpt_path),
        "test_manifest": test_manifest,
        "n_clips": len(test_dataset),
        "global_step": int(ckpt.get("global_step", -1)),
        "seed": args.seed,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "metrics": metrics,
    }

    print("=" * 72)
    print("[ TEST ] VQVAE metrics")
    print(f"  loss        = {_fmt(metrics.get('loss'))}")
    print(f"  recons      = {_fmt(metrics.get('l_recons_pose'))}")
    print(f"  commit      = {_fmt(metrics.get('l_commit_pose'))}")
    print(f"  perplexity  = {_fmt(metrics.get('perplexity_pose'))}")
    print(f"  joint_vel   = {_fmt(metrics.get('l_joint_vel'))}")
    print(f"  skate       = {_fmt(metrics.get('l_skate_contact'))}")
    print("=" * 72)

    out_json = args.out_json
    if out_json is None:
        out_json = str(version_dir / "test_eval.json")
    out_path = Path(out_json)
    if not out_path.is_absolute():
        out_path = repo / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
