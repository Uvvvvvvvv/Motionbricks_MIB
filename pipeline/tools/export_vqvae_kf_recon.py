"""VQVAE recon WITH keyframe conditioning on the 4 hx test clips.

The avatar08 pose VQVAE is a keyframe-conditioned in-betweener: during training
the decoder always sees a few GT keyframes (`sample_keyframes`).  Reconstructing
with zero keyframes (see export_vqvae_recon_npz.py) makes the decoder collapse to
a near-static average pose ("floating / micro-motion").  This tool injects GT
keyframes at inference, mirroring training, in two modes:

  * everyN     : a GT keyframe every N frames (+ first/last)
  * boundary   : first n + last n frames as GT keyframes, in-between is generated

USAGE
=====
    python -m pipeline.tools.export_vqvae_kf_recon \\
        --skeleton avatar08body23 \\
        --ckpt out/motionbricks_vqvae_avatar08_body/version_1/checkpoints/model-step=0900000.ckpt \\
        --manifest datasets/motionbricks-avatar08-body/hx_test.manifest.json \\
        --kf_mode everyN --every_n 8 \\
        --out_dir out/motionbricks_vqvae_avatar08_body/version_1/recon_hx_kf_every8
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from pipeline.skeletons.avatar08 import AVATAR08BODY23_SOURCE_INDICES
from pipeline.tools.export_vqvae_recon_npz import (
    _load_sidecar,
    _resolve_path,
    _resolve_source_npz,
    body_rot_mpjpe,
    build_avatar08_npz,
)
from pipeline.tools.vqvae_recon_util import (
    load_vqvae_model,
    local_features_to_body_rotations,
    reconstruct_local_features_kf,
)
from pipeline.train.train import _resolve_repo_paths, resolve_motion_feature_data_folder


def _keyframe_indices(T: int, mode: str, every_n: int, n_bound: int) -> list:
    if mode == "everyN":
        idx = set(range(0, T, max(1, every_n)))
        idx.add(0)
        idx.add(T - 1)
        return sorted(idx)
    if mode == "boundary":
        n = min(n_bound, T // 2)
        return sorted(set(list(range(0, n)) + list(range(T - n, T))))
    if mode == "none":
        return []
    raise ValueError(f"unknown kf_mode {mode!r}")


@torch.no_grad()
def export_one_clip_kf(model, global_motion, source_npz_path, device, kf_indices):
    recon_local, _pad, kf = reconstruct_local_features_kf(
        model, global_motion, device, kf_indices
    )
    body_lr, root_pos = local_features_to_body_rotations(model, recon_local, device)
    npz_dict = build_avatar08_npz(
        source_npz_path,
        body_lr.cpu().numpy().astype(np.float32),
        root_pos.cpu().numpy().astype(np.float32),
    )
    return npz_dict, int(recon_local.shape[0]), kf


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skeleton", default="avatar08body23")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--kf_mode", required=True, choices=["everyN", "boundary", "none"])
    ap.add_argument("--every_n", type=int, default=8)
    ap.add_argument("--n_bound", type=int, default=5)
    ap.add_argument("--try_motionbricks_root", default=None)
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--copy_gt", action="store_true")
    args = ap.parse_args()

    repo = (Path(args.try_motionbricks_root)
            if args.try_motionbricks_root else _resolve_repo_paths())
    ckpt_path = _resolve_path(args.ckpt, repo)
    manifest_path = _resolve_path(args.manifest, repo)
    out_dir = _resolve_path(args.out_dir, repo)

    with open(manifest_path, encoding="utf-8") as f:
        man = json.load(f)
    feat_folder = resolve_motion_feature_data_folder(man["folder"])
    clips = man["clips"]

    device = torch.device("cuda" if args.devices > 0 and torch.cuda.is_available() else "cpu")
    model, _, _ = load_vqvae_model(repo, args.skeleton, ckpt_path, device)

    recon_dir = out_dir / "recon"
    recon_dir.mkdir(parents=True, exist_ok=True)
    if args.copy_gt:
        (out_dir / "gt").mkdir(parents=True, exist_ok=True)

    print(f"device={device}  kf_mode={args.kf_mode}  every_n={args.every_n}  "
          f"n_bound={args.n_bound}  clips={len(clips)}  out={out_dir}")

    summary = []
    for i, clip in enumerate(clips):
        clip_id = clip["id"]
        npy_path = Path(feat_folder) / f"{clip_id}.npy"
        json_path = Path(feat_folder) / f"{clip_id}.json"
        if not npy_path.exists() or not json_path.exists():
            print(f"[skip] missing feature files for {clip_id}", file=sys.stderr)
            continue

        meta = _load_sidecar(json_path)
        source_npz = _resolve_source_npz(meta["source_npz"])
        motion = torch.from_numpy(np.load(str(npy_path)).astype(np.float32))
        T = int(motion.shape[0])
        kf_indices = _keyframe_indices(T, args.kf_mode, args.every_n, args.n_bound)

        npz_dict, t_len, kf = export_one_clip_kf(
            model, motion, source_npz, device, kf_indices
        )
        out_npz = recon_dir / f"{clip_id}.npz"
        np.savez_compressed(str(out_npz), **npz_dict)

        body_lr = np.stack(
            [npz_dict["local_rot_mats"][:, fi] for fi in AVATAR08BODY23_SOURCE_INDICES], axis=1
        )
        err = body_rot_mpjpe(source_npz, body_lr)

        if args.copy_gt:
            import shutil
            shutil.copy2(str(source_npz), str(out_dir / "gt" / f"{clip_id}.npz"))

        clip_entry = {
            "id": clip_id,
            "T": t_len,
            "body_rot_err": err,
            "kf_mode": args.kf_mode,
            "every_n": args.every_n if args.kf_mode == "everyN" else None,
            "n_bound": args.n_bound if args.kf_mode == "boundary" else None,
            "n_keyframes": len(kf),
            "keyframe_indices": kf,
            "recon_npz": str(out_npz),
            "source_npz": str(source_npz),
            "checkpoint": str(ckpt_path),
            "fps": float(meta.get("fps", 30.0)),
            "skeleton": meta.get("skeleton", args.skeleton),
            "exported_at": datetime.now().isoformat(timespec="seconds"),
        }
        out_json = recon_dir / f"{clip_id}.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(clip_entry, f, indent=2, ensure_ascii=False)
        clip_entry["json"] = str(out_json)
        summary.append(clip_entry)
        print(f"[{i+1}/{len(clips)}] {clip_id}  T={t_len}  n_kf={len(kf)}  "
              f"body_rot_err={err:.4f}  -> {out_npz.name}")

    report = {
        "checkpoint": str(ckpt_path),
        "manifest": str(manifest_path),
        "kf_mode": args.kf_mode,
        "every_n": args.every_n if args.kf_mode == "everyN" else None,
        "n_bound": args.n_bound if args.kf_mode == "boundary" else None,
        "n_clips": len(summary),
        "mean_body_rot_err": float(np.mean([s["body_rot_err"] for s in summary])) if summary else None,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "note": "keyframe-conditioned VQVAE recon; body from VQVAE, fingers copied from source_npz",
        "clips": summary,
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"mean body rot err = {report['mean_body_rot_err']:.4f}" if summary else "no clips")
    print(f"recon npz -> {recon_dir}/")
    print(f"summary   -> {summary_path}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
