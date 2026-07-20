"""Export VQVAE test-set reconstructions to Avatar08-compatible .npz files.

The body23 VQVAE only reconstructs 23 body joints.  Finger joints (38) are
copied from the source clip's .npz so the output matches the upstream
`avatar08_fbx_to_npz.py` layout ([T, 61, 3, 3] local_rot_mats + root_pos_m)
and can be converted to FBX with your existing pipeline.

USAGE
=====
    python -m pipeline.tools.export_vqvae_recon_npz \\
        --skeleton avatar08body23 \\
        --ckpt out/motionbricks_vqvae_avatar08_body/version_1/checkpoints/model-step=0100000.ckpt \\
        --manifest datasets/motionbricks-avatar08-body/test.manifest.json \\
        --out_dir out/motionbricks_vqvae_avatar08_body/version_1/recon_test_npz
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
from pipeline.tools.vqvae_recon_util import (
    load_vqvae_model,
    local_features_to_body_rotations,
    reconstruct_local_features,
)
from pipeline.train.train import _resolve_repo_paths, resolve_motion_feature_data_folder


_STATIC_NPZ_KEYS = (
    "joint_names",
    "parent_indices",
    "rest_offsets",
    "rest_world_positions",
    "rest_world_rotations",
)


def _resolve_path(path: str, repo_root: Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = repo_root / p
    return p.resolve()


def _load_sidecar(source_npy_json: Path) -> dict:
    with open(source_npy_json, encoding="utf-8") as f:
        return json.load(f)


def _resolve_source_npz(source_npz: str) -> Path:
    """Try dev-box and Taiji mount prefixes."""
    p = Path(source_npz)
    candidates = [p]
    long_prefix = "/apdcephfs/share_4502729/apdcephfs_cq11/share_4502729"
    short_prefix = "/apdcephfs_cq11/share_4502729"
    if str(p).startswith(long_prefix):
        candidates.append(Path(short_prefix + str(p)[len(long_prefix):]))
    elif str(p).startswith(short_prefix):
        candidates.append(Path(long_prefix + str(p)[len(short_prefix):]))
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"source npz not found: {source_npz}")


def build_avatar08_npz(
    source_npz_path: Path,
    body_local_rots: np.ndarray,
    root_pos: np.ndarray,
    source_indices=None,
) -> dict:
    """Merge body23 recon into full 61-joint npz dict (avatar08_fbx_to_npz layout)."""
    source_indices = source_indices or AVATAR08BODY23_SOURCE_INDICES
    T = body_local_rots.shape[0]

    with np.load(str(source_npz_path), allow_pickle=True) as src:
        local_rot_full = np.asarray(src["local_rot_mats"], dtype=np.float32)[:T].copy()
        for bi, fi in enumerate(source_indices):
            local_rot_full[:, fi] = body_local_rots[:, bi]

        out = {}
        for k in _STATIC_NPZ_KEYS:
            if k in src:
                out[k] = src[k]
        fps = int(src["fps"]) if "fps" in src else 30

    root_pos = root_pos.astype(np.float32)
    out.update({
        "local_rot_mats": local_rot_full,
        "root_pos_m": root_pos,
        "root_positions": root_pos,
        "fps": np.int64(fps),
        "n_frames": np.int64(T),
    })
    return out


def body_rot_mpjpe(source_npz_path: Path, body_local_rots: np.ndarray,
                   source_indices=None) -> float:
    """Mean rotation-matrix error on body joints vs source npz."""
    source_indices = source_indices or AVATAR08BODY23_SOURCE_INDICES
    T = body_local_rots.shape[0]
    with np.load(str(source_npz_path), allow_pickle=False) as src:
        gt = np.asarray(src["local_rot_mats"], dtype=np.float32)[:T]
    errs = []
    for bi, fi in enumerate(source_indices):
        diff = gt[:, fi] - body_local_rots[:, bi]
        errs.append(np.linalg.norm(diff.reshape(T, -1), axis=-1))
    return float(np.mean(np.concatenate(errs)))


@torch.no_grad()
def export_one_clip(model, global_motion, source_npz_path, device):
    recon_local, _ = reconstruct_local_features(model, global_motion, device)
    body_lr, root_pos = local_features_to_body_rotations(model, recon_local, device)
    npz_dict = build_avatar08_npz(
        source_npz_path,
        body_lr.cpu().numpy().astype(np.float32),
        root_pos.cpu().numpy().astype(np.float32),
    )
    return npz_dict, int(recon_local.shape[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skeleton", default="avatar08body23")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--try_motionbricks_root", default=None)
    ap.add_argument("--max_clips", type=int, default=None)
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--copy_gt", action="store_true",
                    help="also copy original source .npz into out_dir/gt/ for comparison")
    args = ap.parse_args()

    repo = (Path(args.try_motionbricks_root)
            if args.try_motionbricks_root else _resolve_repo_paths())
    ckpt_path = _resolve_path(args.ckpt, repo)
    manifest_path = _resolve_path(args.manifest, repo)

    with open(manifest_path, encoding="utf-8") as f:
        man = json.load(f)
    feat_folder = resolve_motion_feature_data_folder(man["folder"])
    clips = man["clips"]
    if args.max_clips is not None:
        clips = clips[: args.max_clips]

    device = torch.device("cuda" if args.devices > 0 and torch.cuda.is_available() else "cpu")
    model, _, version_dir = load_vqvae_model(repo, args.skeleton, ckpt_path, device)

    if args.out_dir is None:
        out_dir = version_dir / "recon_test_npz"
    else:
        out_dir = _resolve_path(args.out_dir, repo)
    recon_dir = out_dir / "recon"
    gt_dir = out_dir / "gt"
    recon_dir.mkdir(parents=True, exist_ok=True)
    if args.copy_gt:
        gt_dir.mkdir(parents=True, exist_ok=True)

    print(f"device={device}  clips={len(clips)}  out={out_dir}")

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

        npz_dict, t_len = export_one_clip(model, motion, source_npz, device)
        out_npz = recon_dir / f"{clip_id}.npz"
        np.savez_compressed(str(out_npz), **npz_dict)

        body_lr = np.stack(
            [npz_dict["local_rot_mats"][:, fi] for fi in AVATAR08BODY23_SOURCE_INDICES], axis=1
        )
        err = body_rot_mpjpe(source_npz, body_lr)

        if args.copy_gt:
            import shutil
            shutil.copy2(str(source_npz), str(gt_dir / f"{clip_id}.npz"))

        print(f"[{i+1}/{len(clips)}] {clip_id}  T={t_len}  body_rot_err={err:.4f}  -> {out_npz.name}")
        clip_entry = {
            "id": clip_id,
            "T": t_len,
            "body_rot_err": err,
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

    report = {
        "checkpoint": str(ckpt_path),
        "manifest": str(manifest_path),
        "n_clips": len(summary),
        "mean_body_rot_err": float(np.mean([s["body_rot_err"] for s in summary])) if summary else None,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "note": "recon npz: body joints from VQVAE, finger joints copied from source_npz",
        "clips": summary,
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"mean body rot err = {report['mean_body_rot_err']:.4f}" if summary else "no clips")
    print(f"recon npz -> {recon_dir}/")
    print(f"summary   -> {summary_path}")


if __name__ == "__main__":
    main()
