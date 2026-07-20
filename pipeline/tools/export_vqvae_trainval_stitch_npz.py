"""Stitch full-clip VQVAE recon from train/val-style 64-frame windows.

This is a visualization/export companion for MotionBricks' keyframe-conditioned
VQVAE.  It does not run a full clip through the decoder in one shot. Instead it
splits each clip into fixed 64-frame windows (16 VQ tokens), mirrors the
training/validation forward path inside each window (GT keyframes sampled by the
training schedule), and stitches the window reconstructions back to the original
clip length.

By default `--heading_mode original` keeps the original global heading instead
of training's random first-heading augmentation.  This makes the stitched full
clip visually coherent; `--heading_mode random` is available for an even closer
per-window train/val match, but will introduce artificial discontinuities at
window boundaries.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from motionbricks.helper.data_training_util import (
    extract_feature_from_motion_rep,
    sample_keyframes,
)

from pipeline.skeletons.avatar08 import AVATAR08BODY23_SOURCE_INDICES
from pipeline.tools.export_vqvae_recon_npz import (
    _STATIC_NPZ_KEYS,
    _load_sidecar,
    _resolve_path,
    _resolve_source_npz,
    body_rot_mpjpe,
)
from pipeline.tools.vqvae_recon_util import (
    load_vqvae_model,
    local_features_to_body_rotations,
    normalize_global_motion,
)
from pipeline.train.train import _resolve_repo_paths, resolve_motion_feature_data_folder


def _keyframe_probs(model, global_step: int):
    probs = {}
    for module in ["pose", "root"]:
        max_num_keyframes = model.args[f"{module}_vqvae_max_num_keyframes"] * (
            global_step / model.args["keyframe_num_warmup_steps"]
        )
        max_num_keyframes = int(
            max(1, min(max_num_keyframes, model.args[f"{module}_vqvae_max_num_keyframes"]))
        )
        prob_num_keyframes = [
            1.0 if i > 0 and i <= max_num_keyframes else 0.0
            for i in range(model.args[f"{module}_vqvae_max_num_keyframes"] + 1)
        ]
        prob_no_keyframe = model.args[f"{module}_vqvae_no_keyframe_prob"]
        prob_num_keyframes[0] = (
            sum(prob_num_keyframes) / (1 - prob_no_keyframe) * prob_no_keyframe
        )
        prob_num_keyframes = np.array(prob_num_keyframes, dtype=np.float64)
        prob_num_keyframes /= prob_num_keyframes.sum()
        probs[module] = prob_num_keyframes
    return probs["pose"], probs["root"]


def _pad_segment(motion: torch.Tensor, start: int, n_input: int) -> torch.Tensor:
    seg = motion[start:min(start + n_input, motion.shape[0])]
    if seg.shape[0] < n_input:
        pad = seg[-1:].repeat(n_input - seg.shape[0], 1)
        seg = torch.cat([seg, pad], dim=0)
    return seg


@torch.no_grad()
def _recon_window(
    model,
    motion: torch.Tensor,
    start: int,
    out_frames: int,
    device: torch.device,
    global_step: int,
    seed: int,
    heading_mode: str,
):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # training samples num_frames + 1 frames, then converts global->local and
    # keeps the first num_frames.  Repeat-pad the last window if needed.
    seg = _pad_segment(motion, start, out_frames + 1).unsqueeze(0).to(device)
    seg = normalize_global_motion(model, seg)  # RAW on-disk feature -> normalized

    if heading_mode == "random":
        first_heading = (
            torch.rand(1).to(device) * np.pi * 2.0
            if not model.motion_rep.compute_kwargs["removing_heading"]
            else torch.zeros(1, device=device)
        )
        global_motions = model.global_motion_rep.change_first_heading(
            seg,
            first_heading,
            is_normalized=True,
            to_normalize=True,
        )
    elif heading_mode == "original":
        first_heading = torch.zeros(1, device=device)
        global_motions = seg
    else:
        raise ValueError(f"unknown heading_mode {heading_mode!r}")

    local_motions = model.motion_rep.dual_rep.global_to_local(
        global_motions,
        is_normalized=True,
        to_normalize=True,
        lengths=torch.full([1], seg.shape[1], device=device),
    )
    local_motions = local_motions[:, :out_frames, :]
    global_motions = global_motions[:, :out_frames, :]

    pose_motions = local_motions if model.pose_net.motion_rep.name == "local" else global_motions
    prob_pose_num_keyframes, _ = _keyframe_probs(model, global_step=global_step)
    pose_has_target_cond, pose_target_cond = sample_keyframes(
        pose_motions,
        model.args["pose_vqvae_max_num_keyframes"],
        prob_pose_num_keyframes,
    )
    pose_external_cond = extract_feature_from_motion_rep(
        pose_motions,
        model.pose_net.motion_rep,
        model.pose_net.decoder_external_cond_feature_mode,
    )
    batch = {
        "local_motions": local_motions,
        "global_motions": global_motions,
        "pose_has_target_cond": pose_has_target_cond,
    }
    pose_external_cond = model._construct_masked_pose_external_cond_if_needed(
        pose_external_cond, batch
    )

    out = model.pose_net(
        pose_motions,
        target_cond=pose_target_cond,
        has_target_cond=pose_has_target_cond,
        external_cond=pose_external_cond,
    )
    recon_local = out["recon_state"][0]
    body_lr, root_pos = local_features_to_body_rotations(model, recon_local, device)

    return (
        body_lr.cpu().numpy().astype(np.float32),
        root_pos.cpu().numpy().astype(np.float32),
        {
            "start": int(start),
            "out_frames": int(out_frames),
            "n_keyframes": int(pose_has_target_cond[0].sum().item()),
            "keyframe_indices": torch.where(pose_has_target_cond[0])[0].cpu().tolist(),
            "heading_mode": heading_mode,
            "first_frame_heading_angle": float(first_heading[0].item()),
            "perturbed_external_cond": bool(batch.get("perturbed", torch.tensor([False]))[0].item()),
        },
    )


def _build_full_npz(source_npz: Path, body_local_rots: np.ndarray, root_pos: np.ndarray):
    T = int(body_local_rots.shape[0])
    with np.load(str(source_npz), allow_pickle=True) as src:
        local_rot_full = np.asarray(src["local_rot_mats"], dtype=np.float32)[:T].copy()
        for bi, fi in enumerate(AVATAR08BODY23_SOURCE_INDICES):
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


@torch.no_grad()
def export_one(model, motion, source_npz, device, global_step, window, seed, heading_mode):
    body_chunks, root_chunks, chunks = [], [], []
    T = int(motion.shape[0])
    for ci, start in enumerate(range(0, T, window)):
        keep = min(window, T - start)
        body, root, meta = _recon_window(
            model, motion, start, window, device, global_step,
            seed=seed + ci * 1009, heading_mode=heading_mode,
        )
        body_chunks.append(body[:keep])
        root_chunks.append(root[:keep])
        meta["keep_frames"] = int(keep)
        chunks.append(meta)

    body_full = np.concatenate(body_chunks, axis=0)
    root_full = np.concatenate(root_chunks, axis=0)
    npz = _build_full_npz(source_npz, body_full, root_full)
    err = body_rot_mpjpe(source_npz, body_full)
    return npz, chunks, err


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skeleton", default="avatar08body23")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2333)
    ap.add_argument("--heading_mode", choices=["original", "random"], default="original")
    ap.add_argument("--try_motionbricks_root", default=None)
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--copy_gt", action="store_true")
    args = ap.parse_args()

    repo = Path(args.try_motionbricks_root) if args.try_motionbricks_root else _resolve_repo_paths()
    ckpt_path = _resolve_path(args.ckpt, repo)
    manifest_path = _resolve_path(args.manifest, repo)
    out_dir = _resolve_path(args.out_dir, repo)
    recon_dir = out_dir / "recon"
    gt_dir = out_dir / "gt"
    recon_dir.mkdir(parents=True, exist_ok=True)
    if args.copy_gt:
        gt_dir.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, encoding="utf-8") as f:
        man = json.load(f)
    feat_folder = Path(resolve_motion_feature_data_folder(man["folder"]))

    device = torch.device("cuda" if args.devices > 0 and torch.cuda.is_available() else "cpu")
    model, _, _ = load_vqvae_model(repo, args.skeleton, ckpt_path, device)
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    global_step = int(ckpt.get("global_step", 0))

    print(f"device={device} clips={len(man['clips'])} window={args.window} heading={args.heading_mode}")
    summary = []
    for i, clip in enumerate(man["clips"]):
        clip_id = clip["id"]
        npy = feat_folder / f"{clip_id}.npy"
        sidecar = feat_folder / f"{clip_id}.json"
        meta = _load_sidecar(sidecar)
        source_npz = _resolve_source_npz(meta["source_npz"])
        motion = torch.from_numpy(np.load(str(npy)).astype(np.float32))

        npz, chunks, err = export_one(
            model, motion, source_npz, device, global_step,
            window=args.window, seed=args.seed + i * 100003,
            heading_mode=args.heading_mode,
        )
        out_npz = recon_dir / f"{clip_id}.npz"
        np.savez_compressed(str(out_npz), **npz)
        if args.copy_gt:
            import shutil
            shutil.copy2(str(source_npz), str(gt_dir / f"{clip_id}.npz"))

        entry = {
            "id": clip_id,
            "T": int(motion.shape[0]),
            "body_rot_err": err,
            "window": args.window,
            "heading_mode": args.heading_mode,
            "n_chunks": len(chunks),
            "chunks": chunks,
            "recon_npz": str(out_npz),
            "source_npz": str(source_npz),
            "checkpoint": str(ckpt_path),
            "exported_at": datetime.now().isoformat(timespec="seconds"),
        }
        with open(recon_dir / f"{clip_id}.json", "w", encoding="utf-8") as f:
            json.dump(entry, f, indent=2, ensure_ascii=False)
        summary.append(entry)
        print(f"[{i+1}/{len(man['clips'])}] {clip_id} T={motion.shape[0]} "
              f"chunks={len(chunks)} err={err:.4f} -> {out_npz.name}")

    report = {
        "checkpoint": str(ckpt_path),
        "manifest": str(manifest_path),
        "window": args.window,
        "heading_mode": args.heading_mode,
        "global_step_for_kf_schedule": global_step,
        "n_clips": len(summary),
        "mean_body_rot_err": float(np.mean([s["body_rot_err"] for s in summary])) if summary else None,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "note": "full-clip stitched from train/val-style 64-frame keyframe-conditioned windows",
        "clips": summary,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"mean body rot err = {report['mean_body_rot_err']:.4f}" if summary else "no clips")
    print(f"recon npz -> {recon_dir}")
    print(f"summary   -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
