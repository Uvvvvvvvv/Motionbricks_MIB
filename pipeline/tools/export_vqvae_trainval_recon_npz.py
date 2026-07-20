"""Export a VQVAE recon npz by mirroring train/val forward exactly.

Unlike `export_vqvae_recon_npz.py` (zero keyframes, full clip), this script
reproduces the VQVAE `training_step` data path:

1. pick a short window (`num_codes * 4` frames, plus one extra frame for
   global->local conversion);
2. optionally randomize first heading (`change_first_heading`);
3. sample GT keyframes with the same probability schedule as training;
4. call the decoder with `target_cond`, `has_target_cond`, and `external_cond`
   exactly as `training_step` does;
5. export both recon and the matching transformed-GT window as Avatar08 npz.

This is the right visual sanity check for the train/val loss because val reuses
`training_step` and therefore is also keyframe-conditioned on short windows.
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


def _build_avatar08_npz_segment(source_npz_path: Path, body_local_rots, root_pos, start: int):
    source_indices = AVATAR08BODY23_SOURCE_INDICES
    T = int(body_local_rots.shape[0])
    with np.load(str(source_npz_path), allow_pickle=True) as src:
        local_rot_full = np.asarray(src["local_rot_mats"], dtype=np.float32)[start:start + T].copy()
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


def _body_rot_err_npz(a, b):
    source_indices = AVATAR08BODY23_SOURCE_INDICES
    T = min(a["local_rot_mats"].shape[0], b["local_rot_mats"].shape[0])
    errs = []
    for fi in source_indices:
        diff = a["local_rot_mats"][:T, fi] - b["local_rot_mats"][:T, fi]
        errs.append(np.linalg.norm(diff.reshape(T, -1), axis=-1))
    return float(np.mean(np.concatenate(errs)))


@torch.no_grad()
def export_trainval_style(model, motion, source_npz, device, seed, global_step, num_codes=None, start=None):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    min_tokens = int(model.args["min_tokens"])
    max_tokens = int(model.args["max_tokens"])
    if num_codes is None:
        num_codes = int(np.random.choice(np.arange(min_tokens, max_tokens + 1)))
    num_frames = int(num_codes * model.get_num_frames_per_code())
    if motion.shape[0] < num_frames + 1:
        raise ValueError(f"clip too short: T={motion.shape[0]} < {num_frames + 1}")
    if start is None:
        start = int(torch.randint(0, motion.shape[0] - (num_frames + 1) + 1, [1]).item())

    segment = motion[start:start + num_frames + 1].unsqueeze(0).to(device)
    segment = normalize_global_motion(model, segment)  # RAW on-disk -> normalized

    # training_step randomizes the first heading when the rep keeps heading.
    first_frame_heading_angle = (
        torch.rand(1).to(device) * np.pi * 2.0
        if not model.motion_rep.compute_kwargs["removing_heading"]
        else 0.0
    )
    global_motions = model.global_motion_rep.change_first_heading(
        segment,
        first_frame_heading_angle,
        is_normalized=True,
        to_normalize=True,
    )
    local_motions = model.motion_rep.dual_rep.global_to_local(
        global_motions,
        is_normalized=True,
        to_normalize=True,
        lengths=torch.full([1], segment.shape[1], device=device),
    )
    local_motions = local_motions[:, :num_frames, :]
    global_motions = global_motions[:, :num_frames, :]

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

    pose_net_output = model.pose_net(
        pose_motions,
        target_cond=pose_target_cond,
        has_target_cond=pose_has_target_cond,
        external_cond=pose_external_cond,
    )
    recon_local = pose_net_output["recon_state"][0]
    body_lr, root_pos = local_features_to_body_rotations(model, recon_local, device)
    recon_npz = _build_avatar08_npz_segment(
        source_npz,
        body_lr.cpu().numpy().astype(np.float32),
        root_pos.cpu().numpy().astype(np.float32),
        start=start,
    )

    gt_inv = model.global_motion_rep.inverse(
        global_motions,
        is_normalized=True,
        return_quat=False,
        return_all=True,
        joint_positions_from="global_rot_data",
        run_fk=True,
    )
    gt_body_lr = gt_inv["local_joint_rots"][0].cpu().numpy().astype(np.float32)
    gt_root = gt_inv["root_pos"][0].cpu().numpy().astype(np.float32)
    gt_npz = _build_avatar08_npz_segment(source_npz, gt_body_lr, gt_root, start=start)

    meta = {
        "start": int(start),
        "num_codes": int(num_codes),
        "num_frames": int(num_frames),
        "global_step_for_kf_schedule": int(global_step),
        "keyframe_indices": torch.where(pose_has_target_cond[0])[0].cpu().tolist(),
        "n_keyframes": int(pose_has_target_cond[0].sum().item()),
        "first_frame_heading_angle": float(first_frame_heading_angle.item())
        if torch.is_tensor(first_frame_heading_angle) else float(first_frame_heading_angle),
        "perturbed_external_cond": bool(batch.get("perturbed", torch.tensor([False]))[0].item()),
        "body_rot_err_vs_trainval_gt": _body_rot_err_npz(recon_npz, gt_npz),
    }
    return recon_npz, gt_npz, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skeleton", default="avatar08body23")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=2333)
    ap.add_argument("--num_codes", type=int, default=None,
                    help="override train/val random num_codes; default samples uniformly")
    ap.add_argument("--start", type=int, default=None,
                    help="override random segment start")
    ap.add_argument("--try_motionbricks_root", default=None)
    ap.add_argument("--devices", type=int, default=1)
    args = ap.parse_args()

    repo = Path(args.try_motionbricks_root) if args.try_motionbricks_root else _resolve_repo_paths()
    ckpt_path = _resolve_path(args.ckpt, repo)
    manifest_path = _resolve_path(args.manifest, repo)
    out_dir = _resolve_path(args.out_dir, repo)
    recon_dir = out_dir / "recon"
    gt_dir = out_dir / "gt_trainval_window"
    recon_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, encoding="utf-8") as f:
        man = json.load(f)
    clip = man["clips"][0]
    feat_folder = Path(resolve_motion_feature_data_folder(man["folder"]))
    clip_id = clip["id"]
    npy_path = feat_folder / f"{clip_id}.npy"
    meta_path = feat_folder / f"{clip_id}.json"

    device = torch.device("cuda" if args.devices > 0 and torch.cuda.is_available() else "cpu")
    model, _, _ = load_vqvae_model(repo, args.skeleton, ckpt_path, device)
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    global_step = int(ckpt.get("global_step", 0))

    sidecar = _load_sidecar(meta_path)
    source_npz = _resolve_source_npz(sidecar["source_npz"])
    motion = torch.from_numpy(np.load(str(npy_path)).astype(np.float32))

    recon_npz, gt_npz, out_meta = export_trainval_style(
        model, motion, source_npz, device,
        seed=args.seed, global_step=global_step,
        num_codes=args.num_codes, start=args.start,
    )
    recon_path = recon_dir / f"{clip_id}.npz"
    gt_path = gt_dir / f"{clip_id}.npz"
    np.savez_compressed(str(recon_path), **recon_npz)
    np.savez_compressed(str(gt_path), **gt_npz)

    report = {
        "checkpoint": str(ckpt_path),
        "manifest": str(manifest_path),
        "clip_id": clip_id,
        "source_npz": str(source_npz),
        "recon_npz": str(recon_path),
        "gt_trainval_window_npz": str(gt_path),
        "seed": args.seed,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        **out_meta,
    }
    json_path = recon_dir / f"{clip_id}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=== train/val-style VQVAE recon ===")
    print(f"clip={clip_id}")
    print(f"start={report['start']}  frames={report['num_frames']}  codes={report['num_codes']}")
    print(f"n_keyframes={report['n_keyframes']}  keyframes={report['keyframe_indices']}")
    print(f"perturbed_external_cond={report['perturbed_external_cond']}")
    print(f"body_rot_err_vs_trainval_gt={report['body_rot_err_vs_trainval_gt']:.4f}")
    print(f"recon -> {recon_path}")
    print(f"gt    -> {gt_path}")
    print(f"json  -> {json_path}")


if __name__ == "__main__":
    main()
