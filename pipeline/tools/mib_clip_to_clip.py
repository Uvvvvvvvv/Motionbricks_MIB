"""Avatar08 clip-to-clip motion in-betweening (MIB) inference.

Loads trained pose + root models, bridges two clips with 4+4 keyframe
constraints, and exports Avatar08-compatible .npz for FBX conversion.

USAGE
=====
    python -m pipeline.tools.mib_clip_to_clip \\
        --config pipeline/tools/mib_clip_to_clip_config.json \\
        --out_dir out/motionbricks_pose_avatar08_body/version_1/mib_clip_to_clip
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from omegaconf import open_dict

from motionbricks.helper.pl_util import load_motion_rep
from motionbricks.motion_backbone.inference.motion_inference import motion_inference
from motionbricks.motionlib.core.utils.rotations import matrix_to_cont6d
from pipeline.tools.export_vqvae_recon_npz import (
    _resolve_source_npz,
    build_avatar08_npz,
)
from pipeline.train.train import (
    _SUFFIX_BY_SKELETON,
    _resolve_repo_paths,
    build_model,
    load_hparams,
    resolve_motion_feature_data_folder,
)

NUM_KF = 4
FRAMES_PER_TOKEN = 4


def _resolve_path(path: str, repo: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (repo / p).resolve()


def _anchor_frame_ids(anchor: int, n: int = NUM_KF) -> List[int]:
    start = max(0, anchor - n + 1)
    return list(range(start, start + n))


def _insert_to_num_tokens(insert_frames: int, min_tokens: int, max_tokens: int) -> Tuple[int, int]:
    """Return (num_tokens, total_output_frames). total = 4 start + insert + 4 end."""
    total = insert_frames + 2 * NUM_KF
    num_tokens = max(min_tokens, min(max_tokens, (total + FRAMES_PER_TOKEN - 1) // FRAMES_PER_TOKEN))
    actual_total = num_tokens * FRAMES_PER_TOKEN
    return num_tokens, actual_total


@torch.no_grad()
def _anchor_pose_gap(global_rep, a_feats, b_feats, a_start, b_end, device):
    """Body-local rotation distance between the two bridge endpoints (start-anchor
    of A and end-anchor of B).

    Uses BODY-LOCAL joint rotations (`local_joint_rots`), NOT the global rotations
    that carry the world heading -- otherwise two clips that merely FACE different
    directions get a huge gap even when the body pose is nearly identical (which
    saturated every hx bridge to max frames). This measures the actual pose the
    in-between must cover: large gap -> more frames; tiny gap -> few frames (avoid
    dragging N frames of dead micro-motion on a near-static transition).
    """
    def _local_rot(feats, anchor):
        gf = feats[anchor:anchor + 1].unsqueeze(0).to(device)  # [1,1,D] normalized
        inv = global_rep.inverse(
            gf, is_normalized=True, return_quat=False, return_all=True,
            joint_positions_from="global_rot_data", run_fk=True,
        )
        return inv["local_joint_rots"][0, 0]  # [J,3,3] body-local (heading removed)

    ra = _local_rot(a_feats, a_start)
    rb = _local_rot(b_feats, b_end)
    return float(torch.abs(ra - rb).mean().item())


def _adaptive_num_tokens(pose_gap, min_tokens, max_tokens,
                         gap_lo=0.03, gap_hi=0.13):
    """Map an endpoint pose gap to a token count in [min_tokens, max_tokens].

    Linear ramp: gap<=gap_lo -> min_tokens (short, crisp), gap>=gap_hi ->
    max_tokens (long, room for real motion). Defaults calibrated on the hx
    bridges (measured gaps ~0.03 for happy<->neutral_2, ~0.13 for *<->surprised).
    Returns (num_tokens, actual_total_frames).
    """
    if gap_hi <= gap_lo:
        frac = 0.0
    else:
        frac = (pose_gap - gap_lo) / (gap_hi - gap_lo)
    frac = max(0.0, min(1.0, frac))
    num_tokens = int(round(min_tokens + frac * (max_tokens - min_tokens)))
    num_tokens = max(min_tokens, min(max_tokens, num_tokens))
    return num_tokens, num_tokens * FRAMES_PER_TOKEN


def load_inferencer(repo: Path, skeleton: str, pose_ckpt: Path, root_ckpt: Path, device: torch.device,
                    out_suffix: str = None):
    suffix = out_suffix or _SUFFIX_BY_SKELETON[skeleton]
    pose_conf, _ = load_hparams(repo, "pose", max_steps=100000, suffix=suffix)
    root_conf, _ = load_hparams(repo, "root", max_steps=100000, suffix=suffix)

    with open_dict(pose_conf):
        vpath = str(pose_conf.model.args.vqvae_model_ckpt_path)
        if not os.path.isabs(vpath):
            pose_conf.model.args.vqvae_model_ckpt_path = str((repo / vpath).resolve())

    motion_rep = load_motion_rep(pose_conf)
    pose_model = build_model(pose_conf, motion_rep)
    root_model = build_model(root_conf, motion_rep)

    pose_model.load_state_dict(torch.load(str(pose_ckpt), map_location="cpu")["state_dict"], strict=True)
    root_model.load_state_dict(torch.load(str(root_ckpt), map_location="cpu")["state_dict"], strict=True)

    if not pose_model.vqvae_model_loaded:
        raise RuntimeError(f"pose VQVAE not loaded — check {pose_conf.model.args.vqvae_model_ckpt_path}")

    inferencer = motion_inference(
        {"pose": pose_model, "root": root_model},
        dict(pose_model.args),
        device=str(device),
    )
    return inferencer, pose_conf


def _four_frame_constraints(
    global_rep,
    global_feats: torch.Tensor,
    frame_ids: List[int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build unnormalized 4-frame constraint tensors from normalized global features."""
    gf = global_feats[frame_ids].unsqueeze(0).to(device)
    inv = global_rep.inverse(
        gf,
        is_normalized=True,
        return_quat=False,
        return_all=True,
        joint_positions_from="global_rot_data",
        run_fk=True,
    )
    posed = inv["posed_joints"]
    global_rots = inv["all_global_rots"]["global_rot_data"]
    root_idx = global_rep.skeleton.root_idx
    fps = float(global_rep.fps)

    root_pos = posed[:, :, root_idx, :]
    rot_angle = torch.atan2(global_rots[:, :, root_idx, 0, 2], global_rots[:, :, root_idx, 2, 2])
    global_root_values = torch.cat(
        [root_pos, torch.cos(rot_angle)[..., None], torch.sin(rot_angle)[..., None]], dim=-1
    )

    local_root_values = torch.zeros([1, NUM_KF, 4], device=device)
    local_root_values[:, : NUM_KF - 1, 0] = (
        ((rot_angle[:, 1:] - rot_angle[:, :-1] + torch.pi) % (2 * torch.pi)) - torch.pi
    ) * fps
    local_root_values[:, : NUM_KF - 1, 1:3] = (
        (root_pos[:, 1:, [0, 2]] - root_pos[:, :-1, [0, 2]]) * fps
    )
    local_root_values[:, : NUM_KF - 1, 3] = global_root_values[:, : NUM_KF - 1, 1]

    joint_positions = posed[:, :, 1:, :].clone()
    joint_positions[..., 0] -= posed[:, :, :1, 0]
    joint_positions[..., 2] -= posed[:, :, :1, 2]
    rot6d = matrix_to_cont6d(global_rots)
    local_poses = torch.cat(
        [joint_positions.reshape(1, NUM_KF, -1), rot6d.reshape(1, NUM_KF, -1)], dim=-1
    )
    return global_root_values, local_root_values, local_poses


def build_mib_inputs(
    global_rep,
    start_feats: torch.Tensor,
    end_feats: torch.Tensor,
    start_anchor: int,
    end_anchor: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    start_ids = _anchor_frame_ids(start_anchor)
    end_ids = _anchor_frame_ids(end_anchor)

    sg, sl, sp = _four_frame_constraints(global_rep, start_feats, start_ids, device)
    eg, el, ep = _four_frame_constraints(global_rep, end_feats, end_ids, device)

    # target end velocities: copy last segment like official demo
    el[:, -1, 0:3] = el[:, -2, 0:3]
    el[:, :, 3] = eg[:, :, 1]

    global_root_values = torch.cat([sg, eg], dim=1)
    local_root_values = torch.cat([sl, el], dim=1)
    local_poses = torch.cat([sp, ep], dim=1)

    has_global_root_values = torch.ones([1, 2 * NUM_KF], dtype=torch.bool, device=device)
    has_local_root_values = torch.ones([1, 2 * NUM_KF], dtype=torch.bool, device=device)
    has_local_poses = torch.ones([1, 2 * NUM_KF], dtype=torch.bool, device=device)
    has_local_root_values[:, NUM_KF - 1] = False

    return (
        global_root_values,
        has_global_root_values,
        local_root_values,
        has_local_root_values,
        local_poses,
        has_local_poses,
    )


@torch.no_grad()
def run_mib(
    inferencer: motion_inference,
    global_rep,
    start_feats: torch.Tensor,
    end_feats: torch.Tensor,
    start_anchor: int,
    end_anchor: int,
    num_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    inputs = build_mib_inputs(
        global_rep, start_feats, end_feats, start_anchor, end_anchor, device
    )
    num_tokens_t = torch.full([1, 1], num_tokens, dtype=torch.int, device=device)
    config = {
        "num_inference_step": 1,
        "pose_token_sampling_use_argmax": True,
        "skip_ending_target_cond": False,
        "use_constraints_at_decoder": True,
        "allow_pred_out_of_reach_num_tokens": False,
    }
    pred_global, _ = inferencer.predict(*inputs, num_tokens_t, config=config)
    return pred_global[0]


def global_motion_to_npz(
    global_rep,
    pred_global: torch.Tensor,
    template_npz: Path,
) -> dict:
    inv = global_rep.inverse(
        pred_global.unsqueeze(0),
        is_normalized=False,
        return_quat=False,
        return_all=True,
        joint_positions_from="global_rot_data",
        run_fk=True,
    )
    body_lr = inv["local_joint_rots"][0].cpu().numpy().astype(np.float32)
    root_pos = inv["root_pos"][0].cpu().numpy().astype(np.float32)
    return build_avatar08_npz(template_npz, body_lr, root_pos)


def load_clip_features(folder: Path, clip_id: str) -> Tuple[torch.Tensor, dict]:
    npy = folder / f"{clip_id}.npy"
    meta_path = folder / f"{clip_id}.json"
    feats = torch.from_numpy(np.load(str(npy)).astype(np.float32))
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return feats, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="pipeline/tools/mib_clip_to_clip_config.json")
    ap.add_argument("--skeleton", default="avatar08body23")
    ap.add_argument("--pose_ckpt", default=None)
    ap.add_argument("--root_ckpt", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--out_suffix", default=None,
                    help="override component dir suffix (e.g. _avatar08_body_official_c1e8_notp)")
    ap.add_argument("--try_motionbricks_root", default=None)
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--assemble_full", action="store_true",
                    help="also export full npz: GT prefix + MIB bridge + GT suffix, "
                         "anchor-aligned (a_start/b_end) with cross-faded seams")
    ap.add_argument("--blend", type=int, default=4,
                    help="cross-fade width at each splice (<= NUM_KF=4; 0 disables)")
    ap.add_argument("--adaptive_insert", action="store_true",
                    help="pick insert length per bridge from the endpoint pose gap "
                         "(short crisp transition for near-static endpoints; long "
                         "for large motion). Overrides cfg insert_frames unless a "
                         "bridge sets its own 'insert' field.")
    ap.add_argument("--gap_lo", type=float, default=0.03,
                    help="pose gap mapped to min_tokens (adaptive)")
    ap.add_argument("--gap_hi", type=float, default=0.13,
                    help="pose gap mapped to max_tokens (adaptive)")
    args = ap.parse_args()

    repo = Path(args.try_motionbricks_root) if args.try_motionbricks_root else _resolve_repo_paths()
    suffix = args.out_suffix or _SUFFIX_BY_SKELETON[args.skeleton]
    version_pose = repo / "out" / f"motionbricks_pose{suffix}" / "version_1"

    cfg_path = _resolve_path(args.config, repo)
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)

    pose_ckpt = _resolve_path(
        args.pose_ckpt or str(version_pose / "checkpoints" / "model-step=0100000.ckpt"), repo
    )
    root_ckpt = _resolve_path(
        args.root_ckpt or str(repo / "out" / f"motionbricks_root{suffix}" / "version_1"
                              / "checkpoints" / "model-step=0100000.ckpt"),
        repo,
    )
    out_dir = _resolve_path(
        args.out_dir or str(version_pose / "mib_clip_to_clip"), repo
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    full_dir = out_dir / "full"
    if args.assemble_full:
        full_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if args.devices > 0 and torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    print(f"pose_ckpt={pose_ckpt}")
    print(f"root_ckpt={root_ckpt}")
    print(f"out_dir={out_dir}")

    inferencer, pose_conf = load_inferencer(repo, args.skeleton, pose_ckpt, root_ckpt, device,
                                            out_suffix=args.out_suffix)
    global_rep = inferencer.global_motion_rep
    min_t = int(pose_conf.model.args.min_tokens)
    max_t = int(pose_conf.model.args.max_tokens)

    feat_folder = resolve_motion_feature_data_folder(cfg["feature_folder"])
    if not Path(feat_folder).is_absolute():
        feat_folder = str((repo / feat_folder).resolve())
    clip_feats: Dict[str, torch.Tensor] = {}
    clip_meta: Dict[str, dict] = {}
    for name, info in cfg["clips"].items():
        feats, meta = load_clip_features(Path(feat_folder), info["id"])
        # On-disk features are RAW; the model/constraints assume NORMALIZED global
        # motion (is_normalized=True).  Normalize once at load with the same
        # global-rep stats the model un-normalizes with.
        feats = global_rep.normalize(feats)
        clip_feats[name] = feats
        clip_meta[name] = meta
        print(f"loaded {name}: {info['id']} T={feats.shape[0]}")

    results = []
    full_results = []
    insert_list = cfg.get("insert_frames", [30, 60, 90])

    for bridge in cfg["bridges"]:
        a_name, b_name = bridge["a"], bridge["b"]
        a_start = bridge["a_start"]
        b_end = bridge["b_end"]
        a_feats = clip_feats[a_name]
        b_feats = clip_feats[b_name]
        template_npz = _resolve_source_npz(clip_meta[a_name]["source_npz"])

        # Build this bridge's list of (num_tokens, actual_total, tag_label).
        # Precedence: per-bridge manual insert -> adaptive-from-gap -> global list.
        plans = []
        bridge_ins = bridge.get("insert", bridge.get("insert_frames"))
        if bridge_ins is not None:
            for ins in ([bridge_ins] if isinstance(bridge_ins, int) else bridge_ins):
                nt, at_ = _insert_to_num_tokens(ins, min_t, max_t)
                plans.append((nt, at_, f"ins{ins}"))
        elif args.adaptive_insert:
            gap = _anchor_pose_gap(global_rep, a_feats, b_feats, a_start, b_end, device)
            nt, at_ = _adaptive_num_tokens(gap, min_t, max_t,
                                           gap_lo=args.gap_lo, gap_hi=args.gap_hi)
            eff = at_ - 2 * NUM_KF
            plans.append((nt, at_, f"adains{eff}"))
            print(f"[adaptive] {a_name}->{b_name}: pose_gap={gap:.4f} "
                  f"-> num_tokens={nt} insert={eff} total={at_}")
        else:
            for ins in insert_list:
                nt, at_ = _insert_to_num_tokens(ins, min_t, max_t)
                plans.append((nt, at_, f"ins{ins}"))

        for num_tokens, actual_total, ins_label in plans:
            effective_ins = actual_total - 2 * NUM_KF
            tag = f"{a_name}_to_{b_name}_{ins_label}"
            print(f"\n=== {tag}  num_tokens={num_tokens}  total_frames={actual_total}  "
                  f"(effective_insert={effective_ins}) ===")

            pred = run_mib(
                inferencer, global_rep, a_feats, b_feats, a_start, b_end, num_tokens, device
            )
            npz_dict = global_motion_to_npz(global_rep, pred[:actual_total], template_npz)

            out_npz = out_dir / f"{tag}.npz"
            np.savez_compressed(str(out_npz), **npz_dict)
            print(f"saved -> {out_npz}  T={npz_dict['local_rot_mats'].shape[0]}")

            results.append({
                "tag": tag,
                "a": a_name,
                "b": b_name,
                "a_start": a_start,
                "b_end": b_end,
                "insert_label": ins_label,
                "num_tokens": num_tokens,
                "output_frames": int(npz_dict["local_rot_mats"].shape[0]),
                "effective_insert": effective_ins,
                "npz": str(out_npz),
            })

            if args.assemble_full:
                from pipeline.tools.assemble_mib_full_npz import assemble_one_bridge

                # Anchor-aligned + cross-faded splice (uses bridge a_start/b_end).
                full, meta = assemble_one_bridge(
                    bridge, cfg["clips"], clip_meta, out_npz,
                    strip_kf=NUM_KF,
                    blend=args.blend,
                )
                full_npz = full_dir / f"{tag}_full.npz"
                np.savez_compressed(str(full_npz), **full)
                print(f"full -> {full_npz}  T={meta['total_frames']}  "
                      f"(prefix={meta['prefix_frames']} + mib={meta['mib_insert_frames']}"
                      f" + suffix={meta['suffix_frames']})")
                full_results.append({"tag": f"{tag}_full", **meta, "npz": str(full_npz)})

    summary = {
        "pose_ckpt": str(pose_ckpt),
        "root_ckpt": str(root_ckpt),
        "n_outputs": len(results),
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "note": "body joints from MIB; finger joints copied from clip-A source npz",
        "results": results,
    }
    if args.assemble_full:
        summary["full_results"] = full_results
        summary["full_dir"] = str(full_dir)
        summary["full_align"] = "anchor"
        summary["full_blend"] = args.blend
        full_summary_path = full_dir / "summary.json"
        with open(full_summary_path, "w", encoding="utf-8") as f:
            json.dump({
                "n_outputs": len(full_results),
                "align": "anchor",
                "blend": args.blend,
                "exported_at": summary["exported_at"],
                "results": full_results,
            }, f, indent=2, ensure_ascii=False)
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nDone. {len(results)} npz files -> {out_dir}")
    print(f"summary -> {summary_path}")


if __name__ == "__main__":
    main()
