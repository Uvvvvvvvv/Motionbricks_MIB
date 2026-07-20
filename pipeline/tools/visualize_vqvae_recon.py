"""Visualize VQVAE reconstruction on motion clips (GT vs recon skeleton overlay).

Generates per-clip GIF/MP4 stick-figure animations and a simple HTML gallery.

USAGE
=====
    python -m pipeline.tools.visualize_vqvae_recon \\
        --skeleton avatar08body23 \\
        --ckpt out/motionbricks_vqvae_avatar08_body/version_1/checkpoints/model-step=0100000.ckpt \\
        --manifest datasets/motionbricks-avatar08-body/test.manifest.json \\
        --out_dir out/motionbricks_vqvae_avatar08_body/version_1/vis_test
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import torch

from motionbricks.helper.data_training_util import extract_feature_from_motion_rep
from motionbricks.helper.pl_util import load_motion_rep
from pipeline.train.train import (
    _SUFFIX_BY_SKELETON,
    _resolve_repo_paths,
    build_model,
    load_hparams,
    resolve_motion_feature_data_folder,
)
from omegaconf import open_dict


def _resolve_path(path: str, repo_root: Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = repo_root / p
    return p.resolve()


def _load_model(repo: Path, skeleton: str, ckpt_path: Path, device: torch.device):
    suffix = _SUFFIX_BY_SKELETON[skeleton]
    conf, _ = load_hparams(repo, "vqvae", max_steps=100000, suffix=suffix)
    with open_dict(conf):
        conf.data.folder = resolve_motion_feature_data_folder(str(conf.data.folder))
    motion_rep = load_motion_rep(conf)
    model = build_model(conf, motion_rep, want_val=False)
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval().to(device)
    return model, conf


def _align_length(global_motion: torch.Tensor, chunk: int) -> Tuple[torch.Tensor, int]:
    """Pad tail so T % chunk == 0; return (padded_motion, pad_count)."""
    t_len = int(global_motion.shape[0])
    pad = (chunk - (t_len % chunk)) % chunk
    if pad == 0:
        return global_motion, 0
    tail = global_motion[-1:].repeat(pad, 1)
    return torch.cat([global_motion, tail], dim=0), pad


@torch.no_grad()
def reconstruct_clip(model, global_motion: torch.Tensor, device: torch.device):
    """Return GT / recon joint positions for one clip. Shapes [T, J, 3]."""
    chunk = 2 ** int(model.args["down_t"])
    gm, pad = _align_length(global_motion, chunk)
    gm = gm.unsqueeze(0).to(device)
    gm = model.global_motion_rep.stats.normalize(gm)  # RAW on-disk -> normalized
    lengths = torch.full([1], gm.shape[1], device=device, dtype=torch.long)

    local_motions = model.motion_rep.dual_rep.global_to_local(
        gm, is_normalized=True, to_normalize=True, lengths=lengths,
    )
    external_cond = extract_feature_from_motion_rep(
        local_motions,
        model.pose_net.motion_rep,
        model.pose_net.decoder_external_cond_feature_mode,
    )
    b, f = local_motions.shape[:2]
    has_target_cond = torch.zeros(b, f, dtype=torch.bool, device=device)
    target_cond = torch.zeros_like(local_motions)

    out = model.pose_net(
        local_motions,
        target_cond=target_cond,
        has_target_cond=has_target_cond,
        external_cond=external_cond,
    )

    gt_joints = model.global_motion_rep.inverse(
        gm,
        is_normalized=True,
        return_quat=False,
        return_all=False,
        joint_positions_from="ric_data",
    )["posed_joints"][0]

    pred_joints = model.local_motion_rep.inverse(
        out["recon_state"],
        is_normalized=True,
        return_quat=True,
        return_all=True,
    )["posed_joints"][0]

    if pad > 0:
        gt_joints = gt_joints[:-pad]
        pred_joints = pred_joints[:-pad]

    return gt_joints.cpu().numpy(), pred_joints.cpu().numpy()


def mpjpe(gt: np.ndarray, pred: np.ndarray) -> float:
    return float(np.linalg.norm(gt - pred, axis=-1).mean())


def _bone_segments(joints: np.ndarray, parents: Iterable[int]):
    segs = []
    for j, p in enumerate(parents):
        if p < 0:
            continue
        segs.append((joints[j], joints[p]))
    return segs


def _compute_limits(all_joints: List[np.ndarray], margin: float = 0.15):
    pts = np.concatenate(all_joints, axis=0).reshape(-1, 3)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    center = (lo + hi) / 2.0
    radius = max(float((hi - lo).max()) / 2.0, 1e-3)
    radius *= (1.0 + margin)
    return center, radius


def render_clip_gif(
    clip_id: str,
    gt: np.ndarray,
    pred: np.ndarray,
    parents: np.ndarray,
    out_path: Path,
    fps: float = 15.0,
    stride: int = 2,
    dpi: int = 100,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation

    frame_ids = list(range(0, gt.shape[0], max(1, stride)))
    center, radius = _compute_limits([gt, pred])
    cx, cy, cz = center
    parents = [int(p) for p in parents.tolist()]
    views = [("Front (X-Y)", 0, 1, "Y"), ("Top (X-Z)", 0, 2, "Z")]
    err = mpjpe(gt, pred)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    def _draw(ax, title, i0, i1, ylabel, gt2, pred2, frame_idx):
        ax.cla()
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
        y_ref = cy if i1 == 1 else cz
        ax.set_xlim(cx - radius, cx + radius)
        ax.set_ylim(y_ref - radius, y_ref + radius)
        ax.set_xlabel("X")
        ax.set_ylabel(ylabel)
        for j, p in enumerate(parents):
            if p < 0:
                continue
            ax.plot([gt2[j, 0], gt2[p, 0]], [gt2[j, 1], gt2[p, 1]],
                    color="#2563eb", lw=2.0, alpha=0.95)
            ax.plot([pred2[j, 0], pred2[p, 0]], [pred2[j, 1], pred2[p, 1]],
                    color="#dc2626", lw=2.0, alpha=0.85, ls="--")
        ax.scatter(gt2[:, 0], gt2[:, 1], s=12, c="#2563eb", zorder=3)
        ax.scatter(pred2[:, 0], pred2[:, 1], s=12, c="#dc2626", zorder=3)
        ax.plot([], [], color="#2563eb", label="GT")
        ax.plot([], [], color="#dc2626", ls="--", label="Recon")
        ax.legend(loc="upper right", fontsize=8)

    def _update(frame_idx: int):
        for ax, (title, i0, i1, ylabel) in zip(axes, views):
            g2 = gt[frame_idx][:, [i0, i1]]
            p2 = pred[frame_idx][:, [i0, i1]]
            _draw(ax, title, i0, i1, ylabel, g2, p2, frame_idx)
        fig.suptitle(
            f"{clip_id}  frame={frame_idx}/{gt.shape[0]-1}  MPJPE={err:.4f} m",
            fontsize=11,
        )
        return []

    anim = animation.FuncAnimation(
        fig, _update, frames=frame_ids, interval=max(1, int(1000 / fps)), blit=False,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.PillowWriter(fps=fps)
    anim.save(str(out_path), writer=writer, dpi=dpi)
    plt.close(fig)


def write_gallery_html(out_dir: Path, entries: List[dict]):
    rows = []
    for e in entries:
        rows.append(
            f"<div class='card'>"
            f"<h3>{html.escape(e['id'])}</h3>"
            f"<p>T={e['T']}  MPJPE={e['mpjpe']:.4f} m</p>"
            f"<img src='{html.escape(e['gif'])}' alt='{html.escape(e['id'])}'/>"
            f"</div>"
        )
    doc = f"""<!DOCTYPE html>
<html><head><meta charset='utf-8'>
<title>VQVAE test recon</title>
<style>
body {{ font-family: sans-serif; margin: 24px; background: #fafafa; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill,minmax(420px,1fr)); gap: 16px; }}
.card {{ background: white; border: 1px solid #ddd; border-radius: 8px; padding: 12px; }}
img {{ width: 100%; height: auto; border: 1px solid #eee; }}
</style></head>
<body>
<h1>VQVAE reconstruction — test split</h1>
<div class='grid'>
{''.join(rows)}
</div>
</body></html>"""
    (out_dir / "index.html").write_text(doc, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skeleton", default="avatar08body23")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--try_motionbricks_root", default=None)
    ap.add_argument("--max_clips", type=int, default=None)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--stride", type=int, default=2,
                    help="render every N-th frame to keep GIF size reasonable")
    ap.add_argument("--devices", type=int, default=1)
    args = ap.parse_args()

    repo = (Path(args.try_motionbricks_root)
            if args.try_motionbricks_root else _resolve_repo_paths())
    ckpt_path = _resolve_path(args.ckpt, repo)
    manifest_path = _resolve_path(args.manifest, repo)
    suffix = _SUFFIX_BY_SKELETON[args.skeleton]
    version_dir = repo / "out" / f"motionbricks_vqvae{suffix}" / "version_1"
    if args.out_dir is None:
        out_dir = version_dir / "vis_test"
    else:
        out_dir = _resolve_path(args.out_dir, repo)

    with open(manifest_path, encoding="utf-8") as f:
        man = json.load(f)
    folder = resolve_motion_feature_data_folder(man["folder"])
    clips = man["clips"]
    if args.max_clips is not None:
        clips = clips[: args.max_clips]

    device = torch.device("cuda" if args.devices > 0 and torch.cuda.is_available() else "cpu")
    print(f"device={device}  clips={len(clips)}  out={out_dir}")

    model, conf = _load_model(repo, args.skeleton, ckpt_path, device)
    parents = model.motion_rep.skeleton.joint_parents.detach().cpu().numpy()

    entries = []
    summary = []
    for i, clip in enumerate(clips):
        clip_id = clip["id"]
        npy_path = Path(folder) / f"{clip_id}.npy"
        if not npy_path.exists():
            print(f"[skip] missing {npy_path}", file=sys.stderr)
            continue
        motion = torch.from_numpy(np.load(str(npy_path)).astype(np.float32))
        gt, pred = reconstruct_clip(model, motion, device)
        err = mpjpe(gt, pred)
        safe = clip_id.replace("/", "__")
        gif_name = f"{safe}.gif"
        gif_path = out_dir / gif_name
        print(f"[{i+1}/{len(clips)}] {clip_id}  T={gt.shape[0]}  MPJPE={err:.4f}")
        render_clip_gif(clip_id, gt, pred, parents, gif_path,
                        fps=args.fps, stride=args.stride)
        entries.append({"id": clip_id, "T": int(gt.shape[0]), "mpjpe": err, "gif": gif_name})
        summary.append({"id": clip_id, "T": int(gt.shape[0]), "mpjpe": err, "gif": gif_name})

    write_gallery_html(out_dir, entries)
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "checkpoint": str(ckpt_path),
            "manifest": str(manifest_path),
            "n_clips": len(summary),
            "mean_mpjpe": float(np.mean([s["mpjpe"] for s in summary])) if summary else math.nan,
            "clips": summary,
        }, f, indent=2, ensure_ascii=False)
    print(f"mean MPJPE = {np.mean([s['mpjpe'] for s in summary]):.4f}" if summary else "no clips")
    print(f"gallery -> {out_dir / 'index.html'}")
    print(f"summary -> {summary_path}")


if __name__ == "__main__":
    main()
