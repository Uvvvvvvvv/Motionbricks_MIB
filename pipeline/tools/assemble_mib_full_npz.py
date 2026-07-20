"""Assemble full-length MIB clips: GT prefix + MIB bridge + GT suffix.

The splice MUST be aligned to the SAME anchors the bridge was generated with
(bridge["a_start"] / bridge["b_end"]), NOT the clip "keyframe" field. The bridge
is a 64-frame window whose first NUM_KF frames are clip-A around a_start and last
NUM_KF frames are clip-B around b_end:

    bridge[0          : NUM_KF]      == clip-A [a_start-NUM_KF+1 .. a_start]
    bridge[NUM_KF     : -NUM_KF]     == generated transition (insert)
    bridge[-NUM_KF    :       ]      == clip-B [b_end-NUM_KF+1 .. b_end]

So the seamless, no-gap/no-dup timeline is:

    clip-A [0 .. a_start-NUM_KF]                       (pure GT prefix)
    + overlap-A: blend(GT clip-A[a_start-NUM_KF+1..a_start], bridge[0:NUM_KF])
    + bridge[NUM_KF:-NUM_KF]                           (generated middle)
    + overlap-B: blend(bridge[-NUM_KF:], GT clip-B[b_end-NUM_KF+1..b_end])
    + clip-B [b_end+1 .. T_B]                          (pure GT suffix)

The two overlap windows are cross-faded (GT<->bridge) to remove the residual
seam (the bridge's constraint frames reconstruct GT only up to ~rot 0.08 while
pose is early in training). Using the OLD "keyframe" splice instead put the
prefix/suffix tens of frames away from where the bridge actually connects,
causing the visible jump in the assembled full clips.

Can run standalone on existing bridge-only .npz from mib_clip_to_clip.py.

USAGE
=====
    python -m pipeline.tools.assemble_mib_full_npz \\
        --config pipeline/tools/mib_clip_to_clip_config_64f.json \\
        --bridge_dir out/motionbricks_pose_avatar08_v2/version_1/mib_clip_to_clip_64f \\
        --out_dir out/motionbricks_pose_avatar08_v2/version_1/mib_clip_to_clip_64f/full
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np

_STATIC_NPZ_KEYS = (
    "joint_names",
    "parent_indices",
    "rest_offsets",
    "rest_world_positions",
    "rest_world_rotations",
)

NUM_KF = 4
# Number of frames to cross-fade GT<->bridge at each splice (<= NUM_KF, since the
# overlap region is exactly the bridge's NUM_KF constraint frames).
DEFAULT_BLEND = 4


def _orthonormalize_rot(M: np.ndarray) -> np.ndarray:
    """Project [...,3,3] matrices onto SO(3) via SVD (R = U Vt, det=+1)."""
    U, _S, Vt = np.linalg.svd(M)
    R = np.matmul(U, Vt)
    det = np.linalg.det(R)
    flip = det < 0
    if np.any(flip):
        U[flip, :, -1] *= -1.0
        R = np.matmul(U, Vt)
    return R.astype(np.float32)


def _blend_rot(gt_rot: np.ndarray, br_rot: np.ndarray, w_gt: np.ndarray) -> np.ndarray:
    """Per-frame blend of two rotation streams.

    gt_rot, br_rot: [K, J, 3, 3]; w_gt: [K] GT weight in [0,1].
    Linear-interpolate then re-orthonormalize (fine for the small GT<->bridge
    differences here).
    """
    w = w_gt.reshape(-1, 1, 1, 1).astype(np.float32)
    M = w * gt_rot + (1.0 - w) * br_rot
    return _orthonormalize_rot(M)


def _blend_pos(gt_pos: np.ndarray, br_pos: np.ndarray, w_gt: np.ndarray) -> np.ndarray:
    """Per-frame linear blend of two [K,3] root-position streams."""
    w = w_gt.reshape(-1, 1).astype(np.float32)
    return (w * gt_pos + (1.0 - w) * br_pos).astype(np.float32)


def _overlap_gt_weights(k: int) -> np.ndarray:
    """GT-side blend weights across a k-frame overlap, strictly inside (0,1).

    Goes high->low for the HEAD overlap (prefix GT -> bridge); reverse it for the
    TAIL overlap. Endpoints are kept off 0/1 so neither side snaps.
    """
    return np.linspace(1.0, 0.0, k + 2, dtype=np.float32)[1:-1]


def _resolve_repo_paths() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _resolve_source_npz(source_npz: str) -> Path:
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
    raise FileNotFoundError("source npz not found: {}".format(source_npz))


def _resolve_path(path: str, repo: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (repo / p).resolve()


def load_clip_meta(folder: Path, clip_id: str) -> dict:
    meta_path = folder / "{}.json".format(clip_id)
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)


def load_gt_npz_motion(npz_path: Path) -> dict:
    with np.load(str(npz_path), allow_pickle=True) as d:
        out = {
            "local_rot_mats": np.asarray(d["local_rot_mats"], dtype=np.float32),
            "root_pos_m": np.asarray(d["root_pos_m"], dtype=np.float32),
            "fps": int(d["fps"]) if "fps" in d else 30,
        }
        for k in _STATIC_NPZ_KEYS:
            if k in d:
                out[k] = d[k]
    return out


def slice_gt_motion(gt: dict, start: int, end: int) -> dict:
    """Slice [start, end) from GT motion arrays."""
    sl = slice(max(0, start), end)
    out = {k: gt[k] for k in _STATIC_NPZ_KEYS if k in gt}
    out["fps"] = gt["fps"]
    out["local_rot_mats"] = gt["local_rot_mats"][sl].copy()
    out["root_pos_m"] = gt["root_pos_m"][sl].copy()
    return out


def _load_bridge_npz(mib_npz_path: Path) -> dict:
    with np.load(str(mib_npz_path), allow_pickle=True) as d:
        mib = {
            "local_rot_mats": np.asarray(d["local_rot_mats"], dtype=np.float32),
            "root_pos_m": np.asarray(d["root_pos_m"], dtype=np.float32),
            "fps": int(d["fps"]) if "fps" in d else 30,
        }
        for k in _STATIC_NPZ_KEYS:
            if k in d:
                mib[k] = d[k]
    return mib


def assemble_one_bridge(
    bridge: dict,
    clip_info: Dict[str, dict],
    clip_meta: Dict[str, dict],
    mib_npz_path: Path,
    prefix_mode: str = None,   # kept for signature compat; ignored (anchor-aligned)
    suffix_mode: str = None,   # kept for signature compat; ignored (anchor-aligned)
    strip_kf: int = NUM_KF,
    blend: int = DEFAULT_BLEND,
) -> dict:
    """Anchor-aligned, cross-faded assembly (see module docstring).

    Aligns the splice to bridge["a_start"]/bridge["b_end"] (the anchors the
    bridge was generated with), so prefix/suffix connect exactly where the
    bridge does, then cross-fades the NUM_KF overlap frames GT<->bridge.
    """
    a_name, b_name = bridge["a"], bridge["b"]
    a_start = int(bridge["a_start"])
    b_end = int(bridge["b_end"])

    gt_a = load_gt_npz_motion(_resolve_source_npz(clip_meta[a_name]["source_npz"]))
    gt_b = load_gt_npz_motion(_resolve_source_npz(clip_meta[b_name]["source_npz"]))
    mib = _load_bridge_npz(mib_npz_path)

    lr_a, rp_a = gt_a["local_rot_mats"], gt_a["root_pos_m"]
    lr_b, rp_b = gt_b["local_rot_mats"], gt_b["root_pos_m"]
    lr_m, rp_m = mib["local_rot_mats"], mib["root_pos_m"]
    Tb = lr_m.shape[0]

    nk = int(strip_kf)
    k = int(min(blend, nk))  # cross-fade width
    # Bridge<->clip frame correspondence:
    #   bridge[0:nk]      == clip-A [a_start-nk+1 .. a_start]
    #   bridge[nk:Tb-nk]  == generated middle
    #   bridge[Tb-nk:Tb]  == clip-B [b_end-nk+1 .. b_end]
    a_ov_lo = a_start - nk + 1            # first overlap-A frame in clip-A
    b_ov_lo = b_end - nk + 1             # first overlap-B frame in clip-B

    # ---- prefix: pure GT clip-A [0 .. a_ov_lo) ----
    prefix_lr = lr_a[0:a_ov_lo]
    prefix_rp = rp_a[0:a_ov_lo]

    # ---- overlap-A: blend GT clip-A[a_ov_lo..a_start] with bridge[0:nk] ----
    # only cross-fade the last k of the nk overlap frames toward the bridge;
    # the leading (nk-k) frames stay GT to keep prefix continuity.
    w_head = np.ones(nk, dtype=np.float32)
    if k > 0:
        w_head[nk - k:] = _overlap_gt_weights(k)
    ovA_lr = _blend_rot(lr_a[a_ov_lo:a_start + 1], lr_m[0:nk], w_head)
    ovA_rp = _blend_pos(rp_a[a_ov_lo:a_start + 1], rp_m[0:nk], w_head)

    # ---- middle: generated bridge[nk : Tb-nk] ----
    mid_lr = lr_m[nk:Tb - nk]
    mid_rp = rp_m[nk:Tb - nk]

    # ---- overlap-B: blend bridge[Tb-nk:Tb] with GT clip-B[b_ov_lo..b_end] ----
    w_tail = np.zeros(nk, dtype=np.float32)
    if k > 0:
        w_tail[:k] = _overlap_gt_weights(k)[::-1]
    w_tail[k:] = 1.0  # toward suffix, fully GT
    ovB_lr = _blend_rot(lr_b[b_ov_lo:b_end + 1], lr_m[Tb - nk:Tb], w_tail)
    ovB_rp = _blend_pos(rp_b[b_ov_lo:b_end + 1], rp_m[Tb - nk:Tb], w_tail)

    # ---- suffix: pure GT clip-B [b_end+1 .. T_B) ----
    suffix_lr = lr_b[b_end + 1:]
    suffix_rp = rp_b[b_end + 1:]

    out_lr = np.concatenate([prefix_lr, ovA_lr, mid_lr, ovB_lr, suffix_lr], axis=0)
    out_rp = np.concatenate([prefix_rp, ovA_rp, mid_rp, ovB_rp, suffix_rp], axis=0)

    out = {kk: gt_a[kk] for kk in _STATIC_NPZ_KEYS if kk in gt_a}
    t_len = int(out_lr.shape[0])
    out.update({
        "local_rot_mats": out_lr.astype(np.float32),
        "root_pos_m": out_rp.astype(np.float32),
        "root_positions": out_rp.astype(np.float32),
        "fps": np.int64(gt_a["fps"]),
        "n_frames": np.int64(t_len),
    })

    meta = {
        "prefix_frames": int(prefix_lr.shape[0]),
        "overlapA_frames": int(ovA_lr.shape[0]),
        "mib_insert_frames": int(mid_lr.shape[0]),
        "overlapB_frames": int(ovB_lr.shape[0]),
        "suffix_frames": int(suffix_lr.shape[0]),
        "total_frames": t_len,
        "a_start": a_start,
        "b_end": b_end,
        "num_kf": nk,
        "blend": k,
        "align": "anchor",
        "bridge_npz": str(mib_npz_path),
    }
    return out, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="pipeline/tools/mib_clip_to_clip_config.json")
    ap.add_argument("--bridge_dir", required=True,
                    help="dir with bridge-only *.npz from mib_clip_to_clip")
    ap.add_argument("--out_dir", default=None,
                    help="default: <bridge_dir>/full")
    ap.add_argument("--try_motionbricks_root", default=None)
    ap.add_argument("--strip_kf", type=int, default=NUM_KF,
                    help="bridge boundary keyframe count (NUM_KF=4)")
    ap.add_argument("--blend", type=int, default=DEFAULT_BLEND,
                    help="cross-fade width at each splice (<= strip_kf; 0 disables)")
    args = ap.parse_args()

    repo = Path(args.try_motionbricks_root) if args.try_motionbricks_root else _resolve_repo_paths()
    cfg_path = _resolve_path(args.config, repo)
    bridge_dir = _resolve_path(args.bridge_dir, repo)
    out_dir = _resolve_path(args.out_dir or str(bridge_dir / "full"), repo)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)

    feat_folder = _resolve_path(cfg["feature_folder"], repo)

    clip_meta = {}
    for name, info in cfg["clips"].items():
        clip_meta[name] = load_clip_meta(Path(feat_folder), info["id"])

    results = []

    for bridge in cfg["bridges"]:
        a_name, b_name = bridge["a"], bridge["b"]
        # Discover this bridge's npz by glob so any insert label works
        # (ins{N} from a fixed list, or adains{N} from adaptive mode).
        matches = sorted((bridge_dir).glob(f"{a_name}_to_{b_name}_*.npz"))
        if not matches:
            print(f"[skip] no bridge npz for {a_name}_to_{b_name} in {bridge_dir}")
            continue
        for bridge_npz in matches:
            tag = bridge_npz.stem  # e.g. happy_to_neutral_2_adains40

            full, meta = assemble_one_bridge(
                bridge, cfg["clips"], clip_meta, bridge_npz,
                strip_kf=args.strip_kf,
                blend=args.blend,
            )
            out_path = out_dir / "{}_full.npz".format(tag)
            np.savez_compressed(str(out_path), **full)

            print("{}_full: prefix={} + ovA={} + mib={} + ovB={} + suffix={} -> T={}".format(
                tag, meta["prefix_frames"], meta["overlapA_frames"],
                meta["mib_insert_frames"], meta["overlapB_frames"],
                meta["suffix_frames"], meta["total_frames"]))
            results.append({"tag": "{}_full".format(tag), **meta, "npz": str(out_path)})

    summary = {
        "n_outputs": len(results),
        "align": "anchor",
        "strip_kf": args.strip_kf,
        "blend": args.blend,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "results": results,
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nDone. {} full npz -> {}".format(len(results), out_dir))


if __name__ == "__main__":
    main()
