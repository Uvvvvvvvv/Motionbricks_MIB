"""BONES-SEED SOMA Uniform BVH -> motionbricks dual-rep features.

Per-clip pipeline:
    BVH (78 joints, 120 fps, cm)
      |
      |-- kimodo.skeleton.bvh.parse_bvh_motion
      |       (drops dummy "Root", cm -> m, returns local_rot_mats [T, 77, 3, 3]
      |        + root_trans [T, 3] + fps)
      |
      |-- stride-K resample (120 fps -> 30 fps by default)
      |
      |-- motionbricks compute_motion_features(input_dict, motion_rep, ...)
      |       (internally runs FK with our SOMASkel77 neutral_joints +
      |        the kimodo standard_t_pose_global_offsets_rots.p, applies
      |        ric_data / global_rot_data / local_vel / foot_contacts, etc.)
      |
      v
    [T_30, feat_dim] motion features  ->  .npy memmap + .json metadata

Per-clip output layout under --output_dir:
    <clip_name>.npy        # [T, feat_dim] float32
    <clip_name>.json       # {T, fps, feat_dim, source_bvh, ...}

USAGE
=====
Smoke test on a single BVH:

    python -m pipeline.data.bvh_to_features \\
        --bvh_root /apdcephfs_cq11/.../BONES-SEED/soma_uniform/bvh \\
        --output_dir try_motionbricks/datasets/motionbricks-soma-smoke \\
        --skeleton_dir try_motionbricks/out/motionbricks_pose_soma/version_1/skeleton \\
        --max_clips 1

Dev-box-only dry-run (skips motionbricks features computation, only checks the
kimodo BVH parse stage; useful for validating shapes + fps + cm->m without
needing the full motionbricks env):

    python3 -m pipeline.data.bvh_to_features --dry_run --max_clips 1

Full batch (Taiji/container; ~142k clips):

    python -m pipeline.data.bvh_to_features \\
        --bvh_root /apdcephfs/.../soma_uniform/bvh \\
        --output_dir try_motionbricks/datasets/motionbricks-soma/all \\
        --skeleton_dir try_motionbricks/out/motionbricks_pose_soma/version_1/skeleton \\
        --num_workers 11

DEPENDENCIES (Taiji image)
==========================
    kimodo  (for skeleton.bvh.parse_bvh_motion) - via PYTHONPATH or pip install -e
    motionbricks  (for motion_rep + compute_motion_features) - same
    torch, numpy, scipy, einops, hydra-core, omegaconf
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path


# ---------------------------------------------------------------------------
# Path bootstrap: try common CephFS mount points so this script runs both
# on the dev box (where prefix is empty) and inside Taiji containers (where
# CephFS mounts under /apdcephfs/motiongen/).
# ---------------------------------------------------------------------------
def _find_repo_root(rel_path):
    candidates = [
        Path("/apdcephfs/share_4502729/apdcephfs_cq11/share_4502729") / rel_path,
        Path("/apdcephfs/motiongen/apdcephfs_cq11/share_4502729") / rel_path,
        Path("/apdcephfs_cq11/share_4502729") / rel_path,
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]  # default fallback


KIMODO_PKG_ROOT = _find_repo_root("uviwang/try_kimodo/kimodo")           # contains kimodo/ subpackage
MOTIONBRICKS_PKG_ROOT = _find_repo_root(
    "uviwang/try_motionbricks/GR00T-WholeBodyControl/motionbricks"
)                                                                       # contains motionbricks/ subpackage
TRY_MB_ROOT = _find_repo_root("uviwang/try_motionbricks")               # contains pipeline/

for p in (KIMODO_PKG_ROOT, MOTIONBRICKS_PKG_ROOT, TRY_MB_ROOT):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)


# ---------------------------------------------------------------------------
# Compute kwargs taken from
#   motionbricks.motionlib.core.motion_reps.dual_root_global_joints.COMPUTE_KWARGS
# (we hard-code rather than import so --dry_run works without motionbricks).
# ---------------------------------------------------------------------------
DUAL_ROOT_GLOBAL_JOINTS_COMPUTE_KWARGS = {
    "local_vel_without_root": False,
    "local_root_vel_with_y": False,
    "compute_heading_method": "hips_pos",
    "removing_heading": False,
}

DEFAULT_TPOSE_FROM = "capture"   # matches NVIDIA hparams `skeleton.t_pose: capture`


# ---------------------------------------------------------------------------
# Stage 1: BVH parse (uses kimodo, which only needs torch + numpy + scipy)
# ---------------------------------------------------------------------------
_BVH_MODULE = None  # cached after first import


def _load_kimodo_bvh_module():
    """Return the kimodo.skeleton.bvh module.

    On Taiji containers (python 3.10+, full kimodo env), the regular import
    just works.  On the dev box (python 3.8 / 3.6) the kimodo package's
    __init__.py chains imports that need ParamSpec / einops which the dev
    box may not have, so we fall back to direct file-loading just the
    bvh.py module without triggering kimodo's __init__.py.
    """
    global _BVH_MODULE
    if _BVH_MODULE is not None:
        return _BVH_MODULE
    try:
        from kimodo.skeleton import bvh as _m  # type: ignore
        _BVH_MODULE = _m
        return _BVH_MODULE
    except Exception:
        pass
    import importlib.util
    bvh_py = Path(KIMODO_PKG_ROOT) / "kimodo" / "skeleton" / "bvh.py"
    if not bvh_py.exists():
        raise FileNotFoundError(
            f"kimodo skeleton bvh.py not found at {bvh_py}; "
            "set KIMODO_PKG_ROOT correctly or install kimodo."
        )
    spec = importlib.util.spec_from_file_location("_kimodo_bvh", str(bvh_py))
    _BVH_MODULE = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_BVH_MODULE)
    return _BVH_MODULE


def parse_bvh_to_local_rots(bvh_path):
    """Wrapper around kimodo.skeleton.bvh.parse_bvh_motion.

    Returns (local_rot_mats [T, 77, 3, 3] torch.Tensor, root_trans [T, 3]
    torch.Tensor, src_fps float).
    """
    bvh_mod = _load_kimodo_bvh_module()
    local_rot_mats, root_trans, src_fps = bvh_mod.parse_bvh_motion(str(bvh_path))
    return local_rot_mats, root_trans, src_fps


def stride_resample(local_rot_mats, root_trans, src_fps, dst_fps):
    """Naive stride-N temporal resampling.

    BONES-SEED SOMA Uniform is 120 fps; motionbricks trains at 30 fps; so
    stride-4. This drops 3/4 of the frames without anti-aliasing, which is
    fine for the kind of low-frequency mocap motions in BONES-SEED (peaks
    well below the Nyquist of 15 Hz).

    For higher-fidelity downsampling we could slerp rotations + linear
    interp translation, but stride is what NVIDIA's training scripts
    historically use for fps mismatches.
    """
    if abs(src_fps - dst_fps) < 0.5:
        return local_rot_mats, root_trans, src_fps
    stride = max(1, int(round(src_fps / dst_fps)))
    return local_rot_mats[::stride].contiguous(), root_trans[::stride].contiguous(), float(src_fps / stride)


# ---------------------------------------------------------------------------
# Stage 2: motionbricks compute_motion_features
# ---------------------------------------------------------------------------
# Supported skeletons: full 77-joint SOMA, or body-only 25-joint (no fingers,
# no face detail).
SKELETON_CHOICES = ("somaskel77", "somabody25")
DEFAULT_SKELETON = "somaskel77"


def _resolve_skeleton_cls(skeleton):
    """Return (SkeletonClass, source_joint_indices_or_None) for a skeleton name.

    source_joint_indices is None for a full skeleton (no slicing needed) and the
    list of kept-joint indices (into the source joint order) for a body-only
    skeleton.

    Knows the SOMA family (BVH-sourced, 77 joints) as well as the avatar08
    "业务通模" Biped family (npz-sourced, 61 joints).  The avatar08 entries let
    `make_motion_rep` be reused by `pipeline.data.npz_to_features`; this BVH
    script's own CLI still only offers the SOMA skeletons (its input is BVH).
    """
    if skeleton in ("somaskel77", "somabody25"):
        from pipeline.skeletons.soma import (
            SOMABODY25_SOURCE_INDICES,
            SOMABody25,
            SOMASkel77,
        )
        if skeleton == "somaskel77":
            return SOMASkel77, None
        return SOMABody25, list(SOMABODY25_SOURCE_INDICES)
    if skeleton in ("avatar08full61", "avatar08body23"):
        from pipeline.skeletons.avatar08 import (
            AVATAR08BODY23_SOURCE_INDICES,
            Avatar08Body23,
            Avatar08Full61,
        )
        if skeleton == "avatar08full61":
            return Avatar08Full61, None
        return Avatar08Body23, list(AVATAR08BODY23_SOURCE_INDICES)
    raise ValueError(
        f"unknown skeleton {skeleton!r}; choose from somaskel77 / somabody25 / "
        "avatar08full61 / avatar08body23"
    )


def make_motion_rep(skeleton_dir, fps, t_pose=DEFAULT_TPOSE_FROM,
                    skel_name=None, skeleton=DEFAULT_SKELETON, stats=None):
    """Build a motionbricks motion_rep instance ready for compute_motion_features.

    Returns ``(GlobalRootGlobalJoints, source_joint_indices)``.  The motion_rep
    exposes .skeleton / .fps / .joint_parents and is the type NVIDIA's pose
    hparams.yaml uses as `motion_rep._target_`.  ``source_joint_indices`` is
    None for the full 77-joint skeleton, or the list of kept joints (into the
    BVH 77-joint order) for the body-only 25-joint skeleton, so the caller can
    slice parsed rotations [T, 77, 3, 3] -> [T, 25, 3, 3].

    Mirrors the signature seen in NVIDIA's hparams.yaml:
        motion_rep:
          name:    ${skeleton.name}_dual_root_global_joints
          stats:   Stats(folder=.../stats/motion)   <-- pass None for now;
                   compute_motion_features doesn't need normalized output
          fps:     30
          skeleton: SOMASkel77 / SOMABody25 instance
    """
    from motionbricks.motionlib.core.motion_reps.dual_root_global_joints import (
        GlobalRootGlobalJoints,
    )

    skeleton_cls, source_joint_indices = _resolve_skeleton_cls(skeleton)
    if skel_name is None:
        skel_name = skeleton  # class .name ("somaskel77" / "somabody25")

    skeleton_obj = skeleton_cls(
        folder=str(skeleton_dir), name=skel_name, t_pose=t_pose, load=True
    )
    # `name` must contain the substring "dual_root_global_joints" so that
    # GlobalRootLocalBody.__init__ recognises this as a dual representation
    # and constructs the inner DualRootGlobalJoints accordingly.
    motion_rep_name = f"{skel_name}_dual_root_global_joints"
    motion_rep = GlobalRootGlobalJoints(
        fps=fps,
        skeleton=skeleton_obj,
        name=motion_rep_name,
        stats=stats,  # None is OK; compute_motion_features outputs unnormalized
    )
    return motion_rep, source_joint_indices


def compute_features_from_bvh_data(local_rot_mats, root_trans, motion_rep,
                                   t_pose_from=DEFAULT_TPOSE_FROM,
                                   source_joint_indices=None):
    """Call motionbricks compute_motion_features on parsed BVH data.

    Parameters
    ----------
    local_rot_mats : torch.Tensor [T, J, 3, 3]
        Local joint rotation matrices (BVH-native rest pose).  J is the full
        BVH joint count (77 for SOMA Uniform).
    root_trans : torch.Tensor [T, 3]
        Root translations (in metres, world frame).
    motion_rep : GlobalRootGlobalJoints
        From `make_motion_rep`.
    t_pose_from : str
        Tells motionbricks which T-pose convention `local_rot_mats` was
        defined against.  `'capture'` matches the convention kimodo's
        `parse_bvh_motion` returns (BVH-native X-along-bone rest).
    source_joint_indices : list[int] | None
        When the target skeleton is a body-only subset (e.g. SOMABody25, no
        fingers / no face), these are the indices of the kept joints in the
        parsed 77-joint ordering.  The local rotations are sliced to those joints
        BEFORE feature computation, so the motion_rep sees exactly its own
        `nbjoints`.  Because every kept joint keeps its (kept) parent, each
        kept joint's LOCAL rotation is identical to the full-skeleton value,
        so the produced features are the body-only subset — mathematically as
        if fingers never existed.  None means "use all joints unchanged".

    Returns
    -------
    features : torch.Tensor [T, feat_dim]
    """
    import torch
    from motionbricks.motionlib.core.motion_reps.tools.motion_features import (
        compute_motion_features,
    )

    if source_joint_indices is not None:
        idx = torch.as_tensor(source_joint_indices, dtype=torch.long,
                              device=local_rot_mats.device)
        local_rot_mats = local_rot_mats.index_select(1, idx)  # [T, N, 3, 3]

    T = local_rot_mats.shape[0]
    # compute_motion_features expects [..., T, J, ...] (4D for joint rots).
    # Even unbatched [T, J, 3, 3] triggers `len(shape) > 3 -> need lengths`,
    # so always pass lengths explicitly.  Also batch with [None] so the
    # output's first dim is B=1.
    input_dict = {
        "local_joint_rots": local_rot_mats[None],  # [1, T, J, 3, 3]
        "translation":      root_trans[None],      # [1, T, 3]
        # foot_contacts: omitted -> motionbricks computes them from positions+vel
    }
    lengths = torch.tensor([T], dtype=torch.long, device=local_rot_mats.device)
    with torch.no_grad():
        features = compute_motion_features(
            input_dict,
            motion_rep,
            lengths=lengths,
            t_pose_from=t_pose_from,
            **DUAL_ROOT_GLOBAL_JOINTS_COMPUTE_KWARGS,
        )
    # features: [1, T, feat_dim] -> squeeze batch dim
    if features.ndim >= 3 and features.shape[0] == 1:
        features = features[0]
    return features


# ---------------------------------------------------------------------------
# Per-clip driver
# ---------------------------------------------------------------------------
def process_one(bvh_path, out_dir, motion_rep, target_fps,
                dry_run=False, t_pose_from=DEFAULT_TPOSE_FROM,
                skip_existing=True, source_joint_indices=None):
    """Process one BVH file -> .npy + .json under out_dir."""
    import numpy as np

    bvh_path = Path(bvh_path)
    motion_id = bvh_path.stem

    out_npy = out_json = None
    if out_dir is not None:
        out_npy = out_dir / f"{motion_id}.npy"
        out_json = out_dir / f"{motion_id}.json"
        if skip_existing and out_npy.exists() and out_json.exists():
            return ("skip", motion_id, None, "exists")

    try:
        local_rots, root_trans, src_fps = parse_bvh_to_local_rots(bvh_path)
        local_rots, root_trans, used_fps = stride_resample(
            local_rots, root_trans, src_fps, target_fps
        )
        T = local_rots.shape[0]

        if dry_run:
            return ("ok-dry", motion_id, T, {
                "T": int(T),
                "src_fps": float(src_fps),
                "used_fps": float(used_fps),
                "local_rots_shape": list(local_rots.shape),
                "root_trans_shape": list(root_trans.shape),
                "root_trans_y_range": [
                    float(root_trans[:, 1].min()),
                    float(root_trans[:, 1].max()),
                ],
            })

        if motion_rep is None:
            return ("err", motion_id, None,
                    "motion_rep not built; cannot compute features without --dry_run")

        features = compute_features_from_bvh_data(
            local_rots, root_trans, motion_rep, t_pose_from=t_pose_from,
            source_joint_indices=source_joint_indices,
        )
        feat_arr = features.detach().cpu().numpy().astype(np.float32)

        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_npy, feat_arr)
        meta = {
            "T":          int(feat_arr.shape[0]),
            "feat_dim":   int(feat_arr.shape[-1]),
            "fps":        float(used_fps),
            "src_fps":    float(src_fps),
            "source_bvh": str(bvh_path),
            "motion_id":  motion_id,
        }
        with open(out_json, "w") as f:
            json.dump(meta, f, indent=2)

        return ("ok", motion_id, T, meta)

    except Exception as e:
        return ("err", motion_id, None, f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Batch over all BONES-SEED soma_uniform/bvh/* clips
# ---------------------------------------------------------------------------
def collect_bvh_files(bvh_root, max_clips=None):
    """Walk the SOMA Uniform layout: {bvh_root}/{date_dir}/{motion}.bvh."""
    bvh_root = Path(bvh_root)
    if not bvh_root.exists():
        raise FileNotFoundError(f"bvh_root not found: {bvh_root}")
    out = []
    for date_dir in sorted(bvh_root.iterdir()):
        if not date_dir.is_dir():
            continue
        for fn in sorted(date_dir.iterdir()):
            if fn.suffix.lower() == ".bvh":
                out.append(fn)
                if max_clips and len(out) >= max_clips:
                    return out
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--bvh_root",
        default="/apdcephfs/share_4502729/apdcephfs_cq11/share_4502729"
                "/dataset/Motion_Public_Datasets/BONES-SEED/soma_uniform/bvh",
        help="root dir of the SOMA Uniform BVH dataset (date subdirs)",
    )
    ap.add_argument("--output_dir", default=None,
                    help="where to write <motion_id>.npy + .json (one per clip)")
    ap.add_argument("--skeleton_dir", default=None,
                    help="motionbricks skeleton artifacts dir "
                         "(joints.p / parents.p); not needed for --dry_run")
    ap.add_argument("--skeleton", default=DEFAULT_SKELETON, choices=SKELETON_CHOICES,
                    help="target skeleton: 'somaskel77' (full, 77 joints) or "
                         "'somabody25' (body-only: no fingers, no face — "
                         "faithful MotionBricks port). The skeleton_dir "
                         "artifacts must match this choice.")
    ap.add_argument("--target_fps", type=int, default=30,
                    help="resample to this fps (default 30, matches motionbricks hparams)")
    ap.add_argument("--t_pose_from", default=DEFAULT_TPOSE_FROM,
                    help="t_pose convention of input local_rots ('capture' for BVH-native)")
    ap.add_argument("--max_clips", type=int, default=None,
                    help="for smoke tests: only process the first N BVHs")
    ap.add_argument("--no_skip_existing", action="store_true",
                    help="re-write .npy/.json even if they exist")
    ap.add_argument("--shard", type=int, default=0,
                    help="this worker's shard index in [0, num_shards); "
                         "selects every Nth file with offset shard")
    ap.add_argument("--num_shards", type=int, default=1,
                    help="total number of parallel workers (file count "
                         "split round-robin across shards)")
    ap.add_argument("--dry_run", action="store_true",
                    help="only run the kimodo BVH parser stage (no motionbricks); "
                         "prints shape + fps stats")
    args = ap.parse_args()
    if args.num_shards < 1:
        sys.exit("--num_shards must be >= 1")
    if not (0 <= args.shard < args.num_shards):
        sys.exit(f"--shard must be in [0, {args.num_shards})")

    if not args.dry_run:
        if args.output_dir is None or args.skeleton_dir is None:
            sys.exit("Non-dry-run requires --output_dir AND --skeleton_dir")

    files = collect_bvh_files(args.bvh_root, max_clips=args.max_clips)
    n_total = len(files)
    print(f"Found {n_total} BVH files under {args.bvh_root}")
    if not files:
        sys.exit(1)

    if args.num_shards > 1:
        files = files[args.shard::args.num_shards]
        print(f"shard {args.shard}/{args.num_shards}: processing {len(files)}/{n_total} clips "
              f"(every {args.num_shards}th, starting at offset {args.shard})")

    # Eager motion_rep build (so we fail fast on import errors)
    motion_rep = None
    source_joint_indices = None
    if not args.dry_run:
        try:
            motion_rep, source_joint_indices = make_motion_rep(
                args.skeleton_dir, fps=float(args.target_fps),
                t_pose=args.t_pose_from, skeleton=args.skeleton,
            )
            n_src = "all" if source_joint_indices is None else len(source_joint_indices)
            print(f"motion_rep built: {type(motion_rep).__name__}, "
                  f"skeleton={motion_rep.skeleton.name} ({args.skeleton}), "
                  f"fps={motion_rep.fps}, nbjoints={motion_rep.skeleton.nbjoints}, "
                  f"src_joints={n_src}")
        except Exception as e:
            print(f"[ERROR] cannot build motion_rep: {type(e).__name__}: {e}")
            traceback.print_exc()
            sys.exit(2)

    out_dir = Path(args.output_dir).resolve() if args.output_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n_ok, n_skip, n_err = 0, 0, 0
    for i, bvh in enumerate(files, 1):
        status, motion_id, T, info = process_one(
            bvh, out_dir, motion_rep, target_fps=args.target_fps,
            dry_run=args.dry_run, t_pose_from=args.t_pose_from,
            skip_existing=not args.no_skip_existing,
            source_joint_indices=source_joint_indices,
        )
        if status == "ok-dry":
            print(f"[{i}/{len(files)}] {motion_id}: T={T}  src_fps={info['src_fps']:.1f}"
                  f"  used_fps={info['used_fps']:.1f}  rots={info['local_rots_shape']}"
                  f"  trans_y=[{info['root_trans_y_range'][0]:.3f},"
                  f"{info['root_trans_y_range'][1]:.3f}]m")
            n_ok += 1
        elif status == "ok":
            print(f"[{i}/{len(files)}] {motion_id}: T={info['T']} feat_dim={info['feat_dim']}"
                  f"  ({(time.time()-t0)/i:.2f}s/clip avg)")
            n_ok += 1
        elif status == "skip":
            n_skip += 1
        else:
            print(f"[{i}/{len(files)}] {motion_id}: ERROR {info}")
            n_err += 1

    elapsed = time.time() - t0
    print()
    print("=" * 76)
    print(f"DONE in {elapsed:.1f}s | ok={n_ok}, skip={n_skip}, err={n_err}, total={len(files)}")
    print("=" * 76)
    if n_err > 0:
        sys.exit(3)


if __name__ == "__main__":
    main()
