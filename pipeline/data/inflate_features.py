"""Compute dual-rep stats from existing global-subset SOMA features.

Dims are skeleton-dependent (pass --skeleton):
  - somaskel77 (full SOMA):              global subset 930 -> dual 934
  - somabody25 (SOMA body-only):         global subset 306 -> dual 310
  - avatar08body23 (Avatar08 body-only): global subset 282 -> dual 286

Why this is needed
==================
Our `bvh_to_features.py` instantiates `GlobalRootGlobalJoints` (global-subset
view), producing [T, Dg] per-clip features.  But motionbricks's training-time
`motion_rep` init goes through the dual-rep branch (because hparams.yaml has
`name = <skel>_dual_root_global_joints`), and the inner DualRootGlobalJoints
asserts `stats.get_dim() == motion_rep_dim` (the dual dim Dd = global_root(5)
+ local_root(4) + body).

The fix here is **stats-only**: we keep the per-clip .npy files unchanged (the
OUTER `GlobalRootGlobalJoints` automatically slices the inner dual stats to its
own global subset at training time, so the data side never sees the extra
local-root dims).  We just need a dual-dim stats file to satisfy the inner
assertion + give correct slices to global / local subsets.

For each clip we:
  1. Use motionbricks's own `dual_rep.global_to_local` API to compute the
     missing local-root dims from the global features (math identical to
     what NVIDIA's pipeline produces).
  2. Concat into the dual rep.
  3. Update Welford running mean/var across all dual dims.

We DO NOT save per-clip dual-dim data to disk.  Only mean.npy / std.npy go to:
    out/motionbricks_<vqvae|pose|root>_soma[_body]/version_1/stats/motion/{mean,std}.npy

USAGE
=====
Smoke (10 clips):
    python -m pipeline.data.inflate_features \\
        --features_dir try_motionbricks/datasets/motionbricks-soma/all \\
        --skeleton_dir try_motionbricks/out/motionbricks_pose_soma/version_1/skeleton \\
        --output_dirs  /tmp/test_stats \\
        --max_clips 10

Full (142k clips, 8-way sharded inside one Taiji container):
    python -m pipeline.data.inflate_features \\
        --features_dir try_motionbricks/datasets/motionbricks-soma/all \\
        --skeleton_dir try_motionbricks/out/motionbricks_pose_soma/version_1/skeleton \\
        --output_dirs \\
            try_motionbricks/out/motionbricks_vqvae_soma/version_1/stats/motion \\
            try_motionbricks/out/motionbricks_pose_soma/version_1/stats/motion \\
            try_motionbricks/out/motionbricks_root_soma/version_1/stats/motion \\
        --partial_dir /tmp/inflate_partials \\
        --num_shards 8 --shard 0
    # Each shard writes a partial stats file to --partial_dir.  After all
    # shards finish, run with --reduce to merge them into final stats.
    python -m pipeline.data.inflate_features --reduce \\
        --partial_dir /tmp/inflate_partials \\
        --output_dirs ... (same as above)
"""

import argparse
import json
import os
import sys
import time
import traceback
from glob import glob
from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Repo-paths bootstrap (mirrors bvh_to_features.py)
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
    return candidates[0]


KIMODO_PKG_ROOT = _find_repo_root("uviwang/try_kimodo/kimodo")
MOTIONBRICKS_PKG_ROOT = _find_repo_root(
    "uviwang/try_motionbricks/GR00T-WholeBodyControl/motionbricks"
)
TRY_MB_ROOT = _find_repo_root("uviwang/try_motionbricks")

for p in (KIMODO_PKG_ROOT, MOTIONBRICKS_PKG_ROOT, TRY_MB_ROOT):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)


# ---------------------------------------------------------------------------
# Build dual rep instance
# ---------------------------------------------------------------------------
# Dims are skeleton-dependent (all auto-derived from nbjoints):
#   somaskel77    (full SOMA):           global 930 -> dual 934
#   somabody25    (SOMA body-only):      global 306 -> dual 310
#   avatar08body23 (Avatar08 body-only): global 282 -> dual 286
SKELETON_CHOICES = ("somaskel77", "somabody25", "avatar08body23", "avatar08full61")


def make_dual_rep(skeleton_dir, fps=30.0,
                  skel_name=None, t_pose="capture", skeleton="somaskel77"):
    """Instantiate DualRootGlobalJoints (the full dual rep).

    Dim depends on the skeleton (934 for full SOMA-77, 310 for body-only
    SOMA-25, 286 for Avatar08 body-only-23).  No stats needed for inflate (we
    only use global_to_local + cat APIs).
    """
    from motionbricks.motionlib.core.motion_reps.dual_root_global_joints import (
        DualRootGlobalJoints,
    )

    if skeleton in ("somaskel77", "somabody25"):
        from pipeline.skeletons.soma import SOMABody25, SOMASkel77
        skeleton_cls = {"somaskel77": SOMASkel77, "somabody25": SOMABody25}[skeleton]
    elif skeleton in ("avatar08body23", "avatar08full61"):
        from pipeline.skeletons.avatar08 import Avatar08Body23, Avatar08Full61
        skeleton_cls = {"avatar08body23": Avatar08Body23,
                        "avatar08full61": Avatar08Full61}[skeleton]
    else:
        raise ValueError(f"unknown skeleton {skeleton!r}; choose from {SKELETON_CHOICES}")
    if skel_name is None:
        skel_name = skeleton

    skeleton_obj = skeleton_cls(
        folder=str(skeleton_dir), name=skel_name, t_pose=t_pose, load=True
    )
    dual_rep = DualRootGlobalJoints(
        fps=fps,
        skeleton=skeleton_obj,
        name=f"{skel_name}_dual_root_global_joints",
        stats=None,  # not needed for global<->local conversion
    )
    return dual_rep


# ---------------------------------------------------------------------------
# Inflate one clip: [T, 930] -> [T, 934]
# ---------------------------------------------------------------------------
def global_subset_dim(dual_rep):
    """On-disk feature dim = the global-subset dim of the dual rep
    (930 for SOMA-77, 354 for body-only SOMA-29)."""
    return int(dual_rep.global_motion_rep.motion_rep_dim)


def inflate_global_to_dual(features_global, dual_rep):
    """Use motion_rep API to compute the missing local-root dims and cat into
    the full dual rep.

    Dims are derived from `dual_rep` (skeleton-agnostic), so this works for
    both the full SOMA-77 (930 -> 934) and body-only SOMA-25 (306 -> 310).

    Args:
        features_global: numpy [T, Dg] float32 — global subset features as
                         produced by compute_motion_features(GlobalRootGlobalJoints)
        dual_rep:        DualRootGlobalJoints instance (skeleton-bound)

    Returns:
        numpy [T, Dd] float32  (Dd = dual_rep.motion_rep_dim)
    """
    t_features = torch.from_numpy(features_global.astype(np.float32))
    T = t_features.shape[0]
    lengths = torch.tensor([T], dtype=torch.long)

    global_motion = t_features.unsqueeze(0)  # [1, T, Dg]

    local_motion = dual_rep.global_to_local(
        global_motion,
        is_normalized=False,
        to_normalize=False,
        lengths=lengths,
    )

    dual_motion = dual_rep.cat_global_and_local(global_motion, local_motion)

    arr = dual_motion.squeeze(0).detach().cpu().numpy().astype(np.float32)
    expected = int(dual_rep.motion_rep_dim)
    assert arr.shape == (T, expected), \
        f"unexpected dual shape {arr.shape}, expected (T, {expected})"
    return arr


# ---------------------------------------------------------------------------
# Welford online stats (vectorised over [T, 934])
# ---------------------------------------------------------------------------
def welford_update(count, mean, M2, batch):
    """Vectorised Welford merge of a [T, D] frame batch into running stats."""
    T = batch.shape[0]
    if T == 0:
        return count, mean, M2
    batch = batch.astype(np.float64, copy=False)
    new_count = count + T
    batch_mean = batch.mean(axis=0)
    batch_M2 = ((batch - batch_mean) ** 2).sum(axis=0)
    delta = batch_mean - mean
    new_mean = mean + delta * (T / new_count)
    new_M2 = M2 + batch_M2 + (delta ** 2) * count * T / new_count
    return new_count, new_mean, new_M2


def welford_merge(c1, m1, M1, c2, m2, M2):
    """Merge two independent Welford accumulators (used for shard reduce)."""
    if c1 == 0:
        return c2, m2, M2
    if c2 == 0:
        return c1, m1, M1
    c = c1 + c2
    delta = m2 - m1
    m = (c1 * m1 + c2 * m2) / c
    M = M1 + M2 + (delta ** 2) * c1 * c2 / c
    return c, m, M


def finalize_stats(count, mean, M2):
    """Convert Welford accumulators into mean / std (population)."""
    if count < 2:
        raise RuntimeError(f"Need at least 2 frames; got {count}")
    var = M2 / (count - 1)
    std = np.sqrt(var)
    return mean.astype(np.float32), std.astype(np.float32)


# ---------------------------------------------------------------------------
# Per-clip driver: inflate to 934 + Welford-update; do NOT write per-clip files
# ---------------------------------------------------------------------------
def process_one_into_stats(in_npy, dual_rep, count, mean, M2):
    """Inflate one .npy and fold into Welford accumulators.

    Returns (count, mean, M2, status, motion_id, T, info).
    """
    in_path = Path(in_npy)
    motion_id = in_path.stem
    expected_global = global_subset_dim(dual_rep)

    try:
        features_global = np.load(in_path)
        if features_global.shape[-1] != expected_global:
            return (count, mean, M2, "err", motion_id, None,
                    f"unexpected input dim {features_global.shape}, "
                    f"expected last dim {expected_global}")

        features_dual = inflate_global_to_dual(features_global, dual_rep)
        count, mean, M2 = welford_update(count, mean, M2, features_dual)

        return (count, mean, M2, "ok", motion_id, features_dual.shape[0], None)
    except Exception as e:
        return (count, mean, M2, "err", motion_id, None,
                f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------
def collect_npy_files(in_dir, max_clips=None, manifest=None):
    """List .npy files in `in_dir`.  If `manifest` is given, restrict to the
    clip ids it lists (used to compute stats on the TRAIN split only)."""
    if manifest:
        with open(manifest) as fh:
            m = json.load(fh)
        files = [os.path.join(str(in_dir), f"{c['id']}.npy")
                 for c in m.get("clips", [])]
        files = [f for f in files if os.path.exists(f)]
        files.sort()
    else:
        files = sorted(glob(os.path.join(str(in_dir), "*.npy")))
    if max_clips:
        files = files[:max_clips]
    return files


def write_stats_to_dirs(mean, std, output_dirs):
    """Write mean.npy + std.npy into each output dir."""
    for od in output_dirs:
        od_path = Path(od)
        od_path.mkdir(parents=True, exist_ok=True)
        np.save(od_path / "mean.npy", mean)
        np.save(od_path / "std.npy", std)
        print(f"[write] {od_path}/{{mean,std}}.npy  shape={mean.shape}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # Inflate-and-accumulate mode
    ap.add_argument("--features_dir", default=None,
                    help="folder containing global-subset *.npy from "
                         "bvh_to_features (930-dim for somaskel77, 306 for somabody25)")
    ap.add_argument("--skeleton_dir", default=None,
                    help="motionbricks skeleton artifacts dir (joints.p / parents.p)")
    ap.add_argument("--skeleton", default="somaskel77", choices=SKELETON_CHOICES,
                    help="'somaskel77' (full SOMA), 'somabody25' (SOMA body-only: "
                         "no fingers/face), or 'avatar08body23' (Avatar08 Biped "
                         "body-only: no fingers); must match the features in "
                         "--features_dir")
    ap.add_argument("--target_fps", type=float, default=30.0)
    ap.add_argument("--manifest", default=None,
                    help="restrict stats to the clip ids in this manifest "
                         "(e.g. the TRAIN split manifest, to avoid val/test leakage)")
    ap.add_argument("--max_clips", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--partial_dir", default=None,
                    help="for sharded runs: write per-shard Welford partials "
                         "(.npz) here; pass --reduce to merge later")

    # Reduce mode (combine shard partials -> final stats)
    ap.add_argument("--reduce", action="store_true",
                    help="reduce mode: merge all <partial_dir>/shard_*.npz "
                         "into final mean/std and fan out to --output_dirs")

    # Output (always)
    ap.add_argument("--output_dirs", nargs="+", default=None,
                    help="dirs to write final mean.npy + std.npy "
                         "(typically the 3 component stats/motion folders)")
    args = ap.parse_args()

    if args.reduce:
        # ---- REDUCE MODE: merge shard partials ------------------------
        if not args.partial_dir or not args.output_dirs:
            sys.exit("--reduce requires --partial_dir and --output_dirs")
        partials = sorted(Path(args.partial_dir).glob("shard_*.npz"))
        if not partials:
            sys.exit(f"no shard_*.npz under {args.partial_dir}")
        print(f"reducing {len(partials)} shard partials ...")
        total_count = 0
        total_mean = None
        total_M2 = None
        for p in partials:
            data = np.load(p)
            c, m, M2 = int(data["count"]), data["mean"], data["M2"]
            print(f"  {p.name}: count={c}, dim={m.shape}")
            if total_mean is None:
                total_count, total_mean, total_M2 = c, m, M2
            else:
                total_count, total_mean, total_M2 = welford_merge(
                    total_count, total_mean, total_M2, c, m, M2
                )
        mean, std = finalize_stats(total_count, total_mean, total_M2)
        print(f"merged: count={total_count}, dim={mean.shape}")
        print(f"  mean range: [{mean.min():.4f}, {mean.max():.4f}]")
        print(f"  std  range: [{std.min():.6f}, {std.max():.4f}]")
        write_stats_to_dirs(mean, std, args.output_dirs)
        print("done.")
        return

    # ---- INFLATE-AND-ACCUMULATE MODE (single shard or full) ----------
    if args.features_dir is None or args.skeleton_dir is None:
        sys.exit("--features_dir and --skeleton_dir are required (unless --reduce)")
    if args.num_shards < 1:
        sys.exit("--num_shards must be >= 1")
    if not (0 <= args.shard < args.num_shards):
        sys.exit(f"--shard must be in [0, {args.num_shards})")

    files = collect_npy_files(args.features_dir, max_clips=args.max_clips,
                              manifest=args.manifest)
    n_total = len(files)
    if not files:
        sys.exit(f"no .npy files in {args.features_dir}"
                 + (f" matching manifest {args.manifest}" if args.manifest else ""))
    if args.manifest:
        print(f"[stats] restricted to {n_total} clips from manifest {args.manifest}")
    if args.num_shards > 1:
        files = files[args.shard::args.num_shards]
        print(f"shard {args.shard}/{args.num_shards}: {len(files)}/{n_total} clips")

    print(f"building dual_rep (skeleton: {args.skeleton} @ {args.skeleton_dir}) ...")
    dual_rep = make_dual_rep(args.skeleton_dir, fps=args.target_fps,
                             skeleton=args.skeleton)
    D = dual_rep.motion_rep_dim
    print(f"dual_rep ready: {type(dual_rep).__name__}, skeleton={args.skeleton}, "
          f"motion_rep_dim={D}, global_subset_dim={global_subset_dim(dual_rep)}")

    count = 0
    mean = np.zeros(D, dtype=np.float64)
    M2 = np.zeros(D, dtype=np.float64)

    t0 = time.time()
    n_ok = n_err = 0
    for i, f in enumerate(files, 1):
        count, mean, M2, status, motion_id, T, info = process_one_into_stats(
            f, dual_rep, count, mean, M2
        )
        if status == "ok":
            n_ok += 1
            if i % 500 == 0 or i == len(files):
                rate = i / max(time.time() - t0, 1e-3)
                eta = (len(files) - i) / max(rate, 1e-3)
                print(f"[{i}/{len(files)}] {motion_id}: T={T}  count={count}  "
                      f"({rate:.1f} clips/s, ETA {eta/60:.1f}min)")
        else:
            print(f"[{i}/{len(files)}] {motion_id}: ERROR {info}")
            n_err += 1

    elapsed = time.time() - t0
    print()
    print("=" * 76)
    print(f"DONE in {elapsed:.1f}s | ok={n_ok} err={n_err} total={len(files)} "
          f"frames={count}")
    print("=" * 76)
    if n_ok == 0:
        sys.exit(3)

    # Either save partial (sharded run) or finalise + fan out (single-shard run)
    if args.num_shards > 1 and args.partial_dir is not None:
        partial_path = Path(args.partial_dir) / f"shard_{args.shard:02d}.npz"
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(partial_path, count=count, mean=mean, M2=M2)
        print(f"[partial] {partial_path}  (await reduce step)")
    else:
        if args.output_dirs is None:
            sys.exit("--output_dirs required when not in sharded mode")
        mean_f, std_f = finalize_stats(count, mean, M2)
        print(f"final: count={count}, dim={mean_f.shape}")
        print(f"  mean range: [{mean_f.min():.4f}, {mean_f.max():.4f}]")
        print(f"  std  range: [{std_f.min():.6f}, {std_f.max():.4f}]")
        write_stats_to_dirs(mean_f, std_f, args.output_dirs)
        print("done.")


if __name__ == "__main__":
    main()
