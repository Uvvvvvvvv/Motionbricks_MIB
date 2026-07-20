"""Compute per-dim mean / std of motion features over a (preprocessed) dataset.

Reads all `<motion_id>.npy` files under --features_dir, accumulates running
mean / variance across frames + clips, writes:

    <output_dir>/mean.npy      # [feat_dim] float32
    <output_dir>/std.npy       # [feat_dim] float32

These stats are exactly the format expected by motionbricks's
`motionbricks.motionlib.core.utils.stats.Stats` class (which is what the
hparams.yaml `motion_rep.stats` section instantiates).

We use Welford's online algorithm so the entire dataset never needs to
fit in memory; .npy files are mmap'd one at a time.

USAGE
=====
Smoke (over the 1-clip smoke output):

    python -m pipeline.data.compute_stats \\
        --features_dir try_motionbricks/datasets/motionbricks-soma-smoke \\
        --output_dir   try_motionbricks/out/motionbricks_pose_soma/version_1/stats/motion

Full (over the 142k preprocessed clips):

    python -m pipeline.data.compute_stats \\
        --features_dir try_motionbricks/datasets/motionbricks-soma/train \\
        --output_dir   try_motionbricks/out/motionbricks_pose_soma/version_1/stats/motion

Multi-component fanout (vqvae + pose + root all share the same stats):

    python -m pipeline.data.compute_stats \\
        --features_dir try_motionbricks/datasets/motionbricks-soma/train \\
        --output_dirs \\
            try_motionbricks/out/motionbricks_vqvae_soma/version_1/stats/motion \\
            try_motionbricks/out/motionbricks_pose_soma/version_1/stats/motion \\
            try_motionbricks/out/motionbricks_root_soma/version_1/stats/motion
"""

import argparse
import os
import sys
import time
from glob import glob
from pathlib import Path

import numpy as np


def collect_npys(features_dir, ext=".npy"):
    """Return sorted list of *.npy files under features_dir (non-recursive)."""
    files = sorted(glob(os.path.join(features_dir, f"*{ext}")))
    return files


def welford_update(count, mean, M2, x):
    """Vectorised Welford running mean / variance update for a batch of frames.

    Args:
        count: scalar (int) number of frames seen so far
        mean:  [D] running mean
        M2:    [D] running sum of squared deviations
        x:     [T, D] new frames to incorporate

    Returns updated (count, mean, M2).

    See https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm
    """
    T = x.shape[0]
    if T == 0:
        return count, mean, M2
    x = x.astype(np.float64, copy=False)
    new_count = count + T
    batch_mean = x.mean(axis=0)
    batch_M2 = ((x - batch_mean) ** 2).sum(axis=0)
    delta = batch_mean - mean
    new_mean = mean + delta * (T / new_count)
    new_M2 = M2 + batch_M2 + (delta ** 2) * count * T / new_count
    return new_count, new_mean, new_M2


def compute_stats(features_dir, ext=".npy", max_files=None, verbose=True):
    """Stream every frame of every .npy file once, compute mean/std.

    Returns
    -------
    mean : [D] float32
    std  : [D] float32
    n_frames_total, n_files : ints
    """
    files = collect_npys(features_dir, ext=ext)
    if max_files:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No {ext} files found under {features_dir}")

    # Initialise from the first file so we get D
    first = np.load(files[0], mmap_mode="r")
    D = first.shape[-1]
    if verbose:
        print(f"[stats] {len(files)} files, feat_dim={D}, "
              f"first sample T={first.shape[0]}")

    count = 0
    mean = np.zeros(D, dtype=np.float64)
    M2 = np.zeros(D, dtype=np.float64)

    t0 = time.time()
    for i, fpath in enumerate(files, 1):
        try:
            arr = np.load(fpath, mmap_mode="r")
        except Exception as e:
            print(f"[stats] [skip] {os.path.basename(fpath)}: load error: {e}")
            continue
        if arr.ndim != 2 or arr.shape[-1] != D:
            print(f"[stats] [skip] {os.path.basename(fpath)}: bad shape {arr.shape}")
            continue
        count, mean, M2 = welford_update(count, mean, M2, np.asarray(arr))

        if verbose and (i % 1000 == 0 or i == len(files)):
            elapsed = time.time() - t0
            rate = i / max(elapsed, 1e-3)
            print(f"[stats] [{i}/{len(files)}] frames={count}, "
                  f"{rate:.1f} files/s, elapsed={elapsed:.1f}s")

    if count < 2:
        raise RuntimeError(
            f"Need at least 2 frames total to compute std; got {count}."
        )
    var = M2 / (count - 1)         # unbiased sample variance
    std = np.sqrt(var)
    return mean.astype(np.float32), std.astype(np.float32), count, len(files)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features_dir", required=True,
                    help="dir containing per-clip motion features .npy files")
    ap.add_argument("--output_dir", default=None,
                    help="single output dir (writes mean.npy + std.npy)")
    ap.add_argument("--output_dirs", nargs="+", default=None,
                    help="multiple output dirs (fan-out the same stats)")
    ap.add_argument("--max_files", type=int, default=None,
                    help="for smoke: only use the first N files")
    ap.add_argument("--ext", default=".npy",
                    help="extension to glob (default .npy)")
    args = ap.parse_args()

    if args.output_dir is None and not args.output_dirs:
        sys.exit("provide --output_dir or --output_dirs")

    mean, std, n_frames, n_files = compute_stats(
        args.features_dir, ext=args.ext, max_files=args.max_files
    )
    print(f"[stats] computed: mean.shape={mean.shape}, std.shape={std.shape}, "
          f"n_files={n_files}, n_frames={n_frames}")
    print(f"[stats] mean range  : [{mean.min():.4f}, {mean.max():.4f}]")
    print(f"[stats] std  range  : [{std.min():.4f}, {std.max():.4f}]")

    out_dirs = []
    if args.output_dir:
        out_dirs.append(args.output_dir)
    if args.output_dirs:
        out_dirs.extend(args.output_dirs)

    for od in out_dirs:
        Path(od).mkdir(parents=True, exist_ok=True)
        np.save(os.path.join(od, "mean.npy"), mean)
        np.save(os.path.join(od, "std.npy"), std)
        print(f"[write] {od}/{{mean,std}}.npy")

    print("done.")


if __name__ == "__main__":
    main()
