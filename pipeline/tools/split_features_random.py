"""Random train/val/test split over ALL feature .npy in a features dir.

Corpus-agnostic replacement for split_avatar08_full_dataset.py (which is
hard-wired to biz+bones two sources). Scans <features_dir>/*.npy, writes the
standard MotionDataset manifests {train,val,test}.manifest.json directly:

    {folder, fps, feat_dim, n_clips, clips:[{id, T}]}

T is read from the per-clip .json sidecar (fast) or the .npy header.

TEST split precedence:
  1. any clip whose id contains a `--hx_substr` (default "hx_") token is forced
     into test (keeps the recurring hx evaluation clips), capped at --max_hx_test;
  2. plus --n_extra_test random clips.
The remaining clips are split train/val by --val_ratio (seed-fixed).

USAGE
=====
    python -m pipeline.tools.split_features_random \
        --features_dir datasets/motionbricks-avatar08-v3/all \
        --out_dir      datasets/motionbricks-avatar08-v3 \
        --val_ratio 0.02 --seed 42 --hx_substr hx_ --max_hx_test 14
"""

import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from glob import glob

import numpy as np


def _clip_T(npy_path):
    j = npy_path[:-4] + ".json"
    if os.path.exists(j):
        try:
            with open(j) as f:
                return int(json.load(f)["T"])
        except Exception:
            pass
    try:
        return int(np.load(npy_path, mmap_mode="r").shape[0])
    except Exception:
        return None


def _write_manifest(path, folder, fps, feat_dim, clips, split):
    out = {
        "folder": folder,
        "fps": fps,
        "feat_dim": feat_dim,
        "n_clips": len(clips),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "split": split,
        "clips": clips,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--manifest_folder", default=None,
                    help="folder path written into manifests (default: features_dir)")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--feat_dim", type=int, default=282)
    ap.add_argument("--val_ratio", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hx_substr", default="hx_",
                    help="clips whose id contains this go to test (eval set)")
    ap.add_argument("--max_hx_test", type=int, default=14,
                    help="cap forced hx test clips (0 = take all hx)")
    ap.add_argument("--n_extra_test", type=int, default=0,
                    help="extra random test clips on top of hx")
    ap.add_argument("--min_frames", type=int, default=1)
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    folder = args.manifest_folder or os.path.abspath(args.features_dir)

    npys = sorted(glob(os.path.join(args.features_dir, "*.npy")))
    print(f"[scan] {len(npys)} .npy under {args.features_dir}")
    if not npys:
        raise SystemExit("no .npy features found")

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        Ts = list(ex.map(lambda p: (os.path.basename(p)[:-4], _clip_T(p)), npys))
    clips = [{"id": mid, "T": T} for mid, T in Ts if T and T >= args.min_frames]
    dropped = len(Ts) - len(clips)
    print(f"[T] resolved {len(clips)} clips ({dropped} dropped: missing T or < min_frames)")

    rng = random.Random(args.seed)
    clips.sort(key=lambda c: c["id"])

    # 1) hx -> test
    hx = [c for c in clips if args.hx_substr in c["id"]]
    hx.sort(key=lambda c: c["id"])
    if args.max_hx_test and len(hx) > args.max_hx_test:
        hx = rng.sample(hx, args.max_hx_test)
    test_ids = {c["id"] for c in hx}

    # 2) extra random test
    pool = [c for c in clips if c["id"] not in test_ids]
    if args.n_extra_test > 0:
        extra = rng.sample(pool, min(args.n_extra_test, len(pool)))
        for c in extra:
            test_ids.add(c["id"])

    test = [c for c in clips if c["id"] in test_ids]
    rest = [c for c in clips if c["id"] not in test_ids]
    rng.shuffle(rest)
    n_val = int(round(len(rest) * args.val_ratio))
    val = rest[:n_val]
    train = rest[n_val:]

    for name, split in (("train", train), ("val", val), ("test", test)):
        split_sorted = sorted(split, key=lambda c: c["id"])
        p = os.path.join(args.out_dir, f"{name}.manifest.json")
        _write_manifest(p, folder, args.fps, args.feat_dim, split_sorted, name)
        print(f"[{name}] {len(split_sorted)} clips -> {p}")

    print(f"done. total={len(clips)} train={len(train)} val={len(val)} test={len(test)} "
          f"(hx_in_test={len(hx)})")


if __name__ == "__main__":
    main()
