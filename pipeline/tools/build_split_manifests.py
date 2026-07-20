"""Turn a split definition (split_manifest.json) + a features dir into per-split
MotionDataset manifests (train/val/test .manifest.json).

`split_manifest.json` (written by pipeline.tools.split_avatar08_dataset) lists,
per split, the clips with their preprocessed `feature_id` (e.g. biz196__<stem>
or bones9222__<stem>).  This tool reads the per-clip frame count T from the
feature `.npy` (json sidecar or npy header) and writes, for each split, a
manifest in the exact schema MotionDataset expects:

    { "folder": <features_dir>, "fps": 30, "feat_dim": <D>,
      "n_clips": N, "clips": [ {"id": <feature_id>, "T": <int>}, ... ] }

Training then does:  MotionDataset(folder=<features_dir>, manifest=<split>.manifest.json)
so a single feature folder backs all splits (no per-file symlinks).

USAGE
=====
  python -m pipeline.tools.build_split_manifests \\
      --split_manifest <filtered>/split_manifest.json \\
      --features_dir   datasets/motionbricks-avatar08-body/all \\
      --out_dir        datasets/motionbricks-avatar08-body \\
      --fps 30 --feat_dim 282
"""

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

# reuse the official T-readers
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from pipeline.tools.build_manifest import (  # noqa: E402
    _read_T_from_json,
    _read_T_from_npy_header,
)


def _resolve_T(features_dir, feature_id):
    j = os.path.join(features_dir, f"{feature_id}.json")
    if os.path.exists(j):
        T = _read_T_from_json(j)
        if T is not None:
            return T
    return _read_T_from_npy_header(os.path.join(features_dir, f"{feature_id}.npy"))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split_manifest", required=True)
    ap.add_argument("--features_dir", required=True,
                    help="dir containing <feature_id>.npy (the 'all' folder)")
    ap.add_argument("--out_dir", required=True,
                    help="where to write <split>.manifest.json")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--feat_dim", type=int, default=None)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = ap.parse_args()

    with open(args.split_manifest) as f:
        split_def = json.load(f)

    features_dir = os.path.abspath(args.features_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    overall_ok = True
    for split in args.splits:
        items = split_def["splits"].get(split, [])
        clips, n_missing = [], 0
        for rec in items:
            fid = rec.get("feature_id") or rec["id"]
            T = _resolve_T(features_dir, fid)
            if T is None or T <= 0:
                n_missing += 1
                continue
            clips.append({"id": fid, "T": int(T)})
        clips.sort(key=lambda c: c["id"])
        manifest = {
            "folder": features_dir,
            "fps": args.fps,
            "feat_dim": args.feat_dim,
            "n_clips": len(clips),
            "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "clips": clips,
        }
        out_path = os.path.join(args.out_dir, f"{split}.manifest.json")
        with open(out_path, "w") as f:
            json.dump(manifest, f)
        status = "OK" if n_missing == 0 else f"WARN missing={n_missing}"
        print(f"[{split}] {len(clips)} clips -> {out_path}  ({status})")
        if n_missing > 0:
            overall_ok = False

    if not overall_ok:
        print("[build_split_manifests] WARN: some clips had no feature file "
              "(skipped); manifests list only clips with features.")
    else:
        print("done.")


if __name__ == "__main__":
    main()
