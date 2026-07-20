"""Convert the BONES-SEED `filtered/split_manifest.json` (bones9222 + biz196,
seed=42) into MotionDataset manifests for stage-2/3 (pose/root) subset training.

The filtered split lists clips as {id, feature_id, corpus, src}; we emit the
standard MotionDataset manifest ({folder, fps, feat_dim, n_clips, clips:[{id,T}]})
using `feature_id` as the clip id (== the LMDB key / all/<id>.npy basename) and
reading T from the per-clip sidecar all/<feature_id>.json.

Features are NOT recomputed: every filtered clip already has all/<feature_id>.npy
(and is keyed in features_all.lmdb). Standardization is applied at train time by
MotionDataset using the SAME global-rep stats as the full v2 run, so the subset
trains on identically normalized data.

USAGE
=====
    python -m pipeline.tools.build_filtered_manifests \
        --split_manifest /apdcephfs_cq11/share_4502729/dataset/Motion_Public_Datasets/BONES-SEED/filtered/split_manifest.json \
        --all_dir datasets/motionbricks-avatar08-body/all \
        --out_dir datasets/motionbricks-avatar08-body/avatar08_v2_filtered
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np

_LONG = "/apdcephfs/share_4502729/apdcephfs_cq11/share_4502729"
_SHORT = "/apdcephfs_cq11/share_4502729"


def _resolve(path):
    if os.path.isdir(path) or os.path.isfile(path):
        return path
    if path.startswith(_LONG):
        alt = _SHORT + path[len(_LONG):]
    elif path.startswith(_SHORT):
        alt = _LONG + path[len(_SHORT):]
    else:
        return path
    return alt if (os.path.isdir(alt) or os.path.isfile(alt)) else path


def _clip_T(all_dir, fid):
    """Return T from sidecar json (cheap) or the .npy header; None if missing."""
    j = os.path.join(all_dir, fid + ".json")
    if os.path.exists(j):
        try:
            with open(j) as f:
                return int(json.load(f)["T"])
        except Exception:
            pass
    n = os.path.join(all_dir, fid + ".npy")
    if os.path.exists(n):
        try:
            return int(np.load(n, mmap_mode="r").shape[0])
        except Exception:
            return None
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split_manifest", required=True)
    ap.add_argument("--all_dir", required=True,
                    help="dir with <feature_id>.npy/.json (motionbricks-avatar08-body/all)")
    ap.add_argument("--out_dir", required=True,
                    help="output dir for {train,val,test}.manifest.json")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--feat_dim", type=int, default=282)
    ap.add_argument("--manifest_folder", default=None,
                    help="folder path written into the manifest (default: short-prefix all_dir)")
    ap.add_argument("--workers", type=int, default=32,
                    help="parallel threads for reading per-clip T (CephFS small-file IO)")
    ap.add_argument("--from_lmdb", default=None,
                    help="derive T from this features LMDB in ONE sequential cursor "
                         "pass (T = value_nbytes / (4*feat_dim)). Far faster than "
                         "9k random sidecar reads on CephFS; run this on a Taiji pod.")
    args = ap.parse_args()

    split_path = _resolve(args.split_manifest)
    all_dir = _resolve(args.all_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    folder = args.manifest_folder
    if folder is None:
        ad = os.path.abspath(all_dir)
        folder = _SHORT + ad[len(_LONG):] if ad.startswith(_LONG) else ad

    with open(split_path) as f:
        split = json.load(f)

    print(f"split_manifest : {split_path}")
    print(f"all_dir        : {all_dir}")
    print(f"out_dir        : {args.out_dir}")
    print(f"manifest folder: {folder}")

    # Fast path: build feature_id -> T from a single sequential LMDB pass.
    lmdb_T = None
    if args.from_lmdb:
        import time as _time
        import lmdb  # available in the torch-base env on Taiji pods
        t0 = _time.time()
        env = lmdb.open(args.from_lmdb, readonly=True, lock=False, readahead=True)
        lmdb_T = {}
        with env.begin() as txn:
            fd = txn.get(b"__feat_dim__")
            fdim = int(fd.decode()) if fd else args.feat_dim
            for k, v in txn.cursor():
                if k.startswith(b"__"):
                    continue
                lmdb_T[k.decode("utf-8")] = len(v) // (4 * fdim)
        print(f"[lmdb] {args.from_lmdb}: {len(lmdb_T)} keys, feat_dim={fdim}, "
              f"sequential scan {_time.time()-t0:.1f}s")

    def _get_T(fid):
        if lmdb_T is not None:
            return lmdb_T.get(fid)
        return _clip_T(all_dir, fid)

    for sp in ("train", "val", "test"):
        entries = split["splits"][sp]
        fids = [e["feature_id"] for e in entries]
        if lmdb_T is not None:
            Ts = [(fid, _get_T(fid)) for fid in fids]
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                Ts = list(ex.map(lambda fid: (fid, _clip_T(all_dir, fid)), fids))
        clips, missing = [], []
        for fid, T in Ts:
            if T is None or T <= 0:
                missing.append(fid)
                continue
            clips.append({"id": fid, "T": T})
        out = {
            "folder": folder,
            "fps": args.fps,
            "feat_dim": args.feat_dim,
            "n_clips": len(clips),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "source_split_manifest": split_path,
            "split": sp,
            "clips": clips,
        }
        out_path = os.path.join(args.out_dir, f"{sp}.manifest.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f)
        print(f"[{sp}] wrote {len(clips)} clips -> {out_path}"
              + (f"  ({len(missing)} MISSING features!)" if missing else ""))
        if missing:
            print("   missing sample:", missing[:5])


if __name__ == "__main__":
    main()
