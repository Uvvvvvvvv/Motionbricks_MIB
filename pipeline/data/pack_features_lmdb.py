"""One-time packer: consolidate all <motion_id>.npy features into a single LMDB.

WHY
===
The feature corpus is ~81k tiny .npy files on CephFS.  Every consumer
(build_split_manifests, stats, and especially per-rank `preload`) pays a huge
small-file metadata/open cost on the network FS, and `preload` duplicates the
whole corpus once PER rank.  Packing into ONE memory-mapped LMDB gives:
  - far faster startup (one file, sequential/mmap reads, few metadata ops)
  - OS page-cache shared across all ranks on a node (1x RAM, not Nx)
  - restart resilience (no re-reading 81k files after an eviction)

VALUE FORMAT
============
key   = motion_id (the .npy stem), utf-8 bytes
value = raw C-contiguous float32 bytes of the [T, feat_dim] array
Read back with:  np.frombuffer(value, np.float32).reshape(-1, feat_dim)

Meta keys (utf-8):
  __feat_dim__  -> feature dim (e.g. "282")
  __count__     -> number of clips packed

USAGE
=====
    python -m pipeline.data.pack_features_lmdb \
        --features_dir datasets/motionbricks-avatar08-body/all \
        --out_lmdb     datasets/motionbricks-avatar08-body/features_all.lmdb \
        --feat_dim 282 --map_size_gb 64
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import lmdb


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features_dir", required=True,
                    help="directory containing <motion_id>.npy feature files")
    ap.add_argument("--out_lmdb", required=True,
                    help="output LMDB path (a directory; subdir=True)")
    ap.add_argument("--feat_dim", type=int, default=282,
                    help="expected feature dim; all clips must match")
    ap.add_argument("--map_size_gb", type=float, default=64.0,
                    help="LMDB max map size in GiB (virtual; grows as needed)")
    ap.add_argument("--commit_every", type=int, default=2000,
                    help="commit the write txn every N clips")
    ap.add_argument("--read_workers", type=int, default=32,
                    help="threads for reading .npy (I/O bound on CephFS)")
    ap.add_argument("--limit", type=int, default=None,
                    help="only pack the first N clips (smoke test)")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow writing into an existing LMDB dir")
    args = ap.parse_args()

    feat_dir = Path(args.features_dir)
    if not feat_dir.is_dir():
        raise FileNotFoundError(f"missing features_dir: {feat_dir}")

    out_path = Path(args.out_lmdb)
    if out_path.exists() and any(out_path.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"{out_path} already exists and is non-empty; pass --overwrite to reuse")
    out_path.mkdir(parents=True, exist_ok=True)

    npys = sorted(feat_dir.glob("*.npy"))
    if args.limit:
        npys = npys[: args.limit]
    n = len(npys)
    if n == 0:
        raise RuntimeError(f"no .npy found under {feat_dir}")
    print(f"packing {n} .npy from {feat_dir}", flush=True)
    print(f"  -> LMDB {out_path}  (map_size={args.map_size_gb}GiB)", flush=True)

    map_size = int(args.map_size_gb * (1024 ** 3))
    # writemap=False (regular write syscalls) is the safe choice on CephFS.
    env = lmdb.open(str(out_path), map_size=map_size, subdir=True,
                    writemap=False, map_async=False, lock=True, readahead=False)

    def _load_one(p):
        a = np.load(p)
        a = np.ascontiguousarray(a, dtype=np.float32)
        return p.stem, a

    t0 = time.time()
    done = 0
    nbytes = 0
    feat_dims = set()
    txn = env.begin(write=True)
    try:
        with ThreadPoolExecutor(max_workers=args.read_workers) as ex:
            for mid, a in ex.map(_load_one, npys):
                if a.ndim != 2:
                    raise ValueError(f"{mid}: expected 2D [T,feat], got shape {a.shape}")
                feat_dims.add(int(a.shape[1]))
                txn.put(mid.encode("utf-8"), a.tobytes())
                done += 1
                nbytes += a.nbytes
                if done % args.commit_every == 0:
                    txn.commit()
                    txn = env.begin(write=True)
                    rate = done / max(1e-6, time.time() - t0)
                    print(f"  {done}/{n}  {nbytes / 1e9:.2f}GB  "
                          f"{time.time() - t0:.0f}s  ({rate:.0f} clips/s)", flush=True)
        if len(feat_dims) != 1:
            raise ValueError(f"inconsistent feat_dim across clips: {sorted(feat_dims)}")
        fd = feat_dims.pop()
        if fd != args.feat_dim:
            print(f"[WARN] detected feat_dim={fd} != --feat_dim={args.feat_dim}; "
                  f"storing detected {fd}", flush=True)
        txn.put(b"__feat_dim__", str(fd).encode("utf-8"))
        txn.put(b"__count__", str(done).encode("utf-8"))
        txn.commit()
    except BaseException:
        txn.abort()
        raise
    env.sync()
    env.close()
    print(f"DONE: packed {done} clips, {nbytes / 1e9:.2f}GB, feat_dim={fd}, "
          f"in {time.time() - t0:.0f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
