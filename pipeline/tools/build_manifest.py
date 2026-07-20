"""Build a single-file manifest for a MotionDataset folder.

CephFS makes per-file metadata reads extremely expensive: with 142k clips,
having every DDP rank + dataloader worker independently `os.scandir()` the
folder and `open(json_sidecar)` for each clip can stall training for >1h on
init alone.

This tool pre-walks the folder once and writes a single compact JSON file:

    <folder>.manifest.json

Schema:

    {
      "folder":         "<abs path to data folder>",
      "fps":            30,
      "feat_dim":       930,           # or null if not consistent / unknown
      "n_clips":        142220,
      "created_at":     "2026-05-12T10:00:00",
      "loading_mode":   "memmap",
      "clips": [
        {"id": "<motion_id>", "T": <int>}    # implicit path = folder/<id>.npy
      ]
    }

MotionDataset can then load this file in ~1s and avoid touching the data
folder at __init__ time.
"""

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


NPY_HEADER_BYTES = 128  # validated on this dataset; sanity-checked below.


def _read_T_from_json(json_path):
    try:
        with open(json_path) as fh:
            meta = json.load(fh)
        return int(meta["T"])
    except Exception:
        return None


def _read_T_from_npy_header(npy_path):
    try:
        with open(npy_path, "rb") as fh:
            version = np.lib.format.read_magic(fh)
            shape, _, _ = np.lib.format._read_array_header(fh, version)
        return int(shape[0])
    except Exception:
        return None


def _T_from_size(size_bytes, feat_dim):
    """T = (file_size - npy_header_bytes) / (feat_dim * float32_bytes)."""
    payload = size_bytes - NPY_HEADER_BYTES
    stride = feat_dim * 4
    if payload <= 0 or payload % stride != 0:
        return None
    return payload // stride


def _scan_npy_entries(folder):
    """Single scandir pass: yield (id, st_size) for every *.npy file."""
    with os.scandir(folder) as it:
        for ent in it:
            name = ent.name
            if not name.endswith(".npy"):
                continue
            try:
                st = ent.stat(follow_symlinks=False)
            except OSError:
                continue
            yield name[:-4], int(st.st_size)


def build(folder, out_path, fps, feat_dim, log_every=5000, t_source="auto",
          folder_in_manifest=None):
    folder = os.path.abspath(folder)
    folder_in_manifest = (os.path.abspath(folder_in_manifest)
                          if folder_in_manifest else folder)
    print(f"[build_manifest] folder       : {folder}", flush=True)
    print(f"[build_manifest] folder_in_manifest: {folder_in_manifest}", flush=True)
    print(f"[build_manifest] out_path     : {out_path}", flush=True)
    print(f"[build_manifest] t_source     : {t_source}", flush=True)
    print(f"[build_manifest] feat_dim     : {feat_dim}", flush=True)
    t0 = time.time()

    # ---- size-mode: derive T from .npy file size during the single scandir.
    if t_source == "size":
        if feat_dim is None:
            print("[build_manifest] --feat_dim is required for t_source=size",
                  flush=True)
            return 2
        clips = []
        n_bad_size = 0
        last_log = t0
        for i, (mid, size) in enumerate(_scan_npy_entries(folder), start=1):
            T = _T_from_size(size, feat_dim)
            if T is None or T <= 0:
                n_bad_size += 1
                continue
            clips.append({"id": mid, "T": int(T)})
            now = time.time()
            if now - last_log > 5.0:
                rate = i / max(now - t0, 1e-6)
                print(f"[build_manifest] scan+size {i:7d} clips  "
                      f"({rate:7.0f} clips/s)", flush=True)
                last_log = now
        clips.sort(key=lambda c: c["id"])
        elapsed = time.time() - t0
        print(f"[build_manifest] scan+size done: n_clips={len(clips)} "
              f"bad_size={n_bad_size} in {elapsed:.1f}s "
              f"({len(clips)/max(elapsed,1e-6):.0f} clips/s)", flush=True)
        if not clips:
            print("[build_manifest] no usable .npy files; aborting.", flush=True)
            return 1
    else:
        # ---- legacy 2-pass: scandir for ids, then per-clip JSON/header reads.
        ids = []
        has_json = set()
        with os.scandir(folder) as it:
            for ent in it:
                if not ent.is_file():
                    continue
                name = ent.name
                if name.endswith(".npy"):
                    ids.append(name[:-4])
                elif name.endswith(".json"):
                    has_json.add(name[:-5])
        ids.sort()
        print(f"[build_manifest] scandir done : n_npy={len(ids)} "
              f"n_json={len(has_json)} in {time.time() - t0:.1f}s", flush=True)
        if not ids:
            print("[build_manifest] no .npy files found; aborting.", flush=True)
            return 1

        clips = []
        n_json_T, n_header_T, n_failed = 0, 0, 0
        t1 = time.time()
        for i, mid in enumerate(ids):
            T = None
            if t_source in ("auto", "json") and mid in has_json:
                T = _read_T_from_json(os.path.join(folder, f"{mid}.json"))
                if T is not None:
                    n_json_T += 1
            if T is None and t_source in ("auto", "header"):
                T = _read_T_from_npy_header(os.path.join(folder, f"{mid}.npy"))
                if T is not None:
                    n_header_T += 1
            if T is None:
                n_failed += 1
                continue
            clips.append({"id": mid, "T": int(T)})

            if (i + 1) % log_every == 0:
                elapsed = time.time() - t1
                rate = (i + 1) / max(elapsed, 1e-6)
                eta = (len(ids) - i - 1) / max(rate, 1e-6)
                print(f"[build_manifest] {i+1:6d}/{len(ids)}  "
                      f"({rate:5.0f} clips/s, ETA {eta:5.0f}s)", flush=True)

        print(f"[build_manifest] T resolved   : json={n_json_T} header={n_header_T} "
              f"failed={n_failed}  in {time.time() - t1:.1f}s", flush=True)

    manifest = {
        "folder": folder_in_manifest,
        "fps": fps,
        "feat_dim": feat_dim,
        "n_clips": len(clips),
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "clips": clips,
    }

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w") as fh:
        json.dump(manifest, fh)
    os.replace(tmp_path, out_path)
    print(f"[build_manifest] wrote {out_path}  "
          f"({os.path.getsize(out_path)/1e6:.1f} MB, {len(clips)} clips)")
    print(f"[build_manifest] total elapsed: {time.time() - t0:.1f}s")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True,
                    help="MotionDataset folder containing <id>.npy (+ .json) "
                         "(path the *builder* will read from, e.g. dev box's "
                         "long CephFS bind path)")
    ap.add_argument("--folder_in_manifest", default=None,
                    help="folder path to record in the manifest; defaults to "
                         "--folder. Use this to write the short Taiji-side path "
                         "(/apdcephfs_cq11/share_4502729/...) even though the "
                         "builder reads via /apdcephfs/share_4502729/...")
    ap.add_argument("--out", default=None,
                    help="output manifest path "
                         "(default: <folder>.manifest.json)")
    ap.add_argument("--fps", type=float, default=30.0,
                    help="dataset native fps; stored in manifest header")
    ap.add_argument("--feat_dim", type=int, default=None,
                    help="feature dim; stored in manifest header")
    ap.add_argument("--t_source",
                    choices=["auto", "json", "header", "size"], default="size",
                    help="how to read each clip's T (frame count). "
                         "'size' (default) derives T from the .npy file size "
                         "during a single scandir pass — by far the fastest "
                         "on CephFS. 'json'/'header'/'auto' open each clip.")
    ap.add_argument("--log_every", type=int, default=5000)
    args = ap.parse_args()

    folder = os.path.abspath(args.folder)
    folder_in_manifest = (os.path.abspath(args.folder_in_manifest)
                          if args.folder_in_manifest else folder)
    # Default output: place manifest next to the *recorded* folder if a short
    # form was given (so the manifest lives in the recorded namespace), else
    # next to the scanned folder.
    base = folder_in_manifest.rstrip("/")
    out = args.out or (base + ".manifest.json")
    return build(folder, out, fps=args.fps, feat_dim=args.feat_dim,
                 log_every=args.log_every, t_source=args.t_source,
                 folder_in_manifest=folder_in_manifest)


if __name__ == "__main__":
    sys.exit(main())
