"""PyTorch Dataset over preprocessed motion features.

Replaces motionbricks's `motionlib.data.motion_dataset.MotionDataset`
(which is not in the public release) with a minimal Dataset that the
existing public synthetic training scripts can be redirected to.

Per __getitem__ returns the same dict signature as
`motionbricks.data.synthetic_dataset.SyntheticMotionDataset.__getitem__`:

    {
        "keyid":  int,
        "motion": torch.Tensor[T, feat_dim],
    }

so the existing `motionbricks.data.synthetic_dataset.collate_batch`
collator works unchanged.

DATA LAYOUT
===========
Expects the output produced by `pipeline.data.bvh_to_features`:

    <folder>/
        <motion_id_1>.npy   # [T, feat_dim] float32
        <motion_id_1>.json  # metadata (T, fps, feat_dim, ...)
        <motion_id_2>.npy
        ...

Index resolution order:
  1.  An explicit ``manifest`` path argument (a JSON file with
      ``{"folder": ..., "clips": [{"id": ..., "T": ...}, ...]}``).
  2.  ``<folder>.manifest.json`` if it exists alongside the data folder.
  3.  Fall back to scanning ``<folder>/*.npy`` and reading the JSON sidecars
      / .npy headers for each clip.  This is the slow path; on CephFS with
      ~142k clips it can stall init for >30 minutes per rank, so always
      prefer to pre-build a manifest via
      ``python -m pipeline.tools.build_manifest``.

USAGE (in a training script)
============================
    from pipeline.data.motion_dataset import MotionDataset
    from motionbricks.data.synthetic_dataset import collate_batch

    ds = MotionDataset(
        folder="try_motionbricks/datasets/motionbricks-soma/train",
        max_seconds=30,
        fps=30,
        loading_mode="memmap",
    )
    loader = DataLoader(ds, batch_size=128, shuffle=True,
                        collate_fn=collate_batch, num_workers=8,
                        persistent_workers=True)
"""

from __future__ import annotations

import json
import os
import random
from glob import glob
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


def _list_clip_ids(folder, ext=".npy"):
    """Return [(motion_id, npy_path), ...] sorted by motion_id."""
    files = sorted(glob(os.path.join(folder, f"*{ext}")))
    out = []
    for f in files:
        mid = os.path.splitext(os.path.basename(f))[0]
        out.append((mid, f))
    return out


def _load_T(npy_path, json_path=None):
    """Return T (# frames) for a clip, preferring the JSON sidecar
    (which is cheap to read) and falling back to the .npy header."""
    if json_path is not None and os.path.exists(json_path):
        try:
            with open(json_path) as f:
                meta = json.load(f)
            return int(meta["T"])
        except Exception:
            pass
    # Read just the header from the .npy to avoid loading the array.
    arr = np.load(npy_path, mmap_mode="r")
    return int(arr.shape[0])


def _default_manifest_path(folder):
    return folder.rstrip("/") + ".manifest.json"


_CEPH_LONG_PREFIX = "/apdcephfs/share_4502729/apdcephfs_cq11/share_4502729"
_CEPH_SHORT_PREFIX = "/apdcephfs_cq11/share_4502729"


def _resolve_manifest_folder(folder):
    """Swap between the long and short CephFS prefixes if the listed folder is
    not present at the current host (dev vs Taiji mount alias)."""
    if os.path.isdir(folder):
        return folder
    if folder.startswith(_CEPH_LONG_PREFIX):
        alt = _CEPH_SHORT_PREFIX + folder[len(_CEPH_LONG_PREFIX):]
        if os.path.isdir(alt):
            return alt
    elif folder.startswith(_CEPH_SHORT_PREFIX):
        alt = _CEPH_LONG_PREFIX + folder[len(_CEPH_SHORT_PREFIX):]
        if os.path.isdir(alt):
            return alt
    return folder


def _load_manifest(manifest_path):
    """Return list[(mid, npy_path, T)] from a manifest JSON, or None on miss."""
    if not manifest_path or not os.path.exists(manifest_path):
        return None
    with open(manifest_path) as fh:
        m = json.load(fh)
    folder = m.get("folder")
    clips = m.get("clips", [])
    if not folder or not clips:
        return None
    folder = _resolve_manifest_folder(folder)
    out = []
    for c in clips:
        mid = c["id"]
        T = int(c["T"])
        out.append((mid, os.path.join(folder, f"{mid}.npy"), T))
    return out


def _load_motion(npy_path, loading_mode="memmap"):
    """Load a single .npy as a numpy array.

    loading_mode:
        "memmap"  -> mmap'd, no copy until indexed (per-access disk read)
        "full"    -> fully loaded into RAM on each access (per-access disk read)
        "preload" -> handled at the dataset level: every clip is read into RAM
                     ONCE in __init__ and served from a cache (no per-access I/O)
    """
    if loading_mode in ("memmap", "preload"):
        # 'preload' only reaches here for the one-time cache fill in __init__;
        # serve subsequent accesses from the cache (see MotionDataset.__getitem__).
        return np.load(npy_path, mmap_mode="r")
    elif loading_mode == "full":
        return np.load(npy_path)
    else:
        raise ValueError(f"unknown loading_mode={loading_mode!r}")


class MotionDataset(Dataset):
    """A minimal motion-features Dataset.

    Args:
        folder: directory containing <motion_id>.npy + optional .json
        max_seconds: random crop window (NVIDIA hparams default 30s @ 30fps = 900 frames)
        fps: dataset native fps; used together with max_seconds to derive max_frames
        min_frames: skip any clip shorter than this (default = 1)
        loading_mode: "memmap" or "full"
        randomize_first_heading: NVIDIA hparams sets True; we do NOT implement
            heading randomisation in this minimal version yet (left for the
            training-side wrapper).  This kwarg is accepted for hydra-config
            compatibility and quietly ignored — set it to False if you want to
            be honest about what's happening.
        loading_text:  False (we don't have text labels for SOMA Uniform);
            kwarg accepted for hparams-config compat.
        **kwargs: any other hparams-config kwargs are accepted and ignored
            (text_embeddings, augment_text, use_natural_desc, ...).
    """

    def __init__(
        self,
        folder: str,
        max_seconds: float = 30.0,
        fps: float = 30.0,
        min_frames: int = 1,
        loading_mode: str = "memmap",
        randomize_first_heading: bool = False,
        seed: Optional[int] = None,
        manifest: Optional[str] = None,
        require_manifest: bool = False,
        lmdb_path: Optional[str] = None,
        feat_dim: int = 282,
        norm_mean=None,
        norm_std=None,
        norm_eps: float = 1e-5,
        norm_legacy: bool = False,
        **kwargs,  # swallow extra hparams-config keys
    ):
        super().__init__()
        self.folder = folder
        self.max_seconds = float(max_seconds)
        self.fps = float(fps)
        self.max_frames = int(round(self.max_seconds * self.fps))
        self.min_frames = int(min_frames)
        self.loading_mode = loading_mode
        self.randomize_first_heading = bool(randomize_first_heading)
        self.lmdb_path = lmdb_path
        self._lmdb_env = None  # opened lazily per worker (LMDB is not fork-safe)
        self._lmdb_feat_dim = int(feat_dim)

        # ---- On-the-fly normalization (official contract) ------------------
        # MotionBricks' model consumes the ALREADY-normalized global motion
        # feature (the model forward calls change_first_heading/global_to_local
        # with is_normalized=True and immediately UN-normalizes its input).
        # We keep RAW features on disk, so we normalize here with the SAME
        # global-rep stats the model un-normalizes with — i.e. the EXACT inverse
        # of model.global_motion_rep.unnormalize().  Without this the model
        # double-un-normalizes raw data (x -> x*std+mean), corrupting root/height
        # (e.g. true height 1.00 m -> 1.15 m) across all three stages.
        self._normalize = norm_mean is not None and norm_std is not None
        if self._normalize:
            self._norm_mean = torch.as_tensor(
                np.asarray(norm_mean), dtype=torch.float32
            )
            self._norm_std = torch.as_tensor(
                np.asarray(norm_std), dtype=torch.float32
            )
            self._norm_eps = float(norm_eps)
            self._norm_legacy = bool(norm_legacy)
            if self._norm_mean.shape[0] != self._lmdb_feat_dim:
                print(
                    f"[MotionDataset] WARN: norm stats dim "
                    f"{self._norm_mean.shape[0]} != feat_dim "
                    f"{self._lmdb_feat_dim}; relying on broadcast at __getitem__",
                    flush=True,
                )
        else:
            self._norm_mean = self._norm_std = None
            self._norm_eps = float(norm_eps)
            self._norm_legacy = bool(norm_legacy)

        if seed is not None:
            self._rng = random.Random(seed)
        else:
            self._rng = random.Random()

        # ---- Index resolution (manifest-first, fall back to scan) --------
        clips = None
        manifest_path = manifest or _default_manifest_path(folder)
        if manifest_path and os.path.exists(manifest_path):
            clips = _load_manifest(manifest_path)
            if clips is None:
                raise RuntimeError(
                    f"MotionDataset: manifest exists but failed to parse: "
                    f"{manifest_path}"
                )
            self._manifest_used = manifest_path
        else:
            self._manifest_used = None

        if clips is None:
            if require_manifest:
                raise FileNotFoundError(
                    f"MotionDataset: manifest not found "
                    f"(expected at {manifest_path}). "
                    "Pre-build one with `python -m pipeline.tools.build_manifest`."
                )
            # Slow path: scan folder + per-clip T resolution.
            scanned = _list_clip_ids(folder)
            if not scanned:
                raise FileNotFoundError(
                    f"MotionDataset: no .npy files found in {folder}"
                )
            slow = []
            for mid, path in scanned:
                json_path = path[:-4] + ".json"
                T = _load_T(path, json_path)
                if T < self.min_frames:
                    continue
                slow.append((mid, path, T))
            clips = slow

        # Filter by min_frames (manifest path may already include short clips)
        self._clips = [c for c in clips if c[2] >= self.min_frames]
        if not self._clips:
            raise RuntimeError(
                f"MotionDataset: 0 clips after min_frames>={self.min_frames} filter"
            )
        # Build a pre-baked motion_id -> integer keyid map
        self._mid_to_idx = {m: i for i, (m, _, _) in enumerate(self._clips)}

        # Optional one-time RAM cache.  For small corpora (Avatar08 train is
        # ~2 GB) this turns every epoch into a pure in-RAM slice and removes
        # the per-step CephFS reads (each clip would otherwise be re-read from
        # the network FS ~once per epoch, thousands of times over a run).
        self._cache = None
        if self.loading_mode == "lmdb":
            self._init_lmdb()
        elif self.loading_mode == "preload":
            self._preload_all()

    def _init_lmdb(self):
        """Validate the LMDB and read its feat_dim once, then close.

        The env is reopened lazily per worker process in __getitem__ because an
        LMDB env handle is NOT safe to share across fork()."""
        if not self.lmdb_path:
            raise ValueError("loading_mode='lmdb' requires lmdb_path")
        if not os.path.exists(self.lmdb_path):
            raise FileNotFoundError(f"lmdb_path not found: {self.lmdb_path}")
        import lmdb
        env = lmdb.open(self.lmdb_path, readonly=True, lock=False,
                        readahead=False, meminit=False, subdir=True,
                        max_readers=4096)
        with env.begin(write=False) as txn:
            fd = txn.get(b"__feat_dim__")
            if fd is not None:
                self._lmdb_feat_dim = int(fd.decode())
            if self._clips:
                k0 = self._clips[0][0].encode("utf-8")
                if txn.get(k0) is None:
                    raise KeyError(
                        f"LMDB {self.lmdb_path} missing key for first clip "
                        f"{self._clips[0][0]!r}")
        env.close()
        print(f"[MotionDataset lmdb] {self.lmdb_path} ok "
              f"(feat_dim={self._lmdb_feat_dim}, {len(self._clips)} clips)",
              flush=True)

    def _get_lmdb_env(self):
        if self._lmdb_env is None:
            import lmdb
            self._lmdb_env = lmdb.open(
                self.lmdb_path, readonly=True, lock=False, readahead=False,
                meminit=False, subdir=True, max_readers=4096)
        return self._lmdb_env

    def _preload_all(self):
        """Load every clip fully into RAM once (threaded; I/O-bound)."""
        import time
        from concurrent.futures import ThreadPoolExecutor

        n = len(self._clips)
        self._cache = [None] * n
        workers = int(os.environ.get("PRELOAD_WORKERS", "16"))
        t0 = time.time()

        def _load_one(i):
            _, path, _ = self._clips[i]
            return i, np.ascontiguousarray(np.load(path), dtype=np.float32)

        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, arr in ex.map(_load_one, range(n)):
                self._cache[i] = arr
                done += 1
                if done % 2000 == 0 or done == n:
                    gb = sum(a.nbytes for a in self._cache if a is not None) / (1024 ** 3)
                    print(f"[MotionDataset preload] {done}/{n} clips  "
                          f"{gb:.2f}GB  {time.time() - t0:.1f}s",
                          flush=True)
        total = sum(a.nbytes for a in self._cache) / (1024 ** 3)
        print(f"[MotionDataset preload] DONE {n} clips -> {total:.2f}GB RAM "
              f"in {time.time() - t0:.1f}s ({workers} threads)", flush=True)

    # ------------------------------------------------------------------
    # Dataset API
    # ------------------------------------------------------------------
    def __len__(self):
        return len(self._clips)

    def __getitem__(self, idx):
        mid, path, T = self._clips[idx]

        if self.loading_mode == "lmdb":
            env = self._get_lmdb_env()
            with env.begin(write=False) as txn:
                buf = txn.get(mid.encode("utf-8"))
            if buf is None:
                raise KeyError(f"LMDB missing clip {mid!r}")
            arr = np.frombuffer(buf, dtype=np.float32).reshape(-1, self._lmdb_feat_dim)
            T = arr.shape[0]
        elif self._cache is not None:
            arr = self._cache[idx]
            T = arr.shape[0]
        else:
            arr = _load_motion(path, self.loading_mode)
        # Random crop
        if self.max_frames > 0 and T > self.max_frames:
            start = self._rng.randint(0, T - self.max_frames)
            arr = arr[start : start + self.max_frames]

        # Always materialise a private, writable, contiguous float32 copy:
        # - cached arrays must not be mutated downstream (shared across workers)
        # - removes the "non-writable tensor" warning from mmap slices
        motion = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True))

        # Return the ALREADY-normalized global motion feature (official contract).
        if self._normalize:
            if self._norm_legacy:
                motion = (motion - self._norm_mean) / torch.clip(
                    self._norm_std, min=1e-3
                )
            else:
                motion = (motion - self._norm_mean) / torch.sqrt(
                    self._norm_std ** 2 + self._norm_eps
                )

        return {
            "keyid": idx,
            "motion": motion,
        }

    # ------------------------------------------------------------------
    # Convenience getters used in some training infra
    # ------------------------------------------------------------------
    def __repr__(self):
        src = f"manifest={self._manifest_used!r}" if self._manifest_used else "scan"
        return (
            f"MotionDataset(folder={self.folder!r}, n_clips={len(self)}, "
            f"max_frames={self.max_frames}, fps={self.fps}, src={src})"
        )


# Re-export motionbricks's collate_batch so users only import from one place
def collate_batch(batch):
    """Mirror of `motionbricks.data.synthetic_dataset.collate_batch` so this
    module is hydra-instantiable as both `data._target_` AND
    `dataloader.collate_fn._target_`."""
    from motionbricks.data.synthetic_dataset import collate_batch as _cb
    return _cb(batch)
