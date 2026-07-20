"""Avatar08 (业务通模 Biped) NPZ -> motionbricks dual-rep features.

The filtered BONES-SEED clips + business clips were re-retargeted onto the
Avatar08 Biped rig and exported as `.npz` by the upstream
`avatar08_fbx_to_npz.py`.  Each `.npz` contains (61-joint hierarchy):

    local_rot_mats   [T, 61, 3, 3]   per-frame LOCAL joint rotation matrices
    root_pos_m       [T, 3]          root (Bip001) world translation, METERS
    rest_world_positions [61, 3]     rest-pose joint world coords (for joints.p)
    parent_indices   [61]            parent index per joint (-1 root)
    joint_names      [61]            joint names ("Bip001 ...")
    fps              scalar          already 30
    features_mb930   [T, 738]        precomputed GlobalRootGlobalJoints global
                                     subset (61 joints) — used here only to
                                     VALIDATE our recomputation.
    features_mb930_layout            JSON string with block ranges + n_joints

Per-clip pipeline (mirrors bvh_to_features.py, minus kimodo / stride):

    npz (61 joints, 30 fps, meters)
      |
      |-- load local_rot_mats [T,61,3,3] + root_pos_m [T,3]
      |
      |-- slice to body-only 23 joints (drop 38 finger joints) via
      |     Avatar08Body23.source_joint_indices
      |
      |-- motionbricks compute_motion_features(GlobalRootGlobalJoints,
      |     Avatar08Body23 skeleton, t_pose_from="capture")
      |
      v
    [T, 282] motion features  ->  .npy memmap + .json metadata

Per-clip output under --output_dir:
    <motion_id>.npy        # [T, 282] float32
    <motion_id>.json       # {T, feat_dim, fps, source_npz, ...}

WHY recompute (default) instead of reusing features_mb930
=========================================================
Training time `motion_rep.global_to_local` uses the skeleton's `joints.p`
(neutral_joints) to convert between global / local dual representations.  If we
recompute features with the SAME `joints.p` (built from the npz rest pose) via
the official `compute_motion_features`, the on-disk features and the training
motion_rep are self-consistent by construction.  We also slice the precomputed
`features_mb930` to the same 23 joints (`--feature_source mb930_slice` /
`--compare_mb930`) as a cross-check; the two should agree up to float precision.

USAGE
=====
Smoke + validation on the ready 196 business clips (compare vs mb930):

    python -m pipeline.data.npz_to_features \\
        --npz_roots /apdcephfs_cq11/.../BONES-SEED/filtered/business196/196 \\
        --output_dir try_motionbricks/datasets/motionbricks-avatar08-body/all \\
        --skeleton_dir try_motionbricks/out/motionbricks_vqvae_avatar08_body/version_1/skeleton \\
        --max_clips 3 --compare_mb930

Full batch (Taiji; ~9418 clips, shardable):

    python -m pipeline.data.npz_to_features \\
        --npz_roots /apdcephfs_cq11/.../BONES-SEED/filtered/business196/196 \\
                    /apdcephfs_cq11/.../BONES-SEED/filtered/Bonesseed9222 \\
        --output_dir try_motionbricks/datasets/motionbricks-avatar08-body/all \\
        --skeleton_dir try_motionbricks/out/motionbricks_vqvae_avatar08_body/version_1/skeleton \\
        --num_shards 8 --shard 0

DEPENDENCIES (Taiji image)
==========================
    motionbricks  (motion_rep + compute_motion_features) - via PYTHONPATH / pip -e
    torch, numpy, einops, hydra-core, omegaconf
    (NO kimodo needed — input is npz, not BVH.)
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path


# ---------------------------------------------------------------------------
# Path bootstrap (mirrors bvh_to_features.py): make pipeline + motionbricks
# importable across the dev box and Taiji container mount prefixes.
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


MOTIONBRICKS_PKG_ROOT = _find_repo_root(
    "uviwang/try_motionbricks/GR00T-WholeBodyControl/motionbricks"
)
TRY_MB_ROOT = _find_repo_root("uviwang/try_motionbricks")

for p in (MOTIONBRICKS_PKG_ROOT, TRY_MB_ROOT):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)


# Reuse the skeleton-agnostic feature-computation helpers from bvh_to_features
# so the SOMA and avatar08 pipelines share a single code path.
from pipeline.data.bvh_to_features import (  # noqa: E402
    DEFAULT_TPOSE_FROM,
    compute_features_from_bvh_data,
    make_motion_rep,
)

# avatar08 skeletons supported here.  Default is body-only 23 joints (faithful
# MotionBricks port: no fingers).  avatar08full61 keeps all 61 joints and is
# mainly useful for exact comparison against features_mb930.
SKELETON_CHOICES = ("avatar08body23", "avatar08full61")
DEFAULT_SKELETON = "avatar08body23"


# ---------------------------------------------------------------------------
# Slice the precomputed features_mb930 (61-joint global subset) down to the
# body-only joints — used for validation / as an alternative feature source.
# ---------------------------------------------------------------------------
def slice_mb930_to_body(mb930, layout, source_joint_indices):
    """Slice [T, D61] features_mb930 to [T, D_body] using the block layout.

    `layout` is the parsed features_mb930_layout dict with keys:
      global_root_pos, global_root_heading, ric_data, global_rot_data,
      local_vel, foot_contacts (each a [start, end] pair) and n_joints.

    ric_data is indexed over NON-root joints (old idx 1..J-1); the per-joint
    blocks global_rot_data / local_vel are indexed over ALL joints (old idx
    0..J-1).  `source_joint_indices` are the kept joints in the ORIGINAL
    61-joint order (root = 0 must be included).  The produced layout matches
    `compute_motion_features(GlobalRootGlobalJoints)` for the body skeleton.
    """
    import numpy as np

    T = mb930.shape[0]
    J = int(layout["n_joints"])
    src = list(source_joint_indices)
    assert src[0] == 0, "root (joint 0) must be kept"

    def _blk(key):
        a, b = layout[key]
        return mb930[:, a:b]

    rp = _blk("global_root_pos")        # [T, 3]
    hd = _blk("global_root_heading")    # [T, 2]
    ric = _blk("ric_data").reshape(T, J - 1, 3)   # non-root joints 1..J-1
    grot = _blk("global_rot_data").reshape(T, J, 6)
    lvel = _blk("local_vel").reshape(T, J, 3)
    foot = _blk("foot_contacts")        # [T, 4]

    body_nonroot_old = [i for i in src if i != 0]
    ric_idx = [i - 1 for i in body_nonroot_old]   # ric block index = old_idx - 1

    ric_b = ric[:, ric_idx, :].reshape(T, -1)
    grot_b = grot[:, src, :].reshape(T, -1)
    lvel_b = lvel[:, src, :].reshape(T, -1)

    return np.concatenate([rp, hd, ric_b, grot_b, lvel_b, foot], axis=-1).astype(
        np.float32
    )


def _body_feature_blocks(feat, n_joints=23):
    """Split [T, D] body GlobalRootGlobalJoints vector into named blocks."""
    import numpy as np

    J = n_joints
    off = 0
    blocks = {}
    order = [
        ("global_root_pos", 3),
        ("global_root_heading", 2),
        ("ric_data", (J - 1) * 3),
        ("global_rot_data", J * 6),
        ("local_vel", J * 3),
        ("foot_contacts", 4),
    ]
    for name, width in order:
        blocks[name] = feat[:, off : off + width]
        off += width
    assert off == feat.shape[1]
    return blocks


def print_mb930_block_diff(feat_recompute, feat_mb930, motion_id="", n_joints=23):
    """Print per-block max/mean |Δ| and location of global worst."""
    import numpy as np

    n = min(feat_recompute.shape[0], feat_mb930.shape[0])
    rec, mb = feat_recompute[:n], feat_mb930[:n]
    diff = np.abs(rec - mb)
    gmax = float(diff.max())
    t_max, d_max = np.unravel_index(diff.argmax(), diff.shape)

    print()
    if motion_id:
        print(f"[mb930 blocks] {motion_id}  T={n}  feat_dim={rec.shape[1]}")
    print(f"{'block':<22} {'max|Δ|':>10} {'mean|Δ|':>10} {'% worst':>8}")
    print("-" * 54)
    blocks_rec = _body_feature_blocks(rec, n_joints)
    blocks_mb = _body_feature_blocks(mb, n_joints)
    for name in blocks_rec:
        d = np.abs(blocks_rec[name] - blocks_mb[name])
        print(
            f"{name:<22} {d.max():>10.4f} {d.mean():>10.4f} "
            f"{100.0 * d.max() / max(gmax, 1e-12):>7.1f}%"
        )
    print("-" * 54)
    print(f"{'ALL':<22} {gmax:>10.4f} {diff.mean():>10.4f}")
    print(f"global max @ frame={t_max} dim={d_max}")
    off = 0
    for name, blk in blocks_rec.items():
        w = blk.shape[1]
        if off <= d_max < off + w:
            print(f"  -> block={name}  local_dim={d_max - off}  (width={w})")
            break
        off += w


# ---------------------------------------------------------------------------
# Per-clip driver
# ---------------------------------------------------------------------------
def _load_npz_motion(npz_path):
    """Load (local_rot_mats [T,61,3,3] torch.float32, root_pos_m [T,3] torch, fps)."""
    import numpy as np
    import torch

    with np.load(npz_path, allow_pickle=False) as data:
        local_rot_mats = np.asarray(data["local_rot_mats"], dtype=np.float32)
        # Prefer root_pos_m (meters); fall back to root_positions if absent.
        if "root_pos_m" in data:
            root_trans = np.asarray(data["root_pos_m"], dtype=np.float32)
        else:
            root_trans = np.asarray(data["root_positions"], dtype=np.float32)
        fps = float(data["fps"]) if "fps" in data else 30.0
    if local_rot_mats.ndim != 4 or local_rot_mats.shape[1:] != (61, 3, 3):
        raise ValueError(
            f"unexpected local_rot_mats shape {local_rot_mats.shape}, expected [T,61,3,3]"
        )
    return (
        torch.from_numpy(local_rot_mats),
        torch.from_numpy(root_trans),
        fps,
    )


def _load_mb930(npz_path):
    """Return (mb930 [T,D] np.float32, layout dict) or (None, None) if absent."""
    import numpy as np

    with np.load(npz_path, allow_pickle=False) as data:
        if "features_mb930" not in data or "features_mb930_layout" not in data:
            return None, None
        mb930 = np.asarray(data["features_mb930"], dtype=np.float32)
        layout_raw = data["features_mb930_layout"]
        # stored as a 0-d numpy string scalar; .item() -> python str
        layout_str = layout_raw.item() if hasattr(layout_raw, "item") else str(layout_raw)
        layout = json.loads(layout_str)
    return mb930, layout


def _sanitize_motion_id(text):
    return (
        str(text)
        .replace("\\", "__")
        .replace("/", "__")
        .replace(" ", "_")
    )


def make_motion_id(npz_path, id_prefix="", id_mode="stem", id_root=None):
    npz_path = Path(npz_path)
    if id_mode == "stem":
        raw = npz_path.stem
    elif id_mode == "relpath":
        if id_root is None:
            raise ValueError("--id_mode relpath requires --id_root")
        rel = npz_path.resolve().relative_to(Path(id_root).resolve()).with_suffix("")
        raw = "__".join(rel.parts)
    else:
        raise ValueError(f"unknown id_mode {id_mode!r}")
    return id_prefix + _sanitize_motion_id(raw)


def process_one(npz_path, out_dir, motion_rep, source_joint_indices,
                t_pose_from=DEFAULT_TPOSE_FROM, feature_source="recompute",
                compare_mb930=False, skip_existing=True, id_prefix="",
                min_frames=1, skeleton_name="avatar08body23",
                id_mode="stem", id_root=None):
    """Process one npz -> .npy + .json under out_dir."""
    import numpy as np

    npz_path = Path(npz_path)
    motion_id = make_motion_id(npz_path, id_prefix=id_prefix,
                               id_mode=id_mode, id_root=id_root)

    out_npy = out_json = None
    if out_dir is not None:
        out_npy = out_dir / f"{motion_id}.npy"
        out_json = out_dir / f"{motion_id}.json"
        if skip_existing and out_npy.exists() and out_json.exists():
            return ("skip", motion_id, None, "exists")

    try:
        local_rots, root_trans, src_fps = _load_npz_motion(npz_path)
        T = local_rots.shape[0]
        if T < min_frames:
            return ("skip", motion_id, T, f"too short (T={T} < {min_frames})")

        cmp_info = None
        if feature_source == "recompute" or compare_mb930:
            features = compute_features_from_bvh_data(
                local_rots, root_trans, motion_rep, t_pose_from=t_pose_from,
                source_joint_indices=source_joint_indices,
            )
            feat_recompute = features.detach().cpu().numpy().astype(np.float32)

        feat_mb930 = None
        if feature_source == "mb930_slice" or compare_mb930:
            mb930, layout = _load_mb930(npz_path)
            if mb930 is None:
                if feature_source == "mb930_slice":
                    return ("err", motion_id, None,
                            "features_mb930 missing; cannot use mb930_slice source")
            else:
                feat_mb930 = slice_mb930_to_body(mb930, layout, source_joint_indices)

        if compare_mb930 and feat_mb930 is not None:
            n = min(feat_recompute.shape[0], feat_mb930.shape[0])
            diff = np.abs(feat_recompute[:n] - feat_mb930[:n])
            n_j = len(source_joint_indices) if source_joint_indices else 61
            blk = _body_feature_blocks(feat_recompute[:n], n_j)
            blk_mb = _body_feature_blocks(feat_mb930[:n], n_j)
            block_stats = {}
            for name in blk:
                d = np.abs(blk[name] - blk_mb[name])
                block_stats[name] = {
                    "max_abs_diff": float(d.max()),
                    "mean_abs_diff": float(d.mean()),
                }
            cmp_info = {
                "max_abs_diff": float(diff.max()),
                "mean_abs_diff": float(diff.mean()),
                "recompute_shape": list(feat_recompute.shape),
                "mb930_slice_shape": list(feat_mb930.shape),
                "block_stats": block_stats,
            }

        if feature_source == "mb930_slice":
            feat_arr = feat_mb930
        else:
            feat_arr = feat_recompute

        if out_dir is None:
            return ("ok-dry", motion_id, T, {"feat_dim": int(feat_arr.shape[-1]),
                                             "compare": cmp_info})

        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_npy, feat_arr)
        meta = {
            "T":             int(feat_arr.shape[0]),
            "feat_dim":      int(feat_arr.shape[-1]),
            "fps":           float(src_fps),
            "source_npz":    str(npz_path),
            "motion_id":     motion_id,
            "feature_source": feature_source,
            "skeleton":      (motion_rep.skeleton.name
                              if motion_rep is not None else skeleton_name),
        }
        if cmp_info is not None:
            meta["mb930_compare"] = cmp_info
        with open(out_json, "w") as f:
            json.dump(meta, f, indent=2)

        return ("ok", motion_id, T, {**meta, "compare": cmp_info})

    except Exception as e:
        return ("err", motion_id, None, f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Batch: walk one or more npz roots recursively
# ---------------------------------------------------------------------------
def collect_npz_files(npz_roots, max_clips=None, file_list=None):
    files = []
    if file_list:
        with open(file_list, encoding="utf-8") as f:
            files = [Path(line.strip()) for line in f if line.strip()]
        if max_clips:
            files = files[:max_clips]
        return files
    for root in npz_roots:
        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(f"npz root not found: {root}")
        if root.is_file() and root.suffix == ".npz":
            files.append(root)
            continue
        for fn in sorted(root.rglob("*.npz")):
            files.append(fn)
            if max_clips and len(files) >= max_clips:
                return files
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz_roots", nargs="+", default=None,
                    help="one or more dirs (searched recursively) or .npz files")
    ap.add_argument("--file_list", default=None,
                    help="optional text file with one npz path per line; avoids "
                         "re-scanning large recursive roots in every shard")
    ap.add_argument("--output_dir", default=None,
                    help="where to write <motion_id>.npy + .json (one per clip); "
                         "omit for a dry run (compute only, no write)")
    ap.add_argument("--skeleton_dir", default=None,
                    help="avatar08 skeleton artifacts dir (joints.p / parents.p); "
                         "required unless feature_source=mb930_slice without recompute")
    ap.add_argument("--skeleton", default=DEFAULT_SKELETON, choices=SKELETON_CHOICES,
                    help="'avatar08body23' (body-only, no fingers — default, "
                         "faithful port) or 'avatar08full61' (all 61 joints, for "
                         "exact mb930 comparison). skeleton_dir artifacts must match.")
    ap.add_argument("--feature_source", default="recompute",
                    choices=["recompute", "mb930_slice"],
                    help="'recompute' (default): run motionbricks "
                         "compute_motion_features (self-consistent with joints.p). "
                         "'mb930_slice': slice the precomputed features_mb930.")
    ap.add_argument("--compare_mb930", action="store_true",
                    help="also slice features_mb930 and report max/mean abs diff "
                         "vs the recomputed features (validation; needs mb930 in npz)")
    ap.add_argument("--compare_mb930_blocks", action="store_true",
                    help="with --compare_mb930, print per-block breakdown for the "
                         "worst clip (or every clip if --max_clips <= 3)")
    ap.add_argument("--t_pose_from", default=DEFAULT_TPOSE_FROM,
                    help="t_pose convention of input local_rots ('capture' = the "
                         "rest pose stored in joints.p; matches the npz export)")
    ap.add_argument("--id_prefix", default="",
                    help="prepend to each motion_id (namespace corpora to avoid "
                         "filename collisions, e.g. 'biz196__')")
    ap.add_argument("--id_mode", default="stem", choices=["stem", "relpath"],
                    help="'stem' writes <id_prefix><npz_stem>.npy. 'relpath' "
                         "writes <id_prefix><relative/path/from/id_root> with "
                         "path separators replaced by '__' (for recursive "
                         "multi-folder corpora with possible stem collisions).")
    ap.add_argument("--id_root", default=None,
                    help="base directory for --id_mode relpath. Defaults to the "
                         "single --npz_roots entry when exactly one root is given.")
    ap.add_argument("--min_frames", type=int, default=1,
                    help="skip clips shorter than this many frames")
    ap.add_argument("--max_clips", type=int, default=None,
                    help="for smoke tests: only process the first N npz files")
    ap.add_argument("--no_skip_existing", action="store_true",
                    help="re-write .npy/.json even if they exist")
    ap.add_argument("--shard", type=int, default=0,
                    help="this worker's shard index in [0, num_shards)")
    ap.add_argument("--num_shards", type=int, default=1,
                    help="total parallel workers (files split round-robin)")
    ap.add_argument("--max_errors", type=int, default=0,
                    help="allow up to this many per-shard conversion errors "
                         "before exiting nonzero (e.g. corrupt npz)")
    args = ap.parse_args()

    if args.num_shards < 1:
        sys.exit("--num_shards must be >= 1")
    if not (0 <= args.shard < args.num_shards):
        sys.exit(f"--shard must be in [0, {args.num_shards})")
    if args.feature_source == "recompute" and args.skeleton_dir is None and args.output_dir is not None:
        sys.exit("recompute feature_source requires --skeleton_dir")

    if args.file_list is None and not args.npz_roots:
        sys.exit("provide --npz_roots or --file_list")
    files = collect_npz_files(args.npz_roots or [], max_clips=args.max_clips,
                              file_list=args.file_list)
    n_total = len(files)
    src_desc = args.file_list if args.file_list else args.npz_roots
    print(f"Found {n_total} npz files under {src_desc}")
    if not files:
        sys.exit(1)

    if args.num_shards > 1:
        files = files[args.shard::args.num_shards]
        print(f"shard {args.shard}/{args.num_shards}: processing {len(files)}/{n_total} clips")
    id_root = args.id_root
    if args.id_mode == "relpath":
        if id_root is None:
            if not args.npz_roots or len(args.npz_roots) != 1:
                sys.exit("--id_mode relpath needs --id_root when multiple --npz_roots are given")
            id_root = args.npz_roots[0]
        print(f"id_mode=relpath; id_root={id_root}; id_prefix={args.id_prefix!r}")

    # Build motion_rep (needs skeleton_dir).  Required for recompute + compare.
    motion_rep = None
    source_joint_indices = None
    need_rep = (args.feature_source == "recompute") or args.compare_mb930
    if need_rep:
        if args.skeleton_dir is None:
            sys.exit("--skeleton_dir required for recompute / --compare_mb930")
        try:
            motion_rep, source_joint_indices = make_motion_rep(
                args.skeleton_dir, fps=30.0, t_pose=args.t_pose_from,
                skeleton=args.skeleton,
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
    else:
        # mb930_slice without compare: still need the body source indices.
        from pipeline.skeletons.avatar08 import (
            AVATAR08BODY23_SOURCE_INDICES,
        )
        source_joint_indices = (
            list(AVATAR08BODY23_SOURCE_INDICES)
            if args.skeleton == "avatar08body23"
            else list(range(61))
        )

    out_dir = Path(args.output_dir).resolve() if args.output_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n_ok = n_skip = n_err = 0
    worst_diff = 0.0
    worst_clip = None
    for i, npz in enumerate(files, 1):
        status, motion_id, T, info = process_one(
            npz, out_dir, motion_rep, source_joint_indices,
            t_pose_from=args.t_pose_from, feature_source=args.feature_source,
            compare_mb930=args.compare_mb930,
            skip_existing=not args.no_skip_existing,
            id_prefix=args.id_prefix, min_frames=args.min_frames,
            skeleton_name=args.skeleton,
            id_mode=args.id_mode, id_root=id_root,
        )
        if status in ("ok", "ok-dry"):
            n_ok += 1
            cmp = (info or {}).get("compare")
            if cmp is not None:
                if cmp["max_abs_diff"] >= worst_diff:
                    worst_diff = cmp["max_abs_diff"]
                    worst_clip = motion_id
                print(f"[{i}/{len(files)}] {motion_id}: T={T} "
                      f"feat_dim={info.get('feat_dim')}  "
                      f"mb930 max|Δ|={cmp['max_abs_diff']:.3e} "
                      f"mean|Δ|={cmp['mean_abs_diff']:.3e}")
                if args.compare_mb930_blocks and args.max_clips and args.max_clips <= 3:
                    # Re-run block print from stored stats if dry-run lacked arrays;
                    # for ok-dry we recompute below after loop for worst only.
                    bs = cmp.get("block_stats")
                    if bs:
                        print(f"  blocks: " + ", ".join(
                            f"{k}={v['max_abs_diff']:.3f}" for k, v in bs.items()
                        ))
            elif i % 200 == 0 or i == len(files) or status == "ok-dry":
                fd = info.get("feat_dim") if info else None
                print(f"[{i}/{len(files)}] {motion_id}: T={T} feat_dim={fd}"
                      f"  ({(time.time()-t0)/i:.2f}s/clip avg)")
        elif status == "skip":
            n_skip += 1
        else:
            print(f"[{i}/{len(files)}] {motion_id}: ERROR {info}")
            n_err += 1

    elapsed = time.time() - t0
    print()
    print("=" * 76)
    print(f"DONE in {elapsed:.1f}s | ok={n_ok}, skip={n_skip}, err={n_err}, "
          f"total={len(files)}")
    if args.compare_mb930:
        thresh = float(os.environ.get("COMPARE_THRESH", "0.01"))
        ok = worst_diff <= thresh
        print(f"worst mb930-vs-recompute max|Δ| across clips: {worst_diff:.3e} "
              f"(threshold={thresh:g} => "
              f"{'MATCH recompute OK' if ok else 'MISMATCH use mb930_slice or fix convention'})")
        if args.compare_mb930_blocks and worst_clip and need_rep:
            w_npz = None
            for p in files:
                if (args.id_prefix + p.stem) == worst_clip:
                    w_npz = p
                    break
            if w_npz is None:
                print(f"[WARN] cannot find npz for worst_clip={worst_clip!r}")
            else:
                import numpy as np
                local_rots, root_trans, _ = _load_npz_motion(w_npz)
                feat_rec = compute_features_from_bvh_data(
                    local_rots, root_trans, motion_rep,
                    t_pose_from=args.t_pose_from,
                    source_joint_indices=source_joint_indices,
                ).detach().cpu().numpy().astype(np.float32)
                mb930, layout = _load_mb930(w_npz)
                feat_mb = slice_mb930_to_body(mb930, layout, source_joint_indices)
                nj = len(source_joint_indices) if source_joint_indices else 61
                print_mb930_block_diff(feat_rec, feat_mb, worst_clip, nj)
    print("=" * 76)
    if n_err > args.max_errors:
        sys.exit(3)
    if n_err > 0:
        print(f"[WARN] {n_err} error(s) within --max_errors={args.max_errors}")


if __name__ == "__main__":
    main()
