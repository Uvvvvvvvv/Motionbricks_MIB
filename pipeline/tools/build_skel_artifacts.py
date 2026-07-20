"""Build SOMASkel77 skeleton artifacts (joints.p, parents.p, skeleton.yaml).

Writes the artifacts that `motionbricks.motionlib.core.skeletons.base.SkeletonBase`
expects in the skeleton folder:

  joints.p        torch.Tensor [77, 3]  float64    rest-pose joint world coords (m)
  parents.p       torch.Tensor [77]     int64      parent index (root = -1)
  skeleton.yaml   hydra-instantiable config

Plus extra artifacts copied from kimodo (useful for visualization /
T-pose retargeting but not strictly required by SkeletonBase):

  bvh_joints.p                            BVH-frame joint positions (X-along-bone)
  standard_t_pose_global_offsets_rots.p   per-joint T-pose rotmat [77, 3, 3]

SOURCE OF TRUTH
===============
We re-use kimodo's pre-validated SOMA somaskel77 artifacts (from
`try_kimodo/.../assets/skeletons/somaskel77/`) rather than computing
T-pose joint positions ourselves from BONES-SEED motion BVH files.

Why: BONES-SEED `soma_uniform/bvh/*.bvh` files store bone OFFSETs in a
"X-along-bone" convention (every joint OFFSET points along its parent's
local +X axis), so a naive FK that ignores frame-0 rotations produces
garbage rest poses with all limbs collapsed onto the +X axis.  kimodo
already published the correct Y-up T-pose joint positions for the
identical 77-joint hierarchy; we just verify joint name/order parity
and copy.

USAGE
=====
Default: write artifacts to all 3 component dirs under try_motionbricks/out/:

  python -m pipeline.tools.build_skel_artifacts

Custom output dir:

  python -m pipeline.tools.build_skel_artifacts \\
      --out_dir try_motionbricks/out/motionbricks_pose_soma/version_1/skeleton

Custom kimodo source root:

  python -m pipeline.tools.build_skel_artifacts \\
      --kimodo_root /path/to/kimodo/kimodo
"""

import argparse
import ast
import os
import shutil
import sys
from pathlib import Path

import torch


DEFAULT_KIMODO_ROOT = (
    "/apdcephfs/share_4502729/apdcephfs_cq11/share_4502729"
    "/uviwang/try_kimodo/kimodo/kimodo"
)
DEFAULT_KIMODO_ROOT_ALT = (
    "/apdcephfs_cq11/share_4502729/uviwang/try_kimodo/kimodo/kimodo"
)


def find_kimodo_skel(kimodo_root):
    """Locate kimodo's somaskel77 asset dir."""
    candidates = []
    if kimodo_root:
        candidates.append(Path(kimodo_root) / "assets" / "skeletons" / "somaskel77")
    candidates.extend([
        Path(DEFAULT_KIMODO_ROOT) / "assets" / "skeletons" / "somaskel77",
        Path(DEFAULT_KIMODO_ROOT_ALT) / "assets" / "skeletons" / "somaskel77",
    ])
    for c in candidates:
        if c.exists() and (c / "joints.p").exists():
            return c
    raise FileNotFoundError(
        "Could not find kimodo's somaskel77 asset folder. "
        "Pass --kimodo_root explicitly. Searched: "
        + ", ".join(str(c) for c in candidates)
    )


def load_soma_skel77_table():
    """AST-load SOMASkel77.bone_order_names_with_parents without importing
    motionbricks (which the dev box may not have)."""
    soma_py = Path(__file__).resolve().parent.parent / "skeletons" / "soma.py"
    src = soma_py.read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "SOMASkel77":
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for t in stmt.targets:
                        if (isinstance(t, ast.Name)
                                and t.id == "bone_order_names_with_parents"):
                            return ast.literal_eval(stmt.value)
    raise RuntimeError(
        "could not locate SOMASkel77.bone_order_names_with_parents in soma.py"
    )


def parse_kimodo_tpose_bvh_joint_order(bvh_path):
    """Parse the kimodo somaskel77_standard_tpose.bvh file to recover the
    joint name list (in HIERARCHY order).  We use this to verify that
    kimodo's joints.p row order matches our SOMASkel77 exactly (modulo
    dropping the dummy Root at idx 0)."""
    import re
    with open(bvh_path) as f:
        txt = f.read()
    lines = txt.split("\n")
    joints, stack = [], []
    for line in lines:
        line = line.strip()
        if line == "MOTION":
            break
        m = re.match(r"^(ROOT|JOINT)\s+(\S+)", line)
        if m:
            joints.append(m.group(2))
            stack.append(len(joints) - 1)
            continue
        if line == "}":
            if stack:
                stack.pop()
    return joints


# ---------------------------------------------------------------------------
# Skeleton selection (full SOMA-77 vs body-only SOMA-25 / no fingers, no face).
# Keep the drop sets IN SYNC with pipeline/skeletons/soma.py.
# ---------------------------------------------------------------------------
SKELETON_CHOICES = ("somaskel77", "somabody25")

# Substrings identifying the finger chains (wrist "LeftHand"/"RightHand" kept).
_BODY_DROP_NAME_SUBSTRINGS = (
    "HandThumb", "HandIndex", "HandMiddle", "HandRing", "HandPinky",
)
# Exact joint names additionally dropped: the face-detail leaves under Head.
_BODY_DROP_EXACT_NAMES = ("HeadEnd", "Jaw", "LeftEye", "RightEye")

_SKELETON_TARGET = {
    "somaskel77": "pipeline.skeletons.soma.SOMASkel77",
    "somabody25": "pipeline.skeletons.soma.SOMABody25",
}


def _should_drop_joint(name):
    if name in _BODY_DROP_EXACT_NAMES:
        return True
    return any(s in name for s in _BODY_DROP_NAME_SUBSTRINGS)


def filter_body_table(table):
    """Drop finger joints from a (name, parent) table -> (kept_table, src_idx).

    src_idx are the kept joints' positions in the ORIGINAL 77-joint ordering.
    Asserts every kept joint keeps a kept parent (tree stays connected)."""
    kept = [(n, p) for (n, p) in table if not _should_drop_joint(n)]
    kept_names = {n for n, _ in kept}
    for n, p in kept:
        if p is not None and p not in kept_names:
            raise RuntimeError(
                f"joint {n!r} kept but parent {p!r} dropped (disconnected tree)")
    src_idx = [i for i, (n, _) in enumerate(table) if not _should_drop_joint(n)]
    return kept, src_idx


def write_skeleton_yaml(out_dir, base_name="somaskel77",
                        target="pipeline.skeletons.soma.SOMASkel77"):
    """Write skeleton.yaml in NVIDIA's format so hparams.yaml can hydra-load it.
    Hand-formatted so we don't need PyYAML 5.1+ for sort_keys."""
    yml = (
        "base_name: {base_name}\n"
        "folder: ${{data.folder}}/features/motion_rep/${{motion_rep.name}}_fps_${{fps}}/skeleton\n"
        "t_pose: capture\n"
        "orig_prefix: ''\n"
        "name: {base_name}\n"
        "_target_: {target}\n"
    ).format(base_name=base_name, target=target)
    (out_dir / "skeleton.yaml").write_text(yml)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kimodo_root", default=None,
                    help="kimodo package root (auto-detected if omitted)")
    ap.add_argument("--out_dir", default=None,
                    help="single output dir (skip default 3-component fanout)")
    ap.add_argument("--components", nargs="+", default=None,
                    help="when --out_dir not set, write to "
                         "try_motionbricks/out/<component>/version_1/skeleton/ "
                         "(default depends on --skeleton)")
    ap.add_argument("--skeleton", default="somaskel77", choices=SKELETON_CHOICES,
                    help="'somaskel77' (full 77 joints) or 'somabody25' "
                         "(body-only: no fingers, no face — faithful "
                         "MotionBricks port)")
    ap.add_argument("--try_motionbricks_root", default=None,
                    help="root of try_motionbricks/ (auto-detected if omitted)")
    args = ap.parse_args()

    # Default component dirs depend on the skeleton variant (so body-only
    # artifacts land in *_soma_body dirs and never clobber the 77-joint ones).
    if args.components is None:
        if args.skeleton == "somabody25":
            args.components = ["motionbricks_vqvae_soma_body",
                               "motionbricks_pose_soma_body",
                               "motionbricks_root_soma_body"]
        else:
            args.components = ["motionbricks_vqvae_soma",
                               "motionbricks_pose_soma",
                               "motionbricks_root_soma"]

    # 1. Locate kimodo source
    kimodo_skel = find_kimodo_skel(args.kimodo_root)
    print(f"[kimodo source] {kimodo_skel}")

    # 2. Load joints.p, parents derived from class table
    joints = torch.load(kimodo_skel / "joints.p")
    n_joints = joints.shape[0]
    print(f"[kimodo joints] shape={tuple(joints.shape)} dtype={joints.dtype}")
    print(f"  Hips    @ {[round(float(x),4) for x in joints[0]]}  (origin)")
    print(f"  Head    @ {[round(float(x),4) for x in joints[6]]}  (Y up)")
    print(f"  LeftFoot@ {[round(float(x),4) for x in joints[69]]}  (Y down)")

    # 3. Verify hierarchy parity vs our SOMASkel77 class
    table = load_soma_skel77_table()
    our_names = [n for n, _ in table]
    if len(our_names) != n_joints:
        raise RuntimeError(
            f"joint count mismatch: SOMASkel77={len(our_names)}, kimodo joints.p={n_joints}"
        )

    bvh_in_kimodo = kimodo_skel / "somaskel77_standard_tpose.bvh"
    if bvh_in_kimodo.exists():
        ki_full = parse_kimodo_tpose_bvh_joint_order(bvh_in_kimodo)
        if len(ki_full) == n_joints + 1 and ki_full[0] == "Root":
            ki_drop = ki_full[1:]
        else:
            ki_drop = ki_full
        if ki_drop != our_names:
            mismatches = [(i, a, b) for i, (a, b)
                          in enumerate(zip(ki_drop, our_names)) if a != b]
            print(f"[verify] hierarchy mismatch ({len(mismatches)} items):")
            for i, a, b in mismatches[:8]:
                print(f"  pos {i}: kimodo='{a}'  SOMASkel77='{b}'")
            raise RuntimeError("aborting: SOMASkel77 must match kimodo somaskel77")
        print(f"[verify] hierarchy matches SOMASkel77 ({n_joints} joints) ✓")
    else:
        print("[verify] (no T-pose BVH in kimodo source; skipping name parity check)")

    # 4. Build the output skeleton tables/tensors.
    #    For the full skeleton this is the 77-joint set unchanged.  For the
    #    body-only skeleton we drop the finger joints, slicing kimodo's
    #    joints.p rows and remapping parents.  Because every kept joint keeps
    #    a kept parent, the kept joints' rest positions are unchanged — we
    #    simply select a sub-tree.
    if args.skeleton == "somabody25":
        kept_table, src_idx = filter_body_table(table)
        out_names = [n for n, _ in kept_table]
        src_idx_t = torch.as_tensor(src_idx, dtype=torch.long)
        joints_out = joints.index_select(0, src_idx_t).contiguous()
        if not bool((joints_out[0] == 0).all()):
            raise RuntimeError("body skeleton root (Hips) must be at origin")
        base_name = "somabody25"
        print(f"[body-only] dropped {n_joints - len(out_names)} finger+face joints "
              f"-> {len(out_names)} body joints")
    else:
        kept_table = table
        out_names = our_names
        src_idx = list(range(n_joints))
        joints_out = joints
        base_name = "somaskel77"

    target = _SKELETON_TARGET[args.skeleton]
    name_to_idx = {n: i for i, n in enumerate(out_names)}
    parents = torch.tensor(
        [-1 if p is None else name_to_idx[p] for _, p in kept_table],
        dtype=torch.int64,
    )

    def _slice_extra(t):
        """Slice an extra artifact tensor along the joint axis if it is
        indexed by the full 77-joint set; otherwise return unchanged."""
        if args.skeleton != "somabody25":
            return t
        if hasattr(t, "shape") and len(t.shape) >= 1 and t.shape[0] == n_joints:
            return t.index_select(0, src_idx_t).contiguous()
        return t

    # 5. Resolve output dirs
    if args.out_dir is not None:
        out_dirs = [Path(args.out_dir)]
    else:
        if args.try_motionbricks_root:
            tmb_root = Path(args.try_motionbricks_root)
        else:
            tmb_root = Path(__file__).resolve().parent.parent.parent
        out_dirs = [
            tmb_root / "out" / comp / "version_1" / "skeleton"
            for comp in args.components
        ]

    # 6. Write artifacts
    for od in out_dirs:
        od.mkdir(parents=True, exist_ok=True)
        torch.save(joints_out, od / "joints.p")
        torch.save(parents, od / "parents.p")
        write_skeleton_yaml(od, base_name=base_name, target=target)
        # Copy extra (optional) kimodo files for completeness.  For the
        # body-only skeleton these are sliced to the kept joints so they stay
        # coherent (they're not used when t_pose_from == skeleton.t_pose, but
        # we keep them consistent anyway).
        for extra in ("bvh_joints.p", "standard_t_pose_global_offsets_rots.p"):
            src = kimodo_skel / extra
            if not src.exists():
                continue
            if args.skeleton == "somabody25":
                torch.save(_slice_extra(torch.load(src)), od / extra)
            else:
                shutil.copy2(src, od / extra)
        print(f"[write] {od}  (skeleton={base_name}, n_joints={len(out_names)})")

    print("done.")


if __name__ == "__main__":
    main()
