"""Build Avatar08 body-only skeleton artifacts (joints.p, parents.p, skeleton.yaml).

Writes the artifacts that
`motionbricks.motionlib.core.skeletons.base.SkeletonBase` expects in the
skeleton folder:

  joints.p        torch.Tensor [23, 3]  float64   rest-pose joint coords (m),
                                                   ROOT-CENTERED (root at origin)
  parents.p       torch.Tensor [23]     int64     parent index (root = -1)
  skeleton.yaml   hydra-instantiable config -> pipeline.skeletons.avatar08.Avatar08Body23

SOURCE OF TRUTH
===============
Unlike the SOMA pipeline (which reuses kimodo's pre-validated joints.p because
BONES-SEED BVH stores "X-along-bone" offsets), the Avatar08 npz files already
contain a proper Y-up rest pose:

  rest_world_positions  [61, 3]   rest-pose joint world coords (Y-up)
  parent_indices        [61]      parent index per joint
  joint_names           [61]      "Bip001 ..." names

So we read the rest pose straight from an example npz, verify the 61-joint
hierarchy matches `pipeline.skeletons.avatar08.Avatar08Full61`, slice to the
23 body joints (drop the 38 finger joints), root-center the positions (so
neutral_joints[root] == 0, as SkeletonBase asserts), and save.

Because every kept joint keeps a kept parent, the body joints' rest positions
are unchanged (we just select a sub-tree); root-centering only translates the
whole skeleton so the root sits at the origin.

USAGE
=====
Default: write artifacts to all 3 component dirs under try_motionbricks/out/:

    python -m pipeline.tools.build_avatar08_skel_artifacts \\
        --example_npz /apdcephfs_cq11/.../BONES-SEED/filtered/business196/196/female__alert.npz

Custom single output dir:

    python -m pipeline.tools.build_avatar08_skel_artifacts \\
        --example_npz <one.npz> \\
        --out_dir try_motionbricks/out/motionbricks_vqvae_avatar08_body/version_1/skeleton

DEPENDENCIES
============
    numpy (read npz), torch (save .p).  No motionbricks / kimodo needed.
"""

import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import torch


# Default places to look for an example npz if --example_npz is not given.
_DEFAULT_NPZ_DIRS = [
    "/apdcephfs/share_4502729/apdcephfs_cq11/share_4502729/dataset"
    "/Motion_Public_Datasets/BONES-SEED/filtered/business196/196",
    "/apdcephfs_cq11/share_4502729/dataset"
    "/Motion_Public_Datasets/BONES-SEED/filtered/business196/196",
]


def _ast_load_list(module_path, var_name):
    """AST-load a module-level `var_name = [...]` literal without importing the
    module (so this tool needs neither motionbricks nor torch-at-import)."""
    src = Path(module_path).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == var_name:
                    return ast.literal_eval(node.value)
    raise RuntimeError(f"could not find module-level {var_name} in {module_path}")


def _is_finger(name):
    return "Finger" in name


def find_example_npz(example_npz):
    if example_npz:
        p = Path(example_npz)
        if not p.exists():
            raise FileNotFoundError(f"--example_npz not found: {p}")
        return p
    for d in _DEFAULT_NPZ_DIRS:
        dd = Path(d)
        if dd.exists():
            npzs = sorted(dd.glob("*.npz"))
            if npzs:
                return npzs[0]
    raise FileNotFoundError(
        "no --example_npz given and no npz found in default dirs: "
        + ", ".join(_DEFAULT_NPZ_DIRS)
    )


def write_skeleton_yaml(out_dir, base_name="avatar08body23",
                        target="pipeline.skeletons.avatar08.Avatar08Body23"):
    """Write skeleton.yaml in NVIDIA's format so hparams.yaml can hydra-load it."""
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
    ap.add_argument("--example_npz", default=None,
                    help="one Avatar08 npz to read the rest pose / hierarchy from "
                         "(auto-detected from the business196 dir if omitted)")
    ap.add_argument("--with_fingers", action="store_true",
                    help="build the FULL 61-joint skeleton (keep fingers, "
                         "Avatar08Full61, *_avatar08_full dirs). Default drops the "
                         "38 finger joints -> 23-joint Avatar08Body23, *_avatar08_body.")
    ap.add_argument("--out_dir", default=None,
                    help="single output dir (skip default 3-component fanout)")
    ap.add_argument("--components", nargs="+", default=None,
                    help="when --out_dir not set, write to "
                         "try_motionbricks/out/<component>/version_1/skeleton/ "
                         "(default depends on --with_fingers)")
    ap.add_argument("--try_motionbricks_root", default=None,
                    help="root of try_motionbricks/ (auto-detected if omitted)")
    args = ap.parse_args()

    if args.components is None:
        _sfx = "avatar08_full" if args.with_fingers else "avatar08_body"
        args.components = [f"motionbricks_{c}_{_sfx}" for c in ("vqvae", "pose", "root")]

    # 1. Load the canonical 61-joint names + parents from the avatar08 module
    #    (AST, no import) — this is what the skeleton class will use at runtime.
    avatar08_py = Path(__file__).resolve().parent.parent / "skeletons" / "avatar08.py"
    class_names = _ast_load_list(avatar08_py, "AVATAR08_JOINT_NAMES")
    class_parents = _ast_load_list(avatar08_py, "AVATAR08_PARENT_INDICES")
    if len(class_names) != 61 or len(class_parents) != 61:
        sys.exit("avatar08.py joint name/parent lists are not length 61")

    # 2. Read the rest pose + hierarchy from an example npz
    npz_path = find_example_npz(args.example_npz)
    print(f"[example npz] {npz_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        rest = np.asarray(data["rest_world_positions"], dtype=np.float64)  # [61,3]
        npz_parents = np.asarray(data["parent_indices"]).astype(int).tolist()
        npz_names = [str(x) for x in data["joint_names"]]
    print(f"[npz rest]  rest_world_positions shape={rest.shape}")
    if rest.shape != (61, 3):
        sys.exit(f"expected rest_world_positions [61,3], got {rest.shape}")

    # 3. Verify the npz hierarchy matches the avatar08 class definition exactly
    if npz_names != class_names:
        mism = [(i, a, b) for i, (a, b) in enumerate(zip(npz_names, class_names)) if a != b]
        print(f"[verify] joint-name mismatch ({len(mism)} items):")
        for i, a, b in mism[:8]:
            print(f"  idx {i}: npz='{a}'  avatar08.py='{b}'")
        sys.exit("aborting: Avatar08Full61 must match the npz joint_names")
    if npz_parents != list(class_parents):
        sys.exit("aborting: npz parent_indices != AVATAR08_PARENT_INDICES")
    print("[verify] 61-joint hierarchy matches Avatar08Full61 (names + parents) OK")

    # 4. Joint subset: full 61 (with fingers) or body-only 23 (drop fingers)
    if args.with_fingers:
        src_idx = list(range(len(class_names)))           # keep all 61
        base_name = "avatar08full61"
        target = "pipeline.skeletons.avatar08.Avatar08Full61"
        expect_n = 61
    else:
        src_idx = [i for i, n in enumerate(class_names) if not _is_finger(n)]
        base_name = "avatar08body23"
        target = "pipeline.skeletons.avatar08.Avatar08Body23"
        expect_n = 23
    kept_names = [class_names[i] for i in src_idx]
    if len(src_idx) != expect_n:
        sys.exit(f"expected {expect_n} joints, got {len(src_idx)}")
    old_to_new = {old: new for new, old in enumerate(src_idx)}
    parents_body = []
    for old in src_idx:
        p = class_parents[old]
        if p < 0:
            parents_body.append(-1)
        else:
            if p not in old_to_new:
                sys.exit(f"joint {class_names[old]!r} kept but parent dropped")
            parents_body.append(old_to_new[p])

    # 5. Slice + root-center the rest pose (so neutral_joints[root] == 0)
    joints_body = rest[src_idx, :].copy()                 # [23, 3]
    root_pos = joints_body[0].copy()
    joints_body = joints_body - root_pos[None, :]
    joints_body[0, :] = 0.0  # exactly zero (guard against fp residue)

    joints_t = torch.from_numpy(joints_body.astype(np.float64))
    parents_t = torch.tensor(parents_body, dtype=torch.int64)

    print(f"[skeleton={base_name}] {len(src_idx)} joints "
          f"({'with fingers' if args.with_fingers else 'no fingers, dropped %d' % (61 - len(src_idx))})"
          f"; root-centered")
    print(f"  Bip001 @ {[round(float(x),4) for x in joints_t[0]]}  (origin)")
    head_i = kept_names.index("Bip001 Head")
    lfoot_i = kept_names.index("Bip001 L Foot")
    print(f"  Head   @ {[round(float(x),4) for x in joints_t[head_i]]}  (Y up)")
    print(f"  L Foot @ {[round(float(x),4) for x in joints_t[lfoot_i]]}  (Y down)")
    if not bool((joints_t[0] == 0).all()):
        sys.exit("root joint (Bip001) must be at origin after centering")

    # 6. Resolve output dirs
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

    # 7. Write artifacts
    for od in out_dirs:
        od.mkdir(parents=True, exist_ok=True)
        torch.save(joints_t, od / "joints.p")
        torch.save(parents_t, od / "parents.p")
        write_skeleton_yaml(od, base_name=base_name, target=target)
        print(f"[write] {od}  (skeleton={base_name}, n_joints={len(src_idx)})")

    print("done.")


if __name__ == "__main__":
    main()
