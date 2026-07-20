"""Avatar08 "业务通模" (business universal) skeleton for MotionBricks training.

This is the 3ds-Max **Biped** ("Bip001") skeleton that all our retargeted
clips use: the filtered ~9222 BONES-SEED clips plus ~196 business clips were
re-retargeted onto this rig and exported as `.npz` (see the upstream
`avatar08_fbx_to_npz.py`).  Each `.npz` exposes a 61-joint hierarchy.

Joint hierarchy (61 joints, from the npz `joint_names` + `parent_indices`)
==========================================================================
  0   Bip001                 (root reference, parent = -1; carries the world
                              root translation `root_pos_m`)
  1   Bip001 Pelvis          (co-located with Bip001: rest offset is 0)
  2-4 Bip001 Spine/Spine1/Spine2
  5   Bip001 Neck
  6   Bip001 Head
  7-10  Bip001 L Clavicle / L UpperArm / L Forearm / L Hand
  11-29 Bip001 L Finger0..Finger43     (19 left-hand finger joints)
  30-33 Bip001 R Clavicle / R UpperArm / R Forearm / R Hand
  34-52 Bip001 R Finger0..Finger43     (19 right-hand finger joints)
  53-56 Bip001 L Thigh / L Calf / L Foot / L Toe0
  57-60 Bip001 R Thigh / R Calf / R Foot / R Toe0

Why `Bip001` is the root (NOT dropped)
======================================
Unlike SOMA's dummy `Root` (a zero-offset reference that kimodo's BVH parser
drops in favour of `Hips`), the Biped `Bip001` node is the joint that actually
carries the root translation: in every clip `root_pos_m == world_pos(Bip001)`
and `rest_offset(Pelvis) == [0,0,0]` (Pelvis sits exactly on top of Bip001).
So `Bip001` is the natural skeleton root (analogous to SOMA's `Hips`), and the
upstream npz already computes `features_mb930` with `n_joints=61` rooted at it.
We therefore keep `Bip001` as the root joint.

Body-only variant (no fingers) — faithful MotionBricks port
===========================================================
MotionBricks' released models train on a body-only skeleton with **no finger
joints** (the hand is a single end-effector).  The capture has essentially no
finger animation, so the 38 finger joints (19 per hand) carry dead signal.
We drop them, yielding **23 body joints** (61 - 38).  Everything else — the
motion representation, VQVAE, pose/root models, losses, training loop — is the
official skeleton-agnostic motionbricks code, untouched: feature dims auto-
derive from `skeleton.nbjoints` via `get_body_keys_dim`.

Compatibility with motionbricks `motion_rep`
============================================
`GlobalRootGlobalJoints` / `DualRootGlobalJoints` are skeleton-agnostic; their
dims come from `nbjoints`.  As long as we expose the standard SkeletonBase
interface (bone_order_names_with_parents, hip_joint_names, *_foot_joint_names,
neutral_joints via joints.p, joint_parents via parents.p), the existing code
runs without modification.  We use `t_pose = "capture"`, meaning the per-frame
`local_rot_mats` are interpreted directly against the rest pose stored in
`joints.p` (built from the npz `rest_world_positions`, root-centered).
"""

from motionbricks.motionlib.core.skeletons.base import SkeletonBase


# ---------------------------------------------------------------------------
# Canonical 61-joint Biped hierarchy, taken verbatim from the npz metadata
# (`joint_names` + `parent_indices`).  These two lists are the single source of
# truth; the (name, parent_name) table used by SkeletonBase is derived below so
# it cannot drift from the data.
# ---------------------------------------------------------------------------
AVATAR08_JOINT_NAMES = [
    "Bip001",            # 0  root reference (carries root translation)
    "Bip001 Pelvis",     # 1  co-located with Bip001
    "Bip001 Spine",      # 2
    "Bip001 Spine1",     # 3
    "Bip001 Spine2",     # 4
    "Bip001 Neck",       # 5
    "Bip001 Head",       # 6
    "Bip001 L Clavicle", # 7
    "Bip001 L UpperArm", # 8
    "Bip001 L Forearm",  # 9
    "Bip001 L Hand",     # 10
    "Bip001 L Finger0",  # 11  ── left thumb
    "Bip001 L Finger01", # 12
    "Bip001 L Finger02", # 13
    "Bip001 L Finger1",  # 14  ── left index
    "Bip001 L Finger11", # 15
    "Bip001 L Finger12", # 16
    "Bip001 L Finger13", # 17
    "Bip001 L Finger2",  # 18  ── left middle
    "Bip001 L Finger21", # 19
    "Bip001 L Finger22", # 20
    "Bip001 L Finger23", # 21
    "Bip001 L Finger3",  # 22  ── left ring
    "Bip001 L Finger31", # 23
    "Bip001 L Finger32", # 24
    "Bip001 L Finger33", # 25
    "Bip001 L Finger4",  # 26  ── left pinky
    "Bip001 L Finger41", # 27
    "Bip001 L Finger42", # 28
    "Bip001 L Finger43", # 29
    "Bip001 R Clavicle", # 30
    "Bip001 R UpperArm", # 31
    "Bip001 R Forearm",  # 32
    "Bip001 R Hand",     # 33
    "Bip001 R Finger0",  # 34  ── right thumb
    "Bip001 R Finger01", # 35
    "Bip001 R Finger02", # 36
    "Bip001 R Finger1",  # 37  ── right index
    "Bip001 R Finger11", # 38
    "Bip001 R Finger12", # 39
    "Bip001 R Finger13", # 40
    "Bip001 R Finger2",  # 41  ── right middle
    "Bip001 R Finger21", # 42
    "Bip001 R Finger22", # 43
    "Bip001 R Finger23", # 44
    "Bip001 R Finger3",  # 45  ── right ring
    "Bip001 R Finger31", # 46
    "Bip001 R Finger32", # 47
    "Bip001 R Finger33", # 48
    "Bip001 R Finger4",  # 49  ── right pinky
    "Bip001 R Finger41", # 50
    "Bip001 R Finger42", # 51
    "Bip001 R Finger43", # 52
    "Bip001 L Thigh",    # 53
    "Bip001 L Calf",     # 54
    "Bip001 L Foot",     # 55
    "Bip001 L Toe0",     # 56
    "Bip001 R Thigh",    # 57
    "Bip001 R Calf",     # 58
    "Bip001 R Foot",     # 59
    "Bip001 R Toe0",     # 60
]

# parent index per joint (-1 for root); verbatim from npz `parent_indices`.
AVATAR08_PARENT_INDICES = [
    -1, 0, 1, 2, 3, 4, 5, 4, 7, 8, 9, 10, 11, 12, 10, 14, 15, 16, 10, 18,
    19, 20, 10, 22, 23, 24, 10, 26, 27, 28, 4, 30, 31, 32, 33, 34, 35, 33,
    37, 38, 39, 33, 41, 42, 43, 33, 45, 46, 47, 33, 49, 50, 51, 1, 53, 54,
    55, 1, 57, 58, 59,
]

assert len(AVATAR08_JOINT_NAMES) == 61, "expected 61 Biped joints"
assert len(AVATAR08_PARENT_INDICES) == 61, "expected 61 parent indices"
assert len(set(AVATAR08_JOINT_NAMES)) == 61, "duplicate joint name in avatar08"


def _build_table(names, parent_indices):
    """(name, parent_name) table from a names list + parent-index list."""
    table = []
    for i, nm in enumerate(names):
        p = parent_indices[i]
        table.append((nm, None if p < 0 else names[p]))
    return table


_FULL_TABLE = _build_table(AVATAR08_JOINT_NAMES, AVATAR08_PARENT_INDICES)


class Avatar08Full61(SkeletonBase):
    """Full 61-joint Avatar08 (Biped "Bip001") skeleton, rooted at Bip001."""

    name = "avatar08full61"

    # SkeletonBase order [right, left]; heading is computed from the line
    # between the two hip (thigh) joints.
    hip_joint_names = ["Bip001 R Thigh", "Bip001 L Thigh"]

    # Foot joints for foot-contact computation (match the npz `foot_joints`).
    left_foot_joint_names = ["Bip001 L Foot", "Bip001 L Toe0"]
    right_foot_joint_names = ["Bip001 R Foot", "Bip001 R Toe0"]

    # Hand reference joints (wrist).
    left_hand_joint_names = ["Bip001 L Hand"]
    right_hand_joint_names = ["Bip001 R Hand"]

    bone_order_names_with_parents = _FULL_TABLE


# ===========================================================================
# Body-only variant (no fingers) — faithful MotionBricks port.
# ===========================================================================
# The 38 finger joints (19 per hand) all contain the substring "Finger"; the
# wrist joints "Bip001 L/R Hand" do NOT, so they are kept as the arm
# end-effector.  No other body joint contains "Finger".
def _is_finger_joint(name):
    return "Finger" in name


def _filter_body_table(table, drop_pred):
    """Filter a (name, parent) table, dropping joints for which drop_pred(name).

    Returns ``(kept_table, source_indices)`` where ``source_indices`` are the
    positions of the kept joints in the ORIGINAL 61-joint ordering (used by the
    npz preprocessing to slice ``[T, 61, ...] -> [T, 23, ...]``).

    Asserts no kept joint has a dropped parent (reduced skeleton stays a single
    connected tree, required for forward kinematics).
    """
    kept = [(n, p) for (n, p) in table if not drop_pred(n)]
    kept_names = {n for n, _ in kept}
    for n, p in kept:
        assert p is None or p in kept_names, (
            f"joint {n!r} kept but its parent {p!r} was dropped; the reduced "
            "skeleton would be disconnected"
        )
    source_indices = [i for i, (n, _) in enumerate(table) if not drop_pred(n)]
    return kept, source_indices


class Avatar08Body23(SkeletonBase):
    """Avatar08 body-only skeleton: `Avatar08Full61` minus the 38 finger joints.

    23 joints = 61 - 38 fingers.  Identical to `Avatar08Full61` in every other
    respect; the motion representation derives all feature dims from `nbjoints`,
    so the official VQVAE / pose / root code runs unchanged.

    Extra class attribute `source_joint_indices` lists the indices (into the
    `Avatar08Full61` / npz 61-joint ordering) of the joints this skeleton keeps,
    so `npz_to_features` can slice the 61-joint rotations down to 23.
    """

    name = "avatar08body23"

    hip_joint_names = ["Bip001 R Thigh", "Bip001 L Thigh"]
    left_foot_joint_names = ["Bip001 L Foot", "Bip001 L Toe0"]
    right_foot_joint_names = ["Bip001 R Foot", "Bip001 R Toe0"]
    left_hand_joint_names = ["Bip001 L Hand"]
    right_hand_joint_names = ["Bip001 R Hand"]

    bone_order_names_with_parents, source_joint_indices = _filter_body_table(
        _FULL_TABLE, _is_finger_joint
    )


# Convenience export: indices into the Avatar08Full61 (= npz) 61-joint ordering
# of the joints kept by Avatar08Body23.  Used to slice the parsed
# [T, 61, 3, 3] local rotations + the [61, 3] rest pose down to 23 joints.
AVATAR08BODY23_SOURCE_INDICES = list(Avatar08Body23.source_joint_indices)


# ---------------------------------------------------------------------------
# Sanity asserts (run at import; cheap, catch typos in the tables above).
# ---------------------------------------------------------------------------
_full_names = [n for n, _ in Avatar08Full61.bone_order_names_with_parents]
assert _full_names == AVATAR08_JOINT_NAMES, "full table drifted from joint names"
assert _full_names[0] == "Bip001", "Avatar08 root must be Bip001 at index 0"

_body_names = [n for n, _ in Avatar08Body23.bone_order_names_with_parents]
assert len(_body_names) == 23, \
    f"expected 23 body joints (61 - 38 fingers), got {len(_body_names)}"
assert len(set(_body_names)) == 23, "duplicate joint name in Avatar08Body23"
assert _body_names[0] == "Bip001", "Avatar08Body23 root must remain Bip001 at index 0"
assert not any("Finger" in n for n in _body_names), \
    "Avatar08Body23 must not contain any finger joints"
# Expected source indices: all non-finger joints, in original order.
_EXPECTED_BODY_SRC = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                      30, 31, 32, 33,
                      53, 54, 55, 56,
                      57, 58, 59, 60]
assert AVATAR08BODY23_SOURCE_INDICES == _EXPECTED_BODY_SRC, (
    f"unexpected body source indices: {AVATAR08BODY23_SOURCE_INDICES}"
)
# Every kept foot/hip/hand reference joint must survive the finger drop.
for _ref in (Avatar08Body23.hip_joint_names
             + Avatar08Body23.left_foot_joint_names
             + Avatar08Body23.right_foot_joint_names
             + Avatar08Body23.left_hand_joint_names
             + Avatar08Body23.right_hand_joint_names):
    assert _ref in set(_body_names), f"reference joint {_ref!r} missing from body skeleton"
del _full_names, _body_names, _ref
