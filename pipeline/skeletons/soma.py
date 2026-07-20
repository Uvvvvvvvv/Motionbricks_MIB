"""SOMA Uniform 77-joint skeleton for MotionBricks training.

Derived from BONES-SEED's `soma_uniform/bvh/*.bvh` files, which expose a
78-joint hierarchy: a dummy reference `Root` (idx 0, OFFSET 0,0,0, no
animation purpose) plus the 77 actual humanoid joints starting at `Hips`.

We drop the dummy `Root` and use `Hips` as the new skeleton root
(parent = None).  This matches the convention used by Kimodo's
`somaskel77` and is the natural pivot for human motion data.

Joint count breakdown:
  1   Hips (root)
  3   Spine1, Spine2, Chest
  3   Neck1, Neck2, Head
  4   HeadEnd, Jaw, LeftEye, RightEye
  4   LeftShoulder, LeftArm, LeftForeArm, LeftHand
  24  Left fingers (Thumb 4 + Index 5 + Middle 5 + Ring 5 + Pinky 5)
  4   RightShoulder, RightArm, RightForeArm, RightHand
  24  Right fingers (same breakdown)
  5   LeftLeg, LeftShin, LeftFoot, LeftToeBase, LeftToeEnd
  5   RightLeg, RightShin, RightFoot, RightToeBase, RightToeEnd
  ───
  77

Channels in the BVH motion section:
  Root (dropped):        6 ch (XYZ pos + ZYX rot)
  Hips (kept as root):   6 ch (XYZ pos + ZYX rot)
  76 other joints:       3 ch each (ZYX rot)
  Total kept: 6 + 76*3 = 234 ch per frame (vs BVH's 240)

NOTE on joint naming
====================
We keep BVH-native names (Hips, Spine1, ...) without the `_skel` suffix
that NVIDIA's G1 skeleton uses, because:
- the BVH files use these names,
- there's no MuJoCo `_skel` body name to align with on the SOMA side.

Compatibility with motionbricks `motion_rep`
============================================
The `DualRootGlobalJoints` motion representation is skeleton-agnostic:
its feature dims come from `nbjoints` via `get_body_keys_dim`.  As long
as we expose the standard SkeletonBase interface (bone_order_names,
hip_joint_names, *_foot_joint_names, neutral_joints, joint_parents),
the existing motion_rep code works without modification.
"""

from motionbricks.motionlib.core.skeletons.base import SkeletonBase


class SOMASkel77(SkeletonBase):
    """SOMA Uniform 77-joint skeleton (rooted at Hips)."""

    name = "somaskel77"

    # In SkeletonBase order [right, left] for hip_joint_idx; used to
    # compute root heading from the line between the two hip joints.
    # SOMA Uniform's first leg joint after Hips is `LeftLeg` / `RightLeg`,
    # which physiologically corresponds to the hip-rotation joint.
    hip_joint_names = ["RightLeg", "LeftLeg"]

    # Foot joints used for foot-contact computation.  We use the ankle
    # ("Foot") and the toe base, mirroring G1Skeleton34's choice of
    # ankle_roll + toe_base.
    left_foot_joint_names = ["LeftFoot", "LeftToeBase"]
    right_foot_joint_names = ["RightFoot", "RightToeBase"]

    # Hand reference joints (used by motion_rep for contact-style features
    # in some configs; mirrors G1Skeleton's *_hand_roll_skel choice).
    left_hand_joint_names = ["LeftHand"]
    right_hand_joint_names = ["RightHand"]

    # Full kinematic tree (parent = None for root).
    # Order MATTERS — it's both the channel order in the dataset and the
    # row order in joints.p / parents.p.
    bone_order_names_with_parents = [
        # ── core spine / head ──────────────────────────────────────────
        ("Hips",                 None),
        ("Spine1",               "Hips"),
        ("Spine2",               "Spine1"),
        ("Chest",                "Spine2"),
        ("Neck1",                "Chest"),
        ("Neck2",                "Neck1"),
        ("Head",                 "Neck2"),
        ("HeadEnd",              "Head"),
        ("Jaw",                  "Head"),
        ("LeftEye",              "Head"),
        ("RightEye",             "Head"),

        # ── left arm + 5 fingers ───────────────────────────────────────
        ("LeftShoulder",         "Chest"),
        ("LeftArm",              "LeftShoulder"),
        ("LeftForeArm",          "LeftArm"),
        ("LeftHand",             "LeftForeArm"),

        ("LeftHandThumb1",       "LeftHand"),
        ("LeftHandThumb2",       "LeftHandThumb1"),
        ("LeftHandThumb3",       "LeftHandThumb2"),
        ("LeftHandThumbEnd",     "LeftHandThumb3"),

        ("LeftHandIndex1",       "LeftHand"),
        ("LeftHandIndex2",       "LeftHandIndex1"),
        ("LeftHandIndex3",       "LeftHandIndex2"),
        ("LeftHandIndex4",       "LeftHandIndex3"),
        ("LeftHandIndexEnd",     "LeftHandIndex4"),

        ("LeftHandMiddle1",      "LeftHand"),
        ("LeftHandMiddle2",      "LeftHandMiddle1"),
        ("LeftHandMiddle3",      "LeftHandMiddle2"),
        ("LeftHandMiddle4",      "LeftHandMiddle3"),
        ("LeftHandMiddleEnd",    "LeftHandMiddle4"),

        ("LeftHandRing1",        "LeftHand"),
        ("LeftHandRing2",        "LeftHandRing1"),
        ("LeftHandRing3",        "LeftHandRing2"),
        ("LeftHandRing4",        "LeftHandRing3"),
        ("LeftHandRingEnd",      "LeftHandRing4"),

        ("LeftHandPinky1",       "LeftHand"),
        ("LeftHandPinky2",       "LeftHandPinky1"),
        ("LeftHandPinky3",       "LeftHandPinky2"),
        ("LeftHandPinky4",       "LeftHandPinky3"),
        ("LeftHandPinkyEnd",     "LeftHandPinky4"),

        # ── right arm + 5 fingers ──────────────────────────────────────
        ("RightShoulder",        "Chest"),
        ("RightArm",             "RightShoulder"),
        ("RightForeArm",         "RightArm"),
        ("RightHand",            "RightForeArm"),

        ("RightHandThumb1",      "RightHand"),
        ("RightHandThumb2",      "RightHandThumb1"),
        ("RightHandThumb3",      "RightHandThumb2"),
        ("RightHandThumbEnd",    "RightHandThumb3"),

        ("RightHandIndex1",      "RightHand"),
        ("RightHandIndex2",      "RightHandIndex1"),
        ("RightHandIndex3",      "RightHandIndex2"),
        ("RightHandIndex4",      "RightHandIndex3"),
        ("RightHandIndexEnd",    "RightHandIndex4"),

        ("RightHandMiddle1",     "RightHand"),
        ("RightHandMiddle2",     "RightHandMiddle1"),
        ("RightHandMiddle3",     "RightHandMiddle2"),
        ("RightHandMiddle4",     "RightHandMiddle3"),
        ("RightHandMiddleEnd",   "RightHandMiddle4"),

        ("RightHandRing1",       "RightHand"),
        ("RightHandRing2",       "RightHandRing1"),
        ("RightHandRing3",       "RightHandRing2"),
        ("RightHandRing4",       "RightHandRing3"),
        ("RightHandRingEnd",     "RightHandRing4"),

        ("RightHandPinky1",      "RightHand"),
        ("RightHandPinky2",      "RightHandPinky1"),
        ("RightHandPinky3",      "RightHandPinky2"),
        ("RightHandPinky4",      "RightHandPinky3"),
        ("RightHandPinkyEnd",    "RightHandPinky4"),

        # ── left leg ───────────────────────────────────────────────────
        ("LeftLeg",              "Hips"),
        ("LeftShin",             "LeftLeg"),
        ("LeftFoot",             "LeftShin"),
        ("LeftToeBase",          "LeftFoot"),
        ("LeftToeEnd",           "LeftToeBase"),

        # ── right leg ──────────────────────────────────────────────────
        ("RightLeg",             "Hips"),
        ("RightShin",            "RightLeg"),
        ("RightFoot",            "RightShin"),
        ("RightToeBase",         "RightFoot"),
        ("RightToeEnd",          "RightToeBase"),
    ]


# Sanity asserts run at import time; cheap, catches typos in the table above.
assert len(SOMASkel77.bone_order_names_with_parents) == 77, \
    f"expected 77 joints, got {len(SOMASkel77.bone_order_names_with_parents)}"
_names = [n for n, _ in SOMASkel77.bone_order_names_with_parents]
assert len(set(_names)) == 77, "duplicate joint name detected in SOMASkel77"
_name_set = set(_names)
for _, _p in SOMASkel77.bone_order_names_with_parents:
    if _p is not None:
        assert _p in _name_set, f"unknown parent: {_p}"
del _names, _name_set


# ===========================================================================
# Body-only variant (no fingers, no face detail) — faithful port of
# MotionBricks' training skeleton.
# ===========================================================================
# WHY a body-only skeleton:
#   - MotionBricks' released models train on **G1Skeleton34**, a 34-joint
#     robot skeleton that has **no finger joints** (the hand is a single
#     `*_hand_roll` end-effector).  The MotionBricks paper (Table 2) and the
#     sibling Kimodo paper (Sec. 3) both state the corpus is body-only mocap
#     retargeted to a uniform ~27-joint skeleton ("no finger motions").
#   - BONES-SEED `soma_uniform` BVH exposes 77 joints, but the 48 finger
#     joints carry essentially no animation (the capture has no finger
#     motion), so feeding them to the tokenizer wastes capacity on dead dims.
#     The 4 face-detail joints (HeadEnd / Jaw / LeftEye / RightEye) are
#     likewise body-irrelevant for locomotion/in-betweening.
#   - Therefore the faithful SOMA port drops fingers + face detail.  Everything
#     else (motion representation, VQVAE, losses, training loop) is the
#     official skeleton-agnostic code, untouched — feature dims auto-derive
#     from `skeleton.nbjoints` via `get_body_keys_dim`.
#
# Joint count:  77 - 48 fingers - 4 face = 25 body joints.  (The paper's "27"
# uses a slightly different uniform-retarget joint inventory; we keep the
# kinematically meaningful body joints and drop only the dead-signal ones.)

# Substrings identifying the five finger chains of each hand.  The wrist
# joints `LeftHand` / `RightHand` contain none of these, so they are KEPT
# as the arm end-effector (mirroring G1's `*_hand_roll`).
_BODY_DROP_NAME_SUBSTRINGS = (
    "HandThumb", "HandIndex", "HandMiddle", "HandRing", "HandPinky",
)
# Exact joint names additionally dropped: the face-detail leaves under Head.
# (Set to () to keep them; that would yield a 29-joint "no-fingers-only" body.)
_BODY_DROP_EXACT_NAMES = ("HeadEnd", "Jaw", "LeftEye", "RightEye")


def _should_drop_joint(name):
    """True if `name` is a finger (or explicitly listed face) joint to remove."""
    if name in _BODY_DROP_EXACT_NAMES:
        return True
    return any(s in name for s in _BODY_DROP_NAME_SUBSTRINGS)


def _filter_body_table(table, drop_pred):
    """Filter a `bone_order_names_with_parents` table, dropping joints for
    which `drop_pred(name)` is True.

    Returns ``(kept_table, source_indices)`` where ``source_indices`` are the
    positions of the kept joints in the ORIGINAL table ordering (used by the
    preprocessing pipeline to slice ``[T, 77, ...] -> [T, N, ...]``).

    Asserts that no kept joint has a dropped parent, so the reduced skeleton
    is still a single connected tree (required for forward kinematics).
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


class SOMABody25(SkeletonBase):
    """SOMA Uniform body-only skeleton: `SOMASkel77` minus fingers and face.

    25 joints = 77 - 48 fingers - 4 face (HeadEnd / Jaw / LeftEye / RightEye).
    Identical to `SOMASkel77` in every other respect; the motion
    representation derives all feature dims from `nbjoints`, so the official
    VQVAE / pose / root code runs unchanged.

    Extra class attribute `source_joint_indices` lists the indices (into the
    `SOMASkel77` / BVH 77-joint ordering) of the joints this skeleton keeps,
    so `bvh_to_features` can slice the parsed 77-joint rotations down to 25.
    """

    name = "somabody25"

    # In SkeletonBase order [right, left]; used to compute root heading.
    hip_joint_names = ["RightLeg", "LeftLeg"]

    # Foot joints for foot-contact computation (unchanged vs SOMASkel77).
    left_foot_joint_names = ["LeftFoot", "LeftToeBase"]
    right_foot_joint_names = ["RightFoot", "RightToeBase"]

    # Hand reference joints (the wrist; fingers removed).
    left_hand_joint_names = ["LeftHand"]
    right_hand_joint_names = ["RightHand"]

    bone_order_names_with_parents, source_joint_indices = _filter_body_table(
        SOMASkel77.bone_order_names_with_parents, _should_drop_joint
    )


# Convenience export: indices into the SOMASkel77 (= BVH) 77-joint ordering of
# the joints kept by SOMABody25.  bvh_to_features uses this to slice the
# parsed [T, 77, 3, 3] local rotations down to [T, 25, 3, 3].
SOMABODY25_SOURCE_INDICES = list(SOMABody25.source_joint_indices)


# Sanity asserts for the body skeleton.
_body_names = [n for n, _ in SOMABody25.bone_order_names_with_parents]
assert len(_body_names) == 25, \
    f"expected 25 body joints (77 - 48 fingers - 4 face), got {len(_body_names)}"
assert len(set(_body_names)) == 25, "duplicate joint name in SOMABody25"
assert SOMABody25.bone_order_names_with_parents[0] == ("Hips", None), \
    "SOMABody25 root must remain Hips at index 0"
assert not ({"HeadEnd", "Jaw", "LeftEye", "RightEye"} & set(_body_names)), \
    "SOMABody25 must not contain face-detail joints"
assert len(SOMABODY25_SOURCE_INDICES) == 25 and SOMABODY25_SOURCE_INDICES[0] == 0, \
    "SOMABody25 source indices must start at Hips (idx 0)"
del _body_names
