"""Per-block breakdown: recompute vs features_mb930 (body23 slice).

Usage:
    python -m pipeline.tools.diagnose_mb930_diff \\
        --npz /path/to/female__alert.npz \\
        --skeleton_dir out/motionbricks_vqvae_avatar08_body/version_1/skeleton
"""

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for p in (_REPO / "GR00T-WholeBodyControl" / "motionbricks", _REPO):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

from pipeline.data.bvh_to_features import DEFAULT_TPOSE_FROM, compute_features_from_bvh_data, make_motion_rep
from pipeline.data.npz_to_features import (
    _load_mb930,
    _load_npz_motion,
    print_mb930_block_diff,
    slice_mb930_to_body,
)

# Must match Avatar08Body23.source_joint_indices (see avatar08.py).
BODY23_SOURCE_INDICES = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    30, 31, 32, 33,
    53, 54, 55, 56,
    57, 58, 59, 60,
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", required=True, help="single clip .npz path")
    ap.add_argument("--skeleton_dir", required=True)
    ap.add_argument("--skeleton", default="avatar08body23")
    ap.add_argument("--t_pose_from", default=DEFAULT_TPOSE_FROM)
    args = ap.parse_args()

    npz_path = Path(args.npz)
    skel_dir = Path(args.skeleton_dir)
    if not npz_path.is_file():
        sys.exit(f"missing npz: {npz_path}")
    if not (skel_dir / "joints.p").is_file():
        sys.exit(f"missing skeleton_dir: {skel_dir}")

    import numpy as np

    src_idx = list(BODY23_SOURCE_INDICES)
    motion_rep, _ = make_motion_rep(
        str(skel_dir), fps=30.0, skeleton=args.skeleton
    )

    local_rots, root_trans, fps = _load_npz_motion(npz_path)
    feat_rec = compute_features_from_bvh_data(
        local_rots, root_trans, motion_rep,
        t_pose_from=args.t_pose_from,
        source_joint_indices=src_idx,
    ).detach().cpu().numpy().astype(np.float32)

    mb930, layout = _load_mb930(npz_path)
    if mb930 is None:
        sys.exit("npz has no features_mb930 / features_mb930_layout")
    feat_mb = slice_mb930_to_body(mb930, layout, src_idx)

    print(f"clip: {npz_path.name}")
    print(f"feat_dim={feat_rec.shape[1]}  fps={fps}")
    print(f"layout n_joints (mb930): {layout.get('n_joints')}")
    print_mb930_block_diff(feat_rec, feat_mb, npz_path.stem, n_joints=len(src_idx))
    print()
    print("mb930_layout (from npz):")
    print(json.dumps({k: layout[k] for k in layout if k != "n_joints"}, indent=2))


if __name__ == "__main__":
    main()
