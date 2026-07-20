"""Split the Avatar08 npz corpora into train / val / test folders.

Split rule (per user spec):
  TEST =
    - 4 named business hx clips (hand-picked):
        hx__hx_action_happy_1_long_2
        hx__hx_action_neutral_2_long_2
        hx__hx_action_neutral_2_long_5
        hx__hx_action_surprised_2_long_1
    - 3 random `male__*`   business clips
    - 3 random `female__*` business clips
    - 4 random Bonesseed9222 clips
  TRAIN / VAL = everything else, shuffled and split 10 : 1 (train : val).

Output: symlinks (cheap, no data duplication) to the original .npz under
  <filtered>/train/   <filtered>/val/   <filtered>/test/
plus a `split_manifest.json` recording exactly which clip went where (seeded,
reproducible).

Pure stdlib (os/random/json) — safe to run locally; no torch/numpy needed.

USAGE
=====
  python -m pipeline.tools.split_avatar08_dataset \\
      --filtered /apdcephfs/.../BONES-SEED/filtered \\
      --seed 42
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path


NAMED_HX_TEST = [
    "hx__hx_action_happy_1_long_2",
    "hx__hx_action_neutral_2_long_2",
    "hx__hx_action_neutral_2_long_5",
    "hx__hx_action_surprised_2_long_1",
]


def _stems(d):
    """Sorted list of .npz stems in directory d."""
    return sorted(p.stem for p in Path(d).glob("*.npz"))


def main():
    import random

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filtered",
                    default="/apdcephfs/share_4502729/apdcephfs_cq11/share_4502729"
                            "/dataset/Motion_Public_Datasets/BONES-SEED/filtered")
    ap.add_argument("--biz_subdir", default="business196/196")
    ap.add_argument("--bones_subdir", default="Bonesseed9222/9222")
    ap.add_argument("--n_male_test", type=int, default=3)
    ap.add_argument("--n_female_test", type=int, default=3)
    ap.add_argument("--n_bones_test", type=int, default=4)
    ap.add_argument("--val_ratio", type=float, default=1.0 / 11.0,
                    help="fraction of the non-test pool used as val (10:1 -> 1/11)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry_run", action="store_true",
                    help="print the split but do not write anything")
    ap.add_argument("--no_symlinks", action="store_true",
                    help="only write split_manifest.json (the id->split lists); "
                         "do NOT create per-clip symlink folders (fast on CephFS). "
                         "Downstream uses the manifest, not physical folders.")
    args = ap.parse_args()

    filtered = Path(args.filtered)
    biz_dir = filtered / args.biz_subdir
    bones_dir = filtered / args.bones_subdir
    for d in (biz_dir, bones_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"missing data dir: {d}")

    rng = random.Random(args.seed)

    biz = _stems(biz_dir)
    bones = _stems(bones_dir)
    biz_set = set(biz)

    # ---- test selection -------------------------------------------------
    missing = [h for h in NAMED_HX_TEST if h not in biz_set]
    if missing:
        raise RuntimeError(f"named hx test clips not found in {biz_dir}: {missing}")

    male = sorted(s for s in biz if s.startswith("male__"))
    female = sorted(s for s in biz if s.startswith("female__"))
    male_test = sorted(rng.sample(male, args.n_male_test))
    female_test = sorted(rng.sample(female, args.n_female_test))
    bones_test = sorted(rng.sample(bones, args.n_bones_test))

    # source map: stem -> absolute source path  (assert no cross-corpus collision)
    src = {}
    for s in biz:
        src[("biz", s)] = biz_dir / f"{s}.npz"
    for s in bones:
        src[("bones", s)] = bones_dir / f"{s}.npz"

    test_items = (
        [("biz", s) for s in NAMED_HX_TEST]
        + [("biz", s) for s in male_test]
        + [("biz", s) for s in female_test]
        + [("bones", s) for s in bones_test]
    )
    test_set = set(test_items)
    if len(test_set) != len(test_items):
        raise RuntimeError("duplicate clip in test selection")

    # ---- train / val from the remaining pool ----------------------------
    pool = [k for k in src.keys() if k not in test_set]
    rng.shuffle(pool)
    n_val = round(len(pool) * args.val_ratio)
    val_items = sorted(pool[:n_val])
    train_items = sorted(pool[n_val:])

    # collision check on output symlink names (filename must be unique per split)
    for split_name, items in [("train", train_items), ("val", val_items),
                              ("test", test_items)]:
        names = [s for _, s in items]
        if len(set(names)) != len(names):
            dup = [n for n in names if names.count(n) > 1]
            raise RuntimeError(f"filename collision in {split_name}: {sorted(set(dup))}")

    # ---- report ---------------------------------------------------------
    print("=" * 70)
    print(f"Avatar08 dataset split (seed={args.seed})")
    print("=" * 70)
    print(f"business clips : {len(biz)}  (male {len(male)}, female {len(female)})")
    print(f"bones clips    : {len(bones)}")
    print(f"TEST  : {len(test_items)}  = 4 named hx + {len(male_test)} male"
          f" + {len(female_test)} female + {len(bones_test)} bones")
    print(f"   named hx : {NAMED_HX_TEST}")
    print(f"   male     : {male_test}")
    print(f"   female   : {female_test}")
    print(f"   bones    : {bones_test}")
    print(f"VAL   : {len(val_items)}")
    print(f"TRAIN : {len(train_items)}")
    print(f"total : {len(train_items) + len(val_items) + len(test_items)}"
          f"  (expected {len(biz) + len(bones)})")

    if args.dry_run:
        print("\n[dry-run] no symlinks created.")
        return

    # ---- record split + optionally materialize symlinks ----------------
    # The `id` here is the ORIGINAL npz stem.  The preprocessed feature files
    # are prefixed per corpus (biz196__ / bones9222__), so we also record the
    # feature id so downstream manifest building is unambiguous.
    _feat_prefix = {"biz": "biz196__", "bones": "bones9222__"}
    manifest = {"seed": args.seed, "created_at": datetime.now().isoformat(),
                "counts": {"train": len(train_items), "val": len(val_items),
                           "test": len(test_items)},
                "splits": {}}
    for split_name, items in [("train", train_items), ("val", val_items),
                              ("test", test_items)]:
        recorded = []
        out_dir = filtered / split_name
        if not args.no_symlinks:
            out_dir.mkdir(parents=True, exist_ok=True)
        for corpus, stem in items:
            target = src[(corpus, stem)]
            rec = {"id": stem,
                   "feature_id": _feat_prefix[corpus] + stem,
                   "corpus": corpus,
                   "src": str(target)}
            recorded.append(rec)
            if not args.no_symlinks:
                link = out_dir / f"{stem}.npz"
                if link.is_symlink() or link.exists():
                    link.unlink()
                os.symlink(target.resolve(), link)
        manifest["splits"][split_name] = recorded
        if args.no_symlinks:
            print(f"[split] {split_name}: {len(recorded)} clips (manifest only)")
        else:
            print(f"[write] {out_dir}  ({len(recorded)} symlinks)")

    man_path = filtered / "split_manifest.json"
    with open(man_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[write] {man_path}")
    print("done.")


if __name__ == "__main__":
    main()
