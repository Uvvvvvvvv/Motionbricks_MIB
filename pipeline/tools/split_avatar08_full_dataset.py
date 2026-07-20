"""Split full Avatar08 corpora into train / val / test manifest definition.

This variant supports:
  - all business196 clips under filtered/business196/196
  - full BONES-SEED Avatar08 npz recursively under avatar08_skeleton_npz

It writes a split definition consumed by build_split_manifests.py.  No symlinks
are created; training reads all feature files from one preprocessed folder.
"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path


NAMED_HX_TEST = [
    "hx__hx_action_happy_1_long_2",
    "hx__hx_action_neutral_2_long_2",
    "hx__hx_action_neutral_2_long_5",
    "hx__hx_action_surprised_2_long_1",
]


def _npz_files(root, recursive, file_list=None):
    if file_list:
        with open(file_list, encoding="utf-8") as f:
            return sorted(Path(line.strip()) for line in f if line.strip())
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"missing data dir: {root}")
    pat = "**/*.npz" if recursive else "*.npz"
    return sorted(p for p in root.glob(pat) if p.is_file())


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
            raise ValueError("relpath ids require id_root")
        rel = npz_path.resolve().relative_to(Path(id_root).resolve()).with_suffix("")
        raw = "__".join(rel.parts)
    else:
        raise ValueError(f"unknown id_mode {id_mode!r}")
    return id_prefix + _sanitize_motion_id(raw)


def _records(files, corpus, feature_prefix, id_mode, id_root):
    out = []
    seen_feature_ids = set()
    for p in files:
        fid = make_motion_id(p, id_prefix=feature_prefix,
                             id_mode=id_mode, id_root=id_root)
        if fid in seen_feature_ids:
            raise RuntimeError(f"duplicate feature_id {fid!r}; use relpath ids")
        seen_feature_ids.add(fid)
        out.append({
            "id": p.stem,
            "feature_id": fid,
            "corpus": corpus,
            "src": str(p),
        })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--biz_root", required=True)
    ap.add_argument("--bones_root", required=True)
    ap.add_argument("--biz_list", default=None,
                    help="optional text file with one business npz path per line")
    ap.add_argument("--bones_list", default=None,
                    help="optional text file with one bones npz path per line")
    ap.add_argument("--out_manifest", required=True)
    ap.add_argument("--biz_feature_prefix", default="biz196__")
    ap.add_argument("--bones_feature_prefix", default="bonesfull__")
    ap.add_argument("--val_ratio", type=float, default=1.0 / 11.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_male_test", type=int, default=3)
    ap.add_argument("--n_female_test", type=int, default=3)
    ap.add_argument("--n_bones_test", type=int, default=4)
    args = ap.parse_args()

    biz_root = Path(args.biz_root)
    bones_root = Path(args.bones_root)
    biz_files = _npz_files(biz_root, recursive=False, file_list=args.biz_list)
    bones_files = _npz_files(bones_root, recursive=True, file_list=args.bones_list)
    if not biz_files or not bones_files:
        raise RuntimeError(f"empty corpus: biz={len(biz_files)} bones={len(bones_files)}")

    biz_recs = _records(biz_files, "biz", args.biz_feature_prefix,
                        id_mode="stem", id_root=None)
    bones_recs = _records(bones_files, "bones", args.bones_feature_prefix,
                          id_mode="relpath", id_root=bones_root)

    rng = random.Random(args.seed)
    biz_by_stem = {r["id"]: r for r in biz_recs}
    missing = [h for h in NAMED_HX_TEST if h not in biz_by_stem]
    if missing:
        raise RuntimeError(f"named hx test clips missing from {biz_root}: {missing}")

    male = sorted((r for r in biz_recs if r["id"].startswith("male__")),
                  key=lambda r: r["id"])
    female = sorted((r for r in biz_recs if r["id"].startswith("female__")),
                    key=lambda r: r["id"])
    if len(male) < args.n_male_test or len(female) < args.n_female_test:
        raise RuntimeError("not enough male/female business clips for test split")
    if len(bones_recs) < args.n_bones_test:
        raise RuntimeError("not enough bones clips for test split")

    test = [biz_by_stem[h] for h in NAMED_HX_TEST]
    test += rng.sample(male, args.n_male_test)
    test += rng.sample(female, args.n_female_test)
    test += rng.sample(bones_recs, args.n_bones_test)
    test_ids = {r["feature_id"] for r in test}

    pool = [r for r in (biz_recs + bones_recs) if r["feature_id"] not in test_ids]
    rng.shuffle(pool)
    n_val = round(len(pool) * args.val_ratio)
    val = sorted(pool[:n_val], key=lambda r: r["feature_id"])
    train = sorted(pool[n_val:], key=lambda r: r["feature_id"])
    test = sorted(test, key=lambda r: r["feature_id"])

    manifest = {
        "seed": args.seed,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": {
            "biz_root": str(biz_root),
            "bones_root": str(bones_root),
            "biz_feature_prefix": args.biz_feature_prefix,
            "bones_feature_prefix": args.bones_feature_prefix,
            "bones_id_mode": "relpath",
        },
        "counts": {
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "business_total": len(biz_recs),
            "bones_total": len(bones_recs),
        },
        "splits": {
            "train": train,
            "val": val,
            "test": test,
        },
    }

    out_path = Path(args.out_manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print("=" * 72)
    print("Avatar08 full dataset split")
    print("=" * 72)
    print(f"business clips : {len(biz_recs)}")
    print(f"bones clips    : {len(bones_recs)}")
    print(f"TRAIN          : {len(train)}")
    print(f"VAL            : {len(val)}")
    print(f"TEST           : {len(test)}")
    print(f"[write] {out_path}")


if __name__ == "__main__":
    main()
