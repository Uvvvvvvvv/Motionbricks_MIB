"""Probe VQVAE codebook compression capacity (tokenizer fidelity).

The stage-2 MaskGIT prior relies on the stage-1 VQVAE being able to compress
motion into discrete latent tokens.  This tool measures that *on the encoder /
quantizer side*, bypassing the keyframe-conditioned decoder entirely, so the
numbers reflect the codebook itself and are NOT contaminated by keyframe
leakage (unlike recon-based metrics).

Run on short windows (default 64 frames = 16 tokens, matching the VQVAE
training crop length max_tokens*4).

Metrics per checkpoint (aggregated over all windows of all clips):
  * perplexity_per_head : mean per-head codebook perplexity
                          (higher is better, up to nb_code_per_head)
  * active_per_head     : unique codes actually used per head
  * usage_pct           : active_per_head / nb_code_per_head * 100
  * quant_rel_err       : ||x_enc - x_quant|| / ||x_enc||  (lower is better;
                          how well the discrete code approximates the
                          continuous latent)

USAGE
=====
    python -m pipeline.tools.probe_vqvae_codebook \\
        --skeleton avatar08body23 \\
        --ckpt out/motionbricks_vqvae_avatar08_body_notp/version_1/checkpoints/model-step=0950000.ckpt \\
        --manifest datasets/motionbricks-avatar08-body/hx_test.manifest.json \\
        --win 64 \\
        --out_json out/motionbricks_vqvae_avatar08_body_notp/version_1/codebook_probe.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from pipeline.tools.export_vqvae_recon_npz import _resolve_path
from pipeline.tools.vqvae_recon_util import load_vqvae_model, normalize_global_motion
from pipeline.train.train import _resolve_repo_paths, resolve_motion_feature_data_folder


@torch.no_grad()
def probe_clip(model, global_motion, device, win):
    pose_net = model.pose_net
    chunk = 2 ** int(model.args["down_t"])
    win = max(chunk, (win // chunk) * chunk)

    gm = global_motion.unsqueeze(0).to(device)
    gm = normalize_global_motion(model, gm)  # RAW on-disk feature -> normalized
    lengths = torch.full([1], gm.shape[1], device=device, dtype=torch.long)
    local = model.motion_rep.dual_rep.global_to_local(
        gm, is_normalized=True, to_normalize=True, lengths=lengths,
    )
    T = int(local.shape[1])

    starts = list(range(0, T - win + 1, win))
    if not starts:
        win = max(chunk, (T // chunk) * chunk)
        starts = [0]

    nh = int(pose_net.quantizer.num_heads)
    per_head_sets = [set() for _ in range(nh)]
    ppls, rels, ntok = [], [], 0

    for s in starts:
        w = local[:, s:s + win]
        x_in = pose_net.extract_feature(
            w, pose_net.encoder_input_feature_mode
        ).permute(0, 2, 1)
        x_enc = pose_net.encoder(x_in)
        x_q, _commit, ppl, mh = pose_net.quantizer(x_enc)
        rel = (torch.norm(x_enc - x_q) / (torch.norm(x_enc) + 1e-8)).item()
        ppls.append(float(ppl))
        rels.append(rel)
        if mh.dim() == 2:
            mh = mh[:, :, None]
        ntok += int(mh.shape[1])
        for h in range(nh):
            per_head_sets[h].update(int(v) for v in mh[0, :, h].tolist())

    return ppls, rels, per_head_sets, len(starts), ntok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skeleton", default="avatar08body23")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--win", type=int, default=64,
                    help="window length in frames (default 64 = 16 tokens, "
                         "matches VQVAE training crop)")
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--try_motionbricks_root", default=None)
    ap.add_argument("--devices", type=int, default=1)
    args = ap.parse_args()

    repo = (Path(args.try_motionbricks_root)
            if args.try_motionbricks_root else _resolve_repo_paths())
    ckpt_path = _resolve_path(args.ckpt, repo)
    manifest_path = _resolve_path(args.manifest, repo)

    with open(manifest_path, encoding="utf-8") as f:
        man = json.load(f)
    feat_folder = resolve_motion_feature_data_folder(man["folder"])
    clips = man["clips"]

    device = torch.device("cuda" if args.devices > 0 and torch.cuda.is_available() else "cpu")
    model, _, _ = load_vqvae_model(repo, args.skeleton, ckpt_path, device)

    nh = int(model.pose_net.quantizer.num_heads)
    nb_per_head = int(model.pose_net.quantizer.nb_code_per_head)

    all_ppls, all_rels = [], []
    agg_sets = [set() for _ in range(nh)]
    total_windows, total_tokens = 0, 0
    per_clip = []

    for clip in clips:
        clip_id = clip["id"]
        npy_path = Path(feat_folder) / f"{clip_id}.npy"
        if not npy_path.exists():
            continue
        motion = torch.from_numpy(np.load(str(npy_path)).astype(np.float32))
        ppls, rels, sets, nwin, ntok = probe_clip(model, motion, device, args.win)
        all_ppls += ppls
        all_rels += rels
        for h in range(nh):
            agg_sets[h] |= sets[h]
        total_windows += nwin
        total_tokens += ntok
        per_clip.append({
            "id": clip_id,
            "T": int(motion.shape[0]),
            "n_windows": nwin,
            "perplexity_per_head": float(np.mean(ppls)) if ppls else None,
            "quant_rel_err": float(np.mean(rels)) if rels else None,
            "active_per_head": [len(s) for s in sets],
        })
        print(f"{clip_id}  T={motion.shape[0]}  win={args.win}  n_win={nwin}  "
              f"ppl/head={np.mean(ppls):.2f}  quant_rel_err={np.mean(rels):.4f}  "
              f"active/head={[len(s) for s in sets]}")

    active_per_head = [len(s) for s in agg_sets]
    mean_active = float(np.mean(active_per_head)) if active_per_head else 0.0
    report = {
        "checkpoint": str(ckpt_path),
        "manifest": str(manifest_path),
        "win_frames": args.win,
        "num_heads": nh,
        "nb_code_per_head": nb_per_head,
        "total_windows": total_windows,
        "total_tokens": total_tokens,
        "perplexity_per_head": float(np.mean(all_ppls)) if all_ppls else None,
        "quant_rel_err": float(np.mean(all_rels)) if all_rels else None,
        "active_per_head": active_per_head,
        "mean_active_per_head": mean_active,
        "usage_pct": 100.0 * mean_active / nb_per_head if nb_per_head else None,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "clips": per_clip,
    }

    out_json = (_resolve_path(args.out_json, repo) if args.out_json
                else ckpt_path.parent.parent / "codebook_probe.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n==== codebook probe ====")
    print(f"ckpt           : {ckpt_path.name}")
    print(f"heads x codes  : {nh} x {nb_per_head}  (nb_code={nb_per_head ** nh})")
    print(f"perplexity/head: {report['perplexity_per_head']:.2f}  (max {nb_per_head})")
    print(f"active/head    : {mean_active:.1f}  ({report['usage_pct']:.2f}% of {nb_per_head})")
    print(f"quant_rel_err  : {report['quant_rel_err']:.4f}  (lower=better)")
    print(f"-> {out_json}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
