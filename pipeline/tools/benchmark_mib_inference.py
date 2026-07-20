"""Benchmark MIB clip-to-clip inference time / speed.

Measures the deployment-relevant numbers for one MIB bridge (pose+root jointly
generating a 64-frame in-between):

  * model-load time          (build models + load ckpts + init inferencer)
  * cold-start first predict  (includes torch.compile / cuDNN autotune)
  * steady-state predict       (warmup-excluded, CUDA-synced, averaged over N)
      - predict-only:   just inferencer.predict (the model forward)
      - end-to-end:     build_mib_inputs + predict (per-bridge full cost)

Reports per-bridge latency (ms) and throughput (frames/s, bridges/s).

USAGE
=====
    python -m pipeline.tools.benchmark_mib_inference \
        --skeleton avatar08body23 \
        --out_suffix _avatar08_v2 \
        --pose_ckpt out/motionbricks_pose_avatar08_v2/version_1/checkpoints/model-step=0100000.ckpt \
        --root_ckpt out/motionbricks_root_avatar08_v2/version_1/checkpoints/model-step=0200000.ckpt \
        --config pipeline/tools/mib_clip_to_clip_config_64f.json \
        --iters 50 --warmup 10
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.tools.mib_clip_to_clip import (
    NUM_KF,
    _insert_to_num_tokens,
    _resolve_path,
    build_mib_inputs,
    load_clip_features,
    load_inferencer,
    run_mib,
)
from pipeline.train.train import (
    _resolve_repo_paths,
    resolve_motion_feature_data_folder,
)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _predict_once(inferencer, inputs, num_tokens_t, config):
    pred_global, _ = inferencer.predict(*inputs, num_tokens_t, config=config)
    return pred_global


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skeleton", default="avatar08body23")
    ap.add_argument("--out_suffix", default="_avatar08_v2")
    ap.add_argument("--pose_ckpt", required=True)
    ap.add_argument("--root_ckpt", required=True)
    ap.add_argument("--config", default="pipeline/tools/mib_clip_to_clip_config_64f.json")
    ap.add_argument("--try_motionbricks_root", default=None)
    ap.add_argument("--iters", type=int, default=50, help="timed iterations per bridge")
    ap.add_argument("--warmup", type=int, default=10, help="warmup iterations (excluded)")
    ap.add_argument("--max_bridges", type=int, default=3,
                    help="how many bridges from the config to benchmark")
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    repo = Path(args.try_motionbricks_root) if args.try_motionbricks_root else _resolve_repo_paths()
    device = torch.device("cuda" if args.devices > 0 and torch.cuda.is_available() else "cpu")
    pose_ckpt = _resolve_path(args.pose_ckpt, repo)
    root_ckpt = _resolve_path(args.root_ckpt, repo)
    cfg_path = _resolve_path(args.config, repo)
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)

    print(f"device={device}")
    print(f"pose_ckpt={pose_ckpt}")
    print(f"root_ckpt={root_ckpt}")

    # ---- model load timing ----
    _sync(device)
    t0 = time.perf_counter()
    inferencer, pose_conf = load_inferencer(
        repo, args.skeleton, pose_ckpt, root_ckpt, device, out_suffix=args.out_suffix
    )
    _sync(device)
    load_s = time.perf_counter() - t0
    global_rep = inferencer.global_motion_rep
    min_t = int(pose_conf.model.args.min_tokens)
    max_t = int(pose_conf.model.args.max_tokens)
    print(f"[load] inferencer ready in {load_s:.2f}s  (min_tokens={min_t}, max_tokens={max_t})")

    if device.type == "cuda":
        print(f"[gpu] {torch.cuda.get_device_name(0)}")

    # ---- prepare a few real bridge inputs ----
    feat_folder = resolve_motion_feature_data_folder(cfg["feature_folder"])
    if not Path(feat_folder).is_absolute():
        feat_folder = str((repo / feat_folder).resolve())
    clip_feats, clip_meta = {}, {}
    for name, info in cfg["clips"].items():
        feats, meta = load_clip_features(Path(feat_folder), info["id"])
        feats = global_rep.normalize(feats)  # RAW on-disk -> normalized (model contract)
        clip_feats[name] = feats
        clip_meta[name] = meta

    insert = cfg.get("insert_frames", [56])[0]
    num_tokens, actual_total = _insert_to_num_tokens(insert, min_t, max_t)
    num_tokens_t = torch.full([1, 1], num_tokens, dtype=torch.int, device=device)
    config = {
        "num_inference_step": 1,
        "pose_token_sampling_use_argmax": True,
        "skip_ending_target_cond": False,
        "use_constraints_at_decoder": True,
        "allow_pred_out_of_reach_num_tokens": False,
    }
    print(f"[bridge] insert={insert} -> num_tokens={num_tokens}, output_frames={actual_total}")

    bridges = cfg["bridges"][: args.max_bridges]
    # pre-build inputs for predict-only timing
    prebuilt = []
    for br in bridges:
        a, b = br["a"], br["b"]
        inputs = build_mib_inputs(
            global_rep, clip_feats[a], clip_feats[b], br["a_start"], br["b_end"], device
        )
        prebuilt.append((br, inputs))

    # ---- cold start: first predict (compile / autotune included) ----
    br0, inp0 = prebuilt[0]
    _sync(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        _predict_once(inferencer, inp0, num_tokens_t, config)
    _sync(device)
    cold_s = time.perf_counter() - t0
    print(f"[cold] first predict (incl. compile/autotune): {cold_s * 1e3:.1f} ms")

    # ---- warmup ----
    with torch.no_grad():
        for _ in range(args.warmup):
            _predict_once(inferencer, inp0, num_tokens_t, config)
    _sync(device)

    # ---- steady-state predict-only timing (averaged over bridges x iters) ----
    pred_times = []
    with torch.no_grad():
        for _ in range(args.iters):
            for _br, inp in prebuilt:
                _sync(device)
                s = time.perf_counter()
                _predict_once(inferencer, inp, num_tokens_t, config)
                _sync(device)
                pred_times.append((time.perf_counter() - s) * 1e3)  # ms

    # ---- steady-state end-to-end (build_mib_inputs + predict) ----
    e2e_times = []
    with torch.no_grad():
        for _ in range(args.iters):
            for br in bridges:
                a, b = br["a"], br["b"]
                _sync(device)
                s = time.perf_counter()
                inputs = build_mib_inputs(
                    global_rep, clip_feats[a], clip_feats[b], br["a_start"], br["b_end"], device
                )
                _predict_once(inferencer, inputs, num_tokens_t, config)
                _sync(device)
                e2e_times.append((time.perf_counter() - s) * 1e3)

    def stats(xs):
        xs_sorted = sorted(xs)
        return {
            "n": len(xs),
            "mean_ms": statistics.mean(xs),
            "median_ms": statistics.median(xs),
            "std_ms": statistics.pstdev(xs),
            "min_ms": min(xs),
            "p90_ms": xs_sorted[int(0.9 * (len(xs) - 1))],
            "max_ms": max(xs),
        }

    ps = stats(pred_times)
    es = stats(e2e_times)
    fps_pred = actual_total / (ps["mean_ms"] / 1e3)
    fps_e2e = actual_total / (es["mean_ms"] / 1e3)

    print("\n================ MIB inference benchmark ================")
    print(f"device                : {device} "
          f"({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'})")
    print(f"output frames / bridge: {actual_total}  (num_tokens={num_tokens})")
    print(f"model load            : {load_s:.2f} s")
    print(f"cold-start 1st predict: {cold_s*1e3:.1f} ms (one-time)")
    print("--- steady-state PREDICT-ONLY (model forward) ---")
    print(f"  per-bridge latency  : mean {ps['mean_ms']:.2f} ms  median {ps['median_ms']:.2f} "
          f"p90 {ps['p90_ms']:.2f}  min {ps['min_ms']:.2f}  max {ps['max_ms']:.2f}  (n={ps['n']})")
    print(f"  throughput          : {fps_pred:,.0f} frames/s   {1000.0/ps['mean_ms']:.1f} bridges/s")
    print("--- steady-state END-TO-END (build inputs + predict) ---")
    print(f"  per-bridge latency  : mean {es['mean_ms']:.2f} ms  median {es['median_ms']:.2f} "
          f"p90 {es['p90_ms']:.2f}  (n={es['n']})")
    print(f"  throughput          : {fps_e2e:,.0f} frames/s   {1000.0/es['mean_ms']:.1f} bridges/s")
    print("========================================================")

    report = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "output_frames_per_bridge": int(actual_total),
        "num_tokens": int(num_tokens),
        "n_bridges_benchmarked": len(bridges),
        "iters": args.iters,
        "warmup": args.warmup,
        "model_load_s": load_s,
        "cold_start_first_predict_ms": cold_s * 1e3,
        "predict_only": ps,
        "predict_only_frames_per_s": fps_pred,
        "end_to_end": es,
        "end_to_end_frames_per_s": fps_e2e,
        "pose_ckpt": str(pose_ckpt),
        "root_ckpt": str(root_ckpt),
    }
    out_json = args.out_json
    if out_json is None:
        out_json = str(pose_ckpt.parent.parent / "mib_inference_benchmark.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"report -> {out_json}")


if __name__ == "__main__":
    main()
