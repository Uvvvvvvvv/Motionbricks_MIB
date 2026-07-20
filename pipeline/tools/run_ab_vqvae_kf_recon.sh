#!/bin/bash
# Keyframe-conditioned VQVAE recon on the 4 hx clips, for all 4 A/B ckpts.
# Two experiments per ckpt:
#   every8  : a GT keyframe every 8 frames (dense, like training density)
#   bound5  : first 5 + last 5 frames as GT keyframes, middle generated
set -uo pipefail

if [ -d "/apdcephfs/motiongen/apdcephfs_cq11/share_4502729/uviwang/try_motionbricks" ]; then
    PREFIX="/apdcephfs/motiongen"
elif [ -d "/apdcephfs_cq11/share_4502729/uviwang/try_motionbricks" ]; then
    PREFIX=""
elif [ -d "/apdcephfs/share_4502729/apdcephfs_cq11/share_4502729/uviwang/try_motionbricks" ]; then
    PREFIX="/apdcephfs/share_4502729"
else
    echo "[ERROR] cannot find try_motionbricks"; exit 1
fi
TRY_MB="${PREFIX}/apdcephfs_cq11/share_4502729/uviwang/try_motionbricks"
MANIFEST="${MANIFEST:-${TRY_MB}/datasets/motionbricks-avatar08-body/hx_test.manifest.json}"
EVERY_N="${EVERY_N:-8}"
N_BOUND="${N_BOUND:-5}"

PY="${PY:-python}"
export PYTHONPATH="${TRY_MB}:${PYTHONPATH:-}"

run_one() {
    local key="$1" ckpt="$2" mode="$3" tag="$4"
    local out_dir
    out_dir="$(dirname "${ckpt}")/../recon_hx_kf_${tag}"
    echo ""
    echo "========== ${key} / ${tag} (${mode}) =========="
    echo "ckpt : ${ckpt}"
    echo "out  : ${out_dir}"
    [ -f "${ckpt}" ] || { echo "[ERROR] missing ckpt: ${ckpt}"; return 1; }
    rm -rf "${out_dir}"
    "${PY}" -u -m pipeline.tools.export_vqvae_kf_recon \
        --skeleton avatar08body23 \
        --ckpt "${ckpt}" \
        --manifest "${MANIFEST}" \
        --kf_mode "${mode}" \
        --every_n "${EVERY_N}" \
        --n_bound "${N_BOUND}" \
        --out_dir "${out_dir}" \
        --devices 1 \
        --copy_gt
}

cd "${TRY_MB}"
V5="${TRY_MB}/out/motionbricks_vqvae_avatar08_body/version_1/checkpoints/model-step=0900000.ckpt"
NOTP="${TRY_MB}/out/motionbricks_vqvae_avatar08_body_notp/version_1/checkpoints/model-step=0950000.ckpt"
C1E8="${TRY_MB}/out/motionbricks_vqvae_avatar08_body_c1e8/version_1/checkpoints/model-step=0900000.ckpt"
C256="${TRY_MB}/out/motionbricks_vqvae_avatar08_body_c256/version_1/checkpoints/model-step=0550000.ckpt"

FAIL=0
for pair in "v5|${V5}" "notp|${NOTP}" "c1e8|${C1E8}" "c256|${C256}"; do
    key="${pair%%|*}"
    ckpt="${pair#*|}"
    run_one "${key}" "${ckpt}" everyN  "every${EVERY_N}" || FAIL=1
    run_one "${key}" "${ckpt}" boundary "bound${N_BOUND}" || FAIL=1
done

echo ""
if [ "${FAIL}" -eq 0 ]; then
    echo "All keyframe-recon variants exported."
else
    echo "Some variants failed."
    exit 1
fi
