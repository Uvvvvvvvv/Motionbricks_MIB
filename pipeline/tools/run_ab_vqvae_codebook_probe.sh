#!/bin/bash
# Probe codebook compression capacity for all 4 A/B VQVAE ckpts (short windows).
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
WIN="${WIN:-64}"

PY="${PY:-python}"
export PYTHONPATH="${TRY_MB}:${PYTHONPATH:-}"

run_one() {
    local key="$1" ckpt="$2"
    local out_json
    out_json="$(dirname "${ckpt}")/../codebook_probe.json"
    echo ""
    echo "========== ${key} =========="
    echo "ckpt : ${ckpt}"
    [ -f "${ckpt}" ] || { echo "[ERROR] missing ckpt: ${ckpt}"; return 1; }
    "${PY}" -u -m pipeline.tools.probe_vqvae_codebook \
        --skeleton avatar08body23 \
        --ckpt "${ckpt}" \
        --manifest "${MANIFEST}" \
        --win "${WIN}" \
        --out_json "${out_json}" \
        --devices 1
}

cd "${TRY_MB}"
V5="${TRY_MB}/out/motionbricks_vqvae_avatar08_body/version_1/checkpoints/model-step=0900000.ckpt"
NOTP="${TRY_MB}/out/motionbricks_vqvae_avatar08_body_notp/version_1/checkpoints/model-step=0950000.ckpt"
C1E8="${TRY_MB}/out/motionbricks_vqvae_avatar08_body_c1e8/version_1/checkpoints/model-step=0900000.ckpt"
C256="${TRY_MB}/out/motionbricks_vqvae_avatar08_body_c256/version_1/checkpoints/model-step=0550000.ckpt"

FAIL=0
for pair in "v5|${V5}" "notp|${NOTP}" "c1e8|${C1E8}" "c256|${C256}"; do
    run_one "${pair%%|*}" "${pair#*|}" || FAIL=1
done

echo ""
if [ "${FAIL}" -eq 0 ]; then
    echo "All codebook probes done."
else
    echo "Some probes failed."
    exit 1
fi
