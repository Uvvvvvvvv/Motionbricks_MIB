#!/bin/bash
# VQVAE recon on 4 hx test clips (happy / neutral_2 / neutral_5 / surprised)
# for all 4 A/B experiment ckpts.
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

PY="${PY:-python}"
export PYTHONPATH="${TRY_MB}:${PYTHONPATH:-}"

run_one() {
    local key="$1" ckpt="$2"
    local out_dir
    out_dir="$(dirname "${ckpt}")/../recon_hx_test_npz"
    echo ""
    echo "========== ${key} =========="
    echo "ckpt : ${ckpt}"
    echo "out  : ${out_dir}"
    [ -f "${ckpt}" ] || { echo "[ERROR] missing ckpt: ${ckpt}"; return 1; }
    "${PY}" -u -m pipeline.tools.export_vqvae_recon_npz \
        --skeleton avatar08body23 \
        --ckpt "${ckpt}" \
        --manifest "${MANIFEST}" \
        --out_dir "${out_dir}" \
        --devices 1 \
        --copy_gt
}

cd "${TRY_MB}"

# clear previous hx recon outputs
for key in v5 notp c1e8 c256; do
    case "${key}" in
        v5)   out="${TRY_MB}/out/motionbricks_vqvae_avatar08_body/version_1/recon_hx_test_npz" ;;
        notp) out="${TRY_MB}/out/motionbricks_vqvae_avatar08_body_notp/version_1/recon_hx_test_npz" ;;
        c1e8) out="${TRY_MB}/out/motionbricks_vqvae_avatar08_body_c1e8/version_1/recon_hx_test_npz" ;;
        c256) out="${TRY_MB}/out/motionbricks_vqvae_avatar08_body_c256/version_1/recon_hx_test_npz" ;;
    esac
    if [ -d "${out}" ]; then
        echo ">>> remove old ${key} recon: ${out}"
        rm -rf "${out}"
    fi
done

FAIL=0
run_one v5   "${TRY_MB}/out/motionbricks_vqvae_avatar08_body/version_1/checkpoints/model-step=0900000.ckpt" || FAIL=1
run_one notp "${TRY_MB}/out/motionbricks_vqvae_avatar08_body_notp/version_1/checkpoints/model-step=0950000.ckpt" || FAIL=1
run_one c1e8 "${TRY_MB}/out/motionbricks_vqvae_avatar08_body_c1e8/version_1/checkpoints/model-step=0900000.ckpt" || FAIL=1
run_one c256 "${TRY_MB}/out/motionbricks_vqvae_avatar08_body_c256/version_1/checkpoints/model-step=0550000.ckpt" || FAIL=1

echo ""
if [ "${FAIL}" -eq 0 ]; then
    echo "All 4 variants exported (4 clips each)."
else
    echo "Some variants failed."
    exit 1
fi
