"""Shared helpers: load VQVAE ckpt and reconstruct local motion features."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from omegaconf import open_dict

from motionbricks.helper.data_training_util import extract_feature_from_motion_rep
from pipeline.train.train import (
    _SUFFIX_BY_SKELETON,
    build_model,
    load_hparams,
    resolve_motion_feature_data_folder,
)
from motionbricks.helper.pl_util import load_motion_rep


def load_vqvae_model(repo: Path, skeleton: str, ckpt_path: Path, device: torch.device):
    ckpt_path = Path(ckpt_path).resolve()
    version_dir = ckpt_path.parent.parent
    hparams_path = version_dir / "hparams.yaml"
    if hparams_path.exists():
        from omegaconf import OmegaConf
        conf = OmegaConf.load(str(hparams_path))
        with open_dict(conf):
            rel_skel = str(conf.skeleton.folder)
            if not rel_skel.startswith("/"):
                conf.skeleton.folder = str(version_dir / "skeleton")
            rel_stats = str(conf.motion_rep.stats.folder)
            if not rel_stats.startswith("/"):
                conf.motion_rep.stats.folder = str(version_dir / "stats" / "motion")
            conf.data.folder = resolve_motion_feature_data_folder(str(conf.data.folder))
    else:
        suffix = _SUFFIX_BY_SKELETON[skeleton]
        conf, version_dir = load_hparams(repo, "vqvae", max_steps=100000, suffix=suffix)
        with open_dict(conf):
            conf.data.folder = resolve_motion_feature_data_folder(str(conf.data.folder))
    motion_rep = load_motion_rep(conf)
    model = build_model(conf, motion_rep, want_val=False)
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state = ckpt["state_dict"]
    # token_predictor is train-only; ckpt/model may differ on notp vs v5
    missing, unexpected = model.load_state_dict(state, strict=False)
    skip_prefix = "_token_predictor."
    unexpected = [k for k in unexpected if not k.startswith(skip_prefix)]
    missing = [k for k in missing if not k.startswith(skip_prefix)]
    if unexpected:
        print(f"[warn] unexpected ckpt keys (ignored): {unexpected[:8]}")
    if missing:
        print(f"[warn] missing ckpt keys (random init): {missing[:8]}")
    model.eval().to(device)
    return model, conf, version_dir


def normalize_global_motion(model, global_motion: torch.Tensor) -> torch.Tensor:
    """Normalize a RAW global motion feature with the SAME global-rep stats the
    model un-normalizes with (exact inverse of model.global_motion_rep.unnormalize).

    On-disk avatar08 features are RAW; the MotionBricks model consumes NORMALIZED
    motion (forward calls global_to_local/change_first_heading with
    is_normalized=True).  Every place that loads raw features and feeds the model
    MUST normalize first, mirroring the training dataloader's normalization.
    """
    return model.global_motion_rep.stats.normalize(global_motion)


def _align_length(global_motion: torch.Tensor, chunk: int) -> Tuple[torch.Tensor, int]:
    t_len = int(global_motion.shape[0])
    pad = (chunk - (t_len % chunk)) % chunk
    if pad == 0:
        return global_motion, 0
    tail = global_motion[-1:].repeat(pad, 1)
    return torch.cat([global_motion, tail], dim=0), pad


@torch.no_grad()
def reconstruct_local_features(
    model,
    global_motion: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, int]:
    """VQVAE recon in local motion-rep space. Returns [T, D_local], pad_count."""
    chunk = 2 ** int(model.args["down_t"])
    gm, pad = _align_length(global_motion, chunk)
    gm = gm.unsqueeze(0).to(device)
    gm = normalize_global_motion(model, gm)  # RAW on-disk feature -> normalized
    lengths = torch.full([1], gm.shape[1], device=device, dtype=torch.long)

    local_motions = model.motion_rep.dual_rep.global_to_local(
        gm, is_normalized=True, to_normalize=True, lengths=lengths,
    )
    external_cond = extract_feature_from_motion_rep(
        local_motions,
        model.pose_net.motion_rep,
        model.pose_net.decoder_external_cond_feature_mode,
    )
    b, f = local_motions.shape[:2]
    has_target_cond = torch.zeros(b, f, dtype=torch.bool, device=device)
    target_cond = torch.zeros_like(local_motions)

    out = model.pose_net(
        local_motions,
        target_cond=target_cond,
        has_target_cond=has_target_cond,
        external_cond=external_cond,
    )
    recon = out["recon_state"][0]
    if pad > 0:
        recon = recon[:-pad]
    return recon, pad


@torch.no_grad()
def reconstruct_local_features_kf(
    model,
    global_motion: torch.Tensor,
    device: torch.device,
    kf_indices,
) -> Tuple[torch.Tensor, int, list]:
    """VQVAE recon WITH keyframe conditioning, matching training_step.

    During training the decoder always sees a few GT keyframes via
    `sample_keyframes` (target_cond = masked GT local motions, has_target_cond =
    bool mask, external_cond last channel = keyframe-presence flag).  This
    reproduces that at inference: `kf_indices` are GT frame indices (real,
    unpadded frame space) handed to the decoder as anchors.
    """
    chunk = 2 ** int(model.args["down_t"])
    t_real = int(global_motion.shape[0])
    gm, pad = _align_length(global_motion, chunk)
    gm = gm.unsqueeze(0).to(device)
    gm = normalize_global_motion(model, gm)  # RAW on-disk feature -> normalized
    lengths = torch.full([1], gm.shape[1], device=device, dtype=torch.long)

    local_motions = model.motion_rep.dual_rep.global_to_local(
        gm, is_normalized=True, to_normalize=True, lengths=lengths,
    )
    t_pad = local_motions.shape[1]

    kf = sorted({int(i) for i in kf_indices if 0 <= int(i) < t_real})
    has_target_cond = torch.zeros(1, t_pad, dtype=torch.bool, device=device)
    if kf:
        has_target_cond[0, torch.tensor(kf, device=device)] = True
    # masked GT keyframes (non-keyframe frames zeroed) == sample_keyframes output
    target_cond = local_motions * has_target_cond[:, :, None].float()

    external_cond = extract_feature_from_motion_rep(
        local_motions,
        model.pose_net.motion_rep,
        model.pose_net.decoder_external_cond_feature_mode,
    ).clone()
    # last channel carries keyframe-presence flag (matches training)
    external_cond[:, :, -1] = has_target_cond.float()

    out = model.pose_net(
        local_motions,
        target_cond=target_cond,
        has_target_cond=has_target_cond,
        external_cond=external_cond,
    )
    recon = out["recon_state"][0]
    if pad > 0:
        recon = recon[:-pad]
    return recon, pad, kf


@torch.no_grad()
def local_features_to_body_rotations(
    model,
    local_features: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inverse local features -> (local_rot_mats [T,J,3,3], root_pos [T,3])."""
    lf = local_features.unsqueeze(0).to(device)
    inv = model.local_motion_rep.inverse(
        lf,
        is_normalized=True,
        return_quat=False,
        return_all=False,
        joint_positions_from="global_rot_data",
        run_fk=True,
    )
    return inv["local_joint_rots"][0], inv["root_pos"][0]
