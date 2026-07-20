# Avatar08 v2 load-side artifacts

This tree ships the small files needed to reconstruct / continue training
with Avatar08 v2 models. **Checkpoint weights (`.ckpt`) are not included.**

Each stage directory has:
- `hparams.yaml`
- `skeleton/`
- `stats/motion/` (`mean.npy` / `std.npy`)

## Namespaces

### `avatar08_v2` (full data)
- `vqvae/` — stage-1 tokenizer config/stats
- `pose/` — MaskGIT prior config/stats
- `root/` — root model config/stats

### `avatar08_v2_filtered`
- `vqvae/` — metadata only; filtered pose/root reuse the **full** v2 VQVAE
- `pose/` / `root/` — filtered-data stage-2/3 configs

Point local checkpoints at the matching `out/motionbricks_*_avatar08_v2*/version_1/checkpoints/` paths on Ceph, or place your own `.ckpt` under each stage's `checkpoints/` folder.
