"""MotionVQVAEModel + a validation_step (train & val loss both visible).

The official `motionbricks.vqvae.models.motion_vqvae.MotionVQVAEModel` has a
`training_step` (which logs each loss under `loss/train_<key>` and returns
`losses["loss"]`) but **no `validation_step`** — the released training script
trains on synthetic data with validation disabled.

To monitor over-fitting we need a val loss.  Rather than copy the ~90-line
`training_step` forward (and risk drift from the official code), this subclass
reuses `training_step` verbatim and just **redirects its `self.log` calls** to
`loss/val_<key>` (epoch-aggregated) while inside `validation_step`.  The
official model file stays byte-for-byte untouched.
"""

import torch

from motionbricks.vqvae.models.motion_vqvae import MotionVQVAEModel


class MotionVQVAEModelWithVal(MotionVQVAEModel):
    """Official MotionVQVAEModel, plus a validation_step for val-loss logging."""

    def validation_step(self, batch, batch_idx):
        # Temporarily wrap self.log so the loss keys emitted by the (reused)
        # training_step are recorded as `loss/val_*` (epoch-averaged) instead of
        # `loss/train_*`.  This gives a faithful val loss using the exact same
        # forward + loss as training.
        orig_log = self.log

        def _val_log(name, value, *args, **kwargs):
            if isinstance(name, str) and "train_" in name:
                name = name.replace("train_", "val_")
            kwargs["on_step"] = False
            kwargs["on_epoch"] = True
            # prog_bar surfaces val loss in the progress bar / metrics
            kwargs.setdefault("prog_bar", name.endswith("val_loss"))
            return orig_log(name, value, *args, **kwargs)

        self.log = _val_log
        try:
            with torch.no_grad():
                out = self.training_step(batch, batch_idx)
        finally:
            self.log = orig_log
        return out
