"""Best-epoch selection must ignore the LR warm-up.

The monitored metric is scripted per epoch so the test controls exactly where the peaks are: the
global maximum sits inside the warm-up (as in chen22 sweep qbmsh55r, where 77/90 runs peaked
there), and a smaller post-warm-up peak follows. Both callbacks must pick the latter.
"""

import lightning.pytorch as pl
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from interscale.train._utils import PostWarmupEarlyStopping, PostWarmupModelCheckpoint

WARMUP = 3
#                0     1     2    | 3     4     5     6     7     8     9
SCRIPTED_F1 = [0.99, 0.50, 0.40, 0.30, 0.60, 0.70, 0.65, 0.55, 0.50, 0.45]


class ScriptedMetricModule(pl.LightningModule):
    def __init__(self, values):
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)
        self.values = values

    def training_step(self, batch, batch_idx):
        return self.layer(batch[0]).sum()

    def validation_step(self, batch, batch_idx):
        self.log("val_f1_macro", self.values[self.current_epoch], on_epoch=True)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.0)


def _loader():
    return DataLoader(TensorDataset(torch.ones(2, 1)), batch_size=2)


def _fit(tmp_path, start_epoch, patience=2, max_epochs=len(SCRIPTED_F1)):
    ckpt = PostWarmupModelCheckpoint(
        start_epoch=start_epoch, dirpath=tmp_path, filename="m", monitor="val_f1_macro", mode="max", save_top_k=1
    )
    es = PostWarmupEarlyStopping(start_epoch=start_epoch, monitor="val_f1_macro", mode="max", patience=patience)
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        callbacks=[ckpt, es],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        accelerator="cpu",
    )
    trainer.fit(ScriptedMetricModule(SCRIPTED_F1), _loader(), _loader())
    return trainer, ckpt, es


def test_checkpoint_skips_warmup_peak(tmp_path):
    _, ckpt, _ = _fit(tmp_path, start_epoch=WARMUP)
    assert float(ckpt.best_model_score) == pytest.approx(0.70)
    assert torch.load(ckpt.best_model_path, weights_only=False)["epoch"] == 5


def test_early_stopping_counts_patience_from_post_warmup_best(tmp_path):
    # Post-warm-up best is epoch 5; patience 2 -> stops after epoch 7. Had the warm-up peak at
    # epoch 0 set the best score, nothing after it would ever improve on 0.99 and it would stop
    # after epoch WARMUP + 1, before the 0.70 at epoch 5 was ever seen.
    trainer, _, es = _fit(tmp_path, start_epoch=WARMUP)
    assert float(es.best_score) == pytest.approx(0.70)
    assert trainer.current_epoch == 8  # epochs 0..7 ran


def test_start_epoch_zero_is_plain_lightning_behaviour(tmp_path):
    _, ckpt, _ = _fit(tmp_path, start_epoch=0, patience=100)
    assert float(ckpt.best_model_score) == pytest.approx(0.99)
