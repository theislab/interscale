"""Logged metrics must be computed over the whole epoch, not averaged over batches.

Macro-F1, R2 and correlations are not means of per-sample terms, so the mean of their per-batch
values is a different number. The classification case is the chen22 validation set shape (20
control, 11 Mid-AD graphs, unshuffled, batch size 8), where batches hold a single class and the
old batch average scored a constant "always control" predictor 0.583 against a true macro-F1 of
0.392.
"""

import lightning.pytorch as pl
import pytest
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, r2_score
from torch.utils.data import DataLoader, TensorDataset

from interscale.train._trainingplans import MaskedRegressionMetric, TrainingPlan, masked_regression_metrics


class ScriptedModule(nn.Module):
    """Stands in for a BaseModule: returns the predictions it is handed as the batch."""

    def __init__(self, n_output):
        super().__init__()
        self.n_output = n_output
        self.dummy = nn.Parameter(torch.zeros(1))

    def _common_step(self, batch, prediction_task, prediction_level):
        y_pred, y_true = batch
        return None, None, y_pred + 0 * self.dummy, y_true, None, None


def _validate(plan, y_pred, y_true, batch_size):
    loader = DataLoader(TensorDataset(y_pred, y_true), batch_size=batch_size, shuffle=False)
    trainer = pl.Trainer(logger=False, enable_progress_bar=False, enable_model_summary=False, accelerator="cpu")
    return trainer.validate(plan, dataloaders=loader, verbose=False)[0]


def test_val_macro_f1_is_whole_set_value_not_batch_mean():
    y = torch.tensor([0] * 20 + [1] * 11)
    pred = torch.zeros(31, dtype=torch.long)  # always predicts control
    plan = TrainingPlan(
        ScriptedModule(2), "classification", "graph", "CrossEntropy", "cell", 8, None, ["control", "Mid-AD"]
    )

    logged = _validate(plan, nn.functional.one_hot(pred, 2).float(), nn.functional.one_hot(y, 2).float(), 8)

    assert logged["val_f1_macro"] == pytest.approx(f1_score(y, pred, average="macro"), abs=1e-4)  # 0.392
    assert logged["val_f1_control"] == pytest.approx(f1_score(y, pred, average=None)[0], abs=1e-4)
    assert logged["val_f1_Mid-AD"] == pytest.approx(0.0, abs=1e-6)
    assert logged["val_accuracy"] == pytest.approx(20 / 31, abs=1e-4)


def test_val_macro_f1_does_not_depend_on_batch_size():
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 3, (50,), generator=g)
    pred = torch.where(torch.rand(50, generator=g) < 0.6, y, torch.randint(0, 3, (50,), generator=g))
    args = (nn.functional.one_hot(pred, 3).float(), nn.functional.one_hot(y, 3).float())
    values = [
        _validate(
            TrainingPlan(
                ScriptedModule(3), "classification", "graph", "CrossEntropy", "cell", bs, None, ["a", "b", "c"]
            ),
            *args,
            bs,
        )["val_f1_macro"]
        for bs in (2, 7, 50)
    ]
    assert values == pytest.approx([f1_score(y, pred, average="macro")] * 3, abs=1e-4)


def test_val_r2_is_whole_set_value():
    g = torch.Generator().manual_seed(1)
    y_true = torch.randn(40, 5, generator=g)
    y_pred = y_true + 0.5 * torch.randn(40, 5, generator=g)
    plan = TrainingPlan(ScriptedModule(5), "regression", "node", "MSELoss", "cell", 8, None)

    logged = _validate(plan, y_pred, y_true, 8)

    assert logged["val_r2"] == pytest.approx(r2_score(y_true.numpy(), y_pred.numpy()), abs=1e-4)


def test_masked_metric_accumulates_to_the_full_set_value():
    g = torch.Generator().manual_seed(2)
    y_true = torch.randn(60, 6, generator=g)
    y_pred = y_true + 0.3 * torch.randn(60, 6, generator=g)
    mask = torch.rand(60, 6, generator=g) < 0.4

    expected = masked_regression_metrics(y_pred, y_true, mask)
    for name, value in expected.items():
        metric = MaskedRegressionMetric(name, num_outputs=6)
        for i in range(0, 60, 13):  # uneven batches
            metric.update(y_pred[i : i + 13], y_true[i : i + 13], mask[i : i + 13])
        assert metric.compute().item() == pytest.approx(value.item(), abs=1e-5), name
