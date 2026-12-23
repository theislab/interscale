"""Constant-predictor baselines and mask-fill safety for one (layer, split) pair.

Every reconstruction number in ``records/melton25/*/RECORD.md`` is read against the constant
per-gene TRAIN-mean predictor, so that number has to be measured on the exact layer and split a
sweep will run on -- it is the zero point of ``r2`` and therefore the calibration guard
``scripts/rank_loss_sweep.py --guard`` takes. It is NOT transferable between layers: the same
cells under ``log1p_norm`` and under ``log1p_slide_fov_z`` are different regression targets.

The script also answers the question that decides whether a layer can be a reconstruction target
at all: **is the mask fill outside the layer's range?** ``tl.masking`` writes
``cfg.dataset.mask_value`` into masked positions, and a fill that collides with real measurements
makes the corruption invisible -- the failure CLAUDE.md records for a zero fill on ``log1p_norm``.
The donor-normalised layers are centred, so the production fill of -1 sits *inside* them and a
layer-specific fill has to be chosen; the table this prints is how that choice is justified.

Metrics match ``train/_trainingplans.py``: ``r2`` is per-gene with a uniform average over genes
(``torchmetrics.R2Score(multioutput="uniform_average")``), ``cosine_similarity`` is the mean over
cells of the per-cell cosine, ``concordance_corr`` is the mean over genes.

    python scripts/melton25/const_baseline.py --layer log1p_slide_fov_z
    python scripts/melton25/const_baseline.py --layer log1p_norm --split-key split_fov
"""

import argparse

import anndata as ad
import numpy as np
import scipy.sparse as sp

H5AD = "/lustre/groups/ml01/projects/2024_spatial_long_range_GT_francesca.drummer/data/melton25_pp.h5ad"

# Fills worth checking against a layer's support. -1 is the production value (tl.masking.
# MASK_VALUE); 0 is the pre-2026 value CLAUDE.md rejects; the rest are candidates for a centred
# layer, where both of those collide with real measurements.
CANDIDATE_FILLS = (0.0, -1.0, -2.0, -5.0, -6.0, -10.0)

EPS = 1e-8


def _dense(matrix):
    return np.asarray(matrix.todense()) if sp.issparse(matrix) else np.asarray(matrix)


def per_gene_r2(pred, true):
    """Per-gene R2 with a uniform average over genes, skipping genes with no val variance."""
    var_t = true.var(0)
    ss_res = ((pred - true) ** 2).sum(0)
    ss_tot = var_t * true.shape[0]
    r2 = np.where(var_t > EPS, 1 - ss_res / np.maximum(ss_tot, EPS), np.nan)
    return float(np.nanmean(r2))


def per_gene_concordance(pred, true):
    """Mean over genes of Lin's concordance. A constant predictor scores 0 by construction."""
    mean_p, mean_t = pred.mean(0), true.mean(0)
    var_p, var_t = pred.var(0), true.var(0)
    cov = ((pred - mean_p) * (true - mean_t)).mean(0)
    ccc = np.where(var_t > EPS, 2 * cov / (var_p + var_t + (mean_p - mean_t) ** 2 + EPS), np.nan)
    return float(np.nanmean(ccc))


def per_cell_cosine(pred, true):
    """Mean over cells of the per-cell cosine similarity."""
    num = (pred * true).sum(1)
    den = np.linalg.norm(pred, axis=1) * np.linalg.norm(true, axis=1)
    return float(np.mean(np.where(den > EPS, num / np.maximum(den, EPS), 0.0)))


def score(pred, true):
    return {
        "r2": per_gene_r2(pred, true),
        "concordance": per_gene_concordance(pred, true),
        "cosine": per_cell_cosine(pred, true),
        "mse": float(((pred - true) ** 2).mean()),
    }


def main(h5ad=H5AD, layer="log1p_norm", split_key="split_fov"):
    """Print the layer's support, the fill-collision table, and the constant-predictor scores."""
    adata = ad.read_h5ad(h5ad)
    values = adata.layers[layer] if layer else adata.X
    train = (adata.obs[split_key] == "train").to_numpy()
    val = (adata.obs[split_key] == "val").to_numpy()

    x_train = _dense(values[train]).astype(np.float64)
    x_val = _dense(values[val]).astype(np.float64)
    n_entries = values.shape[0] * values.shape[1]

    print(f"{h5ad.split('/')[-1]}  layer={layer}  split_key={split_key}")
    print(f"  cells  train {int(train.sum()):,}   val {int(val.sum()):,}   genes {x_val.shape[1]}")

    # --- layer support and mask-fill safety ----------------------------------------------------
    flat_min = float(min(x_train.min(), x_val.min()))
    flat_max = float(max(x_train.max(), x_val.max()))
    zeros = float((_dense(values) == 0).mean())
    print(f"\n  range over train+val : [{flat_min:+.4f}, {flat_max:+.4f}]   exact zeros {zeros:.2%}")
    print("\n  mask-fill collision (fraction of ALL entries at or below the fill):")
    whole = _dense(values)
    for fill in CANDIDATE_FILLS:
        frac = float((whole <= fill).mean())
        verdict = "SAFE (outside range)" if fill < flat_min else f"COLLIDES ({frac:.3%} of entries)"
        print(f"    fill {fill:+6.1f}  {verdict}")
    del whole

    # --- the constant predictors ---------------------------------------------------------------
    mu = x_train.mean(0)
    rows = [
        ("constant per-gene TRAIN MEAN", np.broadcast_to(mu, x_val.shape)),
        ("constant ZERO", np.zeros_like(x_val)),
    ]
    print(
        f"\n  per-gene train mean: |mu| = {np.linalg.norm(mu):.4f}   "
        f"mean {mu.mean():+.4f}   max |mu_g| {np.abs(mu).max():.4f}"
    )
    print("\n  predictor                       r2         concordance   cosine     mse")
    for name, pred in rows:
        s = score(np.ascontiguousarray(pred), x_val)
        print(f"    {name:<28}  {s['r2']:+.4f}     {s['concordance']:+.4f}      {s['cosine']:+.4f}   {s['mse']:.4f}")
    print(f"\n  entries in layer: {n_entries:,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", default=H5AD)
    ap.add_argument("--layer", default="log1p_norm")
    ap.add_argument("--split-key", default="split_fov")
    a = ap.parse_args()
    main(a.h5ad, a.layer, a.split_key)
