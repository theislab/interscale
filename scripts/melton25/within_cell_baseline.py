"""Annotation-free, NON-SPATIAL within-cell baseline for gene-masked reconstruction.

The question a gene-masking model must beat: how well can a cell's *observed* genes predict its
*masked* genes, using no neighbours and no cell-type labels? That is the honest bar for
InterScale's gene arm, and unlike a cell-type-mean baseline it can be computed on any dataset --
including legnini23, whose `cell_type` is SHH distance zones rather than cell types.

Method: conditional Gaussian imputation. With train mean ``mu`` and gene-gene covariance
``S`` (ridge-regularised), a cell whose observed genes are ``O`` and masked genes ``M`` is
predicted as

    x_M_hat = mu_M + S_MO @ inv(S_OO + lam I) @ (x_O - mu_O)

A FIXED gene split is used rather than a per-cell random mask, so one solve serves every cell.
That makes the baseline tractable and, if anything, slightly favourable to it (the model faces a
different random mask per cell). It is therefore a conservative bar: beating it is meaningful,
failing to beat it is not automatically damning.

An earlier, much cruder attempt -- the per-gene mean rescaled by each cell's observed activity --
scored -0.0038, WORSE than the plain global mean (-0.0007), so it was discarded.

    python scripts/melton25/within_cell_baseline.py
    python scripts/melton25/within_cell_baseline.py --h5ad <other.h5ad> --layer log1p_norm
"""

import argparse

import anndata as ad
import numpy as np
import scipy.sparse as sp

H5AD = "/lustre/groups/ml01/projects/2024_spatial_long_range_GT_francesca.drummer/data/melton25_pp.h5ad"


def _dense(matrix):
    return np.asarray(matrix.todense()) if sp.issparse(matrix) else np.asarray(matrix)


def per_gene_r2(pred, true, cols=None):
    """Uniform-average per-gene R2, skipping genes with no variance -- as the training plan does."""
    eps = 1e-8
    var_t = true.var(0)
    ss_res = ((pred - true) ** 2).sum(0)
    ss_tot = var_t * true.shape[0]
    r2 = np.where(var_t > eps, 1 - ss_res / np.maximum(ss_tot, eps), np.nan)
    return float(np.nanmean(r2 if cols is None else r2[cols]))


def main(h5ad=H5AD, layer="log1p_norm", split_key="split_fov", rate=0.5, lam=1e-2, seed=0):
    """Fit the within-cell predictor on train and score it on the val split's masked genes."""
    adata = ad.read_h5ad(h5ad)
    values = adata.layers[layer]
    train = (adata.obs[split_key] == "train").to_numpy()
    val = (adata.obs[split_key] == "val").to_numpy()

    x_train = _dense(values[train]).astype(np.float64)
    x_val = _dense(values[val]).astype(np.float64)
    n_genes = x_train.shape[1]

    rng = np.random.default_rng(seed)
    masked = np.zeros(n_genes, dtype=bool)
    masked[rng.choice(n_genes, int(round(rate * n_genes)), replace=False)] = True
    observed = ~masked

    mu = x_train.mean(0)
    centred = x_train - mu
    cov = centred.T @ centred / len(centred)

    # Solve once: the gene split is fixed, so inv(S_OO) is shared across every cell.
    a = cov[np.ix_(observed, observed)] + lam * np.eye(observed.sum())
    b = cov[np.ix_(observed, masked)]
    weights = np.linalg.solve(a, b)

    pred = np.broadcast_to(mu, x_val.shape).copy()
    pred[:, masked] = mu[masked] + (x_val[:, observed] - mu[observed]) @ weights

    mean_only = np.broadcast_to(mu, x_val.shape)
    print(
        f"{h5ad.split('/')[-1]}  layer={layer}  genes={n_genes}  masked={int(masked.sum())}  "
        f"val cells={x_val.shape[0]:,}  ridge lam={lam}"
    )
    print("\nscored on the MASKED genes only:")
    print(f"  global per-gene mean (no within-cell info) : r2 {per_gene_r2(mean_only, x_val, masked):+.4f}")
    print(f"  WITHIN-CELL conditional Gaussian           : r2 {per_gene_r2(pred, x_val, masked):+.4f}   <- the bar")
    gain = per_gene_r2(pred, x_val, masked) - per_gene_r2(mean_only, x_val, masked)
    print(f"  within-cell co-expression is worth         : {gain:+.4f} r2")
    return per_gene_r2(pred, x_val, masked)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", default=H5AD)
    ap.add_argument("--layer", default="log1p_norm")
    ap.add_argument("--split-key", default="split_fov")
    ap.add_argument("--rate", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=1e-2)
    a = ap.parse_args()
    main(a.h5ad, a.layer, a.split_key, a.rate, a.lam)
