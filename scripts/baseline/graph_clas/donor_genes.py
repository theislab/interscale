"""Which genes make the donor identifiable from a graph's mean expression profile?

    python scripts/donor_genes.py --dataset melton25 --layer log1p

Companion to scripts/donor_fingerprint.py (same graphs, same donor keys). Two analyses:

1. Per-gene donor effect. For every gene, the fraction of variance of the per-graph mean that is
   explained by the donor (eta^2), computed AFTER subtracting each condition's mean -- so a gene
   that only separates the conditions does not count as fingerprint; what is left is how much
   donors of the SAME condition differ. Ranked, and written to
   results/donor_genes/<dataset>_<layer>.csv together with the gene's mean level and the raw
   (condition-not-removed) eta^2.

2. How concentrated is it? Donor identification (5-fold CV balanced accuracy, logistic regression
   as in donor_fingerprint.py) after REMOVING the top-k genes of that ranking, and using ONLY the
   top-k genes. If removing a handful of genes kills identifiability, the fingerprint is a few
   genes; if accuracy barely moves, it is spread across the panel.
"""

import argparse
import importlib.util
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from interscale.config.registry import resolve_config

REPO = Path(__file__).resolve().parents[1]
OUT = Path("/lustre/groups/ml01/projects/2024_spatial_long_range_GT_francesca.drummer/results/donor_genes")

# Reuse the graph construction, classifier and donor keys, so both scripts see the same graphs.
_spec = importlib.util.spec_from_file_location("donor_fingerprint", REPO / "scripts/donor_fingerprint.py")
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)


def eta_squared(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Per column: between-group sum of squares / total sum of squares."""
    centred = values - values.mean(axis=0)
    ss_tot = (centred**2).sum(axis=0)
    ss_between = np.zeros(values.shape[1])
    for g in np.unique(groups):
        m = groups == g
        ss_between += m.sum() * centred[m].mean(axis=0) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ss_tot > 0, ss_between / ss_tot, 0.0)


def donor_accuracy(X, donor):
    res = fp.stratified_cv(X, donor)
    if res is None:
        return np.nan
    y, pred, _ = res
    return fp.balanced_accuracy_score(y, pred)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(fp.DONOR_KEYS))
    parser.add_argument("--layer", default=None)
    parser.add_argument("--graph_key", default=None, help="default: the config's last sample_key column")
    args = parser.parse_args()

    cfg = resolve_config(args.dataset, "graph_clas", registry_path=REPO / "config_files/registry.yaml")
    layer = args.layer or cfg.dataset.layer_key
    graph_key = args.graph_key or cfg.dataset.sample_key[-1]
    donor_key = fp.DONOR_KEYS[args.dataset]

    adata = ad.read_h5ad(cfg.dataset.h5ad_data)
    if layer:
        adata.X = adata.layers[layer]
    genes = np.asarray(adata.var_names)
    means, donor, label, _ = fp.graph_profiles(
        adata, graph_key, donor_key, cfg.dataset.prediction_obs, cfg.dataset.split_key
    )
    n_donors = len(set(donor))
    print(f"{args.dataset} / {layer}: {len(donor)} graphs of '{graph_key}', {len(genes)} genes, {n_donors} donors")

    # Remove each condition's mean, so what remains is variation among donors of the same condition.
    resid = means.copy()
    for c in np.unique(label):
        resid[label == c] -= resid[label == c].mean(axis=0)
    table = pd.DataFrame(
        {
            "gene": genes,
            "eta2_donor_within_condition": eta_squared(resid, donor),
            "eta2_donor_raw": eta_squared(means, donor),
            "eta2_condition": eta_squared(means, label),
            "mean_level": means.mean(axis=0),
        }
    ).sort_values("eta2_donor_within_condition", ascending=False, ignore_index=True)

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{args.dataset}_{layer}.csv"
    table.to_csv(out, index=False)
    print(f"wrote {out}\n")
    print("top 25 genes by donor effect within condition:")
    print(table.head(25).round(3).to_string(index=False))

    q = table.eta2_donor_within_condition
    print(
        f"\nwithin-condition donor eta^2 over all genes: median {q.median():.3f}, "
        f"genes > 0.5: {(q > 0.5).sum()}, > 0.8: {(q > 0.8).sum()} of {len(q)}"
    )
    rho = pd.Series(q.values).corr(pd.Series(table.mean_level.values), method="spearman")
    print(f"spearman(donor effect, mean level) = {rho:.2f}  (strongly positive -> mostly highly expressed genes)")

    order = table.gene.to_numpy()
    idx = {g: i for i, g in enumerate(genes)}
    print(f"\ndonor identification (bal.acc, chance {1 / n_donors:.3f}) vs top-k donor genes:")
    print(f"   {'k':>5}  {'without top-k':>14}  {'only top-k':>11}")
    print(f"   {0:>5}  {donor_accuracy(means, donor):>14.3f}  {'':>11}")
    for k in [1, 5, 10, 25, 50, 100, 200]:
        if k >= len(genes):
            break
        top = [idx[g] for g in order[:k]]
        rest = [idx[g] for g in order[k:]]
        print(
            f"   {k:>5}  {donor_accuracy(means[:, rest], donor):>14.3f}  {donor_accuracy(means[:, top], donor):>11.3f}"
        )


if __name__ == "__main__":
    main()
