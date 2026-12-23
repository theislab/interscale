"""How identifiable is the DONOR from a graph's mean marker profile?

If a linear classifier on the per-graph mean expression tells donors apart -- in particular donors
of the SAME stage, where disease cannot help -- then a graph model has a donor fingerprint
available that is unrelated to tissue organisation, and with only 2-6 training donors it can fit
the labels by memorising it. That is the suspected cause of the rising val_loss in the chen22 and
damond19 graph_clas sweeps (train loss -> ~0, val loss 3-4x its minimum).

    python scripts/donor_fingerprint.py --dataset damond19
    python scripts/donor_fingerprint.py --dataset chen22

Graphs are built exactly as for training: one per category of each `dataset.sample_key` column
of the resolved registry config. Each column is analysed separately (chen22 has two). Four
checks, all a standardised logistic regression on the per-graph mean of `dataset.layer_key`:

  1. donor, all graphs        -- 5-fold CV over graphs, stratified by donor
  2. donor within each stage  -- same, restricted to one stage's donors (disease cannot help)
  3. stage, random graph CV   -- graphs of one donor land on both sides (leaky)
  4. stage, held-out donors   -- leave-one-donor-out, and the registry's own train/val/test split

The gap between 3 and 4 is what donor identity is worth to a stage classifier; 4 is also a
non-spatial baseline that InterScale should beat.
"""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from interscale.config.registry import resolve_config

REPO = Path(__file__).resolve().parents[1]

# The obs column naming the biological source unit -- donor / patient where one is recorded. Not
# part of the training config, which never needs it.
#   legnini23: no donors; the source unit is the ORGANOID (8; 4 Ctrl, 4 SHH).
#   melton25:  no donor column; the finest recorded source unit is the tissue piece,
#              slide_condition (3 slides x {ND, T1D}). Whether the three pieces of one condition
#              come from one donor or three is not recorded here.
DONOR_KEYS = {
    "chen22": "patient_id",
    "damond19": "case",
    "damond19_imc": "case",
    "legnini23": "organoid",
    "melton25": "slide_condition",
    "vannan25": "patient",
}


def graph_profiles(adata, graph_key, donor_key, label_key, split_key):
    """Per-graph mean expression plus that graph's donor, label and split."""
    x = adata.X
    groups = adata.obs[graph_key].astype(str).to_numpy()
    codes, uniques = pd.factorize(groups)
    # Sparse indicator matrix [graphs x cells] / counts == per-graph mean, without densifying x.
    ind = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(uniques), len(codes)))
    sums = ind @ x
    sums = sums.toarray() if sp.issparse(sums) else np.asarray(sums)
    means = sums / np.asarray(ind.sum(axis=1))

    meta = adata.obs[[donor_key, label_key, split_key]].astype(str).assign(_g=groups).groupby("_g", sort=False)
    n_values = meta.nunique()
    for col in (donor_key, label_key, split_key):
        if (n_values[col] > 1).any():
            raise ValueError(f"{int((n_values[col] > 1).sum())} graphs of '{graph_key}' span several '{col}' values.")
    info = meta.first().loc[uniques]
    return means, info[donor_key].to_numpy(), info[label_key].to_numpy(), info[split_key].to_numpy()


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))


def scores(y_true, y_pred):
    return f"bal.acc {balanced_accuracy_score(y_true, y_pred):.3f}  macro-F1 {f1_score(y_true, y_pred, average='macro'):.3f}"


def stratified_cv(X, y, seed=0):
    """5-fold CV over graphs, stratified by y; folds capped by the rarest class.

    Classes with a single graph cannot be both trained on and tested, so they are dropped.
    Returns ``(y_kept, pred, n_dropped_classes)``, or ``None`` if fewer than two classes remain.
    """
    counts = pd.Series(y).value_counts()
    keep = np.isin(y, counts[counts >= 2].index)
    if keep.sum() == 0 or len(set(y[keep])) < 2:
        return None
    k = int(min(5, counts[counts >= 2].min()))
    pred = cross_val_predict(classifier(), X[keep], y[keep], cv=StratifiedKFold(k, shuffle=True, random_state=seed))
    return y[keep], pred, int((counts < 2).sum())


def cv_result(X, y):
    res = stratified_cv(X, y)
    if res is None:
        return "too few graphs per class"
    y_kept, pred, dropped = res
    note = f"  [{dropped} class(es) with 1 graph dropped]" if dropped else ""
    return scores(y_kept, pred) + note


def analyse(means, donor, label, split, graph_key):
    print(f"\n=== graphs = categories of '{graph_key}': {len(donor)} graphs, {means.shape[1]} features")
    summary = pd.crosstab(pd.Series(label, name="stage"), pd.Series(donor, name="donor"))
    print(summary.to_string())

    n_donors = len(set(donor))
    print(f"\n1. donor from mean profile, all {n_donors} donors        (chance bal.acc {1 / n_donors:.3f})")
    print("   " + cv_result(means, donor))

    print("\n2. donor WITHIN each stage                       (disease cannot help here)")
    for stage in sorted(set(label)):
        m = label == stage
        ds = sorted(set(donor[m]))
        if len(ds) < 2:
            print(f"   {stage:<15} only one donor -- n/a")
            continue
        res = cv_result(means[m], donor[m])
        print(f"   {stage:<15} {len(ds)} donors, {m.sum():4d} graphs  (chance {1 / len(ds):.3f})  {res}")

    n_stages = len(set(label))
    print(f"\n3. stage, random CV over graphs (donor LEAKS)     (chance bal.acc {1 / n_stages:.3f})")
    print("   " + cv_result(means, label))

    print("\n4. stage, donors held out")
    pred = cross_val_predict(classifier(), means, label, groups=donor, cv=LeaveOneGroupOut())
    print("   leave-one-donor-out:      " + scores(label, pred))
    for d in sorted(set(donor)):
        m = donor == d
        print(
            f"      held-out donor {d:<8} ({label[m][0]:<14}) {(pred[m] == label[m]).mean():.2f} of its {m.sum()} graphs correct"
        )
    train = split == "train"
    if train.any() and len(set(label[train])) == n_stages:
        clf = classifier().fit(means[train], label[train])
        for s in ("val", "test"):
            m = split == s
            if m.any():
                print(f"   registry split, train->{s:<5} " + scores(label[m], clf.predict(means[m])))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(DONOR_KEYS))
    parser.add_argument("--task", default="graph_clas")
    parser.add_argument("--layer", default=None, help="layer to use instead of the config's dataset.layer_key")
    args = parser.parse_args()

    cfg = resolve_config(args.dataset, args.task, registry_path=REPO / "config_files/registry.yaml")
    donor_key = DONOR_KEYS[args.dataset]
    layer = args.layer or cfg.dataset.layer_key
    print(f"{args.dataset}: layer '{layer}', label '{cfg.dataset.prediction_obs}', donor '{donor_key}'")

    adata = ad.read_h5ad(cfg.dataset.h5ad_data)
    if layer:
        adata.X = adata.layers[layer]

    for graph_key in cfg.dataset.sample_key:
        analyse(
            *graph_profiles(adata, graph_key, donor_key, cfg.dataset.prediction_obs, cfg.dataset.split_key), graph_key
        )


if __name__ == "__main__":
    main()
