"""Background-filtered, noise-aware donor normalisation; written to <name>_pp_bg.h5ad.

    python scripts/preprocess_noise_aware.py --dataset melton25
    python scripts/preprocess_noise_aware.py --dataset vannan25 --min_detection 0.01

Why: the per-donor z-score (`log1p_donor_z`, scripts/preprocess_donor_scaled.py) divides every gene
by its within-donor SD. For genes at background that SD is counting noise, so the z-score inflates
noise to the scale of real signal, and because background differs between donors the classifier
can still recognise the donor from it -- in melton25 the top "donor genes" of log1p_donor_z were
negative probes and lowly expressed genes (scripts/donor_genes.py).

Steps
  1. Drop the negative probes / blank codewords as features (kept only as the noise reference).
  2. Keep a gene only if it is expressed above background in at least --min_donor_frac of donors,
     tested per donor (interscale.pp.background_filter):
       with probes    mean raw count per cell >= --fold x that donor's per-probe background
       without        detected in >= --min_detection of the donor's cells
  3. log1p of normalize_total, with size factors from ALL real genes (probes excluded), so the
     filter does not change the library sizes.
  4. Noise-aware per-donor scaling (interscale.pp.donor_robust_scale with sd_floor):
       with probes    each donor's SD floor = the --noise_quantile of its negative probes' SDs,
                      transformed exactly like the genes -- the SD a gene has from noise alone
       without        SD floor at the --sd_floor_q quantile of the donor's gene SDs (default 0.5,
                      vs 0.1 before), the best available proxy without a noise reference

Layers written (kept genes only):
  counts          raw counts
  log1p           step 3
  log1p_donor_z   step 4, noise-aware robust z-score per donor
  log1p_donor_c   centred per donor only, no scaling -- removes the donor mean without amplifying
                  anything; the conservative comparison arm
var: the filter table (frac_donors_pass, mean, detection); uns["noise_aware_preprocessing"]: all
parameters, the per-donor background and noise floors, and the dropped genes.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

from interscale.pp import background_filter, donor_robust_scale, negative_probe_mask, probe_noise_sd

DATA = Path("/lustre/groups/ml01/projects/2024_spatial_long_range_GT_francesca.drummer/data")

# input (must carry raw counts), counts layer, donor column
DATASETS = {
    # No donor column; slide_condition is the finest recorded source unit.
    "melton25": ("melton25_pp.h5ad", "counts", "slide_condition"),
    # Xenium export without the control codewords as features -> detection-rate criterion.
    "vannan25": ("vannan25_pp.h5ad", "counts", "patient"),
}

# Layers of the input that refer to the full gene set and would be wrong after filtering.
DROP_INPUT_LAYERS = ("log1p", "log1p_donor_z", "log1p_norm")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--fold", type=float, default=2.0, help="x per-probe background (with probes)")
    parser.add_argument("--min_detection", type=float, default=0.01, help="detection rate (without probes)")
    parser.add_argument("--min_donor_frac", type=float, default=0.75, help="fraction of donors a gene must pass in")
    parser.add_argument("--noise_quantile", type=float, default=0.95, help="quantile of probe SDs used as floor")
    parser.add_argument("--sd_floor_q", type=float, default=None, help="default 0.1 with probes, 0.5 without")
    args = parser.parse_args()

    src_name, counts_layer, donor_key = DATASETS[args.dataset]
    src, out = DATA / src_name, DATA / f"{args.dataset}_pp_bg.h5ad"
    adata = sc.read_h5ad(src)
    for layer in DROP_INPUT_LAYERS:
        adata.layers.pop(layer, None)
    print(f"{args.dataset}: {src.name} -> {out.name}, {adata.n_obs} cells, {adata.n_vars} features")

    counts = adata.layers[counts_layer]
    counts = counts.tocsr().astype(np.float32) if sp.issparse(counts) else sp.csr_matrix(counts, dtype=np.float32)
    neg = negative_probe_mask(adata.var_names)
    donors = adata.obs[donor_key].astype(str).to_numpy()
    print(f"negative probes: {neg.sum()} ({'CosMx/Xenium probes' if neg.any() else 'none -> detection criterion'})")

    # 2. background filter, per donor
    table, background = background_filter(
        adata,
        donor_key,
        counts_layer=counts_layer,
        neg_mask=neg,
        fold=args.fold,
        min_donor_frac=args.min_donor_frac,
        min_detection=args.min_detection,
    )
    keep = table["keep"].to_numpy()
    if background is not None:
        print("per-donor background (mean raw counts per cell per negative probe):")
        print(background.round(4).to_string())
    print(f"genes kept: {keep.sum()} of {(~neg).sum()} real genes ({(~neg).sum() - keep.sum()} below background)")

    # 3. log1p with size factors from all real genes
    lib = np.asarray(counts[:, ~neg].sum(axis=1)).ravel()
    target = float(np.median(lib))
    size = sp.diags((target / np.maximum(lib, 1)).astype(np.float32))
    log_genes = (size @ counts[:, keep]).log1p().toarray().astype(np.float32)

    # 4. noise floor per donor
    if neg.any():
        log_probes = (size @ counts[:, neg]).log1p().toarray().astype(np.float32)
        floor = probe_noise_sd(log_probes, donors, quantile=args.noise_quantile)
        sd_floor_q = 0.1 if args.sd_floor_q is None else args.sd_floor_q
        print("per-donor noise SD floor (from negative probes):", {k: round(v, 4) for k, v in floor.items()})
    else:
        floor = None
        sd_floor_q = 0.5 if args.sd_floor_q is None else args.sd_floor_q
        print(f"no probes: SD floor at quantile {sd_floor_q} of each donor's gene SDs")

    new = sc.AnnData(
        X=sp.csr_matrix(counts[:, keep]),
        obs=adata.obs,
        var=adata.var.loc[keep].join(table.loc[keep, ["frac_donors_pass"]]),
        obsm=adata.obsm,
        uns=adata.uns,
    )
    new.var["mean_counts"] = np.asarray(counts[:, keep].mean(axis=0)).ravel()
    new.var["detection"] = np.asarray((counts[:, keep] > 0).mean(axis=0)).ravel()
    new.layers["counts"] = new.X.copy()
    new.layers["log1p"] = log_genes
    donor_robust_scale(new, donor_key, layer="log1p", out="log1p_donor_z", sd_floor_q=sd_floor_q, sd_floor=floor)
    donor_robust_scale(new, donor_key, layer="log1p", out="log1p_donor_c", scale=False)

    new.uns["noise_aware_preprocessing"] = {
        "source": src.name,
        "donor_key": donor_key,
        "criterion": str(table["criterion"].iloc[0]),
        "fold": args.fold,
        "min_detection": args.min_detection,
        "min_donor_frac": args.min_donor_frac,
        "noise_quantile": args.noise_quantile,
        "sd_floor_q": sd_floor_q,
        "normalize_total_target": target,
        "negative_probes": list(map(str, adata.var_names[neg])),
        "genes_below_background": list(map(str, adata.var_names[~neg & ~keep])),
        "background": {} if background is None else {str(k): float(v) for k, v in background.items()},
        "noise_sd_floor": {} if floor is None else floor,
    }
    z = new.layers["log1p_donor_z"]
    print(
        f"log1p_donor_z: min {z.min():.2f} max {z.max():.2f} | log1p_donor_c: min "
        f"{new.layers['log1p_donor_c'].min():.2f} max {new.layers['log1p_donor_c'].max():.2f}"
    )

    tmp = out.with_name(f".{out.name}.tmp")
    new.write_h5ad(tmp)
    tmp.replace(out)
    print(f"wrote {out}: {new.n_obs} cells x {new.n_vars} genes")


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
