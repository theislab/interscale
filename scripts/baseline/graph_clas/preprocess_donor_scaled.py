"""Add a log1p layer and its per-donor robust z-score to a dataset, and save it as <name>_pp.h5ad.

    python scripts/preprocess_donor_scaled.py --dataset melton25
    python scripts/preprocess_donor_scaled.py --dataset vannan25

Layers written (both dense/sparse as noted), everything else in the input kept as is:
  log1p          normalize_total (to the median library size) + log1p, from the raw `counts` layer
  log1p_donor_z  interscale.pp.donor_robust_scale(log1p) per donor -- removes each donor's mean and
                 spread per gene, i.e. the fingerprint scripts/donor_fingerprint.py finds

The output is written to a temporary file next to the target and renamed over it only once the
write succeeded, so a failed run never leaves a truncated <name>_pp.h5ad. When the target already
exists (vannan25_pp.h5ad is also the INPUT, it carries the sliding windows and the split), it is
first copied to <name>_pp.backup_<date>.h5ad.
"""

import argparse
import datetime
import shutil
from pathlib import Path

import numpy as np
import scanpy as sc
import scipy.sparse as sp

from interscale.pp import donor_robust_scale

DATA = Path("/lustre/groups/ml01/projects/2024_spatial_long_range_GT_francesca.drummer/data")

# input file, raw-count layer, donor column
DATASETS = {
    # No donor column; slide_condition (3 slides x {ND, T1D}) is the finest recorded source unit.
    "melton25": ("melton25.h5ad", "counts", "slide_condition"),
    # The existing _pp file is the input: it holds sliding_window_assignment and the patient split.
    "vannan25": ("vannan25_pp.h5ad", "counts", "patient"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    args = parser.parse_args()

    src_name, counts_layer, donor_key = DATASETS[args.dataset]
    src, out = DATA / src_name, DATA / f"{args.dataset}_pp.h5ad"
    print(f"{args.dataset}: {src} -> {out}  (counts '{counts_layer}', donor '{donor_key}')")

    adata = sc.read_h5ad(src)
    print(adata)
    counts = adata.layers[counts_layer]
    sample = counts[:5000].toarray() if sp.issparse(counts) else np.asarray(counts[:5000])
    if not np.allclose(sample, np.round(sample)) or sample.min() < 0:
        raise ValueError(f"layer '{counts_layer}' does not look like raw counts")

    tmp = sc.AnnData(X=counts.copy())
    sc.pp.normalize_total(tmp)  # target = median library size
    sc.pp.log1p(tmp)
    adata.layers["log1p"] = tmp.X.astype(np.float32)
    del tmp

    donor_robust_scale(adata, donor_key=donor_key, layer="log1p", out="log1p_donor_z")
    z = adata.layers["log1p_donor_z"]
    print(f"log1p_donor_z: {z.shape}, min {z.min():.2f}, max {z.max():.2f}, {adata.obs[donor_key].nunique()} donors")

    if out.exists():
        backup = out.with_name(f"{out.stem}.backup_{datetime.date.today():%Y%m%d}.h5ad")
        if not backup.exists():
            print(f"backing up existing {out.name} -> {backup.name}")
            shutil.copy2(out, backup)
    tmp_out = out.with_name(f".{out.name}.tmp")
    adata.write_h5ad(tmp_out)
    tmp_out.replace(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
