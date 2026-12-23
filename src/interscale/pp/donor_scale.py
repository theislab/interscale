from collections.abc import Mapping

import numpy as np
from anndata import AnnData
from scipy.stats import trim_mean


def donor_robust_scale(
    adata: AnnData,
    donor_key: str,
    layer: str = "log1p",
    out: str = "log1p_donor_z",
    trim: float = 0.05,
    sd_floor_q: float = 0.1,
    clip: float = 5.0,
    scale: bool = True,
    sd_floor: Mapping[str, float] | float | None = None,
) -> AnnData:
    """Robust z-score every gene within each donor, removing the donor's own expression profile.

    A linear classifier on the per-graph mean profile identifies the donor near-perfectly in
    chen22, damond19 and melton25 (``scripts/donor_fingerprint.py``), so a graph model trained on
    a handful of donors can fit the labels by recognising donors. Centring and scaling each donor
    separately removes its mean and spread per gene, which is that fingerprint.

    Parameters
    ----------
    adata
        Modified in place.
    donor_key
        ``adata.obs`` column naming the donor (or the finest recorded source unit).
    layer
        Input layer, e.g. log-normalised expression.
    out
        Name of the layer to write.
    trim
        Fraction cut from EACH end for the trimmed-mean centre; robust to outlier cells and still
        defined for sparse genes.
    sd_floor_q
        Per donor, the SD of every gene is floored at this quantile of that donor's non-zero SDs,
        so near-constant (rare) genes are not blown up by a tiny denominator.
    clip
        Output is clipped to ``[-clip, clip]``.
    scale
        If False, only centre.
    sd_floor
        Noise-aware floor on top of ``sd_floor_q``: a gene's SD is never taken below this, so a gene
        whose within-donor variation is at noise level is divided by the noise SD and stays at its
        natural (small) scale instead of being blown up to unit variance. A mapping gives one value
        per donor (keyed by ``str(donor)``; e.g. :func:`interscale.pp.probe_noise_sd` from the
        negative probes, since background differs between donors), a float one value for all.

    Returns
    -------
    AnnData
        ``adata`` with ``adata.layers[out]`` as a dense float32 array.
    """
    X = adata.layers[layer]
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    Z = np.empty_like(X, dtype=np.float32)
    for d in adata.obs[donor_key].unique():
        idx = np.where(adata.obs[donor_key].values == d)[0]
        Xd = X[idx]
        mu = trim_mean(Xd, proportiontocut=trim, axis=0)  # robust centre, works for sparse genes
        if scale:
            sd = Xd.std(axis=0)
            floor = np.quantile(sd[sd > 0], sd_floor_q) if (sd > 0).any() else 1.0
            if sd_floor is not None:
                floor = max(floor, sd_floor[str(d)] if isinstance(sd_floor, Mapping) else float(sd_floor))
            sd = np.maximum(sd, floor)  # avoid exploding rare genes
        else:
            sd = 1.0
        Z[idx] = (Xd - mu) / sd
    adata.layers[out] = np.clip(Z, -clip, clip)
    return adata
