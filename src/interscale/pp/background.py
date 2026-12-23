import re
from collections.abc import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

# Control features of imaging-based panels: CosMx "NegPrb*", Xenium "NegControlProbe_*",
# "NegControlCodeword_*", "BLANK_*", "UnassignedCodeword_*", "DeprecatedCodeword_*".
NEGATIVE_PROBE_PATTERN = re.compile(r"^(NegPrb|NegControl|BLANK_|Unassigned|Deprecated)", re.IGNORECASE)


def negative_probe_mask(var_names: Sequence[str]) -> np.ndarray:
    """Boolean mask of the control features (negative probes / blank codewords) in ``var_names``."""
    return np.array([bool(NEGATIVE_PROBE_PATTERN.match(str(g))) for g in var_names])


def _column_means(x, rows: np.ndarray) -> np.ndarray:
    sub = x[rows]
    return np.asarray(sub.mean(axis=0)).ravel()


def _detection(x, rows: np.ndarray) -> np.ndarray:
    sub = x[rows]
    return np.asarray((sub > 0).mean(axis=0)).ravel()


def background_filter(
    adata: AnnData,
    donor_key: str,
    counts_layer: str = "counts",
    neg_mask: np.ndarray | None = None,
    fold: float = 2.0,
    min_donor_frac: float = 0.75,
    min_detection: float = 0.01,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Decide per gene whether it is expressed above background, per donor.

    Background differs between donors / tissue pieces (in melton25 the negative-probe rate varies
    2.7x between pieces), so each gene is tested in each donor separately and kept when it passes
    in at least ``min_donor_frac`` of the donors.

    * With negative probes (CosMx): a gene passes in a donor when its mean raw count per cell is at
      least ``fold`` x that donor's background, the mean raw count per cell of one negative probe.
    * Without them (e.g. Xenium exports where the control codewords were dropped): a gene passes in
      a donor when it is detected in at least ``min_detection`` of the donor's cells.

    Parameters
    ----------
    adata
        Not modified.
    donor_key
        ``adata.obs`` column naming the donor.
    counts_layer
        Raw counts.
    neg_mask
        Boolean mask over ``adata.var_names`` of the negative probes; ``None`` -> detected with
        :func:`negative_probe_mask`. An all-False mask selects the detection-rate criterion.
    fold, min_donor_frac, min_detection
        Thresholds, see above.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series | None]
        Per gene (indexed by ``var_names``): ``is_negative_probe``, ``frac_donors_pass``, ``keep``
        (always False for the probes themselves) and the criterion used; and the per-donor
        background (``None`` without probes).
    """
    counts = adata.layers[counts_layer]
    counts = counts.tocsr() if sp.issparse(counts) else np.asarray(counts)
    neg = negative_probe_mask(adata.var_names) if neg_mask is None else np.asarray(neg_mask, dtype=bool)
    donors = adata.obs[donor_key].astype(str).to_numpy()
    uniq = pd.unique(donors)

    passes = np.zeros((len(uniq), adata.n_vars), dtype=bool)
    background = {}
    for i, d in enumerate(uniq):
        rows = np.flatnonzero(donors == d)
        if neg.any():
            means = _column_means(counts, rows)
            background[d] = float(means[neg].mean())
            passes[i] = means >= fold * background[d]
        else:
            passes[i] = _detection(counts, rows) >= min_detection

    frac = passes.mean(axis=0)
    table = pd.DataFrame(
        {
            "is_negative_probe": neg,
            "frac_donors_pass": frac,
            "keep": (frac >= min_donor_frac) & ~neg,
            "criterion": f"mean >= {fold}x neg-probe background" if neg.any() else f"detection >= {min_detection}",
        },
        index=adata.var_names,
    )
    return table, (pd.Series(background, name="background_counts_per_probe_per_cell") if neg.any() else None)


def probe_noise_sd(log_probes: np.ndarray, donors: np.ndarray, quantile: float = 0.95) -> dict[str, float]:
    """Per donor, the SD a feature has from background noise alone.

    ``log_probes`` are the negative probes transformed exactly like the genes (same size factors,
    log1p). They carry no biology, so their within-donor SD is the noise level of the transformed
    data; the ``quantile`` over probes is used as the floor below which a gene's SD is treated as
    noise and not scaled up (see :func:`interscale.pp.donor_robust_scale`, ``sd_floor``).
    """
    out = {}
    for d in pd.unique(donors):
        sd = log_probes[donors == d].std(axis=0)
        out[str(d)] = float(np.quantile(sd, quantile))
    return out
