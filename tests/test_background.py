import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from interscale.pp import background_filter, negative_probe_mask


def _adata():
    rng = np.random.default_rng(0)
    n = 1000
    donors = np.repeat(["a", "b"], n // 2)
    # donor b has 3x the background of donor a
    bg = np.where(donors == "a", 0.05, 0.15)[:, None]
    probes = rng.poisson(bg, (n, 3))
    high = rng.poisson(2.0, (n, 1))  # clearly expressed
    low = rng.poisson(bg * 1.2, (n, 1))  # at background in both donors
    mid = rng.poisson(np.where(donors == "a", 0.2, 0.2)[:, None], (n, 1))  # 4x bg in a, 1.3x in b
    x = np.hstack([probes, high, low, mid]).astype(np.float32)
    var = pd.DataFrame(index=["NegPrb1", "NegPrb2", "NegPrb3", "HIGH", "LOW", "MID"])
    obs = pd.DataFrame({"donor": donors}, index=[str(i) for i in range(n)])
    return AnnData(X=sp.csr_matrix(x), obs=obs, var=var, layers={"counts": sp.csr_matrix(x)})


def test_negative_probe_mask():
    assert negative_probe_mask(
        ["NegPrb3", "NegControlProbe_1", "BLANK_0001", "CD3E", "UnassignedCodeword_2"]
    ).tolist() == [True, True, True, False, True]


def test_filter_is_per_donor_and_drops_probes():
    table, background = background_filter(_adata(), "donor", fold=2.0, min_donor_frac=1.0)
    assert not table.loc[["NegPrb1", "NegPrb2", "NegPrb3"], "keep"].any()
    assert table.loc["HIGH", "keep"] and not table.loc["LOW", "keep"]
    # MID clears 2x background in donor a but not in the noisier donor b -> fails at min_donor_frac=1
    assert table.loc["MID", "frac_donors_pass"] == 0.5 and not table.loc["MID", "keep"]
    assert background["b"] > 2 * background["a"]


def test_detection_criterion_without_probes():
    ad = _adata()[:, ["HIGH", "LOW", "MID"]].copy()
    table, background = background_filter(ad, "donor", min_detection=0.5, min_donor_frac=1.0)
    assert background is None
    assert table["keep"].tolist() == [True, False, False]
