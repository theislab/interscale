import numpy as np
import pandas as pd
from anndata import AnnData

from interscale.pp import donor_robust_scale


def _adata(seed=0):
    rng = np.random.default_rng(seed)
    # Two donors with very different means and spreads: the fingerprint to remove.
    x = np.vstack([rng.normal(1.0, 0.5, (200, 4)), rng.normal(5.0, 2.0, (300, 4))]).astype(np.float32)
    obs = pd.DataFrame({"donor": ["a"] * 200 + ["b"] * 300}, index=[str(i) for i in range(500)])
    return AnnData(X=x.copy(), obs=obs, layers={"log1p": x})


def test_each_donor_is_centred_and_scaled():
    ad = donor_robust_scale(_adata(), "donor")
    z = ad.layers["log1p_donor_z"]
    assert z.dtype == np.float32
    for d in ("a", "b"):
        zd = z[ad.obs.donor.values == d]
        np.testing.assert_allclose(zd.mean(axis=0), 0, atol=0.1)
        np.testing.assert_allclose(zd.std(axis=0), 1, atol=0.1)


def test_donor_means_no_longer_separate():
    ad = donor_robust_scale(_adata(), "donor")
    z, donor = ad.layers["log1p_donor_z"], ad.obs.donor.values
    assert abs(z[donor == "a"].mean() - z[donor == "b"].mean()) < 0.1
    assert abs(ad.layers["log1p"][donor == "a"].mean() - ad.layers["log1p"][donor == "b"].mean()) > 3


def test_clip_and_input_untouched():
    ad = _adata()
    before = ad.layers["log1p"].copy()
    ad = donor_robust_scale(ad, "donor", clip=0.5)
    assert np.abs(ad.layers["log1p_donor_z"]).max() <= 0.5
    np.testing.assert_array_equal(ad.layers["log1p"], before)


def test_noise_floor_stops_noise_inflation():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.01, (400, 1)).astype(np.float32)  # a gene at noise level
    signal = rng.normal(0, 1.0, (400, 1)).astype(np.float32)
    x = np.hstack([noise, signal])
    obs = pd.DataFrame({"donor": ["a"] * 400}, index=[str(i) for i in range(400)])
    plain = donor_robust_scale(AnnData(X=x.copy(), obs=obs, layers={"log1p": x}), "donor", sd_floor_q=0.0)
    floored = donor_robust_scale(AnnData(X=x.copy(), obs=obs, layers={"log1p": x}), "donor", sd_floor={"a": 0.5})
    assert plain.layers["log1p_donor_z"][:, 0].std() > 0.9  # noise blown up to unit variance
    assert floored.layers["log1p_donor_z"][:, 0].std() < 0.05  # stays at its natural scale
    assert floored.layers["log1p_donor_z"][:, 1].std() > 0.9  # real signal unaffected
