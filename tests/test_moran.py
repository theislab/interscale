"""Chord gap of the Moran curve (``tl.delta_from_profile``) and the log-scale / chord options of ``pl.moran_curves``."""

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from interscale import pl, tl  # noqa: E402


def _profile(curves: dict[str, list[float]], ks=(4, 8, 16, 32, 64)) -> pd.DataFrame:
    return pd.DataFrame([{"feature": f, "k": k, "I": i} for f, ys in curves.items() for k, i in zip(ks, ys)])


CURVES = {
    "convex": [0.8, 0.5, 0.35, 0.3, 0.25],  # drops within small neighborhoods: local
    "concave": [0.8, 0.78, 0.7, 0.5, 0.25],  # drops at tissue scale: global
    "straight": [0.8, 0.7, 0.6, 0.5, 0.4],  # same ΔI per doubling: no preferred scale
}


def test_chord_gap_sign_and_midpoint_identity():
    d = tl.delta_from_profile(_profile(CURVES), split=16).set_index("feature")
    local_index = d["slope_local"] - d["slope_global"]
    assert d.loc["convex", "chord_gap"] > 0 > d.loc["concave", "chord_gap"]
    assert np.isclose(d.loc["straight", "chord_gap"], 0)
    # split at the log-midpoint (2 doublings each side): gap = local index = (I4 - 2 I16 + I64) / 2
    assert np.allclose(d["chord_gap"], local_index)
    assert np.isclose(d.loc["convex", "chord_gap"], (0.8 - 2 * 0.35 + 0.25) / 2)


def test_chord_gap_off_midpoint():
    ks = (4, 8, 11, 16, 32, 64, 128)
    prof = _profile({"g": [0.8, 0.6, 0.5, 0.45, 0.4, 0.33, 0.3]}, ks=ks)
    d = tl.delta_from_profile(prof, split=11).iloc[0]
    l1, l2 = np.log2(11 / 4), np.log2(128 / 11)
    assert np.isclose(d["chord_gap"], (d["slope_local"] - d["slope_global"]) * l1 * l2 / (l1 + l2))
    chord_at_split = 0.8 + (0.3 - 0.8) * l1 / (l1 + l2)
    assert np.isclose(d["chord_gap"], chord_at_split - 0.5)


def _adata_with_results() -> ad.AnnData:
    adata = ad.AnnData(np.zeros((1, 1)))
    prof = _profile(CURVES)
    stats = tl.delta_from_profile(prof, split=16).merge(tl.auc_from_profile(prof), on="feature")
    stats["local_index"] = stats["slope_local"] - stats["slope_global"]
    adata.uns["moran_scale"] = {
        "profile": prof,
        "stats": stats,
        "params": {"scale_col": "k", "scales": [4, 8, 16, 32, 64], "split": 16.0},
    }
    return adata


def test_moran_curves_log_chord_normalize():
    adata = _adata_with_results()
    ax = pl.moran_curves(adata, genes=list(CURVES), log_scale=True, show=False)
    assert np.allclose(ax.get_lines()[0].get_xdata(), np.log2([4, 8, 16, 32, 64]))
    assert [t.get_text() for t in ax.get_xticklabels()] == ["4", "8", "16", "32", "64"]

    ax = pl.moran_curves(adata, genes=["convex"], log_scale=True, chord=True, show=False)
    gap = [ln for ln in ax.get_lines() if ln.get_linewidth() == 3][0]
    lo, hi = sorted(gap.get_ydata())
    chord_gap = adata.uns["moran_scale"]["stats"].set_index("feature").loc["convex", "chord_gap"]
    assert np.isclose(hi - lo, chord_gap)

    ax = pl.moran_curves(adata, genes=list(CURVES), log_scale=True, chord=True, normalize=True, show=False)
    for curve in ax.get_lines()[:1]:
        assert np.isclose(curve.get_ydata()[0], 1) and np.isclose(curve.get_ydata()[-1], 0)

    with pytest.raises(ValueError, match="log_scale"):
        pl.moran_curves(adata, genes=["convex"], chord=True, show=False)
