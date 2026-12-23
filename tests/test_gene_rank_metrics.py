import numpy as np
import pytest
from anndata import AnnData
from scipy.stats import pearsonr
from sklearn.metrics import r2_score

from interscale.evaluation import _gene_rank_analysis as gra
from interscale.evaluation import calculate_gene_ranks


@pytest.fixture
def adata():
    rng = np.random.default_rng(0)
    y = rng.gamma(2.0, 0.5, size=(300, 6))
    y[:, 5] = 1.0  # constant gene: no metric is defined
    ad = AnnData(y.copy())
    ad.layers["pred"] = y * rng.uniform(0.5, 1.5, 6) + rng.normal(0, 0.3, y.shape) + 0.2
    ad.layers["pred2"] = rng.normal(size=y.shape)
    return ad


def _reference(metric, t, p):
    if metric == "r2":
        return r2_score(t, p)
    if metric == "pearson_corr":
        return pearsonr(t, p)[0]
    if metric == "concordance_corr":
        return 2 * np.cov(t, p, bias=True)[0, 1] / (t.var() + p.var() + (t.mean() - p.mean()) ** 2)
    return t @ p / np.sqrt((t @ t) * (p @ p))


@pytest.mark.parametrize("metric", gra.GENE_RANK_METRICS)
def test_scores_match_direct_computation(adata, metric):
    df = gra._predict_gene_metric(adata, None, layers_pred="pred", metric=metric)
    expected = [_reference(metric, adata.X[:, g], adata.layers["pred"][:, g]) for g in range(5)]
    np.testing.assert_allclose(df["score"].to_numpy()[:5], expected, rtol=1e-6)
    assert np.isnan(df["score"].iloc[5])
    assert df["rank"].iloc[5] == 1  # undefined score ranks lowest


def test_chunked_equals_unchunked(adata, monkeypatch):
    full = gra._predict_gene_metric(adata, None, layers_pred="pred", metric="concordance_corr")
    monkeypatch.setattr(gra, "_CHUNK_SIZE", 70)
    chunked = gra._predict_gene_metric(adata, None, layers_pred="pred", metric="concordance_corr")
    np.testing.assert_allclose(full["score"], chunked["score"], equal_nan=True)


def test_nan_entries_are_dropped(adata):
    adata.layers["pred"][:10, 0] = np.nan
    df = gra._predict_gene_metric(adata, None, layers_pred="pred", metric="pearson_corr")
    expected = pearsonr(adata.X[10:, 0], adata.layers["pred"][10:, 0])[0]
    np.testing.assert_allclose(df["score"].iloc[0], expected, rtol=1e-6)


def test_calculate_gene_ranks_metric_and_validation(adata):
    df = calculate_gene_ranks(adata, layers_local_pred="pred", layers_global_pred="pred2", metric="pearson_corr")
    assert list(df.columns) == ["gene", "Local Rank", "Global Rank", "Rank Difference", "Avg Rank"]
    with pytest.raises(ValueError, match="metric must be one of"):
        calculate_gene_ranks(adata, layers_local_pred="pred", layers_global_pred="pred2", metric="mae")
