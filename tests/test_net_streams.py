import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from interscale.evaluation import plot_global_directionality

CATEGORIES = ["A", "B", "C", "D"]

# A flow matrix with known magnitudes, antisymmetric the way a real net flow is. The positive
# entries span the thresholds the tests use: 0.02, 0.10, 0.30, 0.50, 0.70, 0.90.
FLOWS = {
    ("A", "B"): 0.02,
    ("A", "C"): 0.30,
    ("A", "D"): 0.70,
    ("B", "C"): 0.10,
    ("B", "D"): 0.50,
    ("C", "D"): 0.90,
}

# Standard deviations, chosen so that ordering by std differs from ordering by flow -- otherwise a
# flow filter and a std filter could not be told apart.
STDS = {
    ("A", "B"): 0.40,
    ("A", "C"): 0.01,
    ("A", "D"): 0.60,
    ("B", "C"): 0.05,
    ("B", "D"): 0.02,
    ("C", "D"): 0.30,
}


def _matrices():
    mean_df = pd.DataFrame(0.0, index=CATEGORIES, columns=CATEGORIES)
    std_df = pd.DataFrame(0.0, index=CATEGORIES, columns=CATEGORIES)
    for (sender, receiver), flow in FLOWS.items():
        mean_df.loc[sender, receiver] = flow
        mean_df.loc[receiver, sender] = -flow
        std_df.loc[sender, receiver] = STDS[(sender, receiver)]
        std_df.loc[receiver, sender] = STDS[(sender, receiver)]
    return mean_df, std_df


def _n_dots(**kwargs):
    """Draw into a throwaway axes and count the markers seaborn actually placed."""
    mean_df, std_df = kwargs.pop("mean_df", None), kwargs.pop("std_df", None)
    if mean_df is None:
        mean_df, std_df = _matrices()
    _, ax = plt.subplots()
    try:
        plot_global_directionality(mean_df, std_df, ax=ax, show=False, **kwargs)
        if not ax.collections:
            return 0
        return len(ax.collections[0].get_offsets())
    finally:
        plt.close("all")


def test_defaults_are_a_no_op():
    # Every strictly-positive entry is drawn, and passing min_flow=0.0 explicitly changes nothing.
    assert _n_dots() == len(FLOWS)
    assert _n_dots(min_flow=0.0) == len(FLOWS)


def test_min_flow_drops_pairs_at_or_below_the_floor():
    assert _n_dots(min_flow=0.05) == sum(f > 0.05 for f in FLOWS.values()) == 5
    assert _n_dots(min_flow=0.50) == sum(f > 0.50 for f in FLOWS.values()) == 2
    # Strict `>`: a pair exactly at the floor is dropped.
    assert _n_dots(min_flow=0.90) == 0


def test_min_flow_is_symmetric_when_both_signs_are_shown():
    # With only_positive=False each pair appears twice, once per direction, so the floor must keep
    # or drop +x and -x together.
    assert _n_dots(only_positive=False) == 2 * len(FLOWS)
    assert _n_dots(only_positive=False, min_flow=0.05) == 2 * sum(f > 0.05 for f in FLOWS.values())


def test_max_std_drops_high_variance_pairs():
    assert _n_dots(max_std=0.10) == sum(STDS[k] <= 0.10 for k in FLOWS) == 3
    assert _n_dots(max_std=0.02) == sum(STDS[k] <= 0.02 for k in FLOWS) == 2


def test_min_consistency_matches_the_equivalent_max_std():
    # Consistency is 1 / (std + 1e-9), so the two filters are reciprocal and must select the same
    # pairs for corresponding cutoffs.
    for cutoff in (0.02, 0.10, 0.30):
        assert _n_dots(min_consistency=1 / (cutoff + 1e-9)) == _n_dots(max_std=cutoff)


def test_filters_are_and_combined():
    # min_flow=0.05 keeps A->C, A->D, B->C, B->D, C->D; max_std=0.10 keeps A->C, B->C, B->D.
    # The intersection is A->C, B->C, B->D.
    assert _n_dots(min_flow=0.05, max_std=0.10) == 3
    # Tightening further with min_consistency equivalent to std <= 0.02 leaves A->C and B->D.
    assert _n_dots(min_flow=0.05, max_std=0.10, min_consistency=1 / (0.02 + 1e-9)) == 2


def test_unknown_variability_is_dropped():
    # A pair absent from std_df merges to NaN Std, and NaN fails both comparisons. Seaborn
    # already omits a point whose size variable is NaN, so the pair is missing with or without a
    # filter -- the filters agree with the unfiltered behaviour rather than changing it.
    mean_df, std_df = _matrices()
    std_df.loc["A", "C"] = np.nan
    assert _n_dots(mean_df=mean_df, std_df=std_df) == len(FLOWS) - 1
    assert _n_dots(mean_df=mean_df, std_df=std_df, max_std=1.0) == len(FLOWS) - 1
    assert _n_dots(mean_df=mean_df, std_df=std_df, min_consistency=0.0) == len(FLOWS) - 1


def test_empty_result_warns_but_still_draws_full_axes():
    mean_df, std_df = _matrices()
    _, ax = plt.subplots()
    try:
        with pytest.warns(UserWarning, match="No flows passed the filters"):
            plot_global_directionality(mean_df, std_df, ax=ax, show=False, min_flow=10.0)
        assert len(ax.get_xticks()) == len(CATEGORIES)
        assert [t.get_text() for t in ax.get_yticklabels()] == CATEGORIES
    finally:
        plt.close("all")


def test_no_warning_when_dots_survive():
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("error", UserWarning)
        assert _n_dots(min_flow=0.05) == 5


@pytest.mark.parametrize(
    "kwargs",
    [{"min_flow": -0.1}, {"max_std": -1.0}, {"min_consistency": -1.0}],
)
def test_negative_thresholds_are_rejected(kwargs):
    mean_df, std_df = _matrices()
    with pytest.raises(ValueError, match="must be non-negative"):
        plot_global_directionality(mean_df, std_df, show=False, **kwargs)
