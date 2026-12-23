"""Add ``obs["split_fov"]`` to melton25_pp.h5ad: an 80/10/10 FOV-level split for regression.

WHY A FOURTH SPLIT COLUMN
-------------------------
The file already carries three split schemes, none of which suits masked reconstruction:

``split`` / ``split_0..2``   leave-one-SLIDE-out. train=S1, val=S2, test=S3 (and its two
                             rotations). Only 28% of cells train, and every validation cell comes
                             from a slide the model has never seen, so ``val_*`` measures slide
                             transfer rather than reconstruction quality. ``records/melton25/
                             graph_classification/RECORD.md`` records that for the global arm val
                             and test are uncorrelated under this scheme -- unusable for ranking
                             sweep trials.
``split_mixed``              donor-held-out and deliberately ADVERSARIAL: each slide carries a
                             different condition label in each split, so a model keying on slide
                             identity is punished at test. That is a stress test for CONDITION
                             CLASSIFICATION. Regression has no condition label, so the property
                             buys nothing here, and it still trains on only 42% of cells.

``split_fov`` is what reconstruction actually wants: a large training set, and val/test drawn
from the same distribution as train so that ``val_concordance_corr`` is a usable selection
signal. The question it answers is "can the model reconstruct a held-out region of tissue it has
not seen", not "does it transfer to a new donor" -- see CAVEAT below.

THE RULE
--------
Allocation is per FOV (``slide_fov``), 80/10/10, stratified by DONOR (``slide_condition``) with
every donor guaranteed at least one FOV in val and one in test. Stratifying by donor rather than
by condition is strictly stronger and still gives what was asked for: each donor carries exactly
one condition and sits on exactly one slide, so balancing donors balances condition and slide as
a consequence, and every split then covers all 6 donors, both conditions and all 3 slides.

Why FOV and not cell: ``prepare_geome_dataset`` splits cells by ``split_key`` and then builds one
graph per ``sample_key`` group, and melton25's sample_key is ``sliding_window_square``, whose
windows are built within ``slide_fov``. No window spans two FOVs (verified: 0 of 596), so a
FOV-level split leaves every window entirely inside one split. A cell-level split would cut
graphs in half and leak neighbours across the boundary.

CAVEAT TO CARRY INTO THE METHODS SECTION
----------------------------------------
FOVs from one donor share that donor's technical and biological background, and every donor
appears in all three splits. Numbers from ``split_fov`` are therefore WITHIN-DONOR generalisation
to held-out tissue regions, and are optimistic relative to a held-out-donor number. Run the same
configuration under ``split_mixed`` to measure that gap rather than assert it.

The write is ADDITIVE: one new categorical obs column, nothing else touched. A pre-modification
copy is made next to the file first.

    python scripts/melton25/make_split_fov.py --dry-run     # report only, write nothing
    python scripts/melton25/make_split_fov.py
"""

import argparse
import shutil
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

H5AD = Path("/lustre/groups/ml01/projects/2024_spatial_long_range_GT_francesca.drummer/data/melton25_pp.h5ad")
COLUMN = "split_fov"
FOV_KEY = "slide_fov"
DONOR_KEY = "slide_condition"
CONDITION_KEY = "condition"
SLIDE_KEY = "slide"
WINDOW_KEY = "sliding_window_square"
PROPORTIONS = (0.8, 0.1, 0.1)
SEED = 0


def _read_categorical(obs, key):
    """Read one categorical obs column out of an open h5ad as a pandas Categorical."""
    group = obs[key]
    categories = np.array([c.decode() if isinstance(c, bytes) else c for c in group["categories"][:]])
    return pd.Categorical.from_codes(group["codes"][:], categories)


def _largest_remainder(n, proportions):
    """Split ``n`` items into integer parts matching ``proportions`` as closely as possible."""
    raw = np.asarray(proportions, dtype=float) * n
    counts = np.floor(raw).astype(int)
    for index in np.argsort(-(raw - counts))[: n - counts.sum()]:
        counts[index] += 1
    return counts


def assign_splits(fov_table, seed=SEED, proportions=PROPORTIONS):
    """Assign each FOV to train/val/test, stratified by donor.

    Parameters
    ----------
    fov_table : pandas.DataFrame
        One row per FOV, indexed by ``slide_fov``, with a ``donor`` column.
    seed : int
        Seed for the per-donor permutation. Fixed, so the column is reproducible.
    proportions : tuple of float
        Train/val/test fractions, applied per donor.

    Returns
    -------
    pandas.Series
        train/val/test, indexed by ``slide_fov``.
    """
    rng = np.random.default_rng(seed)
    assignment = {}
    # Sorted, so the stream of random numbers does not depend on the groupby order.
    for _, subset in sorted(fov_table.groupby("donor", observed=True), key=lambda kv: str(kv[0])):
        fov_ids = rng.permutation(subset.index.to_numpy())
        counts = _largest_remainder(len(fov_ids), proportions)
        # Every donor must reach val and test, or a split would silently lose a donor and stop
        # being the same distribution as train -- which is the whole point of this scheme.
        while counts[1] < 1 or counts[2] < 1:
            short = 1 if counts[1] < 1 else 2
            counts[0] -= 1
            counts[short] += 1
        for name, part in zip(
            ["train", "val", "test"], np.split(fov_ids, [counts[0], counts[0] + counts[1]]), strict=True
        ):
            assignment.update(dict.fromkeys(part, name))
    return pd.Series(assignment, name=COLUMN)


def build_fov_table(path):
    """Read the per-FOV table (donor, slide, condition, cell count) out of the h5ad."""
    with h5py.File(path, "r") as handle:
        obs = handle["obs"]
        frame = pd.DataFrame(
            {
                FOV_KEY: _read_categorical(obs, FOV_KEY),
                DONOR_KEY: _read_categorical(obs, DONOR_KEY),
                CONDITION_KEY: _read_categorical(obs, CONDITION_KEY),
                SLIDE_KEY: _read_categorical(obs, SLIDE_KEY),
                WINDOW_KEY: _read_categorical(obs, WINDOW_KEY),
            }
        )
    table = frame.groupby(FOV_KEY, observed=True).agg(
        donor=(DONOR_KEY, "first"),
        slide=(SLIDE_KEY, "first"),
        condition=(CONDITION_KEY, "first"),
        n_cells=(SLIDE_KEY, "size"),
    )
    return frame, table


def report(frame, table, splits):
    """Print the composition of the proposed split and assert it leaks no window."""
    table = table.assign(**{COLUMN: splits})
    cells = table.groupby(COLUMN, observed=True).n_cells.sum()

    print(f"\n{'=' * 78}\n  proposed obs['{COLUMN}']  --  {len(table)} FOVs, {table.n_cells.sum():,} cells\n{'=' * 78}")
    print("\ncells per split")
    for name in ["train", "val", "test"]:
        print(f"  {name:6s} {cells[name]:>8,}  ({cells[name] / cells.sum() * 100:5.2f}%)")

    print("\nFOVs by condition")
    print(pd.crosstab(table[COLUMN], table.condition, margins=True).to_string())
    print("\nFOVs by donor  (every donor in every split)")
    print(pd.crosstab(table[COLUMN], table.donor).to_string())
    print("\nFOVs by slide  (every slide in every split)")
    print(pd.crosstab(table[COLUMN], table.slide).to_string())

    # The guarantee the whole scheme rests on: a sliding window must not straddle two splits, or
    # training cells sit in the same graph as validation cells.
    window_split = frame.assign(**{COLUMN: frame[FOV_KEY].map(splits)}).groupby(WINDOW_KEY, observed=True)[COLUMN]
    impure = int((window_split.nunique() > 1).sum())
    print(f"\nwindows ({WINDOW_KEY}): {window_split.ngroups}, spanning more than one split: {impure}")
    assert impure == 0, f"{impure} windows straddle a split boundary -- this would leak"
    for name in ["train", "val", "test"]:
        assert (table[COLUMN] == name).any(), f"split '{name}' is empty"
    print("no leakage\n")
    return table


def write_column(path, splits, frame, backup=True):
    """Append ``splits`` to the h5ad as a categorical obs column, in place."""
    if backup:
        destination = path.with_suffix(path.suffix + f".bak-before-{COLUMN}")
        print(f"backing up -> {destination}")
        shutil.copy2(path, destination)

    # Per-cell codes, in the file's own row order.
    per_cell = frame[FOV_KEY].map(splits)
    assert per_cell.notna().all(), "some cells have no FOV assignment"
    categories = np.array(["test", "train", "val"])  # the order the file's other split columns use
    codes = pd.Categorical(per_cell, categories=categories).codes.astype(np.int8)
    assert (codes >= 0).all()

    with h5py.File(path, "r+") as handle:
        obs = handle["obs"]
        if COLUMN in obs:
            print(f"obs['{COLUMN}'] already present -- replacing")
            del obs[COLUMN]
        group = obs.create_group(COLUMN)
        group.attrs["encoding-type"] = "categorical"
        group.attrs["encoding-version"] = "0.2.0"
        group.attrs["ordered"] = np.False_
        group.create_dataset("categories", data=np.array(categories, dtype=object), dtype=h5py.special_dtype(vlen=str))
        group.create_dataset("codes", data=codes)

        order = list(obs.attrs["column-order"])
        if COLUMN not in order:
            obs.attrs["column-order"] = np.array([*order, COLUMN], dtype=object)
    print(f"wrote obs['{COLUMN}'] to {path}")


def verify(path, splits):
    """Re-read the file with anndata and check the new column and that nothing else moved."""
    import anndata as ad

    adata = ad.read_h5ad(path, backed="r")
    assert COLUMN in adata.obs, f"{COLUMN} missing after write"
    counts = adata.obs[COLUMN].value_counts()
    print(f"\nre-read with anndata: {dict(counts)}")
    for other in ["split", "split_0", "split_1", "split_2", "split_mixed"]:
        assert other in adata.obs, f"{other} disappeared"
    # Subset, not equality: backed="r" puts a spurious None key in .layers.
    assert {"counts", "log1p_norm", "log1p_slide_fov_c", "log1p_slide_fov_z"} <= set(adata.layers)
    round_trip = adata.obs.groupby(FOV_KEY, observed=True)[COLUMN].agg(lambda s: s.iloc[0])
    assert (round_trip.astype(str) == splits.reindex(round_trip.index).astype(str)).all()
    assert (adata.obs.groupby(FOV_KEY, observed=True)[COLUMN].nunique() == 1).all()
    print("verified: new column matches, other splits and all four layers intact\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--h5ad", type=Path, default=H5AD)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dry-run", action="store_true", help="report the split, write nothing")
    parser.add_argument("--no-backup", action="store_true", help="skip the pre-modification copy")
    args = parser.parse_args()

    frame, table = build_fov_table(args.h5ad)
    splits = assign_splits(table, seed=args.seed)
    table = report(frame, table, splits)

    if args.dry_run:
        print("dry run -- nothing written")
    else:
        write_column(args.h5ad, splits, frame, backup=not args.no_backup)
        verify(args.h5ad, splits)
