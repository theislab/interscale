"""Summarise the 2x2 mask-fill x decoder-offset ablation (sweep zcglurms).

Reads the finished trials and prints the 2x2 of mean +/- sd val_r2, each arm's movement from its
own post-warm-up start, and a verdict against the read-out criteria fixed in
``config_files/sweeps/maskvalue_melton25_cell.yaml`` BEFORE the runs were launched.

    python scripts/melton25/summarize_maskvalue_ablation.py
"""

import argparse

import numpy as np
import wandb

SWEEP = "n9j3ztq2"
ENTITY, PROJECT = "francesca-drummer", "InterScale_hyperparameter_sweep"
# Constant per-gene-train-mean predictor on the split_fov val split of log1p_norm.
BASELINE = {"r2": -0.0007, "cos": 0.6151, "mse": 0.0288}
ARMS = ["fill_neg1", "fill_zero", "fill_neg1_offset", "fill_zero_offset"]


def collect(sweep_id, entity, project):
    """Return {arm: [per-seed dict]} for every finished trial."""
    api = wandb.Api()
    out = {a: [] for a in ARMS}
    for run in api.sweep(f"{entity}/{project}/{sweep_id}").runs:
        if run.state != "finished":
            continue
        arm = run.config.get("arm")
        if arm not in out:
            continue
        warm = run.config.get("optim.lr_warmup") or 0
        first = last = np.nan
        try:
            hist = run.history(keys=["epoch", "val_r2"], pandas=True).dropna().drop_duplicates("epoch")
            post = hist[hist.epoch >= warm]
            if not post.empty:
                first, last = post.val_r2.iloc[0], post.val_r2.max()
        except (KeyError, ValueError, AttributeError, wandb.errors.CommError):
            # History is best-effort: the summary metrics above are the primary result, and a run
            # whose per-epoch history is unavailable should still contribute its mean.
            pass
        out[arm].append(
            {
                "seed": run.config.get("optim.seed"),
                "r2": run.summary.get("val_r2"),
                "cos": run.summary.get("val_cosine_similarity"),
                "mse": run.summary.get("val_mse"),
                "post_warmup_first": first,
                "post_warmup_best": last,
            }
        )
    return out


def _stat(rows, key):
    vals = [r[key] for r in rows if isinstance(r.get(key), int | float) and not np.isnan(r[key])]
    return (np.mean(vals), np.std(vals), len(vals)) if vals else (np.nan, np.nan, 0)


def main(sweep_id=SWEEP, entity=ENTITY, project=PROJECT):
    """Print the 2x2 table and the verdict."""
    data = collect(sweep_id, entity, project)
    n_done = sum(len(v) for v in data.values())
    print(f"sweep {sweep_id}: {n_done}/12 trials finished")
    print(
        f"BASELINE (constant per-gene train mean): r2 {BASELINE['r2']:+.4f}  "
        f"cos {BASELINE['cos']:.4f}  mse {BASELINE['mse']:.4f}\n"
    )

    print(f"{'arm':20s} {'n':>2s} {'val_r2 mean+/-sd':>22s} {'cos':>14s} {'mse':>14s} {'moved from own start':>22s}")
    summary = {}
    for arm in ARMS:
        rows = data[arm]
        m, s, n = _stat(rows, "r2")
        cm, cs, _ = _stat(rows, "cos")
        mm, ms, _ = _stat(rows, "mse")
        f, _, _ = _stat(rows, "post_warmup_first")
        b, _, _ = _stat(rows, "post_warmup_best")
        summary[arm] = m
        moved = b - f if not (np.isnan(b) or np.isnan(f)) else np.nan
        print(f"{arm:20s} {n:>2d} {m:>13.4f} +/-{s:6.4f} {cm:>8.3f}+/-{cs:5.3f} {mm:>8.4f}+/-{ms:5.4f} {moved:>22.4f}")

    print("\n2x2 of mean val_r2 (baseline -0.0007):")
    print(f"{'':16s} {'offset False':>14s} {'offset True':>14s}")
    for fill, a, b in [
        ("mask_value -1.0", "fill_neg1", "fill_neg1_offset"),
        ("mask_value  0.0", "fill_zero", "fill_zero_offset"),
    ]:
        print(f"{fill:16s} {summary[a]:>14.4f} {summary[b]:>14.4f}")

    if any(np.isnan(v) for v in summary.values()):
        print("\nIncomplete -- verdict withheld until all four arms have finished trials.")
        return summary

    base = summary["fill_neg1"]
    d_off = np.mean([summary["fill_neg1_offset"] - base, summary["fill_zero_offset"] - summary["fill_zero"]])
    d_fill = np.mean([summary["fill_zero"] - base, summary["fill_zero_offset"] - summary["fill_neg1_offset"]])
    print(f"\nmain effect of OFFSET : {d_off:+.4f} r2")
    print(f"main effect of FILL=0 : {d_fill:+.4f} r2")
    reach = {a: v > BASELINE["r2"] - 0.01 for a, v in summary.items()}
    print("\nverdict (criteria fixed before launch, see the sweep yaml):")
    if not any(reach.values()):
        print("  NOTHING reaches the baseline -> neither factor explains it. Next: the criterion")
        print("  (SCELoss), GraphMAE re-mask decoding, or drop the target cell's input (AMICI/NCEM).")
    elif reach["fill_neg1_offset"] and abs(d_fill) < abs(d_off) / 2:
        print("  OFFSET explains it -> adopt model.decoder.mean_offset; fill stays -1.")
    elif reach["fill_zero"] and abs(d_off) < abs(d_fill) / 2:
        print("  FILL explains it -> -1 does not transfer to this panel. Bounds legnini23, does")
        print("  not overturn it.")
    else:
        print("  BOTH contribute -> adopt both; report the 2x2 rather than one number.")
    print("\nNote: an offset arm near 0 may simply be sitting at its initialisation. Check the")
    print("'moved from own start' column -- if it is ~0, the model learned nothing beyond the mean.")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", default=SWEEP)
    ap.add_argument("--entity", default=ENTITY)
    ap.add_argument("--project", default=PROJECT)
    a = ap.parse_args()
    main(a.sweep, a.entity, a.project)
