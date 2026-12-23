"""Summarise a stage-2 REGRESSION seed sweep as mean +/- sd, with the calibration bar subtracted.

``sweep_stability.py summarize`` does the same job for graph classification, but it is hardcoded
to ``val_f1_macro`` and groups by the ``arm`` parameter. A reconstruction seed sweep varies
``optim.seed`` and nothing else, and the number that goes in a record is a **dR2 against that
layer's constant per-gene train-mean predictor**, not an absolute r2.

    python scripts/summarize_seed_sweep.py --sweep_id 6yct0oqx --guard -0.0001
    python scripts/summarize_seed_sweep.py --sweep_id <id> --guard -0.0007 --csv out.csv

``--guard`` is that bar, measured per (layer, split) by scripts/melton25/const_baseline.py. It is
subtracted to give dR2 and is also applied as a pass/fail check per seed: a seed below the bar is
worse-calibrated than predicting the training mean, and an arm where some seeds fail and others
pass is unstable in the way that matters, however good its mean looks.

``val_masked_r2`` is the held-out column under BOTH masking strategies (see
scripts/rank_loss_sweep.py). ``val_r2`` is reported beside it for reference only; never rank or
guard on it for a reconstruction arm.
"""

import argparse
import statistics

import pandas as pd
import wandb

SEED_KEY = "optim.seed"
METRICS = [
    "val_pearson_corr",
    "val_masked_r2",
    "val_masked_pearson_corr",
    "val_r2",
    "val_concordance_corr",
    "val_cosine_similarity",
    "val_mse",
    "epoch",
    "total_parameters",
]


def _flatten(node, prefix=""):
    """Wandb stores the whole nested cfg; flatten it to the dotted names the sweep declares."""
    out = {}
    for key, value in (node or {}).items():
        name = f"{prefix}{key}"
        if isinstance(value, dict) and "value" in value:
            out[name] = value["value"]
        elif isinstance(value, dict):
            out.update(_flatten(value, name + "."))
        else:
            out[name] = value
    return out


def fetch(sweep_id, project, entity):
    sweep = wandb.Api(timeout=90).sweep(f"{entity}/{project}/{sweep_id}")
    rows = []
    for run in sweep.runs:
        cfg = _flatten(run.config)
        row = {"run": run.name, "id": run.id, "state": run.state, "url": run.url, "seed": cfg.get(SEED_KEY)}
        row.update({m: run.summary.get(m) for m in METRICS})
        rows.append(row)
    return sweep, pd.DataFrame(rows)


def _mean_sd(values):
    """Return the mean and sample sd (n-1); with one seed there is no spread, hence None."""
    clean = [v for v in values if pd.notna(v)]
    if not clean:
        return None, None
    return statistics.mean(clean), (statistics.stdev(clean) if len(clean) > 1 else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep_id", required=True)
    ap.add_argument(
        "--guard",
        type=float,
        required=True,
        help="The constant per-gene train-mean predictor's r2 on this layer and split. Subtracted "
        "to give dR2, and applied per seed as a pass/fail calibration check.",
    )
    ap.add_argument("--guard_metric", default="val_masked_r2")
    ap.add_argument("--project", default="InterScale_hyperparameter_sweep")
    ap.add_argument("--entity", default="francesca-drummer")
    ap.add_argument("--csv", default=None, help="Write the per-seed table here (the durable artifact).")
    args = ap.parse_args()

    sweep, df = fetch(args.sweep_id, args.project, args.entity)
    n_all = len(df)
    df = df[df.state == "finished"].sort_values("seed").copy()
    print(f"sweep {args.sweep_id}  ({sweep.config.get('name')})")
    print(f"  {len(df)} finished of {n_all} trials;  bar {args.guard_metric} = {args.guard:+.4f}\n")
    if df.empty:
        return

    df["dR2"] = df[args.guard_metric] - args.guard
    df["passes"] = df[args.guard_metric] >= args.guard
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"  wrote {args.csv}\n")

    cols = [
        "seed",
        "val_pearson_corr",
        args.guard_metric,
        "dR2",
        "val_masked_pearson_corr",
        "val_mse",
        "epoch",
        "passes",
    ]
    print(df[[c for c in cols if c in df.columns]].to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

    print("\n-- mean +/- sd over seeds " + "-" * 40)
    for metric in ("val_pearson_corr", args.guard_metric, "dR2", "val_masked_pearson_corr", "val_mse"):
        if metric not in df.columns:
            continue
        mean, sd = _mean_sd(df[metric])
        if mean is None:
            continue
        spread = f" +/- {sd:.4f}" if sd is not None else "  (n=1, no sd)"
        cv = f"   CV {abs(sd / mean):.2f}" if sd is not None and mean else ""
        print(f"  {metric:<24} {mean:+.4f}{spread}{cv}   [{df[metric].min():+.4f}, {df[metric].max():+.4f}]")

    n_pass = int(df["passes"].sum())
    print(f"\n  seeds at or above the bar: {n_pass} of {len(df)}")
    if n_pass != len(df):
        print("  NOT every seed clears the constant-mean predictor. Report the failure, and do not")
        print("  quote the mean as if the configuration reliably beats the baseline.")
    at_cap = int((df["epoch"] >= 199).sum()) if "epoch" in df.columns else 0
    if at_cap:
        print(f"  {at_cap} of {len(df)} seeds ran to the epoch cap -- truncation-limited, raise the schedule.")


if __name__ == "__main__":
    main()
