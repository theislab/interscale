"""Rank a loss-function sweep by ``val_pearson_corr`` under a calibration guard.

Pearson is invariant to any per-gene affine rescaling of the predictions (see the comment at
``train/_trainingplans.py:408``), so the top trial by correlation can be a decoder whose output
scale has drifted by an order of magnitude -- on legnini sweep ``b09ro15p`` the Pearson winner
scored ``val_r2`` -113.4. Such a model is useless for the gene-rank and net-flow analyses that
run off stage-2 checkpoints.

So the winner is the best ``val_pearson_corr`` among trials that ALSO satisfy

    val_masked_r2 >= <the constant per-gene train-mean predictor's r2 on this split and layer>

Use ``--guard_metric val_masked_r2`` on EVERY reconstruction arm, cell-masked or gene-masked;
the ``val_r2`` default is correct only for a task with no held-out entries at all. The baseline
is the same number either way: on a random cell subsample it moves by <0.0002 (legnini -0.0156
-> -0.0157 at rate 0.5, melton -0.0007 -> -0.0008 at rate 0.3), so only the COLUMN matters.

The guard lives here rather than in the sweep yaml because wandb's sweep ``metric`` is a single
scalar with no room for a constraint, and because a guarded sweep *objective* would also change
which epoch each trial restores -- conflating selection with reporting.

    python scripts/rank_loss_sweep.py --sweep_id d08hjdyk --guard -0.0007
    python scripts/rank_loss_sweep.py --sweep_id tq4d0x6a --guard -0.0156 --csv out.csv

Baselines measured for this round (val split, ``log1p_norm``):

    legnini23  split      r2 -0.0156   cos 0.8402   mse 0.3928
    melton25   split_fov  r2 -0.0007   cos 0.6151   mse 0.0288
"""

import argparse

import pandas as pd
import wandb

# Axes the sweeps vary. Printed in the ranking table so a row can be read without opening wandb.
AXES = [
    "optim.loss",
    "model.decoder.mean_offset",
    "dataset.mask_percentage",
    "dataset.mask_value",  # constant on most arms (skipped from the per-axis table); searched on melton25/node_reg_fovz
    "optim.lr",
    "optim.wd",
    "optim.lr_warmup",
    "model.n_embed",
    "model.local_component.parameters.num_layers",
    "model.local_component.parameters.hidden_dim",
    "model.local_component.parameters.dropout_local",
    "model.global_component.parameters.num_layers",
    "model.global_component.parameters.n_heads",
    "model.global_component.parameters.dim_feedforward",
    "model.global_component.parameters.dropout_global",
    "model.decoder.dropout_decoder",
    "dataset.batch_size",
]
# val_masked_* exist only under gene masking, where every cell is a target and only the blanked
# entries are scored. They exist under CELL masking too -- _base_global_module.py:179 broadcasts
# batch.mask over the gene axis -- so val_masked_* is the held-out score on BOTH arms and val_*
# is not. Guard on val_masked_r2 always.
METRICS = [
    "val_pearson_corr",
    "val_r2",
    "val_concordance_corr",
    "val_cosine_similarity",
    "val_mse",
    "val_masked_pearson_corr",
    "val_masked_r2",
    "test_pearson_corr",
    "test_r2",
    "epoch",
    "total_parameters",
]
SHORT = {a: a.split(".")[-1] for a in AXES}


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
        row = {"run": run.name, "id": run.id, "state": run.state, "url": run.url}
        row.update({a: cfg.get(a) for a in AXES})
        row.update({m: run.summary.get(m) for m in METRICS})
        rows.append(row)
    return sweep, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep_id", required=True)
    ap.add_argument(
        "--guard",
        type=float,
        required=True,
        help="Constant per-gene train-mean predictor's val_r2 on this split and layer. Trials "
        "below it are reported but excluded from the winner.",
    )
    ap.add_argument(
        "--guard_metric",
        default="val_r2",
        help="Which r2 the guard is applied to. ALWAYS val_masked_r2 for a reconstruction arm, "
        "under EITHER masking strategy. val_* covers every cell the transformer produced, "
        "masked and unmasked; val_masked_* covers only the held-out entries. This is true of "
        "cell masking too -- _base_global_module.py:179 builds the entry_mask by broadcasting "
        "batch.mask over the gene axis, so the masked_ companions are logged on both arms. "
        "The gap is large and its SIGN differs by strategy, so neither direction is safe to "
        "assume: gene arm tq4d0x6a/sl8nhbff had val_r2 +0.1026 vs val_masked_r2 -0.0640 "
        "(unmasked entries copied), while cell arm pyao75av had val_r2 +0.0758 vs "
        "val_masked_r2 +0.1314 (the decoder is trained only on rows whose own input was "
        "MASK_VALUE, so true-valued input rows are out of distribution for it). Guarding the "
        "cell arms on val_r2 wrongly failed 26 of 60 melton trials and produced a spurious "
        "0/60 negative result.",
    )
    ap.add_argument("--metric", default="val_pearson_corr")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--project", default="InterScale_hyperparameter_sweep")
    ap.add_argument("--entity", default="francesca-drummer")
    ap.add_argument("--csv", default=None, help="Write every finished trial here (the durable artifact).")
    args = ap.parse_args()

    sweep, df = fetch(args.sweep_id, args.project, args.entity)
    n_all = len(df)
    df = df[df.state == "finished"].copy()
    print(f"sweep {args.sweep_id}  ({sweep.config.get('name')})")
    print(
        f"  {len(df)} finished of {n_all} trials;  ranked on {args.metric};  guard {args.guard_metric} >= {args.guard:+.4f}\n"
    )
    if df.empty:
        return

    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"  wrote {args.csv}\n")

    if args.guard_metric not in df.columns or df[args.guard_metric].isna().all():
        raise SystemExit(
            f"ERROR: --guard_metric {args.guard_metric} is absent from every trial in this sweep. "
            "val_masked_* is logged only under gene masking; use val_r2 for a cell-masking arm."
        )
    df["passes_guard"] = df[args.guard_metric] >= args.guard

    # --- the loss question, which is what the sweep exists for --------------------------------
    print("-- by loss (all finished trials) " + "-" * 50)
    by_loss = df.groupby("optim.loss").agg(
        n=("run", "size"),
        n_pass=("passes_guard", "sum"),
        pearson_max=(args.metric, "max"),
        pearson_median=(args.metric, "median"),
        r2_max=(args.guard_metric, "max"),
        r2_median=(args.guard_metric, "median"),
    )
    print(by_loss.sort_values("pearson_max", ascending=False).to_string(float_format=lambda v: f"{v:+.4f}"))

    kept = df[df.passes_guard]
    print(f"\n-- by loss (GUARDED: {len(kept)} of {len(df)} trials pass) " + "-" * 32)
    if kept.empty:
        print("  NO TRIAL PASSES THE GUARD. Every configuration is worse-calibrated than the")
        print("  constant per-gene mean. Do not pick a winner from this sweep -- report that.")
    else:
        gl = kept.groupby("optim.loss").agg(
            n=("run", "size"),
            pearson_max=(args.metric, "max"),
            pearson_median=(args.metric, "median"),
            r2_at_best=(args.guard_metric, "max"),
        )
        print(gl.sort_values("pearson_max", ascending=False).to_string(float_format=lambda v: f"{v:+.4f}"))

    # --- flat-or-not, per axis ----------------------------------------------------------------
    print("\n-- per-axis medians (guarded trials only; a flat column means the axis did not matter) ")
    for axis in AXES:
        if axis == "optim.loss" or kept.empty or kept[axis].nunique() < 2:
            continue
        g = kept.groupby(axis)[args.metric].agg(["size", "median", "max"])
        cells = "  ".join(f"{idx}: {r['median']:+.4f} (n={int(r['size'])})" for idx, r in g.iterrows())
        print(f"  {SHORT[axis]:<18} {cells}")

    # --- the rankings -------------------------------------------------------------------------
    cols = ["run", args.metric, args.guard_metric, "passes_guard"] + AXES
    cols = list(dict.fromkeys(cols))
    cols = [c for c in cols if c in df.columns]
    rename = {a: SHORT[a] for a in AXES}

    print(f"\n-- TOP {args.top} UNGUARDED (what ranking on {args.metric} alone would pick) " + "-" * 10)
    top = df.sort_values(args.metric, ascending=False).head(args.top)[cols].rename(columns=rename)
    print(top.to_string(index=False))

    print(f"\n-- TOP {args.top} GUARDED (the actual candidates) " + "-" * 28)
    if kept.empty:
        print("  none")
    else:
        topg = kept.sort_values(args.metric, ascending=False).head(args.top)[cols].rename(columns=rename)
        print(topg.to_string(index=False))
        best = kept.sort_values(args.metric, ascending=False).iloc[0]
        print(f"\nBEST GUARDED TRIAL: {best['run']}")
        print(
            f"  {args.metric} {best[args.metric]:+.4f}   "
            f"{args.guard_metric} {best[args.guard_metric]:+.4f}   "
            f"dR2 {best[args.guard_metric] - args.guard:+.4f}"
        )
        for extra in (
            "val_concordance_corr",
            "val_cosine_similarity",
            "val_mse",
            "val_masked_pearson_corr",
            "val_masked_r2",
        ):
            if pd.notna(best.get(extra)):
                print(f"  {extra} {best[extra]:+.4f}")
        print(f"  stopped at epoch {best.get('epoch')}   {best['url']}")
        print("\n  config:")
        for axis in AXES:
            print(f"    {axis}: {best[axis]}")


if __name__ == "__main__":
    main()
