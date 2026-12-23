# Scripts for reproducibility of figures

Each figure in the InterScale manuscript is produced by a script here, from results written by a
registered `(dataset, task)` run. This file is the map from one to the other.

## Graph classification

Three model arms are compared: **GCN** (local only), **Transformer only** (global only), and
**InterScale** (GCN + Transformer).

1. Sweep for hyperparameter settings → select the best config.
2. Re-run that config across seeds 40–45 → report stability.

## Running a registered pair

Which config a pair resolves to is decided by `config_files/registry.yaml`, not by any script.

```bash
scripts/run.sh --list                                  # every registered pair
sbatch scripts/run.sh melton25 graph_clas              # one run
sbatch scripts/run.sh melton25 graph_clas \
    --sweep_cfg config_files/sweeps/hyperparameters_melton25.yaml    # a sweep
```

Configs layer most-general-first, later winning:
`base.yaml` → `datasets/<dataset>.yaml` → `tasks/<task>.yaml` → the pair's `overrides:` block.

Where a run _saves_ is not part of that layering: it is derived from the pair as
`<results_root>/models/<dataset>/<task>/`, using the `results_root:` and `task_dirs:` declared
once at the top of `registry.yaml`. A new pair needs no path of its own.

## Where results go

```
/lustre/groups/ml01/projects/2024_spatial_long_range_GT_francesca.drummer/results/revisions/
├── figures/<dataset>/<task>/     rendered figures, and the CSV each one is drawn from
├── models/<dataset>/<task>/      seed-robustness checkpoints ONLY
└── _scratch/<dataset>/<task>/    hyperparameter and parameter sweeps; deleted after recording
```

The written account of each pair is **not** on lustre — it lives in the repo at
`records/<dataset>/<task>/RECORD.md`, in the working tree but gitignored.

`<dataset>` is the registry key exactly as `--dataset` takes it. `<task>` is a spelled-out
directory name, not the registry key:

| registry task key      | directory              | what it is                                                   |
| ---------------------- | ---------------------- | ------------------------------------------------------------ |
| `graph_clas`           | `graph_classification` | one label per sample graph                                   |
| `node_ct`, `node_clas` | `node_classification`  | one label per cell                                           |
| `node_reg`             | `node_mask`            | masked reconstruction, whole cells blanked                   |
| `node_reg_genemask`    | `node_genemask`        | masked reconstruction, single `(cell, gene)` entries blanked |

The two reconstruction arms are named for **what they mask**, not for the regression, because
masking granularity is the only thing that separates them. Their metrics share names but are
computed over different entry sets, so a `val_r2` from one is not comparable with the other as an
absolute number — see `CLAUDE.md` § Masking.

## Which runs keep a model

Only the seed-robustness stage. A hyperparameter sweep exists to produce a _ranking_ and a
parameter sweep a _curve_; neither is loaded again, so both write to `_scratch/` and are deleted
once their numbers are in the record.

Do **not** set `model.save: null` to avoid saving. The same value gates the checkpoint callback,
and the best-epoch checkpoint is what `train()` restores before `trainer.validate()` — without it
the run reports final-epoch metrics, including the value wandb ranks trials on. Point
`model.save` at a `_scratch/` path instead.

Full procedure, per-stage commands and the artifact checker: `.claude/SKILLS/revisions/`.

## Configs and this directory move to the reproducibility repo

`config_files/*.yaml` is gitignored in this repo and is **not** version-controlled anywhere yet.
The configs and these scripts belong in
[theislab/InterScale_reproducibility](https://github.com/theislab/InterScale_reproducibility),
which already tracks yaml and is organised per dataset. Until that move, the resolved `cfg` dump
inside each `RECORD.md` is the only record of what a run was configured to do.
