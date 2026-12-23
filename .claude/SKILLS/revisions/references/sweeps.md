# Running a sweep stage, and cleaning up after it

Verified against the source on 2026-10-27.
`<root>` below is `/lustre/groups/ml01/projects/2024_spatial_long_range_GT_francesca.drummer/results/revisions`.

Everything launches through `scripts/run.sh`, which resolves the `(dataset, task)` pair via
`config_files/registry.yaml`. Passing `--sweep_cfg` is what selects sweep mode; `--sweep_goal`
defaults to `hyperparmeter` (sic — the typo is in `config/sweep.py::SWEEP_GOALS`) and `--count`
defaults to 30.

```bash
scripts/run.sh --list                                        # registered pairs
sbatch scripts/run.sh melton25 graph_clas                    # one run
sbatch scripts/run.sh melton25 graph_clas --sweep_cfg config_files/sweeps/hyperparameters_melton25.yaml
```

`--sweep_goal` is a validated label, not a dispatch key: `apply_sweep_config` applies whatever
dotted names the yaml declares, so the goal does not change which keys are set. Choose the one
that describes the axis (`hyperparmeter`, `robustness`, `segmentation`, `loss`). There is no
`parameter` goal; use `hyperparmeter` for stage 3 and say so in the record.

## The one switch

`cfg.model.save` gates both write sites in `src/interscale/train/_training.py` — the
`PostWarmupModelCheckpoint` (`:183`) and the final `trainer.save_checkpoint` + `self.save` pair
(`:285`).

**`null` disables best-epoch selection as well as saving.** The same guard builds the callback,
and `train()` restores the best checkpoint before `trainer.validate()` (`:259-266`). Without it
the run prints `WARNING: no best checkpoint found; evaluating FINAL-epoch weights.` and every
reported metric — including the value wandb ranks on — comes from the final epoch.

For stages that keep nothing, use a scratch directory instead, as a single-valued grid parameter:

```yaml
parameters:
  model.save:
    values:
      [
        "/lustre/groups/ml01/projects/2024_spatial_long_range_GT_francesca.drummer/results/revisions/_scratch/melton25/graph_classification/",
      ]
```

Trailing slash required — the path is built by string concatenation.

## Stage 1 — hyperparameter search

```bash
# register once, then run several agents against the same id (also how to resume after walltime)
python src/interscale/main_sweep.py --dataset melton25 --task graph_clas \
    --model_type CombinedModel --sweep_cfg config_files/sweeps/hyperparameters_melton25.yaml \
    --create_only
for i in 1 2 3; do SWEEP_ID=<id> sbatch scripts/run.sh melton25 graph_clas \
    --sweep_cfg config_files/sweeps/hyperparameters_melton25.yaml --count 30; done
```

Record the sweep id immediately — it is the only handle on the trials once scratch is gone.

Then pick the configs to carry forward:

```bash
python scripts/sweep_stability.py propose --dataset melton25 --sweep_id <id> --top_k 8
```

This reads `config_files/sweeps/hyperparameters_<dataset>.yaml`, keeps the top-k distinct configs
by `val_f1_macro`, and writes `stability_<dataset>_candidates.yaml` from the stage-2 template
`config_files/sweeps/stability_<dataset>.yaml`. **That template must exist** — only `chen22` and
`damond19` have one; copy and adapt for a new dataset before running `propose`.

Fill the stage-1 ranking table in the record, then delete the scratch directory.

## Stage 2 — robustness across seeds

The only stage that keeps checkpoints. Give it a permanent, dedicated directory —
`config_files/sweeps/seed.yaml` is the worked example and explains why in its own comments.

```bash
sbatch scripts/run.sh melton25 graph_clas \
    --sweep_cfg config_files/sweeps/stability_melton25_candidates.yaml \
    --sweep_goal robustness --count 5
```

Then:

```bash
python scripts/sweep_stability.py summarize --dataset melton25 --sweep_id <id> \
    --csv <root>/figures/melton25/graph_classification/stability.csv
bash <skill-dir>/references/check_artifacts.sh <results-dir>
```

`summarize` groups by arm and reports mean / sd / min, naming both the best-mean and the most
stable (`mean - sd`) arm. `check_artifacts.sh` must come back clean before those numbers go into
the record.

## Stage 3 — parameter scaling

Vary one size axis (`model.n_embed`, `model.local_component.parameters.hidden_dim`,
`*.num_layers`) with everything else at the stage-1 config, several seeds per point, scratch
`model.save`.

`total_parameters` and `trainable_parameters` are logged to wandb automatically at
`_training.py:238-240`, so the x-axis needs no extra instrumentation. Pull both together:

```python
import wandb, pandas as pd
runs = wandb.Api().sweep("<entity>/<project>/<sweep_id>").runs
pd.DataFrame([
    {"run": r.name,
     "params": r.summary.get("total_parameters"),
     "metric": r.summary.get("val_f1_macro"),
     "seed": r.config.get("optim.seed")}
    for r in runs if r.state == "finished"
]).to_csv("<root>/figures/melton25/graph_classification/param_scaling.csv", index=False)
```

The CSV is the durable artifact; the checkpoints are not.

## Cleanup

Scratch deletion is the step that actually reclaims the disk, and it is irreversible — so look
before deleting, and only after the record's tables are filled in.

```bash
SCRATCH=/lustre/groups/ml01/projects/2024_spatial_long_range_GT_francesca.drummer/results/revisions/_scratch/melton25/graph_classification
du -sh "$SCRATCH"
find "$SCRATCH" -name '*.ckpt' -o -name '*.pt' | wc -l
find "$SCRATCH" -maxdepth 1 -type f | head            # confirm it is what you think it is
rm -rf "$SCRATCH"                                     # only once the record is written
```

To see what any directory is currently holding:

```bash
du -sh <dir>
find <dir> \( -name '*.ckpt' -o -name '*.pt' \) | wc -l
bash <skill-dir>/references/check_artifacts.sh <dir>
```

For reference, on 2026-10-27 `results/legnini23_revision/` held 646 model files in 4.4 GB, and
`results/legnini23/` 459 files with 403 `-vN` checkpoints — almost all of it from stages that
only ever needed a ranking.
