---

name: graph-clas-benchmark
description: Benchmark graph-label classification (one condition label per sliding window/sample) for the three InterScale manuscript arms — GCN (LocalModel), PCATransformer (GlobalModel + PCA) and InterScale (CombinedModel) — on a registered dataset, from the stage-1 hyperparameter sweep through the stage-2 five-seed sweep to a notebook with per-condition test-F1 bars and Welch t-test significance brackets, logged to a dataset-specific wandb project. Use this skill whenever the user wants graph classification results, a model comparison figure, "test F1 per condition", significance between GCN/PCATransformer/InterScale, stage 1 / stage 2 / seed-stability sweeps, or to repeat the melton25 graph-classification figure for another dataset (vannan25, damond19, chen22, ...), even if they only name one of the steps.
---

# Graph-classification benchmark: three arms, two stages, one figure

Output: one notebook per dataset, `InterScale_reproducibility/notebooks/<dataset dir>/graph_class_performance.ipynb`,
with a bar plot of test F1 per condition (mean ± SD over 5 seeds) for GCN, PCATransformer and
InterScale, Welch t-test brackets InterScale vs each baseline, and the tables behind it. The
figure is also saved to `InterScale_reproducibility/figures/<dataset>/graph_class/`.

## Read first

- `CLAUDE.md` (repo root): config system, registry, masking.
- The headers of `config_files/sweeps/hyperparameters_melton25.yaml` and `stability_melton25.yaml`:
  the original version of this pipeline, with the reasoning for one stage-1 file serving all three arms.
- Run every Python step in the Apptainer container
  (`/ictstr01/groups/ml01/workspace/francesca.drummer/tools/apptainer_containers/interscale/run_interscale.sh <script> ...`),
  never `uv run`: home has a 46 GB quota and a `.venv` has already filled it once.

## The three arms

| label in figure | `MODEL_TYPE`    | what trains                      | config detail                                                                                                      |
| --------------- | --------------- | -------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| GCN             | `LocalModel`    | local GCN only                   | global keys dropped from the sweep automatically                                                                   |
| PCATransformer  | `GlobalModel`   | transformer on PCA of expression | `scripts/sweep_graph_clas.sh` adds `--set model.global_component.parameters.type_gex_embedding=PCA` in both stages |
| InterScale      | `CombinedModel` | GCN → transformer                | `type_gex_embedding` stays None                                                                                    |

`scripts/sweep_graph_clas.sh` drives everything; one invocation handles one arm and one step.
Give every step of an arm the same `MODEL_TYPE` and every step of the benchmark the same
`SWEEP_PROJECT`: agents, `propose` and the notebook look sweeps up in that project.

## Step 0: check the dataset is ready

1. `python src/interscale/main.py --list` (in the container) shows `<dataset>/graph_clas`. If
   not, register it in `config_files/registry.yaml` (task `tasks/graph_clas.yaml`, override
   `dataset.prediction_obs`) with a `datasets/<dataset>.yaml`.
2. `config_files/sweeps/hyperparameters_<dataset>.yaml` and `stability_<dataset>.yaml` exist.
   If not, copy the vannan25 pair and change only what the data dictates:
   - `dataset.batch_size` values: attention memory grows with batch × heads × max_seq_len²;
     batch 8 at max_seq_len ≈ 4000 with 4 heads and 4 layers peaked at 29 GB.
   - `model.n_embed` values must stay ≤ the number of genes (it is the PCA rank for the GlobalModel arm).
   - `optim.lr_warmup` values below `optim.min_epochs`.
   - stage-1 `model.save` points at `<results_root>/_scratch/<dataset>/graph_classification/`.
   - stage-2 `optim.seed: [40, 41, 42, 43, 44]` and a `baseline` arm equal to the resolved
     config for the widest model (CombinedModel). Verify it by resolving the config and comparing
     key by key; `propose` trims it for the other two arms.
3. Validate before spending GPU time: for each model type, `build_sweep_config(yaml,
   prediction_task="classification", model_type=M)` and apply ~100 random trials with
   `apply_sweep_config` against `resolve_config(dataset, "graph_clas")`. Graph-level tasks are
   unmasked; a sweep that sets `dataset.mask_percentage > 0` is rejected by design.

## Step 1: stage-1 hyperparameter search, all three arms

```bash
for M in LocalModel GlobalModel CombinedModel; do
  MODEL_TYPE=$M SWEEP_PROJECT=<project> N_AGENTS=4 COUNT=15 \
      bash scripts/sweep_graph_clas.sh <dataset> stage1
done
```

Run it directly with `bash` on a node that reaches api.wandb.ai and can `sbatch` (the GPU
agents are submitted by it). Each prints `SWEEP_ID=...`, a wandb URL and the agent job IDs;
record all three. 4 agents × 15 trials = 60 random trials per arm; trials are ranked on
`val_f1_macro`. Wait with a background loop on `squeue --me -h -o %j` filtered to the job
names `<dataset>_<local|global|combined>_hyperparmeter_agent`, not with repeated polling.

When they finish, check before moving on: `sacct -j <ids>` states, and in
`logs/<dataset>_<arm>_hyperparmeter_agent_*.out` the counts of `Restoring best` (trials that
finished) versus `sweep trial failed` (OOM or errors). A model with many failures needs smaller
batch sizes, not a stage 2.

## Step 2: stage-2 seed stability (5 seeds)

```bash
for M in LocalModel GlobalModel CombinedModel; do
  MODEL_TYPE=$M SWEEP_PROJECT=<project> TOP_K=3 \
      bash scripts/sweep_graph_clas.sh <dataset> propose <stage-1 sweep id of M>
  MODEL_TYPE=$M SWEEP_PROJECT=<project> N_AGENTS=4 \
      bash scripts/sweep_graph_clas.sh <dataset> stage2
done
```

`propose` writes `config_files/sweeps/stability_<dataset>_<local|global|combined>_candidates.yaml`:
the top-3 distinct stage-1 configurations plus `baseline`, each run with seeds 40–44
(4 arms × 5 seeds = 20 runs per model). Stage-2 checkpoints go to the registry-derived
`<results_root>/models/<dataset>/graph_classification/`; arms of different models share that
folder safely because the checkpoint name includes the components. Record the three stage-2
sweep IDs.

## Step 3: the notebook

```bash
run_interscale.sh .claude/SKILLS/graph-clas-benchmark/scripts/make_notebook.py \
    --dataset <dataset> --title "<Author> et al., <year>" --project <project> \
    --gcn <stage-2 id> --pcatransformer <stage-2 id> --interscale <stage-2 id> \
    --out /home/icb/francesca.drummer/1-Projects/A3_InterScale/InterScale_reproducibility/notebooks/<dataset dir>/graph_class_performance.ipynb
run_interscale.sh -m jupyter nbconvert --to notebook --execute --inplace <that notebook>
```

The notebook only holds parameters and calls; the analysis is
`InterScale_reproducibility/src/graph_clas_figure.py` (tested in
`InterScale_reproducibility/tests/test_graph_clas_figure.py`). Change behaviour there, not in a
copy inside a notebook.

## Why the analysis is built this way

- **One configuration per arm, chosen on validation F1.** Choosing the configuration with the best
  test score and then reporting that score inflates it. `select_arms` never reads test columns.
- **Welch's unpaired t-test, not a paired one.** Seed 40 of GCN and seed 40 of InterScale share no
  initialisation, so seeds are not matched units across architectures.
- **Uncorrected p-values, labelled ns / * / ** / ***.** Matches the manuscript figure. Say so in the
  legend; mention Holm correction if the user plans more comparisons.
- **The error bar is seed variation on one split.** It measures training randomness, not how the
  result transfers to other patients or slides. When a dataset has few test donors per class
  (vannan25: one control patient in test), say that next to the figure. Leave-one-slide/patient-out
  folds answer the transfer question; report them per fold, and compare methods by paired
  differences within a fold.
- **Metric names.** Current runs log `val_f1_macro`, `test_f1_macro` and `test_f1_<class>`
  (class names from the label's categories, e.g. `test_f1_Control`). `src/wandb.py::Wandb_evaluation`
  expects the older `test_f1_class_*` names and will find nothing in new runs.

## Report back to the user

A table with, per arm: stage-1 sweep ID, stage-2 sweep ID, wandb links, SLURM job IDs, finished /
failed trial counts; the selected configuration per arm with its validation mean ± SD; the
per-condition test F1 (mean ± SD, n seeds) and the t-test p-values; the notebook and figure
paths. State anything not done (e.g. the notebook not executed) explicitly.
