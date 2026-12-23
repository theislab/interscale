---

name: revisions
description: Reproducibility discipline for InterScale training runs and sweeps — which sweep stage keeps model checkpoints and which only needs a ranking, how to name an arm so checkpoints cannot collide, which of the three saved artifacts is authoritative, and the per-task record that accumulates hyperparameter, robustness and parameter results in one file. Use this skill whenever the user is about to launch, re-run, sweep, or document an InterScale experiment, asks where a result or checkpoint came from, wants to stop saving every model, wants to reproduce or re-load a trained model, mentions sweeps, run records, seeds, stability, checkpoint naming, `model.save`, or `-v1.ckpt` files, or asks what has been run so far — even if reproducibility is never named.
---

# Reproducibility discipline for InterScale runs

## Read first

1. `CLAUDE.md` (repo root) — config system, model/module hierarchy, masking axes.
2. `config_files/registry.yaml` — the dataset/task pairs that exist and how configs layer.
3. `references/sweeps.md` (this skill) — per-stage commands and the checkpoint-cleanup recipe.
4. `references/artifacts.md` (this skill) — what each saved file is and how to verify a set agrees.
5. `.claude/background.md` — only when the run's _scientific_ framing matters, not its bookkeeping.

Paths written `references/...` and `templates/...` below are relative to this skill's own
directory, so they stay correct if it is moved or renamed.

Verified against the source on 2026-10-27. If a function or line reference has moved, locate it
before trusting the surrounding claim.

## What this skill is for

Making any InterScale number re-derivable — without keeping every model that ever trained.
Most runs do not need a checkpoint. A hyperparameter trial exists to produce a _ranking_; a
parameter-scaling run exists to produce a _point on a curve_. Only runs you will genuinely load
again are worth the disk and the ambiguity.

The durable output of a stage is therefore its **record**, not its weights.

Scope is the experimental side only: what to save, where, and what the written record says.
Manuscript prose and response letters belong to the ARS plugin (`/ars-revision-coach`).

## Where everything goes

Results from the revision round live under one root on lustre:

```
/lustre/groups/ml01/projects/2024_spatial_long_range_GT_francesca.drummer/results/revisions/
├── figures/<dataset>/<task>/     rendered figures, and the CSV each one is drawn from
├── models/<dataset>/<task>/      stage-2 checkpoints only
└── _scratch/<dataset>/<task>/    stages 1 and 3; deleted once the record is written
```

The written record lives in the **repo**, not on lustre, so it opens in the editor alongside the
code:

```
<repo>/records/<dataset>/<task>/RECORD.md
```

`<dataset>` is the registry key, exactly as `--dataset` takes it (`melton25`, `legnini23_coarse`).
`<task>` is the spelled-out name, not the registry key. The two reconstruction arms are named
for what they mask rather than for the regression, because the masking granularity is the
thing that distinguishes them (`CLAUDE.md` § Masking):

| registry task key      | directory                                                              |
| ---------------------- | ---------------------------------------------------------------------- |
| `graph_clas`           | `graph_classification`                                                 |
| `node_ct`, `node_clas` | `node_classification`                                                  |
| `node_reg`             | `node_mask` — masked reconstruction, whole cells blanked               |
| `node_reg_genemask`    | `node_genemask` — masked reconstruction, single `(cell, gene)` entries |

**`model.save` is derived, never written per pair.** `registry.yaml` declares the root and the
task directory names once:

```yaml
results_root: <root>/
task_dirs:
  graph_clas: graph_classification
  node_reg: node_mask
  ...
```

and `config/registry.py::results_dir` builds `<results_root>/<kind>/<dataset>/<task_dir>/` from
the `--dataset` and `--task` the user gave. Adding a pair to the registry therefore needs no path
at all, and no two pairs can drift apart. The same function serves `figures/` and `_scratch/`.

An explicit `model.save` still wins wherever one is set — in a pair's `overrides:` block, or in a
sweep yaml, which is how a sweep redirects its trials into `_scratch/`.

The dataset files keep a dataset-level `save:` as a fallback for `--cfg` one-offs, which bypass
the registry entirely; without it such a run would write nothing _and_ silently report
final-epoch metrics. Registry-resolved runs ignore it, since the derived value is applied last.

`_scratch/` is a **sibling** of `models/`, never a subdirectory of it, so deleting a scratch
tree can never reach a checkpoint you meant to keep.

`records/` is in the repo working tree but is gitignored, so a record opens in one click and
still never reaches GitHub. It is the only piece of the four that is not on lustre.

## Configuration has no version history

`.gitignore` line 9 ignores `*.yaml`, and `config_files/` is not force-added — so the registry,
the dataset files, the task files and every sweep yaml are **untracked**. There is no `git log`
for the configuration that produced any result, and no way to recover what a file said last week.

Two consequences, both load-bearing:

1. **The resolved `cfg` dump in the record is the only provenance that survives.** Pasting it is
   mandatory, not a nicety — the commit sha pins the code but pins nothing about the config.
2. **Edits to `config_files/` are irreversible.** Copy a file before changing it if the current
   values matter.

## The three sweep stages

A `(dataset, task)` pair is normally taken through these in order. They differ in what survives.

| Stage                 | Decides                                | Keep checkpoints? | What the record gains                             |
| --------------------- | -------------------------------------- | ----------------- | ------------------------------------------------- |
| **1. Hyperparameter** | which config to carry forward          | **No**            | ranking of configs tried, sweep id, chosen config |
| **2. Robustness**     | how stable that config is across seeds | **Yes**           | mean ± sd per seed, checkpoint paths              |
| **3. Parameter**      | performance vs model size              | **No**            | metric against `total_parameters`, per point      |

Only stage 2 produces models you will load again — the reconstructions, attention extraction and
gene-loading analyses all run off those checkpoints. Stages 1 and 3 are answered entirely by
wandb plus the record.

`scripts/sweep_stability.py` already bridges stages 1 → 2 for `graph_clas`:

```bash
python scripts/sweep_stability.py propose   --dataset chen22 --sweep_id <stage-1 id> --top_k 8
python scripts/sweep_stability.py summarize --dataset chen22 --sweep_id <stage-2 id> --csv out.csv
```

`propose` keeps the top-k distinct configs by `val_f1_macro` and writes them as arms of
`stability_<dataset>_candidates.yaml`; `summarize` reports mean / sd / min per arm and names both
the best-mean and the most stable (highest `mean - sd`). It needs
`config_files/sweeps/stability_<dataset>.yaml` to exist as the stage-2 template — currently only
`chen22` and `damond19` have one.

## The save policy, and the trap in it

`cfg.model.save` is the only switch. It guards **both** write sites in
`src/interscale/train/_training.py` — the `PostWarmupModelCheckpoint` construction (`:183`) and
the final `trainer.save_checkpoint(...)` + `self.save(...)` pair (`:285`). Set it to `null` and
nothing is written.

**Do not use `null` for a sweep you intend to rank.** The same guard builds the checkpoint
callback, and `train()` restores the best checkpoint before `trainer.validate()`
(`_training.py:259-266`). With no callback, `best_ckpt` is empty, the run prints

```
WARNING: no best checkpoint found; evaluating FINAL-epoch weights.
```

and every validation metric — including the last-logged value wandb ranks the trial on — comes
from the **final epoch instead of the best one**. Under early stopping that is `optim.patience`
epochs past the best. The sweep still completes and still produces a ranking; the ranking just
answers a different question than you asked.

**So: for stages 1 and 3, point `model.save` at a scratch directory and delete it afterwards.**
Best-epoch selection stays intact, and nothing durable accumulates.

```yaml
# in the sweep yaml, as a single-valued grid parameter
model.save:
  values: [
      "/lustre/groups/ml01/projects/2024_spatial_long_range_GT_francesca.drummer/results/revisions/_scratch/<dataset>/<task>/",
    ] # trailing slash required
```

The trailing slash is not cosmetic: the path is built by string concatenation
(`cfg.model.save + run_name + "model.ckpt"`).

Cleanup, and the exact `du`/`find` commands to check what a stage left behind, are in
`references/sweeps.md`.

> A cleaner fix exists but is a code change, not a config one: when `model.save` is `null`,
> still build the checkpoint callback against a temporary directory so best-epoch restore works,
> and skip only the two final saves. Roughly six lines in `_training.py`. Worth doing if scratch
> directories become a nuisance; until then the scratch pattern is equivalent and needs no patch.

## The naming contract

`tl.utils.get_model_filename_prefix` (`src/interscale/tl/utils.py:54`) builds every filename:

```
{dataset.name}_{prediction_task[:4]}_{prediction_level}_{optim.seed}_{local_component}_{global_component}_
```

It contains nothing about mask strategy, rate, lr, loss, decoder type, dual-vs-single decoder,
donor bias or segmentation noise. Two runs differing only in `mask_strategy` produce identical
prefixes.

**So `cfg.dataset.name` is the arm identifier, not the dataset identifier** — which is why the
existing results hold `legnini23_genemask`, `dual_legnini23_coarse` and
`dual_legnini23_donorbias_genemask_l2_1em1`. Nothing in the code validates this; forgetting is
silent. This matters only for stage 2, since it is the only stage that keeps files.

## Hard constraints

1. **Only stage 2 writes to a permanent directory.** Stages 1 and 3 go to `_scratch/` and are
   deleted when the record is written.
2. **Never `model.save: null` on a ranked sweep** — it silently moves the reported metric to the
   final epoch. Scratch directory instead.
3. **One arm, one `dataset.name`**, encoding every axis varied; values as `1em1`, not `0.1`.
4. **A `-vN.ckpt` file is an unidentifiable run.** Lightning appends `-v1`, `-v2`, … when the
   name is taken. Never cite, load or publish from one.
5. **Give each sweep its own `model.save` subdirectory.** `config_files/sweeps/seed.yaml` already
   does this and documents why; `component_ablation_cell/` is the only results directory in the
   project that scans clean, and it is the only one that follows this.
6. **Seeds 40–44, more than one.** The seed is in the prefix, so seeds never collide. A
   single-seed result is a pilot.
7. **Record before you launch.** An unrecorded run is indistinguishable from one that never
   happened once the scrollback is gone.

## Running a stage

**1 — Fix the stage.** Write the stage's header block in the task record _before_ launching:
which of the three stages, what it decides, which config it starts from, where `model.save`
points, and whether that directory is scratch or permanent.

**2 — Resolve the config explicitly.**

```bash
python src/interscale/main.py --list                       # what pairs exist
python src/interscale/main.py --dataset melton25 --task graph_clas --model_type CombinedModel
sbatch scripts/run.sh legnini23 node_reg \
    --sweep_cfg config_files/sweeps/seed.yaml --sweep_goal robustness --count 5
```

Layering is `base.yaml` → `datasets/<dataset>.yaml` → `tasks/<task>.yaml` → `registry.yaml`
overrides, later winning. `main()` prints the merged `cfg` at `src/interscale/main.py:37` — paste
it into the record for a single run; for a sweep, the sweep yaml plus the sweep id is the
equivalent. Record `git rev-parse --short HEAD` and whether the tree was dirty.

**3 — Launch.** `set_full_reproducibility(cfg.optim.seed)` seeds `random`, `numpy`, `torch` and
CUDA and sets `cudnn.deterministic = True`, `benchmark = False` (`main.py:36`). Determinism holds
per seed _on the same hardware and library versions_, so note the GPU in the record. With
`wandb.use: true` each run logs under the filename prefix, and `total_parameters` /
`trainable_parameters` are logged automatically (`_training.py:238-240`) — stage 3's x-axis needs
no extra instrumentation.

**4 — Verify, stage 2 only.**

```bash
bash references/check_artifacts.sh <results-dir>
```

Flags `-vN` files and any `model.pt` older than the checkpoints beside it. Clean output is
required before any stage-2 number enters the record.

**5 — Update the task record.** One file per `(dataset, task)`, appended to as stages complete —
see the next section.

**6 — Evaluation outputs.** A figure and the table behind it go together in
`figures/<dataset>/<task>/`, with arm and seed as _columns_ in the table, not only in its
filename. Figure scripts live in `scripts/`, listed in `scripts/README.md`.

## The task record

One `RECORD.md` per `(dataset, task)` pair, at `records/<dataset>/<task>/RECORD.md` in the
repo. Start it from `templates/task_record.md`.

It is in the working tree so it opens next to the code, and gitignored so it never reaches
GitHub. It is the thing that outlives the checkpoints: it survives scratch cleanup, and it
carries the links to every model and figure the pair produced, so a figure can always be traced
back to the run that made it.

Because it is the only artifact _not_ on lustre, it is also the only one with no second copy —
worth keeping in mind when the configs and scripts move to `InterScale_reproducibility`. Each stage appends its own section; nothing is overwritten. When a stage is re-run the
old section stays and is marked superseded, with one line saying why.

Because the configs are untracked (above), the record's `cfg` dump is the only surviving
statement of what the run was configured to do.

## Anti-patterns

- **Keeping stage-1 checkpoints "just in case".** 646 model files and 4.4 GB currently sit in
  `legnini23_revision/`, almost none of which will be loaded. The ranking was the deliverable.
- **`model.save: null` to save disk on a sweep.** See the trap above.
- **Re-running an arm to "refresh" it.** It forks the directory into inconsistent states. New
  run, new arm name.
- **Reading `-v7.ckpt` because it is newest.** Newest is not most-correct and cannot be traced.
- **Loading `model.pt` without checking its mtime** — `BaseModel.save()` defaults to
  `overwrite=False` and returns silently when the file exists.
- **A result in the manuscript whose `(dataset, task)` has no record file.**

## Deliverables

Per `(dataset, task)` — the record in the repo, the rest under the revisions root:

1. `<repo>/records/<dataset>/<task>/RECORD.md` — one section per stage, linking to 2 and 3.
2. `models/<dataset>/<task>/` — stage-2 checkpoints only, unambiguous prefixes, scanning clean.
3. `figures/<dataset>/<task>/` — each figure and the CSV it is drawn from.
4. `_scratch/<dataset>/<task>/` — deleted.
