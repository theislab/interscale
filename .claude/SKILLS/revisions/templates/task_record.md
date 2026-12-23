# <dataset> / <task>

Lives at `records/<dataset>/<task>/RECORD.md` in the repo — in the working tree so it opens
beside the code, and gitignored so it never reaches GitHub. Each stage **appends** its own section as it completes; nothing here is
overwritten. A re-run adds a new section and marks the old one superseded with one line saying why.

|               |                                                         |
| ------------- | ------------------------------------------------------- |
| Registry pair | `--dataset <d> --task <t>`                              |
| `model_type`  | `CombinedModel` / `LocalModel` / `GlobalModel`          |
| Metric        | `val_f1_macro` (classification) / `val_r2` (regression) |
| wandb project |                                                         |
| Status        | `stage 1 running` / `stage 2 done` / `final`            |

## Where this pair's outputs are

Fill these in as they are produced — this block is what makes a figure traceable back to a run.

| What                   | Path                                |
| ---------------------- | ----------------------------------- |
| Models (stage 2 only)  | `<root>/models/<dataset>/<task>/`   |
| Figures + their tables | `<root>/figures/<dataset>/<task>/`  |
| Scratch (deleted)      | `<root>/_scratch/<dataset>/<task>/` |

| Figure / panel | File | Table it is drawn from | Stage |
| -------------- | ---- | ---------------------- | ----- |
|                |      |                        |       |

| Checkpoint prefix | Seeds | Path |
| ----------------- | ----- | ---- |
|                   |       |      |

---

## Stage 1 — Hyperparameter search

**Decides:** which configuration to carry into stage 2. **Checkpoints: not kept.**

|                |                                                             |
| -------------- | ----------------------------------------------------------- |
| Sweep yaml     | `config_files/sweeps/hyperparameters_<dataset>.yaml`        |
| Sweep id / URL |                                                             |
| Trials         | e.g. 90                                                     |
| `model.save`   | `<root>/_scratch/<dataset>/<task>/` — **deleted on <date>** |
| Commit         | `<short sha>` (dirty: yes/no)                               |
| GPU / env      |                                                             |

**Parameters searched.** Names and ranges, or "as in the sweep yaml at `<sha>`" if unchanged.

**Ranking.** Top configurations by the metric. Enough rows to show where the plateau is, not all
of them.

| Rank | <metric> | key settings that differ | run |
| ---- | -------- | ------------------------ | --- |
| 1    |          |                          |     |
| 2    |          |                          |     |
| 3    |          |                          |     |

**Chosen config, and why.** The top row is not automatically the choice — say if you took a
simpler or more stable config from the plateau instead.

```yaml
# the settings carried into stage 2
```

**Read:** which hyperparameters actually mattered and which were flat. This is the part that
survives when the sweep is gone.

---

## Stage 2 — Robustness across seeds

**Decides:** how stable the chosen config is. **Checkpoints: kept — this is the only stage that
produces models to load.**

|                          |                                                                 |
| ------------------------ | --------------------------------------------------------------- |
| Sweep yaml               | `config_files/sweeps/stability_<dataset>.yaml` (or `seed.yaml`) |
| Sweep id / URL           |                                                                 |
| Seeds                    | 40, 41, 42, 43, 44                                              |
| `dataset.name` (arm key) |                                                                 |
| `model.save`             | `<root>/models/<dataset>/<task>/` (derived from the pair)       |
| Filename prefix          | `{dataset.name}_{task[:4]}_{level}_{seed}_{local}_{global}_`    |
| Commit                   | `<short sha>` (dirty: yes/no)                                   |
| GPU / env                |                                                                 |
- [ ] `bash <skill-dir>/references/check_artifacts.sh <results-dir>` is clean
- [ ] no prefix in that directory belongs to another arm

| Seed          | <metric> | `.ckpt` (best post-warm-up) | `model.pt` |
| ------------- | -------- | --------------------------- | ---------- |
| 40            |          |                             |            |
| 41            |          |                             |            |
| 42            |          |                             |            |
| 43            |          |                             |            |
| 44            |          |                             |            |
| **mean ± sd** |          |                             |            |

**Read:** is the spread small enough for the claim being made? If `sd` is comparable to the gap
against the baseline, say so here rather than letting a figure imply otherwise.

---

## Stage 3 — Parameter scaling

**Decides:** how performance relates to model size. **Checkpoints: not kept.**

|                 |                                                             |
| --------------- | ----------------------------------------------------------- |
| Sweep yaml      |                                                             |
| Sweep id / URL  |                                                             |
| Axis varied     | e.g. `model.n_embed`, `*.hidden_dim`, `*.num_layers`        |
| `model.save`    | `<root>/_scratch/<dataset>/<task>/` — **deleted on <date>** |
| Seeds per point |                                                             |
| Commit          | `<short sha>` (dirty: yes/no)                               |

`total_parameters` and `trainable_parameters` are logged to wandb automatically
(`_training.py:238-240`); no extra instrumentation is needed.

| Config point | `total_parameters` | <metric> mean ± sd | seeds |
| ------------ | ------------------ | ------------------ | ----- |
|              |                    |                    |       |

**Read:** where the curve turns over, and whether the configuration chosen in stage 1 sits before
or after that point.

Derived table backing the figure: `<root>/figures/<dataset>/<task>/<file>.csv`.

---

## What goes in the paper

- **Claim:**
- **Figure / panel:**
- **Numbers quoted, and the stage they come from:**
- **What this does not show:** the limits a reviewer would press on — spread, one dataset, a
  comparison the metric definition does not license (`val_r2` is not comparable across mask
  strategies, see `CLAUDE.md` § Masking).

## Cleanup

- [ ] stage 1 scratch deleted
- [ ] stage 3 scratch deleted
- [ ] stage 2 directory scans clean
- [ ] every figure in `figures/<dataset>/<task>/` has its table beside it, and is listed above
