# What each saved file is, and which one to trust

Verified against the source on 2026-10-27.

## The three artifacts

A finished training run writes three files into `cfg.model.save`, from three different places in
`src/interscale/train/_training.py`. They are not copies of each other.

| File                 | Written by                                                              | Contains                                                           | On a name collision                                       |
| -------------------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------ | --------------------------------------------------------- |
| `{prefix}.ckpt`      | `PostWarmupModelCheckpoint` (`_training.py:186`, `:204`)                | the **best post-warm-up epoch** by `optim.monitor`, `save_top_k=1` | Lightning writes `{prefix}-v1.ckpt`; the original is kept |
| `{prefix}model.ckpt` | `trainer.save_checkpoint` (`_training.py:287`)                          | the **final epoch**, whatever it was                               | silently overwritten                                      |
| `{prefix}model.pt`   | `BaseModel.save` (`_training.py:288` → `model/base/_base_model.py:544`) | `module.state_dict()` only, under key `state_dict`                 | **not written at all** — warns and returns                |

`{prefix}` is `get_model_filename_prefix(...)` — see SKILL.md § The naming contract.
Donor-bias arms additionally write `{prefix}donor_map.json` (the donor → index mapping; a
checkpoint's per-donor bias rows are meaningless without it).

## Why this matters

`.ckpt` and `model.ckpt` hold **different epochs by design**. The first is the best monitored
epoch after warm-up; the second is wherever training stopped. They agree only when the last
epoch happened to be the best one. Comparing them is not a sanity check — a difference is normal.

The hazard is the third column. Re-run an arm into a directory that already holds it and:

- `.ckpt` → a **new** `-v1.ckpt` appears; the old `.ckpt` still sits there looking current
- `model.ckpt` → **replaced** by the new run
- `model.pt` → **untouched**, still the first run's weights

The directory now mixes two runs. `CombinedModel.load(...)` reads `model.pt`, so it returns the
_old_ model while every `.ckpt` beside it is new.

## This has already happened

In `/lustre/.../results/legnini23_revision/`, prefix
`dual_legnini23_coarse_regr_node_44_GCN_self-attn-transformer_`:

```
15:59  ..._.ckpt          run 1, best epoch
16:49  ..._-v1.ckpt       run 2, best epoch
16:49  ..._model.ckpt     run 2, final epoch   <- overwritten
15:59  ..._model.pt       run 1, state dict    <- 50 minutes stale
```

`model.pt` and `model.ckpt` are from different runs. Anything loaded through the model API gets
run 1; anything reading the checkpoint gets run 2.

## Which to load

- **Reproducing a reported metric** → `{prefix}.ckpt`. `train()` restores the best checkpoint
  before `trainer.validate()`, so reported metrics come from that epoch, not the final one.
- **`CombinedModel.load(...)` / downstream analysis** → `{prefix}model.pt`. Check its mtime
  against the `.ckpt` first.
- **Resuming or inspecting optimiser state** → `{prefix}model.ckpt` (full Lightning checkpoint).
- **Never** a `-vN` file. It cannot be tied back to a config.

`BaseModel.load` remaps legacy state-dict keys (`global_module.module.` → `global_module.`,
stripped `module.` prefixes, `tl.utils.detect_and_remap_state_dict_keys`), so an old checkpoint
loading cleanly is not evidence that it came from the current code.

## Repairing a desynchronised directory

Do not try to work out which file is which after the fact — the timestamps only tell you _that_
two runs happened. Re-run the arm into a clean directory under a fresh `dataset.name`, or move
the whole prefix into `_scratch/` and re-run. Both are cheaper than a wrong figure.

To get a correct `model.pt` from a run you still trust, re-save with `overwrite=True`:

```python
model.save(dir_path=<results-dir>, overwrite=True)
```
