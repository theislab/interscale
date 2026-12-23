---

name: donor-bias-tta
description: Implement and evaluate a learnable per-donor gene bias in the InterScale decoders (theislab/interscale), learned on training donors and re-fitted at test time on unmasked spots of held-out donors with all other weights frozen. Use this skill whenever the user wants to remove donor, sample, slide or batch offsets from InterScale (or similar GCN+transformer masked-reconstruction models) without cell-type labels, or mentions donor effects, batch effects, per-donor centering, test-time adaptation, reference/query mapping, architecture surgery, or held-out-donor evaluation, even if the technique is not named.
---

# Learnable donor bias in the InterScale decoders, fitted at test time

## Read first

Before touching code, read in this order:

1. `CLAUDE.md` (repo root) — config system, model/module hierarchy, data pipeline.
2. `.claude/background.md` — why local/global decoders are separate; the bias must not break that.
3. The module docstring of `src/interscale/tl/masking.py` — mask strategies, `MASK_VALUE`, `entry_mask`.
4. `references/literature.md` (this skill) — only when the user asks for justification or citations.

This skill was written from `CLAUDE.md` and `.claude/background.md`, not from the source files.
Every file, class and function name below that is not in `CLAUDE.md` is a best guess:
**locate and verify each one before editing**, and adapt the plan if the code differs.

## What this does and why

Spatial models trained across donors learn donor-specific expression offsets (depth, chemistry,
sex genes, tissue handling). On held-out donors these offsets become error, and in classification
a shortcut. This skill adds one additive vector per donor (one value per gene) to the output of
**both** linear decoders of `DualDecoderCombinedModule`:

```
y_pred_local  = LinearDecoder_L(H_local)  + b_d
y_pred_global = LinearDecoder_G(H_global) + b_d
```

- `b_d ∈ R^G` is shared by both decoders: the offset belongs to the donor, not to a spatial scale.
  Sharing also keeps local-vs-global attribution intact, because `W_L` and `W_G` (which drive the
  standardized gene loadings) are untouched and the offset cannot be split differently between them.
- No cell-type labels are used.
- Training donors: `b_d` learned jointly with the model.
- Held-out donors: a fresh `b_d` is fitted on that donor's unmasked spots with every other
  parameter frozen (test-time adaptation, architecture-surgery style), then evaluation uses it fixed.

## Hard constraints

1. **Regression + node level only.** Raise a `ValueError` when `cfg.model.decoder.donor_bias` is
   true and `prediction_task != "regression"` or `prediction_level != "node"`. Never route `b_d`,
   the donor index or anything derived from them into a classification head or the CLS token. When
   donor is nested in condition (Chen et al. Visium AD: donor = slide = label), a training donor's
   bias encodes its label.
2. **Index by donor.** Add a new key `cfg.dataset.donor_key`; do not reuse `sample_key` (with
   sliding windows `sample_key` is the window / library unit). In CosMx pancreas a slide holds an
   ND and a T1D donor, so slide ≠ donor. If slide effects also matter, add `b_slide` separately
   with its own L2 penalty and state that identifiability relies on slides crossing donors.
3. **Splits must be donor-level.** Assert every donor's samples fall into one value of
   `cfg.dataset.split_key`.
4. **Do not also pre-centre the input per donor.** Keep the existing expression layer.
5. **Do not change masking semantics.** `MASK_VALUE` stays -1. Pass `mask_strategy` explicitly as
   `tl.masking.apply_mask` expects, and restrict every loss to `entry_mask` via
   `tl.masking.masked_loss`, including during the test-time fit.
6. **The test-time fit never sees evaluation targets** (see Step 6). This is where inflated numbers come from.

## Step 1 — Config (yacs)

`load_config` merges the user YAML onto defaults and freezes, so new keys must exist in the defaults
first or merging fails.

- `config/model_config.py`: `cfg.model.decoder.donor_bias = False`, `cfg.model.decoder.donor_bias_l2 = 1e-3`.
- `config/dataset_config.py`: `cfg.dataset.donor_key = None`.
- New defaults block (e.g. in `model_config.py` or a new `tta_config.py` wired into `get_cfg_defaults()`):
  `cfg.tta.lr = 1e-2`, `cfg.tta.max_steps = 500`, `cfg.tta.patience = 25`,
  `cfg.tta.l2 = None` (falls back to `donor_bias_l2`), `cfg.tta.grid = 4`, `cfg.tta.eval_block_frac = 0.25`,
  `cfg.tta.val_block_frac = 0.1`, `cfg.tta.n_block_seeds = 3`, `cfg.tta.n_mask_seeds = 3`.
- Validation: `donor_bias=True` requires `dataset.donor_key`, regression, node level, and
  `model.decoder.dual_decoder=True` (or a single `LinearDecoder`; refuse `LinearLSEDecoder`, whose
  output is not additive in a final bias).

## Step 2 — AnnData registration and donor index

- In `BaseModel._setup_anndata` / `register_fields`, register `donor_key` as a categorical obs field
  when set, so it is validated like the other keys.
- Build `donor2idx` from **training donors only** (`split == "train"`), ordered and saved with the
  model (see Step 8).

## Step 3 — Carry the donor index into the PyG graphs

In `tl.geome_utils.prepare_geome_dataset` (and `prepare_a2d_dataset` if used):

- For each yielded `Data` (one per `sample_key` value), assert the sample has exactly one donor and set
  `data.donor_idx = torch.tensor([donor2idx.get(donor, -1)], dtype=torch.long)`.
  `-1` marks held-out donors; any forward pass over a `-1` graph without an active override must raise.
- In the module, node-level index: `donor_node = batch.donor_idx[batch.batch]`.
- Check `pad_batch` and anything else that reorders, samples or truncates nodes (context length `S`).
  Bias is added to decoder outputs, so gather `donor_node` with the same index ordering the
  decoder output uses. Add an assert that shapes match `y_pred`.

## Step 4 — `DonorBias` module and wiring

Put it in `interscale.nn` next to `LinearDecoder`:

```python
import torch
import torch.nn as nn

class DonorBias(nn.Module):
    """Additive per-donor gene offset; zero-mean across training donors.

    Parameters
    ----------
    n_train_donors
        Number of training donors (rows of ``weight``).
    n_genes
        Output dimension of the decoders.
    """

    def __init__(self, n_train_donors: int, n_genes: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n_train_donors, n_genes))
        self._override = None  # (n_genes,) tensor for one held-out donor

    def set_override(self, b: torch.Tensor) -> None:
        self._override = b

    def clear_override(self) -> None:
        self._override = None

    def forward(self, donor_node: torch.Tensor) -> torch.Tensor:
        if self._override is not None:
            return self._override.unsqueeze(0).expand(donor_node.shape[0], -1)
        if (donor_node < 0).any():
            raise RuntimeError("Held-out donor in batch but no bias override set.")
        return self.weight[donor_node]
```

Wiring:

- Instantiate in `DualDecoderCombinedModule` (and `CombinedModule` / `BaseModule` for single-decoder
  runs) only when `cfg.model.decoder.donor_bias` is true. With the flag off, behaviour and
  `state_dict` keys must be identical to `main`.
- In `_common_step`, add `self.donor_bias(donor_node)` to the decoder output(s) **before** the loss
  and before returning `(local_emb, global_emb, y_pred, y_true, attn, entry_mask)`. Inspect how
  `y_pred` is structured for the dual decoder (tuple vs stacked) and add the same `b_d` to each part.
- Add `donor_bias_l2 * self.donor_bias.weight.pow(2).mean()` to the training loss in the training
  plan (`TrainingPlan` in `train/_trainingplans.py`; verify the name).
- Identifiability: after each optimizer step (e.g. `on_train_batch_end` or `optimizer_step` hook),
  move the mean donor bias into the decoders' own biases so predictions are unchanged:

```python
@torch.no_grad()
def recentre_donor_bias(donor_bias, decoders):
    m = donor_bias.weight.mean(0)
    donor_bias.weight -= m
    for dec in decoders:          # final nn.Linear of each LinearDecoder; must have bias=True
        dec.bias += m
```

If a `LinearDecoder`'s final layer has no bias, add a separate `global_bias` parameter rather than
changing the decoder (changing it would break old checkpoints).

## Step 5 — Training runs

- Loss: keep the repo's regression loss (scaled cosine error or Gaussian NLL). Gaussian NLL is
  preferred here because SCE is partly scale-invariant, so an additive offset is less identified;
  document which one was used. The closed-form check in Step 6 needs MSE (or Gaussian NLL with
  fixed variance).
- Change nothing else versus the baseline run (mask strategy, rate, windows, seeds), so M0 vs M1
  isolates the bias.
- Give the M1 run its own `dataset.name` (or extend `tl.utils.get_model_filename_prefix` with the
  flag) so M0 and M1 checkpoints do not overwrite each other — the repo already does this for the
  node/gene masking ablation pair.
- Sweep `donor_bias_l2 ∈ {1e-4, 1e-3, 1e-2, 1e-1}` with `main_sweep.py --sweep_goal hyperparmeter`
  (spelling as in the repo).

## Step 6 — Held-out donor protocol (test-time fit)

Implement as `interscale/tl/donor_bias.py` with `fit_donor_bias(...)` and `evaluate_heldout_donor(...)`,
plus a script entry point (e.g. `src/interscale/main_tta.py --cfg ... --model_type CombinedModel --ckpt ...`).
Run it for every **val** donor (hyperparameter selection) and **test** donor, one donor at a time.

1. **Spatial block split at spot level, in AnnData, before windowing.**
   Tile the donor's bounding box into `grid × grid` blocks; assign `eval_block_frac` of blocks to
   **E** (evaluation), the rest to **A** (adaptation); move `val_block_frac` of A blocks to **A_val**.
   Repeat for `n_block_seeds` assignments. Spatial blocks, not random spots, because neighbours are
   autocorrelated and Visium has lateral transcript diffusion.
2. **Adaptation dataset.** Subset the held-out donor's AnnData to A spots and run the normal
   `prepare_geome_dataset` windowing on it. E spots never enter adaptation graphs, which also removes
   overlap leakage from sliding windows.
3. **Freeze and fit.**

   ```python
   module.eval()                          # dropout off; LayerNorm has no running stats
   for p in module.parameters():
       p.requires_grad_(False)
   b = torch.zeros(n_genes, device=device, requires_grad=True)
   module.donor_bias.set_override(b)
   opt = torch.optim.Adam([b], lr=cfg.tta.lr)
   # per step: apply_mask(batch, mask_strategy=cfg.dataset.mask_strategy, ...)  -> fresh masks
   #           (local_emb, global_emb, y_pred, y_true, attn, entry_mask) = module._common_step(...)
   #           loss = masked_loss(...) over entry_mask + l2 * b.pow(2).mean()
   # early-stop on the masked loss of A_val graphs (masks also resampled), patience cfg.tta.patience
   ```

   Assert after fitting that every parameter except `b` is bit-identical to before (hash the
   `state_dict`).
4. **Closed-form check (MSE / fixed-variance Gaussian only).** With the override at zero, collect
   residuals `r = y_true − (y_pred_local + y_pred_global)/2` on masked A entries; set
   `b_cf = r.sum(0) / (n_entries_per_gene + l2')`. The gradient fit should be close; a large gap
   usually means a donor-index or padding bug.
5. **Evaluation graphs.** Window the **full** section of the donor. Build masks restricted to E:
   under `node`, `data.mask = bernoulli(rate) & is_E`; under `gene`, zero `data.gene_mask` rows of
   non-E cells. Do this explicitly for the configured strategy; do not infer it. Use
   `n_mask_seeds` mask draws. Predict with `b` fixed through `CombinedModel.get_model_output`, then
   score with `train._trainingplans.masked_regression_metrics` (same metric names as training).
6. `module.donor_bias.clear_override()` before the next donor.

Report the transductive step in the methods: an unsupervised per-donor offset is fitted on each
held-out donor's own unmasked spots before evaluation.

## Step 7 — Baselines and metrics

Score masked E entries per held-out donor, then average over block seeds, mask seeds and training
seeds. Metric values from `node` and `gene` masking are not comparable (see `CLAUDE.md`), so report
them separately.

| Run                        | Prediction for a masked entry             | Purpose                                  |
| -------------------------- | ----------------------------------------- | ---------------------------------------- |
| B0 global mean             | training-set gene mean                    | floor                                    |
| B1 donor bias only         | decoder global bias + `b_d` (fitted on A) | what the offset alone explains           |
| B2 neighbour average       | mean of unmasked graph neighbours         | local smoothing floor                    |
| M0 InterScale              | `donor_bias=False` checkpoint             | current model                            |
| M1 InterScale + donor bias | this skill                                | proposed                                 |
| Oracle                     | M1 with `b_d` fitted on A ∪ E             | leakage sensitivity only, never a result |

Headline: **ΔR²(M1 − B1)** and **ΔR²(M1 − B2)** on held-out donors, separately for the local and
global decoder outputs. M1 > M0 only shows the offset mattered; M1 > B1 and B2 shows the spatial
model adds information beyond offset and smoothing. If Oracle ≫ M1, raise L2 or block size.

## Step 8 — Save / load

- `save`/`load` persist only the module `state_dict`. Save `donor2idx` and the TTA config next to
  the checkpoint (JSON) and load it back; without it, `donor_bias.weight` rows are meaningless.
- `load` already remaps legacy keys. Loading an M0 checkpoint into an M1 module must fail loudly
  unless the user explicitly asks to warm-start, in which case allow only the `donor_bias.*` keys to
  be missing and initialise them to zero.

## Step 9 — Diagnostics (report briefly)

1. **Donor probe** on `H_local`, `H_global` and CLS of training windows (logistic regression,
   grouped CV by `sample_key`), M0 vs M1, overall and within condition.
2. **Bias recovery:** correlate each `b_d` with the donor's pseudobulk minus the training pseudobulk.
   High correlation is expected; if they are near-identical, say the bias is acting as plain centering.
3. **Composition sensitivity:** spread of a held-out donor's `b_d` across block seeds. Large spread
   means the offset depends on sampled regions, not only donor.
4. **Condition absorption:** difference in mean `b_d` between conditions among training donors.
   Report it; this is why the bias is regression-only.
5. **Interpretability:** standardized gene loadings use `W` and embeddings, so their form is
   unchanged. For M1 compute the gene standard deviation on donor-centred expression `x − b_d` and
   state which version each figure uses.

## Step 10 — Tests (`tests/test_donor_bias.py`, using the synthetic AnnData fixture in `conftest.py`)

1. Flag off: outputs and `state_dict` keys identical to the current implementation.
2. Flag on with all-zero bias: predictions identical to flag off (same seed, same weights).
3. `recentre_donor_bias` leaves predictions unchanged.
4. Test-time fit changes only `b` (state_dict hash check).
5. Gradient fit ≈ closed form under MSE.
6. Classification or graph-level config with `donor_bias=True` raises `ValueError`.
7. Under `gene` masking, the test-time loss uses only `entry_mask` entries.

Run `uv run pytest tests/test_donor_bias.py`, then `pre-commit run --all-files`.

## Deliverables

1. Code behind `cfg.model.decoder.donor_bias` (default `False`) with docs in numpy style.
2. `main_tta.py` producing a per-donor results table (B0, B1, B2, M0, M1, Oracle; local and global).
3. A short diagnostics summary (Step 9), including the condition-absorption result.
