# tga-algzoo-experiment

Small **Triply Gated Attention (TGA) + SwiGLU** model organisms trained on
[AlgZoo](https://github.com/alignment-research-center/alg-zoo)-style
algorithmic tasks (`longest_cycle`, `2nd_argmax`, `argmax`, `argmedian`,
`median`, `argoutlier`).

This is a sister experiment to `pretrain-experiment` (condition `DS` / Sprout
TGA) and `tga-retrofit-experiment`. Where ARC's AlgZoo uses bias-free Elman
ReLU RNNs and unprivileged linear-QK attention-only transformers, this repo
asks how much of AlgZoo's opacity is an artifact of architecture and capacity
starvation — and what remains hard even when every Q, K, OV, and MLP unit sits
in a clean privileged basis.

## Organisms

The primary organism is `TGATransformer` (`tga_algzoo/models.py`), a small
pre-RMSNorm transformer matching `pretrain-experiment`'s canonical TGA block:

- **Attention (`attn_mode="tga"`):**
  - `q = HeadRMSNorm_q(SiLU(W_q x))` (per-head learned gain, initialized to 1)
  - `k = RMS(SiLU(W_k x))` (gain-free RMSNorm)
  - `v = W_v x`
  - `y = W_o(sigmoid(W_gate x) ⊙ concat_heads(softmax(q kᵀ / √d_head + mask) v))`
- **MLP:** Bias-free SwiGLU (`W_down(SiLU(W_gate h) ⊙ W_up h)`), or omitted
  with `--mlp-dim 0` for attention-only ablations.
- **Paired controls:** `attn_mode="ga"` drops `SiLU` from `Q` and `K` while
  keeping the exact same parameter set and initialization order (paired init
  matching `D` vs `DS`); `attn_mode="vanilla"` also drops QK-RMSNorm and the
  output gate; `AlgZooRNN` provides the reference 1-layer bias-free ReLU RNN.
- **Readout:** Final `RMSNorm` + bias-free linear unembedding at the last
  position (with optional `--eot-token` to separate readout from the final
  input slot).
- **Optimizer & schedule (`tga_algzoo/optim.py`):** Matches
  `pretrain-experiment`'s stack — **NorMuonH** (Nesterov momentum `0.95`,
  5-step quintic Newton–Schulz, longer-axis second moment `0.95`, 3 power
  iterations, Hyperball sphere retraction on hidden projections and free norm on
  output gates) + constant-momentum **NAdam** (`0.95`/`0.95`, no warming ramp;
  `20 × lr` on O(1) embeddings/norms/query gains, `lr` on the `0.02`-scale
  unembedding), zero weight decay, under a **WSD** schedule (2% linear warmup,
  stable hold, 25% `1 − √u` cooldown to zero).

## Quickstart

Install editable into the shared Python 3.13 environment:

```bash
uv pip install -e .
```

Train a small TGA + SwiGLU organism on `longest_cycle` (sequence length 5,
exact population evaluation over all $5^5 = 3{,}125$ inputs):

```bash
tga-algzoo train \
  --task longest_cycle --seq-len 5 \
  --d-model 8 --n-layers 2 --n-heads 2 --mlp-dim 16 \
  --attn-mode tga --steps 10000 --run lc5_tga_d8
```

Compare against a paired-init `ga` control (`--seed 0 --data-seed 0`):

```bash
tga-algzoo train \
  --task longest_cycle --seq-len 5 \
  --d-model 8 --n-layers 2 --n-heads 2 --mlp-dim 16 \
  --attn-mode ga --steps 10000 --run lc5_ga_d8
```

Inspect unit cleanliness (kurtosis vs. random orthogonal rotation, positive-half
drift, QK dot-product concentration, gate sparsity, top-activating inputs):

```bash
tga-algzoo inspect runs/lc5_tga_d8/checkpoint.pt --top-examples 5
```

Evaluate accuracy / MSE and weight-noise sensitivity:

```bash
tga-algzoo eval runs/lc5_tga_d8/checkpoint.pt --noise-stds 0.01 0.03 0.05
```

## Layout

- `tga_algzoo/tasks.py`: AlgZoo task registry, online batch sampling, and exact
  enumeration for small discrete tasks.
- `tga_algzoo/models.py`: `TGATransformer` (`tga`, `ga`, `vanilla`) with
  `forward_with_cache`, `pretrain-experiment` scaling init, and reference
  `AlgZooRNN`.
- `tga_algzoo/optim.py`: `NorMuonH` (Hyperball + free-norm control),
  constant-momentum `NAdam`, parameter grouping, and `WSDSchedule` (`1 − √u`
  cooldown).
- `tga_algzoo/train.py`: training loop, paired seeding, checkpointing, and
  evaluation.
- `tga_algzoo/inspect.py`: unit cleanliness diagnostics (kurtosis vs. orthogonal
  rotation, `K_pos%`/`Q_pos%`, `top_k` QK dot share, gate sparsity, top
  activating inputs, and matched Q↔K channel reads).
- `tga_algzoo/cli.py`: `tga-algzoo` CLI (`train`, `eval`, `inspect`).
- `docs/findings.md`: measured runs and mechanistic reads.
- `tests/`: portable contract tests.
