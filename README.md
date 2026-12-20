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

Models live in `tga_algzoo/models.py`, matching `pretrain-experiment`'s
pre-RMSNorm blocks:

- **TGA (`--arch tga`, default):** `TGATransformer` uses canonical TGA on every layer:
  - `q = HeadRMSNorm_q(SiLU(W_q x))` (per-head learned gain, initialized to 1)
  - `k = RMS(SiLU(W_k x))` (gain-free RMSNorm)
  - `v = W_v x`
  - `y = W_o(sigmoid(W_gate x) ⊙ concat_heads(softmax(q kᵀ / √d_head + mask) v))`
- **Hybrid (`--arch hybrid`):** `HybridTransformer` uses
  `pretrain-experiment`'s plain Gated DeltaNet (GDN) with negative eigenvalues
  (`β = 2 sigmoid(b(x))`, causal depthwise `Conv1d` + `SiLU`, per-head
  L2-normalized Q/K, low-rank output gate + shared head `RMSNorm`) on layers
  `0..L−2`, followed by canonical causal NoPE TGA on the final layer `L−1` (no
  positional embeddings). Continuous inputs enter as `x w + c`, with `c` a
  learned constant: with no position vector beside it, layer 0's `RMSNorm`
  would reduce `x w` to `sign(x)`.
- **Pure GDN (`--arch gdn`):** `GDNTransformer` uses `pretrain-experiment`'s
  causal NoPE GDN with negative eigenvalues on every layer `0..L−1`.
- **MLP:** Bias-free SwiGLU (`W_down(SiLU(W_gate h) ⊙ W_up h)`), or omitted
  with `--mlp-dim 0` for mixer-only ablations.
- **RNN baseline (`--arch rnn`):** `AlgZooRNN` provides ARC's reference 1-layer
  bias-free ReLU RNN for continuous-input tasks.
- **Readout:** Final `RMSNorm` + bias-free linear unembedding at the last
  input token, as in ARC's AlgZoo models. There is no separate readout (EOT)
  token: the last token is both a value and the readout.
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
  --task longest_cycle --seq-len 5 --arch tga \
  --d-model 8 --n-layers 2 --n-heads 2 --mlp-dim 16 \
  --steps 10000 --run lc5_tga_d8
```

Compare TGA vs. AlgZoo's 1-layer ReLU RNN on `2nd_argmax` (`L = 10`):

```bash
tga-algzoo train --task 2nd_argmax --seq-len 10 --arch tga --d-model 8 --n-layers 2 --n-heads 2 --mlp-dim 16 --steps 10000 --run 2nd10_tga_d8
tga-algzoo train --task 2nd_argmax --seq-len 10 --arch rnn --d-model 16 --steps 10000 --run 2nd10_rnn_h16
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

Trace a trained TGA circuit in `neuron-lens` units (QK, OV, SwiGLU MLP neurons,
plus `val_embed` vs. `pos_embed` subspace split) or deductively estimate
accuracy/RMSE via symmetry reduction and order-statistic quadrature:

```bash
tga-algzoo trace runs/2nd10_tga_d8/checkpoint.pt
tga-algzoo estimate runs/2nd10_tga_d8/checkpoint.pt --compare-mc --noise-stds 0.0 0.005 0.01
```

Read a `longest_cycle` organism as a graph algorithm: per-class accuracy,
attention mass by graph relation (successor, predecessors, cycle nodes),
layer-0 lookup codes, feature probes, errors by cycle structure and tail depth,
and how the readout counts long-cycle nodes (readout attention by node height,
count probes on the readout stream, and a patch that flips one node's "has a
predecessor" signal). `--long-min` sets the cycle length the model's window
cannot see:

```bash
tga-algzoo cycles runs/lc5_tga_d8/checkpoint.pt --long-min 4
```

Decompile a two-layer organism into a short program, checking each step against
the network's own answers. For pointer tasks (`argmax`, `2nd_argmax`,
`argmedian`, `median`): layer 0 made position-free for every token but the
readout (the last token keeps its own position), each token's state reduced to
its value, position and one or two context numbers per layer-0 head, the readout
rebuilt from those states, a pointer program under the readout's own query, and a
ridge rule (a line, or a few units for several context numbers) and a nine-number
closed form; `median` reads out a soft pointer, the mean value under the pointer
head's softmax. It also reads how much of each QK, OV and MLP
unit is a function of the token's value, its state, or the position the pointer
selects. For `longest_cycle` (n ≤ 6, every input checked): layer-0 attention by
graph relation, per-node context numbers named by graph features, and per-node
states built from named features such as $f(f(i))$ and in-degree:

```bash
tga-algzoo decompile runs/2nd10_tga_d4_m8/checkpoint.pt
```

Draw a unit circuit: QK channels, OV units and MLP units kept by greedy mean
ablation, with causal edges between them from path patching (needs the
`figures` extra):

```bash
tga-algzoo circuit runs/2nd10_tga_d4_m8/checkpoint.pt --out circuit.png --json circuit.json
```

Redraw the findings figures into `docs/figures` (needs `uv pip install -e .[figures]`):

```bash
tga-algzoo figures
```

Train the parameter-matched twins of ARC's 116 AlgZoo models (5 seeds per twin) and
mark each cell's best seed on a fixed evaluation set:

```bash
tga-algzoo zoo plan
tga-algzoo zoo train --workers 8 --threads 2
tga-algzoo zoo select --out data/summary/zoo_select.json
tga-algzoo zoo decompile --out data/summary/zoo_select.json
tga-algzoo zoo circuits
tga-algzoo zoo export --out data/summary/zoo_select.json
```

`zoo decompile` writes every seed's decompile to `data/summary/zoo/`, with its depth: the
deepest step of the decompile ladder that stays faithful to the network. `zoo circuits` traces
every seed's unit circuit into `data/summary/zoo_circuits/` (`--min-level` keeps the deeper ones). `zoo export` writes the
Hugging Face model folder `export/tga-algzoo`: per cell, `cell.json` with the best seed and
every seed's score and depth, and a `seed<k>/` folder per seed (weights, decompile, readable
program, a standalone closed-form `program.py` where one exists, and the unit circuit as JSON
and a diagram), plus the card and its figures.
`load_twin(cell_folder)` loads the best seed, and `load_twin(cell_folder, seed=k)` any other.
The published twins are at [stdlogits/tga-algzoo](https://huggingface.co/stdlogits/tga-algzoo);
`docs/findings.md` section 8 compares them with ARC's models and says where they decompile;
section 9 reads the circuits of the ones that decompile furthest.

## Layout

- `tga_algzoo/tasks.py`: AlgZoo task registry, online batch sampling, and exact
  enumeration for small discrete tasks.
- `tga_algzoo/models.py`: `TGATransformer` (default; canonical TGA + SwiGLU),
  `HybridTransformer` (GDN with negative eigenvalues + final-layer NoPE TGA),
  `GDNTransformer` (pure GDN with negative eigenvalues), `forward_with_cache`,
  `pretrain-experiment` scaling init, and reference `AlgZooRNN`.
- `tga_algzoo/optim.py`: `NorMuonH` (Hyperball + free-norm control),
  constant-momentum `NAdam`, parameter grouping, and `WSDSchedule` (`1 − √u`
  cooldown).
- `tga_algzoo/train.py`: training loop, paired seeding, checkpointing, and
  evaluation.
- `tga_algzoo/inspect.py`: unit cleanliness diagnostics (kurtosis vs. orthogonal
  rotation, `K_pos%`/`Q_pos%`, `top_k` QK dot share, gate sparsity, top
  activating inputs, and matched Q↔K channel reads).
- `tga_algzoo/circuit.py`: `neuron-lens`-style QK/OV/MLP circuit tracing,
  subspace factorization, and deductive mechanistic accuracy/RMSE estimation.
- `tga_algzoo/cycles.py`: graph-structured reads of `longest_cycle` organisms
  (pointer lookups, attention by relation, probes, error structure, counting
  reads and the predecessor patch).
- `tga_algzoo/decompile.py`: verified decompilation of pointer organisms
  (position-free layer 0, per-token context numbers, readout from the reduced
  states, ridge rule, closed form, soft pointer for `median`) and per-unit reads
  by variable.
- `tga_algzoo/decompile_graph.py`: decompilation of `longest_cycle` organisms
  over every input (attention by graph relation, context numbers named by graph
  features, symbolic per-node states).
- `tga_algzoo/zoo.py`: the AlgZoo twin grid (ARC's parameter counts, the closest
  TGA config per cell, training, best-seed selection, decompile depth, and the
  Hugging Face export and card).
- `tga_algzoo/unit_graph.py`: unit circuits (a unit-level forward with ablation
  and path patching, greedy circuit search, causal edges, node profiles).
- `tga_algzoo/figures.py`: the findings figures and circuit diagrams.
- `tga_algzoo/cli.py`: `tga-algzoo` CLI (`train`, `eval`, `inspect`, `trace`,
  `estimate`, `cycles`, `decompile`, `circuit`, `zoo`, `figures`).
- `docs/findings.md`: measured runs and mechanistic reads.
- `tests/`: portable contract tests.
