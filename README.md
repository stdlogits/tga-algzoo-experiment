# tga-algzoo-experiment

Small **Triply Gated Attention (TGA) + SwiGLU** model organisms trained on
[AlgZoo](https://github.com/alignment-research-center/alg-zoo)-style
algorithmic tasks (`longest_cycle`, `2nd_argmax`, `argmax`, `argmedian`,
`median`, `argoutlier`, and RASP-style sequence tasks: `hist`, `count_prev`,
`sort`, `reverse`, `mode`, `dyck`, `induction`, `argsort`), the tools to read
their circuits unit by unit, a compiler from programs to TGA weights, and a
lifter from TGA weights back to programs.

This is a sister experiment to `pretrain-experiment` (condition `DS` / Sprout
TGA) and `tga-retrofit-experiment`. Where ARC's AlgZoo uses bias-free Elman
ReLU RNNs and unprivileged linear-QK attention-only transformers, this repo
trains models whose every Q, K, OV and MLP unit sits in a privileged basis,
so each one can be read on its own, as in `neuron-lens`.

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

Install editable into the shared Python 3.13 environment (the `figures` extra
adds matplotlib for circuit diagrams):

```bash
uv pip install -e ".[figures]"
```

Train a small TGA + SwiGLU organism on `longest_cycle` (sequence length 5,
exact population evaluation over all $5^5 = 3{,}125$ inputs):

```bash
tga-algzoo train \
  --task longest_cycle --seq-len 5 --arch tga \
  --d-model 8 --n-layers 2 --n-heads 2 --mlp-dim 16 \
  --steps 10000 --run lc5_tga_d8
```

Compare TGA with AlgZoo's 1-layer ReLU RNN on `2nd_argmax` (`L = 10`):

```bash
tga-algzoo train --task 2nd_argmax --seq-len 10 --arch tga --d-model 8 --n-layers 2 --n-heads 2 --mlp-dim 16 --steps 10000 --run 2nd10_tga_d8
tga-algzoo train --task 2nd_argmax --seq-len 10 --arch rnn --d-model 16 --steps 10000 --run 2nd10_rnn_h16
```

Evaluate accuracy / RMSE and weight-noise sensitivity:

```bash
tga-algzoo eval runs/lc5_tga_d8/checkpoint.pt --noise-stds 0.01 0.03 0.05
```

Read every unit: cleanliness (kurtosis against a random orthogonal rotation,
positive-half drift, QK dot-product concentration, gate sparsity) and each
unit's top-activating inputs:

```bash
tga-algzoo inspect runs/lc5_tga_d8/checkpoint.pt --top-examples 5
```

Trace a TGA model's unit circuit and draw it: the QK channels, OV units and MLP
units that greedy mean ablation keeps, with causal edges between them from path
patching, and in each node the unit's profile by token group and by answer:

```bash
tga-algzoo circuit runs/lc5_tga_d8/checkpoint.pt --out circuit.png --json circuit.json
```

## The AlgZoo twins

`tga_algzoo/zoo.py` trains a parameter-matched TGA twin of each of ARC's 116
AlgZoo models (same task and sequence length, the parameter count closest to
ARC's model), from 5 seeds each, marks each cell's best seed on a fixed
evaluation set, traces every seed's circuit, and writes the Hugging Face model
folder:

```bash
tga-algzoo zoo plan --out data/summary/zoo_plan.json
tga-algzoo zoo train --workers 8 --threads 2
tga-algzoo zoo select --out data/summary/zoo_select.json
tga-algzoo zoo circuits
tga-algzoo zoo export
```

`zoo circuits` writes every seed's circuit to `data/summary/zoo_circuits/`.
`zoo export` writes `export/tga-algzoo`: per cell, `cell.json` with ARC's
numbers, every seed's score and circuit size and the best seed, and a
`seed<k>/` folder per seed (weights, config, and the circuit as JSON and a
diagram), plus the card and its figure. `load_twin(cell_folder)` loads the best
seed, and `load_twin(cell_folder, seed=k)` any other. The published twins are
at [stdlogits/tga-algzoo](https://huggingface.co/stdlogits/tga-algzoo).

## Decompiling and compiling

`tga-algzoo decompile` turns a two-layer checkpoint into a short program,
printed as plain Python, with each statement annotated by the units that
carry it; `tga-algzoo compile` turns such a program back into TGA weights with
no training:

```bash
tga-algzoo decompile runs/zoo_2nd_argmax_n5_d5_h1_m0_s4/checkpoint.pt --json program.json
tga-algzoo compile program.json --out runs/compiled_2nd_argmax_n5/checkpoint.pt
```

Over the whole grid, `zoo decompile` writes every seed's program and report to
`data/summary/zoo_programs/`, and `zoo round-trip` compiles each program and
compares the compiled model with the network it came from:

```bash
tga-algzoo zoo decompile --workers 9 --threads 1   # --redo to redo seeds already decompiled
tga-algzoo zoo round-trip
```

[docs/decompile.md](docs/decompile.md) reads the results: what the twins
compute, how the decompiler finds it and how far to trust each program.

`decompile` is built for the AlgZoo tasks. `lift` assumes only the
architecture: it reads any TGA checkpoint into a program sublayer by
sublayer, exact when the model's heads are hard and its inputs discrete (or
used only through their order). The compiler takes any program of the
language, on any task, and `fuzz.py` checks it on random programs:

```bash
tga-algzoo lift runs/<run>/checkpoint.pt --json lifted.json
python -c "from tga_algzoo.fuzz import fuzz; print(fuzz(200))"
```

[docs/lift.md](docs/lift.md) reads lifts of compiled, random and trained
models, and says when a lift is exact and when it is legible.

## Layout

- `tga_algzoo/tasks.py`: AlgZoo and sequence task registry (answers at the
  last token or at every token), online batch sampling, and exact enumeration
  for small discrete tasks.
- `tga_algzoo/models.py`: `TGATransformer` (default; canonical TGA + SwiGLU),
  `HybridTransformer` (GDN with negative eigenvalues + final-layer NoPE TGA),
  `GDNTransformer` (pure GDN with negative eigenvalues), `forward_with_cache`,
  `pretrain-experiment` scaling init, and reference `AlgZooRNN`.
- `tga_algzoo/optim.py`: `NorMuonH` (Hyperball + free-norm control),
  constant-momentum `NAdam`, parameter grouping, and `WSDSchedule` (`1 − √u`
  cooldown).
- `tga_algzoo/train.py`: training loop, paired seeding, checkpointing, and
  evaluation.
- `tga_algzoo/inspect.py`: per-unit reads (kurtosis vs. orthogonal rotation,
  `K_pos%`/`Q_pos%`, `top_k` QK dot share, gate sparsity, top-activating
  inputs, and matched Q↔K channel reads).
- `tga_algzoo/unit_graph.py`: unit circuits (a unit-level forward with
  ablation and path patching, greedy circuit search, causal edges, node
  profiles, readout reads).
- `tga_algzoo/zoo.py`: the AlgZoo twin grid (ARC's parameter counts, the
  closest TGA config per cell, training, best-seed selection, circuits, and the
  Hugging Face export and card).
- `tga_algzoo/program.py`: the program language (counts, reductions,
  pointer gathers, per-token maps; returns), batched and printed as Python.
- `tga_algzoo/decompile.py`: automatic decompilation by layer-0 sufficiency,
  fitted returns and unit reads; decision trees for `longest_cycle`.
- `tga_algzoo/compile.py`: any program to TGA weights (categorical and
  numerical sequences, blocks, scheduler, a hand-written argmax model).
- `tga_algzoo/fuzz.py`: random programs, compiled and checked sequence by
  sequence against their trace.
- `tga_algzoo/lift.py`: any TGA model to a program, layer by layer.
- `tga_algzoo/figures.py`: circuit diagrams and the twins-beside-ARC figure.
- `tga_algzoo/cli.py`: `tga-algzoo` CLI (`train`, `eval`, `inspect`,
  `circuit`, `decompile`, `lift`, `compile`, `zoo`).
- `data/summary/`: ARC's reference numbers, the twin plan and selection,
  every twin seed's circuit and decompiled program, and the compiler round
  trip.
- `docs/decompile.md`: what the decompiled programs say.
- `docs/lift.md`: the general compiler and the layer-by-layer lifter.
- `tests/`: portable contract tests.

## Credits

Tasks, reference models and the grid are ARC's AlgZoo (MIT-0). Organisms,
circuit tracer, twins, decompiler, lifter and compiler by a9lim and treetowntree
(Standard Logits), with Claude; the compiler's size pass by Gemini.
