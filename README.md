# tga-algzoo-experiment

Small **Triply Gated Attention (TGA) + SwiGLU** model organisms trained on
[AlgZoo](https://github.com/alignment-research-center/alg-zoo)-style
algorithmic tasks (`longest_cycle`, `2nd_argmax`, `argmax`, `argmedian`,
`median`, `argoutlier`, and RASP-style sequence tasks: `hist`, `count_prev`,
`sort`, `reverse`, `mode`, `dyck`, `induction`, `argsort`), and the tools to
read their circuits unit by unit.

This is a sister experiment to `pretrain-experiment` (conditions `DB` and `DBC`)
and `tga-retrofit-experiment`. Where ARC's AlgZoo uses bias-free Elman
ReLU RNNs and unprivileged linear-QK attention-only transformers, this repo
trains models whose Q, K, OV and MLP units sit in privileged bases,
so each one can be read on its own, as in `neuron-lens`.

## Organisms

Models live in `tga_algzoo/models/arch.py`, matching `pretrain-experiment`'s
pre-RMSNorm blocks:

- **bTGA (`--arch btga`, default):** `BTGATransformer` uses Bilinear Triply
  Gated Attention (`pretrain-experiment` condition `DB`) on every layer:
  - `q = HeadRMSNorm_q(SiLU(W_q x))` (per-head learned gain, initialized to 1)
  - `k = RMS(SiLU(W_k x))` (gain-free RMSNorm)
  - `q_routed_h = q_h B_h` (per-head identity-initialized Hyperball routing matrix `B_h ∈ ℝ^{d_h × d_h}`)
  - `v = W_v x`
  - `y = W_o(sigmoid(W_gate x) ⊙ concat_heads(softmax(q_routed kᵀ / √d_head + mask) v))`
- **Hybrid (`--arch hybrid`):** `HybridTransformer` matches
  `pretrain-experiment` condition `DBC`: bilinear Gated DeltaNet (**bGDN**,
  with negative eigenvalues `β = 2 sigmoid(b(x))`, causal depthwise `Conv1d` +
  `SiLU`, per-head L2-normalized Q/K, a per-head identity-initialized Hyperball
  routing matrix `B_h` on queries before the recurrence, and a full-rank
  bias-free output gate + shared head `RMSNorm`) on layers `0..L−2`, followed
  by causal NoPE **bTGA** on the final layer `L−1` (no positional embeddings).
  Continuous inputs enter as `x w + c`, with `c` a learned constant: with no
  position vector beside it, layer 0's `RMSNorm` would reduce `x w` to
  `sign(x)`.
- **Pure bGDN (`--arch bgdn`):** `BGDNTransformer` uses causal NoPE **bGDN**
  with negative eigenvalues on every layer `0..L−1`.
- **MLP:** Bias-free SwiGLU (`W_down(SiLU(W_gate h) ⊙ W_up h)`), or omitted
  with `--mlp-dim 0` for mixer-only ablations.
- **RNN baseline (`--arch rnn`):** `AlgZooRNN` provides ARC's reference 1-layer
  bias-free ReLU RNN for continuous-input tasks.
- **Readout:** Final `RMSNorm` + bias-free linear unembedding at the last
  input token, as in ARC's AlgZoo models. There is no separate readout (EOT)
  token: the last token is both a value and the readout.
- **Optimizer & schedule (`tga_algzoo/models/optim.py`):** Matches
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
  --task longest_cycle --seq-len 5 --arch btga \
  --d-model 8 --n-layers 2 --n-heads 2 --mlp-dim 16 \
  --steps 10000 --run lc5_btga_d8
```

Compare bTGA with AlgZoo's 1-layer ReLU RNN on `2nd_argmax` (`L = 10`):

```bash
tga-algzoo train --task 2nd_argmax --seq-len 10 --arch btga --d-model 8 --n-layers 2 --n-heads 2 --mlp-dim 16 --steps 10000 --run 2nd10_btga_d8
tga-algzoo train --task 2nd_argmax --seq-len 10 --arch rnn --d-model 16 --steps 10000 --run 2nd10_rnn_h16
```

Evaluate accuracy / RMSE and weight-noise sensitivity:

```bash
tga-algzoo eval runs/lc5_btga_d8/checkpoint.pt --noise-stds 0.01 0.03 0.05
```

Read every unit: cleanliness (kurtosis against a random orthogonal rotation,
positive-half drift, QK dot-product concentration, gate sparsity) and each
unit's top-activating inputs:

```bash
tga-algzoo inspect runs/lc5_btga_d8/checkpoint.pt --top-examples 5
```

Trace a model's unit circuit and draw it: the K, Q, OV, MLP, and bGDN α/β
units that greedy mean ablation keeps on the simplified listing, with causal
residual read edges, bilinear `K -> Q` (`B_h`) wires, and intra-head routing
edges from path patching, and in each node the unit's profile by token group
and by answer:

```bash
tga-algzoo circuit runs/lc5_btga_d8/checkpoint.pt --out circuit.png --json circuit.json
```

The tracer runs on etaoin listings (below), so it also takes a listing: `tga-algzoo circuit
lc5.etaoin --task longest_cycle --out circuit.png`.

Disassemble a `btga`, `hybrid`, or `bgdn` model into etaoin, an assembly language that writes the
model one unit per line in s-expressions ([docs/etaoin.md](docs/etaoin.md)), simplify it
([docs/simplifier.md](docs/simplifier.md)), compile/decompile between etaoin and the circuit
language shrdlu ([docs/shrdlu.md](docs/shrdlu.md), [docs/compiler.md](docs/compiler.md),
[docs/decompiler.md](docs/decompiler.md)), and assemble a listing back into a checkpoint.
[docs/transpiler.md](docs/transpiler.md) documents the Python transpiler and detranspiler
(with Rust planned). The disassembler writes the residual in a RelP-weighted canonical frame
and comments each slot with the units that write and read it. `etaoin shrdlu` is the first two
columns of a Linotype keyboard, and Winograd's SHRDLU, a Lisp AI program, took its name from them:

```bash
tga-algzoo disasm runs/lc5_btga_d8/checkpoint.pt --out lc5.etaoin
tga-algzoo simplify lc5.etaoin --task longest_cycle --out lc5_clean.etaoin
tga-algzoo asm lc5.etaoin --task longest_cycle --out runs/lc5_btga_d8/assembled.pt
```

## The AlgZoo twins

`tga_algzoo/models/zoo.py` trains a width-matched twin (`d_model = h`, `mlp_dim = 2h`,
`n_heads = 2` for even `h ≥ 4` else `1`) of each of ARC's 116 AlgZoo models
(`hybrid` for the three RNN families, `btga` for `longest_cycle`), from 5 seeds
each, marks each cell's best seed on a fixed evaluation set, simplifies and
traces every seed's circuit, and writes the Hugging Face model folder:

```bash
tga-algzoo zoo plan --out data/summary/zoo_plan.json
tga-algzoo zoo train --workers 8 --threads 2
tga-algzoo zoo select --out data/summary/zoo_select.json
tga-algzoo zoo export --workers 6 --threads 1
```

`zoo export` runs in parallel (and resumes cleanly) straight into
`export/tga-algzoo`: per cell, `cell.json` with ARC's numbers, every seed's
score and simplified unit count and the best seed, and a `seed<k>/` folder per
seed (weights, config, `model.etaoin`, `simplified.etaoin`, and `circuit.json`
/ `circuit.png`), plus `index.json`, `figures/zoo_vs_arc.png`, and `README.md`.
`load_twin(cell_folder)` loads the best seed, and `load_twin(cell_folder, seed=k)`
any other. The published models are at
[stdlogits/tga-algzoo](https://huggingface.co/stdlogits/tga-algzoo).

## The census

`tga_algzoo/models/census.py` trains small models on AlgZoo tasks and on sequence tasks
chosen to show how bTGA and Hybrid compute each kind of thing shrdlu can say
(selection, aggregation, gathers, pointer chasing, `last`, comparisons, stacks,
causal state, associative recall), at two widths (`d=8` and `d=32`) and three
seeds each, 246 models in all:

```bash
tga-algzoo census train
tga-algzoo census export --workers 6 --threads 1 --out export/tga-algzoo
```

## Layout

- `tga_algzoo/models/`: architectures, tasks, optimizers, and training:
  - `arch.py`: `BTGATransformer` (default; bilinear TGA + SwiGLU, condition `DB`), `HybridTransformer` (bGDN + final-layer NoPE bTGA, condition `DBC`), `BGDNTransformer`, `forward_with_cache`, `pretrain-experiment` scaling init, and reference `AlgZooRNN`.
  - `gdn_ops.py`: shared bGDN kernels (causal depthwise conv, fused QKV conv+SiLU+L2Norm, decay gate, parallel chunked WY recurrence, sequential reference recurrence, cached masks, and optional CUDA FLA dispatch).
  - `optim.py`: `NorMuonH` (Hyperball + free-norm control), constant-momentum `NAdam`, parameter grouping, and `WSDSchedule` (`1 − √u` cooldown).
  - `tasks.py`: AlgZoo task registry, census sequence tasks, online batch sampling, and exact enumeration.
  - `train.py` & `batched.py`: training loop, paired seeding, checkpointing, evaluation, and multi-seed batched training (`BatchedModel`).
  - `zoo.py`, `census.py`, `figures.py`: AlgZoo twin grid, census training/export, and circuit/comparison figures.
- `tga_algzoo/etaoin/`: assembly language, unit interpreter, canonical framing, and simplifier:
  - `asm.py`: etaoin reader, `Listing`, formatter, assembler, and disassembler (re-exporting the interpreter from `interp.py`).
  - `interp.py`: unit-by-unit etaoin interpreter (`interpret`, `PreparedListing`, `Run`, `Lazy`, `unit_means`, `write_means`) with ablation, patching, suffix caching, and CUDA FLA / Flash SDPA fast paths.
  - `frame.py`: RelP-weighted writer/reader joint diagonalization canonical frame and slot comments.
  - `simplify/`: modular multi-round `etaoin -> etaoin` simplifier (`eval.py`, `gauge.py`, `drop.py`, `bgdn_drop.py`, `snap.py`, `merge.py`, `compact.py`, `__init__.py`).
- `tga_algzoo/analysis/`: mechanistic attribution, circuit graphs, lenses, corpus mining, probes, and inspection:
  - `relp.py`: single-pass RelP attribution scoring K, Q, `B_h`, bGDN α/β controls, depthwise conv taps, OV units, and MLP units with `CVaR_99` tail aggregation.
  - `unit_graph.py`: unit circuits traced directly on simplified etaoin listings via single-pass RelP attribution, node profiles, and readout diagnostics.
  - `lens.py`, `stream_mine.py`, `probes.py`, `inspect.py`: dual RelP-linearized S/R lenses, streaming corpus n-gram miner, multi-domain probes, and per-unit cleanliness reads.
- `tga_algzoo/shrdlu/`: shrdlu v4 language, optimizer, and compiler:
  - `ast.py`, `check.py`, `eval.py`, `opt.py`: parser, formatter, type/legality checker, interpreter, and exact algebraic optimizer/linter.
  - `compile/`: modular `shrdlu -> etaoin` compiler (`ir.py`, `alloc.py`, `lower.py`, `scans.py`, `attend.py`, `passes.py`).
- `tga_algzoo/decompile/`: mechanistic `etaoin -> shrdlu` decompiler and iterative peeler:
  - `__init__.py`, `dual_lens.py`, `prompt.py`: unified `decompile()` driver, Stage 2B dual S/R-lens pass, and prompt zooid decompiler.
  - `ledger/`: Stage 2A Typed Stream Ledger (`types.py`, `btga.py`, `bgdn.py`, `local.py`, `composite.py`, `__init__.py`).
  - `lifters/`: specialized v4 circuit lifters (`context.py`, `bgdn.py`, `btga.py`, `mlp.py`, `routers.py`).
  - `peel/`: iterative Ghidra-style peeler (`prune.py`, `bridges.py`, `checkpoint.py`, `search.py`, `commit.py`, `step.py`, `loop.py`).
- `tga_algzoo/transpile/`: Python ↔ shrdlu transpiler (`py_to_shrdlu.py`, `shrdlu_to_py.py`).
- `tga_algzoo/cli.py`, `runtime.py`, `metrics_kl.py`: `tga-algzoo` CLI (`train`, `eval`, `inspect`, `circuit`, `disasm`, `asm`, `simplify`, `zoo`, `census`), shared device/AMP/pool runtime helpers, and KL/tail-KL metrics.
- `data/summary/`: ARC's reference numbers, the twin plan and selection, and every twin seed's circuit.
- `tests/`: portable contract tests.

## Credits

Tasks, reference models and the grid are ARC's AlgZoo (MIT-0). Organisms,
circuit tracer and twins by a9lim and treetowntree (Standard Logits).
