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

Models live in `tga_algzoo/models.py`, matching `pretrain-experiment`'s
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

The tracer runs on etaoin listings (below), so it also takes a listing: `tga-algzoo circuit
lc5.etaoin --task longest_cycle --out circuit.png`.

Read the residual stream, with the questions Caleb Briggs asks of Gemma in
[the residual stream is already clean](https://www.lesswrong.com/posts/JfCBrTKsNzH9Kj4iH/the-residual-stream-is-already-clean-an-exploration),
each against a control: whether covariance eigenvectors align with coordinates
(against random rotations), whether RMSNorm gains undo per-coordinate storage
scale, which directions of the embedding block 0 leaves untouched (what each
carries and who reads it, beside the same model at initialization), and, for
tasks answered with a position, whether copying one slot's held block into the
answer slot moves the answer:

```bash
tga-algzoo resid runs/2nd10_tga_d8/checkpoint.pt
```

On the twins, coordinates are only mildly privileged (about a quarter of seeds
beat the rotation control at the embedding, 7% at the readout) and the gains
grow with depth rather than tracking storage scale. The structure is
basis-free: in 2nd_argmax and argmedian twins with `d ≥ 4`, block 0 leaves a
pure-position block untouched (position η² 0.99, against 0.39 at
initialization) and reads it about a third as strongly as the rest, while it
rewrites the value direction into rank. Where layer 1 takes the answer's
address from the answer slot's position embedding, copying only the held block
gets about 90% of the full swap's effect, against about 30% for a random
subspace of the same size.

Disassemble a TGA model into etaoin, an assembly language that writes the model one unit per
line in s-expressions ([docs/etaoin.md](docs/etaoin.md)), and assemble a listing back into a
checkpoint. The disassembler writes the residual in a canonical frame and comments each slot with
the units that write and read it. [docs/shrdlu.md](docs/shrdlu.md) is a draft of shrdlu, the language for
what a model computes, and `programs/` has 35 programs written in it; nothing runs shrdlu
yet. `etaoin shrdlu` is the first two columns of a Linotype keyboard, and Winograd's SHRDLU, a Lisp AI
program, took its name from them:

```bash
tga-algzoo disasm runs/lc5_tga_d8/checkpoint.pt --out lc5.etaoin
tga-algzoo asm lc5.etaoin --task longest_cycle --out runs/lc5_tga_d8/assembled.pt
```

## The AlgZoo twins

`tga_algzoo/zoo.py` trains a width-matched twin (`d_model = h`, `mlp_dim = 2h`,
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

`tga_algzoo/census.py` trains small models on AlgZoo tasks and on sequence tasks
chosen to show how bTGA and Hybrid compute each kind of thing shrdlu can say
(selection, aggregation, gathers, pointer chasing, `last`, comparisons, stacks,
causal state, associative recall), at two widths (`d=8` and `d=32`) and three
seeds each, 246 models in all:

```bash
tga-algzoo census train
tga-algzoo census export --workers 6 --threads 1 --out export/tga-algzoo/census
```

## Layout

- `tga_algzoo/tasks.py`: AlgZoo task registry, the census's sequence tasks,
  online batch sampling, and exact enumeration for small discrete tasks.
- `tga_algzoo/models.py`: `BTGATransformer` (default; bilinear TGA + SwiGLU,
  condition `DB`), `HybridTransformer` (bilinear GDN with negative eigenvalues
  + final-layer NoPE bTGA, condition `DBC`), `BGDNTransformer` (pure bilinear
  bGDN with negative eigenvalues), `forward_with_cache`, `pretrain-experiment`
  scaling init, and reference `AlgZooRNN`.
- `tga_algzoo/optim.py`: `NorMuonH` (Hyperball + free-norm control),
  constant-momentum `NAdam`, parameter grouping, and `WSDSchedule` (`1 − √u`
  cooldown).
- `tga_algzoo/train.py`: training loop, paired seeding, checkpointing, and
  evaluation.
- `tga_algzoo/inspect.py`: per-unit reads (kurtosis vs. orthogonal rotation,
  `K_pos%`/`Q_pos%`, `top_k` QK dot share, gate sparsity, top-activating
  inputs, and matched Q↔K channel reads).
- `tga_algzoo/resid.py`: residual-stream reads (coordinate privilege against
  random rotations, norm gains against storage scale, held/written/free
  directions across block 0 with an initialization control, and the address
  patch).
- `tga_algzoo/gdn_ops.py`: shared bGDN kernels (causal depthwise conv, fused
  QKV conv+SiLU+L2Norm, decay gate, parallel chunked WY recurrence, sequential
  reference recurrence, cached masks, and optional CUDA FLA dispatch).
- `tga_algzoo/runtime.py`: shared device resolution, CUDA Tensor Core / Flash
  SDPA setup, BF16 autocast, pinned async H2D transfers, atomic checkpoint
  saving, and heterogeneous multi-device worker pools.
- `tga_algzoo/batched.py`: multi-seed batched training (`BatchedModel` +
  `train_batched`) for GPU/MPS throughput.
- `tga_algzoo/unit_graph.py`: unit circuits traced directly on simplified
  etaoin listings (causal residual read edges, bilinear `K -> Q` `B_h` wires,
  intra-head routing edges, node profiles, and readout diagnostics).
- `tga_algzoo/asm.py`: etaoin reader, `Listing`, formatter, assembler, and
  disassembler (re-exporting the interpreter from `interp.py`).
- `tga_algzoo/interp.py`: unit-by-unit etaoin interpreter (`interpret`,
  `PreparedListing`, `Run`, `Lazy`, `unit_means`, `write_means`) with ablation,
  patching, suffix caching, and CUDA FLA / Flash SDPA fast paths.
- `tga_algzoo/relp.py`: single-pass RelP attribution scoring every K, Q, `B_h`
  wire, bGDN α/β control, OV unit, and MLP unit with `CVaR_99` tail aggregation.
- `tga_algzoo/frame.py`: the disassembler's canonical frame (RelP-weighted
  writer/reader joint diagonalization, numba JIT with vectorized NumPy fallback)
  and slot comments naming each slot's writers and readers.
- `tga_algzoo/simplify.py`: mechanistic multi-round `etaoin -> etaoin` simplifier (exact gauge
  normalization, `neuron-lens` RelP attribution with exact final-norm and `CVaR_99` tail scoring,
  RelP-ordered coarse & unit pruning, constant/dead unit snapping, kurtosis-guarded constant-open
  OV & MLP subset realignment, generalized TV twin-head merging, activation-space OV/QK/MLP
  merging, active-subspace re-framing, weight sparsification, and rounding).
- `tga_algzoo/zoo.py`: the AlgZoo twin grid (ARC's parameter counts, the
  closest TGA config per cell, training, best-seed selection, circuits, and the
  Hugging Face export and card).
- `tga_algzoo/census.py`: the census (its tasks, widths and seeds, and training).
- `tga_algzoo/figures.py`: circuit diagrams and the twins-beside-ARC figure.
- `tga_algzoo/cli.py`: `tga-algzoo` CLI (`train`, `eval`, `inspect`,
  `resid`, `circuit`, `disasm`, `asm`, `simplify`, `zoo`, `census`).
- `data/summary/`: ARC's reference numbers, the twin plan and selection, and
  every twin seed's circuit.
- `tests/`: portable contract tests.

## Credits

Tasks, reference models and the grid are ARC's AlgZoo (MIT-0). Organisms,
circuit tracer and twins by a9lim and treetowntree (Standard Logits).
