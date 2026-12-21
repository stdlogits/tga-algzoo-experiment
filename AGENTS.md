# AGENTS.md

Context for agents working here. [README.md](README.md) has the commands.

## What this is

`stdlogits/tga-algzoo-experiment` trains small **Triply Gated Attention (TGA) +
SwiGLU** model organisms on ARC's AlgZoo tasks and reads them unit by unit. Its
main product is a grid of parameter-matched TGA twins of ARC's 116 AlgZoo
models (5 seeds each), published with every seed's unit circuit at
`stdlogits/tga-algzoo` on Hugging Face. It is a sister to `pretrain-experiment`,
whose architecture and optimizer it reuses at tiny scale. The repository is
public, so a push publishes.

## Models

`tga_algzoo/models.py` has four paths, chosen by `ModelConfig.arch`:

- `tga` (default): canonical TGA (`pretrain-experiment` condition `S`). Queries
  are SiLU then a per-head RMSNorm with gain, keys SiLU then gain-free RMSNorm,
  values linear, and a sigmoid output gate multiplies the attention output
  before `W_o`. Non-causal, with learned absolute positions. Because SiLU and
  the norms are elementwise and the gate is per channel, every QK channel, OV
  unit and SwiGLU unit sits in a privileged basis, which is what the analysis
  relies on.
- `hybrid`: `pretrain-experiment`'s Gated DeltaNet (negative eigenvalues) on
  every layer but the last, then causal NoPE TGA.
- `gdn`: that GDN on every layer. Both NoPE paths give the continuous value
  embedding a learned bias; without a position vector, layer 0's RMSNorm would
  otherwise see only `sign(x)`.
- `rnn`: ARC's one-layer bias-free ReLU RNN, as a reference.

Every model reads out at its last input token, as ARC's do; there is no
separate readout token. `forward_with_cache` exposes Q/K before and after their
nonlinearities, attention weights, gates, OV units and MLP units, and returns
the same logits as `forward`.

`tga_algzoo/optim.py` mirrors `pretrain-experiment`'s stack: NorMuonH
(Hyperball retraction on hidden matrices, free norm on gates and GDN/RNN
controls) with constant-momentum NAdam on embeddings, gains and the readout, no
weight decay, and a WSD schedule with a `1 − √u` cooldown. Initialization is
keyed by `seed` and data by `data_seed` and step, so runs reproduce.
`tga_algzoo/tasks.py` copies ARC's task definitions verbatim and adds RASP-style
sequence tasks (`hist`, `count_prev`, `sort`, `reverse`, `mode`, `dyck`,
`induction`, `argsort`), most of them answered at every token (`readout="all"`).

## Analysis

- `inspect.py`: per-unit reads in the spirit of `neuron-lens`: how
  axis-aligned each unit family is (kurtosis against a random rotation), QK
  dot-product concentration, gate sparsity, and top-activating inputs.
- `unit_graph.py`: unit circuits for TGA models. A unit-level forward that can
  mean-ablate any unit or patch any single read; greedy ablation finds the
  units the answers need, and path patching scores the edges between them.
  Each node also carries its profile by token group (rank, or the cycle a
  node's walk reaches for `longest_cycle`) and by answer.
- `program.py`: a small program language (counts, reductions, pointer
  gathers and per-token maps, then a return) that runs batched on tensors and
  prints as plain Python with loops and `if`s.
- `decompile.py`: automatic decompilation of two-layer models into programs.
  It scores per-token variables by layer-0 sufficiency (layer 0's write at the
  value tokens replaced by its leave-one-out mean given position, value and the
  variable), breaks ties by how much of layer 0's unit activity the variable
  explains, fits returns to the network's answers, and annotates the program
  with unit reads (which OV and MLP units carry the variable, how layer 0 attends, how
  the readout's answer splits between attention and value votes). Continuous
  tasks get selection programs; `longest_cycle` gets a decision tree over
  counts of node kinds. Each program is labeled exact, behavioral or
  approximate.
- `compile.py`: any program of the language to TGA weights with no training.
  It learns each sequence's values from the program's trace (categorical,
  held one-hot, or numerical), then places each statement at the first
  sublayer whose residual holds its inputs. A large constant in the residual
  makes every RMSNorm a fixed scale, SiLU's linear and zero regimes make
  indicators, steps and ramps, SwiGLU products make tables, and query gains
  make heads hard. A size pass then merges values that behave alike, shares
  histograms, merges identical units and heads, and reuses dead slots (erased by
  one unit), so `trace_errors` reads each sequence at the time it is ready.
  `hand_argmax` is a model written matrix by matrix.
- `fuzz.py`: random programs over every task; `fuzz` compiles them and checks
  every sequence in the residual against the program's trace.
- `lift.py`: any TGA model to a program, sublayer by sublayer, with no task
  hypothesis. Heads become tables of logit levels over a few variables, then
  predicates or argmax scores, then pointers or counts; MLPs become class
  variables; tables are searched for short expressions. Exact when heads are
  hard and inputs discrete or used only through their order.
  [docs/lift.md](docs/lift.md) reads lifts of compiled, random and trained
  models.
- `figures.py` draws the circuit diagrams and the twins-beside-ARC grid;
  `zoo.py` holds the twin grid (ARC's parameter counts, the closest TGA config
  per cell, training, best-seed selection, circuits, decompiled programs and
  their round trip through the compiler, the Hugging Face export and card).

## Data

`runs/`, `logs/` and `export/` are local. `data/summary/` is tracked: ARC's
reference numbers (`arc_zoo_reference.json`), the twin plan and best-seed
selection, every twin seed's circuit (`zoo_circuits/`), every seed's
decompiled program and its report (`zoo_programs/`), and the round trip of
those programs through the compiler (`zoo_round_trip.json`).
[docs/decompile.md](docs/decompile.md) reads the programs. The grid trains in
well under an hour on an M-series Mac with MPS and CPU workers together,
traces every circuit in a few minutes, and decompiles every seed in about half
an hour on CPU workers.

## Working here

Python 3.13 from the shared `~/.venv` (`uv pip install -e ".[figures]"`);
models run on CPU, MPS or CUDA. `pytest` covers task exactness, seeding, cache
equivalence, the TGA, hybrid, GDN and RNN paths, the optimizer, the unit
forward and circuit search, the program language, compiled models against
their programs (and random programs), decompiling a compiled model, lifting
compiled programs back exactly, and a train/eval/inspect smoke run, in about
half a minute on CPU.

Public text names people by their credit handles (a9lim, treetowntree) and
leaves out hosts, machines and local paths. a9 keeps capabilities work
(training recipes, scaling fits, new speed work) out of public repos;
`pretrain-experiment`'s AGENTS.md describes where that line sits.
