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
`induction`, `argsort`) and the census's (`position_of`, `nearest_smaller`, the
`hop` pointer chases, `modadd`, prefix counts and parity, `majority`,
`count_distinct`, `flip_flop`, `since_zero`, `dyck2`, `rotate`, `rank`,
`greater_before`, `inversions`, `prev_same`, `kth_one`, `window_argmax`), most of
them answered at every token (`readout="all"`). A task can bring its own input
sampler; `dyck2` draws mostly balanced brackets, so its answer needs a stack.

## Analysis

- `inspect.py`: per-unit reads in the spirit of `neuron-lens`: how
  axis-aligned each unit family is (kurtosis against a random rotation), QK
  dot-product concentration, gate sparsity, and top-activating inputs.
- `resid.py`: residual-stream reads, after Caleb Briggs' "the residual stream is
  already clean": coordinate privilege against random rotations, RMSNorm gains
  against per-coordinate storage scale, the embedding directions block 0 leaves
  untouched (generalized eigenvectors of its write energy against the
  embedding's; what each carries and who reads it, beside the untrained model),
  and an address patch for position-answer tasks. On the twins the structure is
  basis-free more than coordinate-aligned: selection twins park position in a
  block that layer 0 neither writes nor reads much.
- `unit_graph.py`: unit circuits, traced on etaoin listings through `asm.interpret`
  (a disassembled model or any other listing): greedy mean ablation finds the
  units the answers (every token's, with readout all) need, and path patching
  scores the edges between them. Each node also carries its profile by token
  group (rank, or the cycle a node's walk reaches for `longest_cycle`) and by
  answer.
- `asm.py`: etaoin, a unit-by-unit assembly language for TGA in s-expressions
  (`docs/etaoin.md`): the reader, the listing, the assembler and disassembler
  (exact inverses up to float32 rounding, in any orthonormal frame), and an
  interpreter that runs a listing unit by unit with mean ablation and read
  patching under `unit_graph.py`'s unit names, computing units and writes only
  when read and reusing an earlier run's unchanged sites. Slots are flat, `(d
  i)`. `frame.py` gives the disassembler its canonical frame, the rotation that
  jointly diagonalizes every writer's write energy and every reader's read
  matrix (Jacobi sweeps compiled with numba), and comments each slot with the
  writers and readers that hold the most of theirs there. The names are etaoin
  shrdlu, a Linotype keyboard's first two columns; listings are `.etaoin` files,
  programs `.shrdlu`.
- `shrdlu.py`: shrdlu, a small Scheme a person reads (`docs/shrdlu.md`): the
  reader, the interpreter and a program's size. `programs/` has 32 programs,
  each giving its task's answers.
- `compile.py`, `reader.py` and `decompile.py` (`docs/compiler.md`), all on discrete inputs: the
  compiler looks for the listing with the fewest units, using linear programs for a head's gains and
  for the readout. The reader is the decompiler's main route. It goes through a listing one layer at
  a time, names where each head looks and what a token then holds, and tests each layer by holding the
  residual to those names; what it can't name is a hole in the program. `decompile.py` is the second
  opinion, a search for the shortest program from the answers alone and then from the heads. `swap.py`
  is the bar for both, the swap test: with the attention the program implies in every head, the
  listing keeps its answers. Where that fails for the reader, `weights.py` names how each head weighs its
  keys in at most three short terms, which have to beat terms with wrong names. The simplifier planned
  between them is not built; pruning did not make models easier to read. `docs/to-do.md` lists
  what is decided but not built, and `docs/to-check.md` the open questions.
  `docs/linked-lists.md` reads the linked lists that pointer models keep in their states, and
  `docs/how-models-work.md` the models whose heads don't look where their program does.
- `census.py`: the census (`docs/census.md`), small models trained on tasks
  chosen to show how TGA computes each kind of thing shrdlu has to say, read for
  the catalog that will pair shrdlu forms with etaoin patterns. Each read has the
  circuit, each head's attention as named relations between query and key and
  as a softmax of pair features fit to it by cross-entropy (with derived
  variables such as bracket depth, the innermost open bracket and x^k(i)), and
  each circuit unit's variables. Entries ending in `_c` are trained under the
  causal mask. About a sixth of the heads circuits use still read as mixed.
  `docs/catalog.md` drafts the catalog from it: each shrdlu form, the etaoin
  patterns that compute it, and their cost, counted as the rank of a head's
  logit table (QK channels) and the logit range its gains buy. Its hand-built
  listings (`docs/catalog/*.etaoin`) are exact on every input.
- `figures.py` draws the circuit diagrams and the twins-beside-ARC grid;
  `zoo.py` holds the twin grid (ARC's parameter counts, the closest TGA config
  per cell, training, best-seed selection, circuits, the Hugging Face export
  and card).

## Data

`runs/`, `logs/` and `export/` are local. `data/summary/` is tracked: ARC's
reference numbers (`arc_zoo_reference.json`), the twin plan and best-seed
selection, every twin seed's circuit (`zoo_circuits/`), the census's reads (`census/`), and
what the reader (`readings.json`) and the search (`decompiled.json`) make of the census's models and
of compiled listings.
The grid trains in well under an hour on an M-series Mac with MPS and CPU workers together, and traces every circuit in about a minute; census
batch 1 trains in under two hours and batch 2 in under one; a batch reads in
under an hour, or in about twenty minutes with `--redo`, which keeps the
circuits.

## Working here

Python 3.13 from the shared `~/.venv` (`uv pip install -e ".[figures]"`); models
run on CPU, MPS or CUDA. `pytest` covers task exactness, seeding, cache
equivalence, the TGA, hybrid, GDN and RNN paths, the optimizer, the unit forward
and circuit search, the residual reads, etaoin's round trips and interpreter, the
census's tasks and reader, the catalog's listings, shrdlu's programs, the compiler,
the reader, short weights, the search and the swap test, and
train/eval/inspect smoke runs (one answering at every token), in seconds on CPU.

Public text names people by their credit handles (a9lim, treetowntree) and
leaves out hosts, machines and local paths. a9 keeps capabilities work
(training recipes, scaling fits, new speed work) out of public repos;
`pretrain-experiment`'s AGENTS.md describes where that line sits.
