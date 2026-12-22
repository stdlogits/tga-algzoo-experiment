# AGENTS.md

Context for agents working here. [README.md](README.md) has the commands.

## What this is

`stdlogits/tga-algzoo-experiment` turns trained models into programs a person can read, and programs into
models. Two languages meet here:

- **etaoin** (`docs/etaoin.md`) is an assembly language for Triply Gated Attention (TGA) models. A listing
  is a model's exact weights, one line per unit.
- **shrdlu** (`docs/shrdlu.md`) is a small Scheme that says what is computed and leaves out how.

The **decompiler** goes from etaoin to shrdlu, and the **compiler** from shrdlu to etaoin. The toy models
here (ARC's AlgZoo tasks and a census of small algorithmic ones) are where the two are worked
out. The aim is a decompiler that reads a model of about 300M parameters, so a technique counts for more
the less it depends on toy scale. The repository is public, so a push publishes. It is a sister to
`pretrain-experiment`, whose architecture and optimizer it reuses at tiny scale.

## Decompiling mechanistically

A program here is meant to come out of the mechanism: which units there are, what each one reads and
writes, how they join into circuits, and what those circuits compute, said as code. TGA helps, because SiLU,
the norms and the gates act on one channel at a time. So each QK channel, OV unit and MLP unit sits in a
privileged basis and can be read by itself. The compiler is the same thing backwards, from the parts of a
program to the units that compute them. A program explains a model when it follows from the parts of the
model that matter, and changing those parts changes the answers the way the program says.

Three ways this goes wrong:

1. **Moving the confusion somewhere else.** Lookup tables are the plain case: they give every answer and
   explain nothing. Quieter ones are a constant fitted per case, an average over states so rare that each is
   one input, a long expression that fits by chance, and exact weights left beside the names, which can
   decode whatever the names miss. This is why what can't be read is printed as a hole, `(? L1 H0)`, and why
   checks run beside a control with the same freedom.
2. **Shallow rules.** A pile of heuristics can read the tasks it was made on and teach nothing. A rule that
   makes sense and holds across tasks is worth having even if few models need it, and models built to break
   the current rules are a good way to find one.
3. **Treating a head as a primitive.** A head is many channels and gated values, and naming it as a whole
   hides what they do. It also makes the first two mistakes easier to make.

**Searches** are good for checking and risky as the method. A search over programs, or over units, reaches
something that works sooner or later whether or not anyone understands the mechanism, which is the first
mistake. It is also fragile, and grows too fast to reach large models, which is the second. An answer found
by search is a useful second opinion on one that was read or built.

## The languages and what connects them

- `asm.py`: etaoin's reader, listing, assembler and disassembler (exact inverses up to float32 rounding, in
  any orthonormal frame), and `interpret`, which runs a listing unit by unit. It can ablate units, patch a
  single read, replace attention, and hold a residual, and it reuses an earlier run's unchanged sites.
  `frame.py` gives the disassembler its canonical frame, a joint diagonalization of what is written and
  what is read.
- `shrdlu.py`: shrdlu's reader, interpreter and size. `programs/` has 32 programs, each giving its task's
  answers.
- `decompile.py`: goes through a listing one layer at a time, names what a token holds after it, and tests
  each layer by holding the residual to those names. `terms.py` has the short expressions it picks from,
  `heads.py` describes heads one by one, and `swap.py` asks whether the listing keeps its answers with the
  attention the program implies. It reads discrete inputs only. It names heads more than units, its layer
  test needs states that recur, which large models don't have, and its last step searches for an
  expression that gives the answers.
- `compile.py`: looks for the listing with the fewest units, using linear programs for a head's gains and
  for the readout. It tries patterns until one works, so it is a search too, and slows down fast with the
  size of the program and the number of values.
- `unit_graph.py`: the units a model's answers need, by greedy mean ablation, and the edges between them by
  path patching.
- `docs/catalog.md` pairs shrdlu forms with the etaoin patterns that compute them, with hand-built listings
  in `docs/catalog/`. `docs/compiler.md` covers both directions and what they read so far,
  `docs/how-models-work.md` and `docs/linked-lists.md` read particular models, and `docs/to-check.md` has
  the open questions.

The names are etaoin shrdlu, a Linotype keyboard's first two columns. Listings are `.etaoin` files, programs
`.shrdlu`.

## Models

`tga_algzoo/models.py` has four paths, chosen by `ModelConfig.arch`:

- `tga` (default): canonical TGA (`pretrain-experiment` condition `S`). Queries
  are SiLU then a per-head RMSNorm with gain, keys SiLU then gain-free RMSNorm,
  values linear, and a sigmoid output gate multiplies the attention output
  before `W_o`. Non-causal, with learned absolute positions. Because SiLU and
  the norms are elementwise and the gate is per channel, every QK channel, OV
  unit and SwiGLU unit sits in a privileged basis, which is what the decompiler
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

## Other analysis

- `census.py` (`docs/census.md`): small models trained on tasks chosen to show how TGA computes each kind of
  thing shrdlu can say. They are what the decompiler is worked out on. Entries ending in `_c` are trained
  under the causal mask.
- `zoo.py`: parameter-matched TGA twins of ARC's 116 AlgZoo models, 5 seeds each, published with every
  seed's circuit and listing at `stdlogits/tga-algzoo` on Hugging Face. `figures.py` draws the circuits and
  the twins-beside-ARC grid.
- `inspect.py` and `resid.py`: reads of single units and of the residual stream. On the twins the residual's
  structure is basis-free more than aligned with coordinates, while the units are aligned with theirs.

## Data

`runs/`, `logs/` and `export/` are local. `data/summary/` is tracked: ARC's reference numbers
(`arc_zoo_reference.json`), the twin plan and best-seed selection, every twin seed's circuit
(`zoo_circuits/`), the census's reads (`census/`), and what the decompiler makes of the census's models and
of compiled listings (`readings.json`). The twin grid trains in well under an hour on an M-series Mac, and
the census in under three.

## Working here

Python 3.13 from the shared `~/.venv` (`uv pip install -e ".[figures]"`); models
run on CPU, MPS or CUDA. `pytest` covers task exactness, seeding, cache
equivalence, the four architectures, the optimizer, circuits, the residual reads,
etaoin's round trips and interpreter, the census, the catalog's listings, shrdlu's
programs, the compiler, the decompiler and its checks, and train/eval/inspect smoke
runs, in about a minute on CPU.

Public text names people by their credit handles (a9lim, treetowntree) and
leaves out hosts, machines and local paths. a9 keeps capabilities work
(training recipes, scaling fits, new speed work) out of public repos;
`pretrain-experiment`'s AGENTS.md describes where that line sits.
