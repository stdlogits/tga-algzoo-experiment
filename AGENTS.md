# AGENTS.md

Context for agents working here. [README.md](README.md) has the commands.

## What this is

`stdlogits/tga-algzoo-experiment` is for turning trained models into programs a person can read, and programs
into models. Two languages meet here:

- **etaoin** (`docs/etaoin.md`) is an assembly language for Bilinear Triply Gated Attention (`btga`),
  Hybrid (`hybrid`), and Bilinear Gated DeltaNet (`bgdn`) models. A listing is a model's exact weights,
  one line per unit.
- **shrdlu** (`docs/shrdlu.md`) says what is computed, one line per circuit: a group of units, from any heads and
  layers, whose inputs and output are each one clear thing. It is a v3 draft covering `btga`, `hybrid`, and `bgdn`.

The **decompiler** goes from etaoin to shrdlu, and the **compiler** from shrdlu to etaoin. etaoin, the
simplifier, and the unit circuit tracer work across `btga`, `hybrid`, and `bgdn`; shrdlu is being designed
together with the decompiler (`docs/decompiler.md`) and the compiler, and neither is built yet. The
toy models here (ARC's AlgZoo tasks and a census of small algorithmic ones) are for working the two out. The
aim is a decompiler that reads a model of about 300M parameters, so a technique counts for more the less it
depends on toy scale. Failing the other way is fine: a technique that works on large models may fail on very
small or constrained ones. The repository is public, so a push publishes. It is a sister to
`pretrain-experiment`, whose architecture and optimizer it reuses at tiny scale.

## Decompiling mechanistically

A program here is meant to come out of the mechanism: which units there are, what each one reads and
writes, how they join into circuits, and what those circuits compute, said as code. bTGA and bGDN help,
because SiLU, the norms, the causal convs, and the gates act on one channel at a time. So each K neuron,
Q neuron (wired to K via `B_h`), OV unit, MLP unit, and bGDN `alpha`/`beta` control sits in a privileged
basis and can be read by itself. The compiler is the same thing backwards, from the parts of a
program to the units that compute them. A program explains a model when it follows from the parts of the
model that matter, and changing those parts changes the answers the way the program says.

Three ways this goes wrong:

1. **Moving the confusion somewhere else.** Lookup tables are the plain case: they give every answer and
   explain nothing. Quieter ones are a constant fitted per case, an average over states so rare that each is
   one input, a long expression that fits by chance, and exact weights left beside the names, which can
   decode whatever the names miss. shrdlu has a hole, `(?)`, for units that can't be read, and a check says
   more beside a control with the same freedom.
2. **Shallow rules.** A pile of heuristics can read the tasks it was made on and teach nothing. A rule that
   makes sense and holds across tasks is worth having even if few models need it, and models built to break
   the current rules are a good way to find one.
3. **Treating a head as a primitive.** A head is many channels and gated values, and naming it as a whole
   hides what they do. It also makes the first two mistakes easier to make.

**Searches** are good for checking and risky as the method. A search over programs, or over units, reaches
something that works sooner or later whether or not anyone understands the mechanism, which is the first
mistake. It is also fragile, and grows too fast to reach large models, which is the second. An answer found
by search is a useful second opinion on one that was read or built.

## The languages

- `etaoin/asm.py` & `etaoin/interp.py`: etaoin's reader, listing, assembler, disassembler (exact inverses up to float32
  rounding, in any orthonormal frame), and unit-by-unit interpreter (`interpret`, `PreparedListing`),
  which can ablate units, patch reads / `B_h` wires / routing, and reuse an earlier run's unchanged sites.
- `analysis/relp.py` & `etaoin/frame.py`: Listing RelP attribution (using `relp.ops` / `relp.rules` derivative rules)
  and the disassembler's canonical frame, a RelP-weighted joint diagonalization of what is written and what is read.
- `analysis/lens.py`: zero-copy `listing_to_spec` adapter onto `relp.StackSpec`, dual S/R-lens Jacobian transport
  and SPD metrics via `rslens.transport` and `rslens.metric`, and exact bGDN unrolling / bTGA pair credits via
  `sprout.diagnostics`.
- `etaoin/simplify/`: modular mechanistic `etaoin -> etaoin` simplifier across `btga`, `hybrid`, and `bgdn` (`eval`, `gauge`, `drop`, `bgdn_drop`, `snap`, `merge`, `compact`).
- `analysis/unit_graph.py`: the units a model's answers need, by greedy mean ablation on the simplified listing, and
  the causal edges between them by path patching (`k -> q -> ov -> mlp`, plus `alpha`/`beta` on `bgdn`).
- KL and scalar fidelity metrics across `decompile/` and `peel/` use `rslens.kl` directly.

The names are etaoin shrdlu, a Linotype keyboard's first two columns. Listings are `.etaoin` files, programs
`.shrdlu`.

## Models

`tga_algzoo/models/arch.py` wraps `sprout.blocks`, `sprout.models`, and `sprout.gdn_ops` (from `sprout-lm`)
with the task-aware `ModelConfig` and has four paths, chosen by `ModelConfig.arch`:

- `btga` (default): Bilinear Triply Gated Attention (`pretrain-experiment`
  condition `DB`). Queries are SiLU then a per-head RMSNorm with gain, keys SiLU
  then gain-free RMSNorm, a per-head identity-initialized Hyperball routing
  matrix `B_h` right-multiplies gated queries (`q_h @ B_h`) before attention,
  values are linear, and a sigmoid output gate multiplies the attention output
  before `W_o`. Non-causal, with learned absolute positions. Because SiLU and
  the norms are elementwise and the gate is per channel, Q units, K units, OV
  units and SwiGLU units each sit in a privileged basis, with `B_h` wiring Q to
  K inside each head.
- `hybrid`: bilinear GDN (**bGDN**, `pretrain-experiment`'s Gated DeltaNet with
  negative eigenvalues plus a per-head identity-initialized Hyperball routing
  matrix `B_h` on L2-normalized queries before the recurrence) on layers
  `0..L-2`, then causal NoPE bTGA on layer `L-1` (`pretrain-experiment`
  condition `DBC`).
- `bgdn`: pure bGDN on every layer. The NoPE paths (`hybrid`, `bgdn`) give the
  continuous value embedding a learned bias; without a position vector, layer
  0's RMSNorm would otherwise see only `sign(x)`.
- `rnn`: ARC's one-layer bias-free ReLU RNN, as a reference.

Every model reads out at its last input token, as ARC's do; there is no
separate readout token. `forward_with_cache` exposes Q/K before and after their
nonlinearities, attention weights, gates, OV units and MLP units, and returns
the same logits as `forward`.

`tga_algzoo/models/optim.py` delegates to `sprout.optim`: NorMuonH
(Hyperball retraction on hidden matrices, free norm on gates and GDN/RNN
controls) with constant-momentum NAdam on embeddings, gains and the readout, no
weight decay, and a WSD schedule with a `1 − √u` cooldown, plus a helper for
multi-seed `BatchedModel`. Initialization is
keyed by `seed` and data by `data_seed` and step, so runs reproduce.
`tga_algzoo/models/tasks.py` copies ARC's task definitions verbatim and adds RASP-style
sequence tasks (`hist`, `count_prev`, `sort`, `reverse`, `mode`, `dyck`,
`induction`, `argsort`) and the census's (`position_of`, `nearest_smaller`, the
`hop` pointer chases, `modadd`, prefix counts and parity, `majority`,
`count_distinct`, `flip_flop`, `since_zero`, `dyck2`, `rotate`, `rank`,
`greater_before`, `inversions`, `prev_same`, `kth_one`, `window_argmax`), most of
them answered at every token (`readout="all"`). A task can bring its own input
sampler; `dyck2` draws mostly balanced brackets, so its answer needs a stack.

## Training and other analysis

- `models/census.py`: trains small `btga` and `hybrid` models on tasks chosen to show how they compute each kind of
  thing shrdlu can say, at d 8 and d 32 with three seeds each. Entries ending in `_c` are trained under the
  causal mask.
- `models/zoo.py`: parameter-matched `hybrid` / `btga` twins of ARC's 116 AlgZoo models, 5 seeds each, published
  with every seed's simplified listing and circuit at `stdlogits/tga-algzoo` on Hugging Face. `models/figures.py`
  draws the circuits and the twins-beside-ARC grid.
- `analysis/inspect.py`: per-unit cleanliness reads (kurtosis vs. orthogonal rotation, QK dot concentration, gate
  sparsity, and top-activating inputs), delegating basis-privilege statistics to `sprout.diagnostics`.

## Data

`runs/`, `logs/` and `export/` are local. `data/summary/` tracks ARC's reference
numbers (`arc_zoo_reference.json`). The twin grid trains in well under an hour
on an M-series Mac, and the census in under three.

## Working here

Python 3.13 from the shared `~/.venv` (`uv pip install -e ".[figures]"`); models
run on CPU, MPS or CUDA. `pytest` covers task exactness, seeding, cache
equivalence, the four architectures, the optimizer, circuits,
etaoin's round trips, canonical framing, simplifier, and train/eval/inspect
smoke runs, in seconds on CPU.

Public text names people by their credit handles (a9lim, treetowntree) and
leaves out hosts, machines and local paths. a9 keeps capabilities work
(training recipes, scaling fits, new speed work) out of public repos;
`pretrain-experiment`'s AGENTS.md describes where that line sits.
