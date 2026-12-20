# AGENTS.md

Notes for coding agents and contributors. [README.md](README.md) is the overview
and [docs/findings.md](docs/findings.md) records measured results.

## What this is

A public sister experiment repository (`stdlogits/tga-algzoo-experiment`)
studying small **Triply Gated Attention (TGA) + SwiGLU** model organisms on
AlgZoo-style algorithmic tasks (`longest_cycle`, `2nd_argmax`, `argmax`,
`argmedian`, `median`, `argoutlier`).

## Contracts

Preserve:

- **Single canonical mixer paths (`tga` default, `hybrid`, `gdn`, and `rnn` only):**
  no `attn_mode` ablation knobs. `TGATransformer` (`--arch tga`, default) always runs
  canonical TGA (`pretrain-experiment` condition `S`) — FP32 `SiLU` before
  `HeadRMSNorm_q` on queries, FP32 `SiLU` before gain-free `RMSNorm` on keys,
  linear `V`, and a post-attention sigmoid output gate `sigmoid(W_gate x)`
  applied before `W_o`. There is no EOT token: every model reads out at its last input
  token, as ARC's AlgZoo models do, so that token is both a value and the readout.
  `HybridTransformer` (`--arch hybrid`) uses
  `pretrain-experiment`'s plain Gated DeltaNet with negative eigenvalues
  (`beta = 2 sigmoid(b(x))`, width-4 causal depthwise conv, per-head
  L2-normalized Q/K, low-rank output gate + shared head `RMSNorm`) on layers
  `0..L-2`, followed by canonical causal NoPE TGA on layer `L-1` (no positional
  embeddings). `GDNTransformer` (`--arch gdn`) uses that same causal NoPE GDN on
  every layer `0..L-1`. All linear projections are bias-free except GDN's
  output-gate expansion and, in NoPE models, the value embedding: its bias is a
  learned constant token vector, without which layer 0's `RMSNorm` would reduce
  every continuous input `x * w` to `sign(x)`.
- **Optimizer & schedule parity:** matches `pretrain-experiment` — `NorMuonH`
  (Hyperball sphere on hidden 2D projections, free-norm control on output gates,
  GDN scalar controls, and RNN recurrence, free-norm expansion on GDN's
  output-gate expansion, Nesterov `0.95`, 5-step quintic Newton–Schulz,
  longer-axis second moment `0.95`, 3-step spectral power iteration) +
  constant-momentum `NAdam` (`0.95`/`0.95`, `20 × lr` on O(1) embeddings,
  gains, and GDN conv/decay/bias parameters, `lr` on `0.02`-scale readout), zero
  weight decay, and a WSD schedule with `1 − √u` cooldown to zero.
- **Deterministic seeding:** model initialization is keyed by `--seed` and
  online batches are keyed deterministically by `--data-seed` and step.
- **Exact cache equivalence:** `model.forward_with_cache(x)` must return logits
  matching `model(x)` while exposing pre- and post-nonlinearity `Q`/`K`,
  attention weights, output gate, gated `OV` units, and SwiGLU `MLP` units.
- **AlgZoo task fidelity:** task definitions in `tga_algzoo/tasks.py` match
  ARC's `alignment-research-center/alg-zoo` (`tasks.py`) verbatim.
- **Single current path:** keep one clean implementation; remove superseded
  experiments or shims rather than accumulating legacy flags.

## Boundaries

- **Public:** this repository is public on GitHub, so a push publishes. It went
  public on 2026-12-19 because its optimizer stack is broadly downstream of the
  nanogpt speedrun and not experimental optimizer work. New work that might
  fail the capabilities test (training recipes, scaling fits, new speed work;
  `pretrain-experiment`'s AGENTS.md has the rules) waits for a9's yes before it
  lands here.
- Compact summaries may be tracked under `data/summary/`; raw runs (`runs/`),
  logs (`logs/`), and caches (`data/`) stay untracked.
- README, docs, and comments name people only by credit handles, with no hosts,
  machines, or local paths.

## Runtime and verification

- Python 3.13 in the shared `~/.venv`: `uv pip install -e .` (no project-local
  venvs).
- Runs on CPU, MPS, and CUDA (`--device auto`).
- Run `pytest` after edits to verify task exactness, paired initialization,
  cache equivalence, TGA normalization/gating contracts, cleanliness metrics,
  the `longest_cycle` graph reads, the unit-circuit forward, and the
  train/eval/inspect smoke path.
