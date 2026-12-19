# AGENTS.md

Notes for coding agents and contributors. [README.md](README.md) is the overview
and [docs/findings.md](docs/findings.md) records measured results.

## What this is

A **private** sister experiment repository (`stdlogits/tga-algzoo-experiment`)
studying small **Triply Gated Attention (TGA) + SwiGLU** model organisms on
AlgZoo-style algorithmic tasks (`longest_cycle`, `2nd_argmax`, `argmax`,
`argmedian`, `median`, `argoutlier`).

## Contracts

Preserve:

- **Canonical TGA definition:** matches `pretrain-experiment` condition `S` —
  FP32 `SiLU` before `HeadRMSNorm_q` on queries, FP32 `SiLU` before gain-free
  `RMSNorm` on keys, linear `V`, and a post-attention sigmoid output gate
  `sigmoid(W_gate x)` applied before `W_o`. All linear projections are
  bias-free.
- **Optimizer & schedule parity:** matches `pretrain-experiment` — `NorMuonH`
  (Hyperball sphere on hidden 2D projections, free-norm control on output gates
  and RNN recurrence, Nesterov `0.95`, 5-step quintic Newton–Schulz,
  longer-axis second moment `0.95`, 3-step spectral power iteration) +
  constant-momentum `NAdam` (`0.95`/`0.95`, `20 × lr` on O(1) embeddings and
  gains, `lr` on `0.02`-scale readout), zero weight decay, and a WSD schedule
  with `1 − √u` cooldown to zero.
- **Paired initialization:** `attn_mode="tga"` and `attn_mode="ga"` share the
  exact parameter set, names, shapes, and initialization order for a given
  `--seed`, and online batches are keyed deterministically by `--data-seed` and
  step so comparisons across modes are strictly paired.
- **Exact cache equivalence:** `model.forward_with_cache(x)` must return logits
  matching `model(x)` while exposing pre- and post-nonlinearity `Q`/`K`,
  attention weights, output gate, gated `OV` units, and SwiGLU `MLP` units.
- **AlgZoo task fidelity:** task definitions in `tga_algzoo/tasks.py` match
  ARC's `alignment-research-center/alg-zoo` (`tasks.py`) verbatim.
- **Single current path:** keep one clean implementation; remove superseded
  experiments or shims rather than accumulating legacy flags.

## Boundaries

- **Private:** this repository is private on GitHub. Do not make it public or
  push its contents to a public remote without explicit approval.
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
  and the train/eval/inspect smoke path.
