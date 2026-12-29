# Mechanistic Decompiler (`etaoin -> shrdlu`)

`tga_algzoo/decompile/` turns an `etaoin` listing (`btga`, `hybrid`, or `bgdn`, including
Block AttnRes and heterogeneous layer widths) into a standalone `shrdlu` v4 program
([docs/shrdlu.md](shrdlu.md)) via a single unified, circuit-centric iterative pipeline.

## Architecture: One Scale-Invariant Loop (`M = P_sym + M_rem`)

Both small algorithmic models (3–100 units) and 300M-parameter language models run through the
same iterative decomposition state (`DecompileState`), maintaining an exact hybrid model
`M(x) = P_sym(x) + M_rem(x)`:

1. **Trace & Metrics (`analysis/unit_graph.py`, `analysis/lens.py`, `discover.py`).**
   Run the current hybrid remainder (`M_rem` with committed symbolic bridges injected at each
   peeled site), compute signed RelP attribution and causal edges, and fit the downstream
   read metric $M_{\text{down}} = J_{\text{down}}^T J_{\text{down}}$ from the R-lens and live
   downstream readers.
2. **Circuit-First Frontier Discovery (`discover.py`).**
   Before naming anything, group active units into candidate **circuits** — minimal cooperating
   groups whose inputs and output are each one coherent quantity:
   - **Sub-head splitting:** Split multiplexed `bGDN` heads across channels whenever `v_conv`
     taps, dynamical regime, `W_g` gate reads, or downstream write subspaces diverge; split `bTGA`
     heads when channel-level `W_v`/`W_g` reads, local pass-through vs. routing variance, or write
     targets diverge (including constant-`v` scalar ejection).
   - **Cross-head, multi-unit, & coupled `(L attn + L mlp)` merging:** Merge channels across heads
     and MLP units across compatible read sets whenever they write into a shared downstream
     subspace under $M_{\text{down}}$; form coupled `(L attn + L mlp)` joint frontier circuits
     (verified with dual `SiteBridge`s and combined `bank_dof`) when an attention bank and its
     downstream MLP jointly compute one coherent quantity.
   - **Subspace-orthogonal attribution:** Attribute read vectors greedily by incremental variance
     explained, orthogonalizing against already-selected streams so correlated upstream inputs do
     not mask newly peeled derived streams.
   - **Block AttnRes routers & `W_U`-nullspace temperature banks:** Detect dynamic routers
     and variance-modulating banks explicitly as frontier candidates.
3. **Physics-Based Derivation (`lift_bgdn.py`, `lift_btga.py`, `lift_local.py`).**
   Derive candidate `shrdlu` expressions directly from model physics — no task-shaped recipe
   menus and no combinatorial template searches:
   - **`bGDN` (`lift_bgdn.py`):** NoPE clocks (`step-index`), joint `q_conv`/`k_conv`/`v_conv`
     lags and contrasts (`prev`, 2-tap diffs, bilinear `k_conv × q_conv` comparisons, multi-tap
     `(window K s)` contrast bases), continuous Householder `(scan -1 x)`, spectral & empirical
     state-space operator fitting (`S_t ≈ A_g S_{t-1} + b_g` for rank-1 signed balances,
     `det(A_g) < 0` parity, and Abelian/non-Abelian finite groups), `alpha`-reset `since`/`latch`,
     `beta`-gated `prefix-any?`/`prefix-count`/salience, per-channel multi-token `prefix-any?`
     vectors, EMAs & decayed indicator scans, and single-/cross-head `dict-lookup` / `scan-dict`.
   - **`bTGA` (`lift_btga.py`):** Per-position gate/write-weighted combined routing surfaces
     across merged heads, `B_h` SVD additive decomposition separating positional/recency modes
     from semantic match/order modes (`S_match = S - S_pos`), discrete `U × V` bilinear score
     factoring (`=`, `<>`, reverse, lag, cyclic shift, `<`/`<=`/`between?`, `lookup-last`,
     `prev-same`), large-vocab LM-safe equality/induction without $V \times V$ tables, continuous
     `=~`/`<`/nearest/`*`, key-side U-shaped contrast curves, mixed positional-real kernels
     (`window-argmax`, `rank`-to-`pos`), `W_g`-gated `count-of`/`rank`, and grouped Fourier
     quadrature OV banks.
   - **Local & Readout (`lift_local.py`):** Dynamic routers, 1D curves (`<`, `>`, `between?`,
     `abs`, `sq`, `bin`, smooth 1D curve calibration), discrete indicators & sparse LM `vote` rules,
     2-stream geometry (`+`, `-`, `*`, `min`, `max`, `if`, `%`, `ref`, `vec` reductions including
     `+` / `(int (+ v))`), and final readout extraction.
4. **Anti-FM1 Verification & Peeling (`verify.py`, `state.py`).**
   Every candidate circuit must pass four strict gates on held-out `x[vs:]` before committing:
   - **Strict MDL compression:** `expr_dof + bridge_dof < bank_dof`, charging both expression
     complexity and multi-column/one-hot bridge width honestly.
   - **High local downstream-metric fidelity:** Held-out $R^2_{M_{\text{down}}} \ge 0.70$
     (sparse LM gates $\ge 0.55$).
   - **Subspace-targeted causal patching vs. freedom-matched control:** Replacing the
     candidate units with the symbolic bridge must stay within the KL / tail-KL budget and beat
     a freedom-matched batch-permuted control in the exact same subspace.
   - **Honest holes:** Units that fail verification remain in `M_rem` and count honestly toward
     `hole_fraction` (with `(? (from ...) (type ...))` emitted whenever unlifted units are
     still needed). Committed units are zeroed in `M_rem` with exact 0-ULP dead-unit cascade
     (`prune_dead_remainder`), exposing the next frontier round.

## Modules

- `types.py`: `DecompileConfig`, `DecompileResult`, `Stream`, `CircuitCandidate`,
  `CommittedCircuit`, `LiftProposal`, `SiteBridge`, DOF and math helpers.
- `state.py`: `DecompileState` (live ledger + `save()`/`load()` checkpoints), `kl_and_tail`
  (using `rslens.kl` with hidden-space KL for `out >= 4096`), `zero_units_inplace`,
  `prune_dead_remainder`.
- `discover.py`: `build_downstream_metric`, read attribution, conv tap classification,
  `discover_frontier_circuits`.
- `lift_bgdn.py`, `lift_btga.py`, `lift_local.py`: Physics lifters and final readout extractor.
- `verify.py`: Held-out MDL + $R^2_{M_{\text{down}}}$ + causal patching vs. permuted control.
- `driver.py`: `decompile`, `peel_step`, `peel_loop`, `peel_with_probes`, `peel_active_discover`.
- `prompt.py`: `decompile_prompt` (single-prompt active subgraph extractor).

## CLI Usage

```bash
# Decompile a checkpoint or simplified listing
tga-algzoo decompile runs/my_run/checkpoint.pt --out program.shrdlu
tga-algzoo decompile simplified.etaoin --task 2nd_argmax --out program.shrdlu

# Batch-decompile an exported zoo/census folder
tga-algzoo decompile-export --export-dir export/tga-algzoo --best-only --workers 4

# Multi-session LM peeling with checkpoints
tga-algzoo decompile-lm model.etaoin --checkpoint ckpt_peel --tokens batch.pt --rounds 4
```
