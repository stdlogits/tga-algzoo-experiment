# Simplifier (`raw.etaoin → clean.etaoin`)

*Implementation: `tga_algzoo/etaoin/simplify/` (`eval.py`, `gauge.py`, `drop.py`, `bgdn_drop.py`, `snap.py`, `merge.py`, `compact.py`; CLI `tga-algzoo simplify`), sharing RelP attribution (`tga_algzoo/analysis/relp.py`), canonical framing (`tga_algzoo/etaoin/frame.py`), and the unit interpreter (`tga_algzoo/etaoin/interp.py`) across `btga`, `hybrid`, and `bgdn` (including heterogeneous `(H_l, D_l)` and `block-routing` models).*

The **simplifier** is a deterministic, zero-search `etaoin → etaoin` pipeline that strips structural slack from every component of a raw trained listing — attention Q/K/`B_h`/`gamma`, `bGDN` depthwise convs and `alpha`/`beta` controls, OV and MLP units, Block AttnRes routers, embeddings/`pos`/`val_bias`/readouts, and residual width `d` — while verifying exact fidelity against the original logits on every accepted edit:

```text
python/rust  --transpiler-->  shrdlu  --compiler-->  etaoin  --assembler-->  weights
python/rust  <--detranspiler--  shrdlu  <--decompiler-- etaoin  <--simplifier--  etaoin  <--disassembler--  weights
```

Simplifying before decompiling separates two error budgets:
- **Simplifier cost (`raw.etaoin → clean.etaoin`):** how much fidelity was traded for sparsity, deduplication, and minimal width.
- **Idealization cost (`clean.etaoin → prog.shrdlu`):** how faithfully the lifted symbolic program explains the simplified circuit.

---

## Pipeline overview

```mermaid
flowchart LR
    A["raw.etaoin"] --> B["Stage 0: Canonicalize<br/>(exact 0-KL gauge)"]
    B --> C["Stage 1: RelP<br/>(unit, wire & conv-tap scores)"]
    C --> D["Stage 2a–2b: Bottom-Up Drop<br/>(coarse & routers -> unit/wire/conv drop)"]
    D --> E["Stage 3a–3d: Snap & Merge<br/>(snap -> realign -> heads -> units)"]
    E --> F["Stage 4a–4b: Reframe & Compact<br/>(slots -> nullspace -> sparsify -> compact)"]
    F -->|"units/wires/slots/nnz shrank"| C
    F -->|"converged"| G["Stage 4c: Prune Width<br/>(nullspace -> d -> k)"]
```

Every candidate edit is accepted only if the resulting listing still meets **all** active fidelity bounds against the **original** unsimplified logits on the calibration batch `x`:
- **Classification (`out > 1`, `scalar=False`):**
  - `max_kl`: maximum mean $\mathrm{KL}(p_{\text{ref}} \parallel p_{\text{new}})$ in nats (default `0.05`).
  - `max_tail_kl`: maximum worst-1% mean KL ($\mathrm{CVaR}_{99}$) in nats; `"auto"` (default) scales as `20 * max_kl` (`None` disables).
- **Scalar regression (`out == 1` auto-detected, or `scalar=True`):**
  - `min_score`: minimum $1 - \mathrm{RMSE}/\mathrm{sd}$ fidelity (default `0.985`).

There is no post-hoc decimal rounding stage; surviving weights stay at exact float32 precision so orthogonality, router balances, and downstream decompilation slopes remain intact.

Internally, `_FastEval` maintains a single device-resident `PreparedListing` (with an IO-only `_io_ref` shell and `slim_prep`/`slim_cache` support), suffix-resuming `Run` cache (`cur_run`), 4 KB router fast-patching (`with_router`), optional `inject_resid` & band-local `layers=(lo, hi)` / `compact=False` peeling support, and exact FP32/FP64 chunked hidden-space KL (`tga_algzoo/metrics_kl.py`, supporting cross-width `cand_reads` and reusable `hidden_lse`/`cand_lse`) without materializing `[B, T, V]` logit tensors for `V >= 4096`.

---

## Stage by stage

### Stage 0: Exact gauge canonicalization (`canonicalize_gauge`, strict 0-KL)

Eliminates continuous weight symmetries without changing logits:
- **`btga`:** Hungarian `B_h` diagonalization (jointly permuting live Q/K channels while keeping dead Q rows at exact identity), unit-norm active `B_h` rows (folding norms and dominant signs into `gamma`), unit-norm OV `v` reads folded into `write` with positive dominant write sign, and dead-by-zero cleanup that preserves `RMSNorm_D` Q/K ballast on live heads.
- **`bgdn`:** positive-scale balancing (`‖q_read‖ = ‖k_read‖ = ‖v_read‖ = 1` folded into `q_conv`/`k_conv`/`v_conv`, preserving signs across SiLU), joint `(q_conv, k_conv)` dominant-tap sign alignment, bit-exact `B_h` sign normalization (jointly flipping `B_h` and OV writes), exact constant-`alpha` `(A_log, dt_bias)` fold into `A_log = 0`, and dead-channel cleanup preserving `L2Norm` Q/K ballast on live heads.
- **MLP & readout:** unit-norm `up` folded into `write` with positive dominant write sign; mean-centered classification readout rows (`out > 1`).

### Stage 1: Shared RelP attribution (`relp.py`)

Runs one (automatically microbatched on large models) forward + RelP backward pass with chunked readout covariance `C_U`:
- **LN rule (detached `rsqrt`):** pre-sublayer residual RMSNorms on feature paths (`v`, `mlp`, `q`/`k` pre-SiLU).
- **Identity rule (`z · σ(z).detach()`):** every SiLU (MLP gate, `btga` Q/K, `bgdn` post-conv Q/K/V).
- **Half rule (`β = 0.5`):** SwiGLU elementwise products `SiLU(gate) * up`.
- **True product rule + A1 `_exact_norm`:** `btga` and `bgdn` attention output gates `o * σ(g)` use the true product rule with `g = W_gate · RMSNorm_true(r)` (cancelling radial perturbations into `W_gate` and avoiding `0.5^L` cross-layer attenuation across depth).
- **True derivative on score/head norms & mixing weights:** `btga` Q/K RMSNorms (retaining pre-norm `qs`/`ks` grads to capture softmax-temperature ballast), exact zero-memory `bgdn` Q/K L2-norm denominator-ballast RelP ($a_c g_{a,c} = q_c g_{q,c} - q_c^2 (q \cdot g_q)$), `bgdn` per-head `output_norm` (scoring OV via `max(|act_ov · g|, |out_raw · g|)` to capture denominator-ballast channels), Block AttnRes router key RMSNorms (and exact centered `route_bank` outgoing edges in `unit_graph.py`), pre-sublayer RMSNorm feeding `bgdn` `a_read`/`b_read` (`_scores_norm`), bilinear `B_h`, softmax, `alpha`/`beta` controls, the delta-rule recurrence, and the final readout RMSNorm (exact radial-projection Jacobian capturing $W_U$-nullspace temperature units).
- Aggregates per-unit scores over K, Q, `B_h` wires, `alpha`/`beta`, exact unsigned per-tap `q_conv`/`k_conv`/`v_conv`, OV, and MLP using `rms + 0.5 * CVaR_99` tail aggregation (with zero-safe division and `inject_resid` support).

### Stage 2a–2b: Bottom-up coarse drop, routers, unit/wire/conv drop & mean-write absorption

Because transformers are feedforward, pruning proceeds **bottom-up (`L0 → L(L-1)`)**:

- **Stage 2a (`_stage_coarse_drop` & `_simplify_routers`):** Conservative Round-1 budget (`f_coarse = 0.02`, tight step KL cap) so Round 1 only removes truly dead structure, opening to `0.95` on Round 2+. Handles:
  - Constant/median `pos` folding into `embed`/`val_bias`, whole-`pos` drop, and per-position `pos` pruning (preserving load-bearing positions such as BOS `pos[0]`).
  - `val_bias → 0` pruning on NoPE continuous models.
  - RelP-ordered dead sublayers (and adjacent cancelling sublayer pairs), uniform `btga` heads (`Q = K = 0`, `B = I`), constant-QK `bgdn` head collapse (`±one_slot`), and dead heads (using RelP probe-1 + bisection at high head counts).
  - Block AttnRes router simplification (`_simplify_routers` via 4 KB `with_router` patching): uniform `(0, 0)` batch probe, hard-pick snapping (`max(w_mean) > 0.85`), static bias-only snapping (`q = 0`), and bias-free snapping (`b = 0`).
- **Stage 2b (`_stage_unit_drop`):** Walks layers `l = 0, ..., L-1`, pruning **`L{l} attn` (`K → Q → B_h wires → bGDN controls & conv taps → OV`)**, refreshing suffix activations if attention changed, then pruning **`L{l} mlp`**, followed by CV-ordered mild mean-write absorption (`_drop_units_with_mean_absorb`, absorbing near-constant OV/MLP writes and whole near-constant heads into `embed`/`val_bias`):
  - Sole remaining `B_h` wires of a Q row (or `btga` K col) inherit `max(B_sc, q_sc, k_sc)` so ballast anchors cannot sit below redundant wires; K, Q, `B_h`, OV, and MLP pools pair RelP-ordered bisection with a bounded `O(8)` skip-over (`max_miss = 2` when `N >= 16`).
  - `btga` K/Q/`B_h` drops test RMS-energy `gamma` compensation automatically; `bgdn` K/Q/`B_h` trials reuse cached query-independent WY chunk factors on GPU; `bgdn` OV bisection masks `out_raw` on-device with exact `RMSNorm_D` write-scale compensation.
  - `_prune_bgdn_controls_and_convs` runs GPU-cached unqueried-K ballast cleanup (preserving Q L2-norm ballast), RelP-ordered `a_read`/`b_read` bisection, and exact per-tap conv RelP pruning (guarding the rightmost min-lag tap of 1-channel Q/K heads against `l2norm` discontinuity cliffs).

### Stage 3a–3d: Snap, realign, and merge

All four sub-stages run bottom-up across layers `0..L-1`:

- **Stage 3a (`_stage_snap_units` & `_simplify_routers`):** Single owner of structural snapping — zeroes always-closed OV (`sigmoid(g) < 0.02`, with gate+write-only fallback on `bgdn` `output_norm` ballast), MLP (`g < -6`), and K/Q (`pre < -6`) units plus key-constant `btga` K channels; snaps constant-open OV/MLP gates, constant `btga`/`bgdn` Q queries, constant `v`/`up` reads, `gamma ≈ 1`, collinear SwiGLU (`gate ∥ up`), `bgdn` `B_h` global scale & near-1 diagonal entries, constant `bgdn` `alpha`/`beta` controls (`alpha ∈ {0, 0.5, 1}`, `beta ∈ {1, 2}`), and general single-tap lag-`k` depthwise convs; re-runs router snapping on newly cleaned blocks.
- **Stage 3b (`_stage_realign_subsets`):** Kurtosis-guarded SVD realignment of structurally constant-open (`one_slot`-snapped) `btga` OV subsets, same-lag single-tap `bgdn` OV subsets (with SiLU sign orientation and `RMSNorm_D` energy compensation), and constant-open MLP subsets when `_basis_is_unprivileged` confirms no excess-kurtosis basis privilege.
- **Stage 3c (`_stage_merge_heads`):** Generalized head merging on both `btga` (TV-distance twin-head overlap folding via vectorized GPU Gram prefiltering, behavioral equivalence `Y_C ≈ α Y_B`, constant-open SVD merge, free-slot migration) and `bgdn` (bidirectional Gram-solved Case-1 write folding plus compatible-`(alpha, beta)` Case-2 packing with `out_raw_e2` norm compensation).
- **Stage 3d (`_stage_merge_units`):** Activation-space functional rank-1 merging (using on-device sparse/chunked Gram prefiltering) for within-head and cross-head OV pairs, separate K and Q pairs (folding linear combinations into `B_h` on both `btga` and `bgdn`), and within-layer MLP pairs.

### Stage 4a–4c: Reframe, nullspace cleanup, sparsify, compact, and minimal width

- **Stage 4a (`_stage_reframe_slots` & `_prune_downstream_nullspace_writes`):** RelP-weighted canonical re-framing (`frame.py`: streaming rank-32 GPU compression, parallel Numba FP32 round-robin Jacobi on CPU/MPS or Triton Jacobi on CUDA, and non-equalized RelP-weighted `slot_imp`), dead-slot bisection + bounded `O(16)` skip-over via zero-copy `slot_mask` evaluation, and downstream-nullspace write pruning (zeroing write coordinates unread by any downstream consumer).
- **Stage 4b (`_stage_sparsify_compact`):** Streaming layer-by-layer relative weight sparsification across embeddings, reads (including softmax-nullspace near-constant columns), `B_h`, `bgdn` convs, and routers, followed by dead-write zombie cleanup, gauge re-canonicalization, and exact contiguous head/unit/slot compaction (permuting `B_h` rows/columns alongside Q/K).
- **Convergence:** Repeats Stages 1–4b up to `max_rounds` (always running at least Round 2 after Round 1's conservative `f_coarse = 0.02`) until `(units, b_nnz, slots, nnz)` stops improving.
- **Stage 4c (`_prune_width_d`):** Final downstream-nullspace write cleanup followed by minimal-width residual pruning (`d -> k`, `prune_width=True` default), permuting active slots to `0..k-1` with exact $\sqrt{d/k}$ read and router rescaling.

---

## Coupling with iterative peeling (`peel_loop`)

During bottom-up iterative decompilation ([decompiler.md](decompiler.md)), peeling circuits zeroes their OV and MLP write rows out of `ckpt.remainder`. `peel.prune_dead_remainder` immediately runs an exact 0-ULP cascade clearing upstream `gate`/`v`/`v_conv`/`up`, whole dead heads (`Q`/`K`/`B`/`gamma`/`alpha`/`beta`/convs), and dead routers; `peel_loop(..., run_simplify_remainder=True)` couples band-local `simplify(..., layers=(lo, hi), compact=False, prune_width=False, coarse_frac_r0=0.0, inject_resid=...)` on `ckpt.remainder` under a tight incremental KL budget to collapse depleted heads and redundant remainder units without shifting peeled unit indices.

---
## Python API & CLI

```bash
tga-algzoo simplify runs/<run>/checkpoint.pt --out clean.etaoin
```

```python
from tga_algzoo import simplify

res = simplify.simplify(
    lst, x,
    max_kl=0.05,         # mean KL(p_ref || p_new) in nats (ignored when out == 1 / scalar=True)
    max_tail_kl="auto",  # scales as 20 * max_kl (or float / None)
    min_score=0.985,     # 1 - RMSE/sd fidelity when out == 1 / scalar=True
    max_rounds=3,
    prune_width=True,    # shrink residual width d -> k
    device="auto",
)
clean_lst = res.listing
print(res.report["raw"], "->", res.report["simplified"])
```
