# Simplifier (`raw.etaoin → clean.etaoin`)

*Implementation: `tga_algzoo/simplify.py` (CLI `tga-algzoo simplify`), sharing RelP attribution (`tga_algzoo/relp.py`) and canonical framing (`tga_algzoo/frame.py`) across `btga`, `hybrid`, and `bgdn` (including heterogeneous `(H_l, D_l)` and `block-routing` models).*

The **simplifier** is a deterministic, zero-search `etaoin → etaoin` pipeline that strips structural slack from a raw trained listing while measuring exact fidelity (`agreement`, mean `KL`, and worst-1% `CVaR_99` tail `KL`) against the original logits on every edit:

```text
python/rust  --transpiler-->  shrdlu  --compiler-->  etaoin  --assembler-->  weights
python/rust  <--detranspiler--  shrdlu  <--decompiler-- etaoin  <--simplifier--  etaoin  <--disassembler--  weights
```

Simplifying before decompiling separates two error budgets:
- **Simplifier cost (`raw.etaoin → clean.etaoin`):** how much fidelity was traded for sparsity and deduplication.
- **Idealization cost (`clean.etaoin → prog.shrdlu`):** how faithfully the lifted symbolic program explains the simplified circuit.

---

## Pipeline overview

```mermaid
flowchart LR
    A["raw.etaoin"] --> B["Stage 0: Canonicalize<br/>(exact 0-loss gauge)"]
    B --> C["Stage 1: RelP<br/>(unit & wire scores)"]
    C --> D["Stage 2a–2b: Bottom-Up Drop<br/>(coarse -> per-sublayer bisection)"]
    D --> E["Stage 3a–3d: Snap & Merge<br/>(snap -> realign -> heads -> units)"]
    E --> F["Stage 4a–4b: Reframe & Compact<br/>(slots -> sparsify -> compact)"]
    F -->|"units/slots/nnz shrank"| C
    F -->|"converged"| G["Stage 5: Round<br/>(clean decimals)"]
```

Every candidate edit is accepted only if the resulting listing still meets **all** active fidelity bounds against the **original** unsimplified logits on the calibration batch `x`:
- `keep`: minimum argmax agreement (or `1 - RMSE/sd` when `scalar=True`; pass `keep=None` on LMs where KL alone should govern fidelity).
- `max_kl`: maximum mean $\mathrm{KL}(p_{\text{ref}} \parallel p_{\text{new}})$ in nats.
- `max_tail_kl`: maximum worst-1% mean KL ($\mathrm{CVaR}_{99}$) in nats, protecting rare conditional branches.

Internally, `_FastEval` keeps a single device-resident `PreparedListing` and prefix `Run` cache (with chunked KL evaluation for large vocabularies `V >= 4096`), so editing layer `l` resumes directly at `L{l} attn` or `L{l} mlp` and skips untouched prefix layers and host→device copies.

---

## Stage by stage

### Stage 0: Exact gauge canonicalization (`canonicalize_gauge`, 0-loss)

Eliminates continuous weight symmetries without changing logits:
- **`btga`:** unit-norm active `B_h` rows (folding row norms and dominant signs into `gamma`), unit-norm OV `v` reads folded into `write` with positive dominant write sign, and dead-by-zero cleanup.
- **`bgdn`:** positive-scale balancing (`‖q_read‖ = ‖k_read‖ = ‖v_read‖ = 1` folded into `q_conv`/`k_conv`/`v_conv`, preserving signs across SiLU) and dead-channel cleanup without perturbing `RMSNorm_D` on live heads.
- **MLP & readout:** unit-norm `up` folded into `write` with positive dominant write sign; mean-centered classification readout rows (`out > 1`).

### Stage 1: Shared RelP attribution (`relp.py`)

Runs one forward + RelP backward pass aligned to `neuron-lens` rules:
- LN rule on pre-sublayer RMSNorms, `bgdn` `output_norm`, and final readout norm.
- Exact identity rule on SiLU; `β = 0.5` half rule on elementwise products (OV output gates, SwiGLU `gate * up`, `bGDN` state updates).
- Exact derivatives on Q/K norms, bilinear `B_h`, softmax, `alpha`/`beta` controls, block-routed residual banks, and the delta-rule recurrence.
- Aggregates per-unit scores over K, Q, `B_h` wires, `alpha`/`beta`, OV, and MLP (combining mean sensitivity with `CVaR_99` tail aggregation so rare branches are not scored near zero).

### Stage 2a–2b: Bottom-up coarse drop & unit bisection

Because transformers are feedforward, pruning proceeds **bottom-up (`L0 → L(L-1)`)** so removing dead or redundant early units cleans the residual stream before downstream layers are tested:

- **Stage 2a (`_stage_coarse_drop`):** Conservative budget (`f_coarse = 0.02` in Round 1 with tight marginal KL and agreement guards, so coarse drops only remove truly dead components). Tries dropping unused or constant `pos` (folding discrete constant `pos` into `embed`), RelP-lowest dead sublayers (and cancelling adjacent sublayer pairs), uniform `btga` heads (`Q = K = 0`, `B = I`), and dead heads, breaking ties bottom-up.
- **Stage 2b (`_stage_unit_drop`):** Walks layers `l = 0, ..., L-1`, pruning **`L{l} attn` (`K → Q → B_h wires → OV`) first**, refreshing the suffix `Run` once if attention changed, then pruning **`L{l} mlp`**. Each bank uses RelP-ordered binary search (`probe_last=True` on Round 2+):
  - `btga` K/Q/`B_h` drops test RMS-energy `gamma` compensation automatically.
  - `bgdn` K/Q/`B_h` trials reuse precomputed query-independent WY chunk factors on GPU.
  - `bgdn` OV bisection masks `out_raw` on-device and tests exact `RMSNorm_D` write-scale compensation.

### Stage 3a–3d: Snap, realign, and merge

All four sub-stages run bottom-up across layers `0..L-1`:

- **Stage 3a (`_stage_snap_units`):** Single owner of structural snapping criteria — zeroes always-closed OV (`sigmoid(g) < 0.02`), MLP (`g < -6`), and K/Q (`pre < -6`) units plus key-constant `btga` K channels (exact softmax invariance); snaps constant-open OV/MLP gates and constant `btga` Q queries to 1-term `one_slot`; snaps constant `bgdn` `alpha` (folding mean into `dt_bias`), constant `beta`, and near-lag-0 depthwise conv taps.
- **Stage 3b (`_stage_realign_subsets`):** Kurtosis-guarded SVD realignment of structurally constant-open (`one_slot`-snapped) `btga` OV subsets and constant-open MLP subsets, firing only when `_basis_is_unprivileged` confirms activations show no excess-kurtosis basis privilege over random orthogonal rotations.
- **Stage 3c (`_stage_merge_heads`):** Generalized TV-distance twin-head merging on `btga` layers (`A ∪ B` with `A ∪ C`: overlap folding, behavioral equivalence `Y_C ≈ α Y_B`, constant-open SVD merge, and free-slot migration).
- **Stage 3d (`_stage_merge_units`):** Activation-space functional rank-1 merging (using on-device Gram prefiltering) for within-head `btga` OV pairs, separate K and Q pairs (folding linear combinations into `B_h`), `bgdn` Q pairs and shared-write OV pairs, and within-layer MLP pairs.

### Stage 4a–4b & Stage 5: Reframe, sparsify, compact, and round

- **Stage 4a (`_stage_reframe_slots`):** RelP-weighted canonical re-framing (`frame.py`) of the active subspace and dead-slot bisection via zero-copy `slot_mask` evaluation.
- **Stage 4b (`_stage_sparsify_compact`):** Binary-searched relative weight sparsification (across embeddings, reads, `B_h`, and `bgdn` convs), gauge re-canonicalization, and exact contiguous head/unit index compaction (permuting `B_h` rows/columns alongside Q/K).
- **Convergence:** Repeats Stages 1–4b up to `max_rounds` until `(units, b_nnz, slots, nnz)` stops improving.
- **Stage 5 (`_round_listing`):** Tries rounding nonzero decimals to `sigfigs` (falling back to `sigfigs + 1`, `sigfigs + 2` if needed).

---

## Coupling with iterative peeling (`peel_loop`)

During bottom-up iterative decompilation ([decompiler.md](decompiler.md)), peeling circuits zeroes their OV and MLP write rows out of `ckpt.remainder`. `peel.prune_dead_remainder` immediately runs an exact 0-ULP cascade clearing upstream `gate`/`v`/`v_conv`/`up` and whole dead heads (`Q`/`K`/`B`/`gamma`/`alpha`/`beta`/convs), and `peel_loop(..., run_simplify_remainder=True)` can optionally invoke `simplify()` on `ckpt.remainder` between outer sweeps under a tight KL budget to fold newly exposed slack before the next peeling sweep.

---

## Python API & CLI

```bash
tga-algzoo simplify runs/<run>/checkpoint.pt --out clean.etaoin
```

```python
from tga_algzoo import simplify

res = simplify.simplify(
    lst, x,
    keep=0.985,          # or None for LM KL-only fidelity
    max_kl=0.05,
    max_tail_kl=0.25,
    sigfigs=2,           # or None to skip decimal rounding
    max_rounds=3,
    device="auto",
)
clean_lst = res.listing
print(res.report["raw"], "->", res.report["simplified"])
```
