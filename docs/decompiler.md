# Decompiler (`clean.etaoin → shrdlu`)

*Implementation: `tga_algzoo/decompile.py` (`decompile`, `decompile_prompt`), `tga_algzoo/decompile_ledger.py`, `tga_algzoo/decompile_lifters.py`, `tga_algzoo/peel.py` (`DecompileCheckpoint`, `peel_step`, `peel_loop`, `peel_with_probes`, `prune_dead_remainder`, `peel_from_prompt`), `tga_algzoo/stream_mine.py`, `tga_algzoo/metrics_kl.py`, `tga_algzoo/lens.py`, `tga_algzoo/probes.py`, and `tga_algzoo/shrdlu_opt.py` across `btga`, `hybrid`, and `bgdn` (including heterogeneous `(H_l, D_l)` and `block-routing` models).*

The **decompiler** translates a simplified [etaoin](etaoin.md) listing into a symbolic [shrdlu](shrdlu.md) v4 circuit program:

```text
python/rust  --transpiler-->  shrdlu  --compiler-->  etaoin  --assembler-->  weights
python/rust  <--detranspiler--  shrdlu  <--decompiler-- etaoin  <--simplifier--  etaoin  <--disassembler--  weights
```

Its core design constraint is **derivation-first, zero search**: it does not enumerate a menu of candidate `shrdlu` expressions and pick whichever correlates best with activations. Instead, it follows the weights, conv taps, `B_h` wires, `alpha`/`beta` controls, and unit geometry directly — projecting read vectors onto upstream writers, grouping cooperating units into sub-head or cross-head circuits *before* naming them, deriving each circuit's symbolic form algebraically from its score surface, state transitions, or 1D/2D response geometry, and using subspace-targeted causal patching strictly as a **falsification gate**. Anything that cannot be derived cleanly or fails verification is emitted honestly as `(?)`.

---

## Non-negotiable invariants

1. **No candidate-menu sweeps.** Enumerating template expressions against activations fails to generalize to unseen circuits and explodes combinatorially with depth and width (especially toward ~300M-parameter models). Weights tell you which 1–2 upstream streams a unit reads; geometry tells you what function a unit bank computes.
2. **Circuit-centric, neither head-centric nor unit-assembly.** Cooperating unit banks are formed from weight/gate/subspace structure across heads and inside heads *before* lifting. Two independent OV jobs inside one head split into two circuits; a logical operation split across heads unifies into one.
3. **Strict DOF compression.** A lifted `shrdlu` expression is valid only if it has strictly fewer degrees of freedom than the `etaoin` unit bank it explains. A 1:1 re-encoding of MLP units as `max(0, w·x + b)` lines, raw `bGDN` matrix recurrences, or opaque truth tables is rejected and emitted as `(?)`.
4. **Label-free.** Task targets are never read during decompilation. Readout geometry comes solely from `W_U` (`reads`) and forward traces on unlabeled inputs.
5. **Pre-gate vs. post-gate separation.** Both `bTGA` and `bGDN` use per-channel sigmoid output gates that routinely mix a query-side gate `g(r̂_i)` with a clean transported or recurrent quantity `o` (e.g., in `dyck`, pre-gate `o` matches prefix balance cleanly while post-gate `g · o` mixes query conditions; in `modadd`, pre-gate `o` carries `in[0]` while post-gate `g · o` computes Fourier quadrature). OV units must factor `w_g` and pre-gate `o` separately before combining (and on `bGDN`, account for per-head `output_norm` `RMSNorm_D` normalizing sparse head outputs).

---

## The 5-stage pipeline

```mermaid
flowchart LR
    A["clean.etaoin"] --> B["1. Stream Ledger<br/>(per-writer Δ_s)"]
    B --> C["2. Read Attribution<br/>(w · shift_k Δ_s / ρ)"]
    C --> D["3. Type, Pole-Split & Group<br/>(bTGA / bGDN / OV / MLP)"]
    D --> E["4. Causal Gate<br/>(subspace patch vs. control + DOF)"]
    E -->|"pass"| F["5. Prune & Fold<br/>(prog.shrdlu + sidecar)"]
    E -->|"fail"| G["Honest hole (?)"]
    G --> F
```

### Stage 1: Typed Stream Ledger

Walking layers `0 → L-1`, the decompiler maintains a ledger of known streams `s`, each recording:

- Its `shrdlu` name and structural type (`real`, `bool`, `enum`/`pos`, `vec`, `phase`, `store`, `logits`).
- Its **exact residual contribution** `Δ_s(x) ∈ R^{B × T × d}` produced by its writer bank (plus discrete prototypes `E_s` for `enum`/`pos`/`vec`, 1D direction + affine calibration for `real`/`bool`, 2D planes for `phase`, or key/value stream specs for `store`).

At Layer 0:
- When `pos_embed` is present (`btga` without `nope`), the ledger starts with `{tok (or x), pos, one}` read directly from `embed` and `pos`.
- Under `nope` (`hybrid`, `bgdn`, or NoPE `btga`), the ledger starts with `{tok (or x), one}` only — `pos` is **not** assumed; it enters the ledger only if a `bGDN` layer synthesizes a position clock (`step-index`) that passes Stage 4.

After each sublayer, every verified circuit appends its `Δ_new(x)` to the ledger. Tracking per-writer contributions `Δ_s(x)` rather than assuming orthogonal static residual slots handles slot reuse cleanly (e.g., when L0 writes a running count or state back into a slot shared with `in`).

*Scaling to ~300M models:* Nothing in Stages 2–5 assumes a small discrete vocabulary. At LM scale, Layer 0's ledger swaps in `neuron-lens` / sparse feature streams without changing the rest of the pipeline.

---

### Stage 2: Weight-Driven Read Attribution

Before interpreting any unit weight vector `w ∈ R^d` (`w_q`, `w_k`, `w_g`, `w_v`, `w_u`, plus `bGDN` `w_a` and `w_b`), compute its effective read variance `Var(w · (Δ_s(x) / ρ(x)))` across every stream `s` currently in the ledger (where `ρ(x)` is the pre-sublayer RMSNorm scale).

- For `bTGA`, MLP, and `bGDN` gate/`alpha`/`beta` reads, this immediately narrows `w` from all `d` residual dimensions down to the **1–2 upstream streams** it actually reads (plus `one`), in $O(N_{\text{units}} \cdot K_{\text{streams}})$ linear algebra with zero search.
- For `bGDN` conv-filtered reads (`q`, `k`, `v`), first inspect the 1D conv tap weights `c[0..K-1]` (indexed `[t-(K-1) .. t]`):
  - **Single dominant tap `k`** (`>80%` tap energy): attribute `w` to `(shift k s)` (`k = 0` is bare `s`).
  - **Two opposite-signed taps `(k1, k2)`**: attribute to local finite difference `(- (shift k1 s) (shift k2 s))` (`2nd_argmax` L0).
  - **Multi-tap same-sign smoothing**: record smoothed `(s, taps)` for Stage 3b.

---

### Stage 3: Unit Typing, Pole-Splitting, and Circuit Grouping

Cooperating units are grouped into candidate circuits *before* lifting, and each circuit's symbolic form is derived algebraically from its weights, convs, `B_h` wires, controls, and response geometry.

#### 3a. `bTGA` Bilinear Attention Kernels (Algebraic Factoring of `S_h`)

Inside a `bTGA` head `h`, K neurons and Q neurons are separate units coupled by the bilinear routing matrix `B_h`. Partition all active pairs `(i, j)` with `|B_{h,ij}| > 0` by their `(query_stream, key_stream)` pair from Stage 2 and sum each group into its **head-summed bilinear score surface**:

$$F(u, v) = \sum_{(i, j) \in \text{group}} \gamma_i \, B_{h,ij} \, q_i(u) \, k_j(v)$$

Summing over `(i, j)` handles rectangular/asymmetric `B_h` banks (`14 Q × 2 K` in `sort`, `10 Q × 5 K` in `reverse`) and low-rank bilinear matching (`D < V`) automatically without inspecting single wires in isolation. Factor `F(u, v)` directly by its structure:

| Structure of `F(u, v)` | Derived `shrdlu` score factor |
|---|---|
| 0 active wires, or `Var_v(F) ≈ 0` | `uniform` |
| Constant in `u` (`Var_u(F) ≈ 0`) | `(key f(v))` — 1D function of key stream `v` |
| Discrete × discrete: single peak per row `argmax_v F(u, v) = π(u)` with clean margin | `(= u (key v))` if `π = id`; `(= (expr u) (key v))` for simple affine/mod `π` (`n - 1 - pos`, `pos - 1`, `(pos + c) mod n`); `(= (key pos) c_0)` for constant `π` |
| Discrete × discrete: unique minimum per row on `π(u)` | `(<> u (key v))` (or `-select` when paired with negated OV write) |
| Discrete × discrete: triangular step (`v < u`, `v <= u`) or band (`u - w <= v <= u`) | `(< (key v) u)`, `(<= (key v) u)`, `(<= (- u w) (key v) u)` |
| Discrete × discrete: `log A(i, j)` linear in `i - j` | `(ema~ lam)` |
| Discrete × discrete: rank-1/2 asymmetric outer product `a(u) · b(v)` | `(steer a(u) b(v))` (or `(+ (steer a1 b1) (steer a2 b2))` via split-Q/K peeling) |
| Continuous × continuous: rotate to `(u - v, u + v)` — ridge peaked at `u - v ≈ 0` | `(=~ u (key v))` (width from peak FWHM); inverted ridge → `(<>~ u (key v))` |
| Continuous × continuous: monotone ramp/step in `v - u` | `(<~ u (key v))` / `(>~ u (key v))` |
| Unstructured | `(?)` |

For **multi-factor heads** (`S_h = F_1 + F_2 + ...`), compare dynamic ranges `Δ(F_1)` vs. `Δ(F_2)`:
- Dominant binary `F_1` (`Δ(F_1) ≫ Δ(F_2)`) → `(where F_1 F_2)` when empty-`F_1` routes to a sink (BOS / self) or closes the OV gate, or `(lex F_1 F_2)` for pure priority tie-breaking.
- Comparable soft scales → `(+ F_1 (* F_2 c))`.

**Hard vs. soft & polarity:** Read directly from `A_h`'s concentration (mass on argmax/tie-set vs. smooth entropy) and whether `A_h` places mass `≈ 0` on `argmax(score)` while its OV write carries negative alignment with the transported subspace (`-select` / `-select~`).

#### 3b. `bGDN` Shifts, Controls, and Recurrent State Lifting

Inside a `bGDN` head `h`, the state update is $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ with routed readout $o_t = \mathrm{RMSNorm}_D(S_t (B_h^\top q_t))$. Derive the head's mechanism directly from its `alpha`/`beta` control regime (with upstream trigger streams from Stage 2), conv lags, and `(q, B_h, k)` geometry:

1. **Stateless causal shift (`α ≈ 0` everywhere, or single-step memory):** When `max(α) ≪ 1` and `k`, `q` carry no cross-step key structure, the recurrence collapses to `o_t ∝ v_t` — lift directly from `v_conv` as `(shift k val)` or `(- (shift k1 val) (shift k2 val))` (`kv_overflow` L0).
2. **Accumulation, latches, and NoPE position clocks (`β ≤ 1` or reset-paired `α ∈ {0, 1}` with rank-1 / constant `k`, `q`):**
   - Constant `α ≈ 1` with constant `v` → `(step-index)` (when feeding positional queries/readouts under NoPE) or `(prefix-sum val)` (`dyck`, `prefix_count`).
   - Binary reset `α ≈ 0` on predicate `reset?` and `α ≈ 1` otherwise → `(reset-count reset?)` (when `val` increments on `not reset?`, as in `since_zero`) or `(latch reset? val)` (when `β` writes only on `reset?`, as in `flip_flop`).
   - Continuous/constant `α ∈ (0, 1)` → `(accum~ decay val)` or salience-gated `(latch~ gate val)` (`running_max`).
3. **Associative key-value store (`α` near `1` or gentle decay, `β ≈ 1`, multi-channel distinct keys `k(u)` wired via `B_h` to `q(u')`):**
   - Project `k` and `B_h^T q` onto Stage 2's conv-attributed streams `(k_stream, q_stream)` and verify diagonal/bijective matching `q_routed(u) · k(u') ≈ δ_{u, u'}`.
   - Lift as `(kv-get (kv-store k_stream v_stream [decay]) q_stream [default])`, preserving any conv lag on `k_stream`, `v_stream`, and `q_stream` (e.g., `(shift 2 in)` / `(shift 1 in)` in `kv_overwrite`, `(shift 1 in)` / `in` in 1-layer `induction`, or `(shift 1 ...)` on both `k` and `v` for strictly-past-only lookup).
   - If `β ≈ 0` on a subset of tokens/positions (e.g. non-key steps), emit the write guard `(if write? k_stream 'none)`.
4. **Negative-eigenvalue reflections & finite-group actions (`β` crossing `1`, approaching `2` so `α(1 - β) < 0`):**
   - **1D sign-flipping state:** `α ≈ 1`, `β ≈ 2` on trigger predicate `flip?`, 1 active OV channel normalized by head `RMSNorm_D` to `±√D` → `(toggle flip?)` (`prefix_parity`).
   - **Finite-group transition algebra:** For discrete tokens `g ∈ 0..G-1`, test whether the mean transition matrices $T_g = \alpha_g (I - \beta_g k_g k_g^\top)$ act faithfully as a small named finite group (`S_3`, `D_4`, `Z_p`, etc.) on the readout subspace → `(scan-group op elem)` (`s3_compose`).
   - **Unstructured or superposed `β > 1` dynamics** (e.g. shallow erase-on-pop stack hacks that do not compress to a clean rule) → emit `(?)`.
5. **OV gate & `RMSNorm_D` factoring:** Factor each `bGDN` OV unit's sigmoid gate `w_g` separately from `o_h` (e.g., wrapping guarded writes in `(if pred ...)`), and treat constant-`v` / zero-`o` units alongside MLP units in Stage 3d.

#### 3c. `bTGA` OV Typing & Sub-Head / Cross-Head Grouping

Type each active `bTGA` OV unit by factoring `w_g` and pre-gate `o_c = A_h @ (w_v · r̂)` separately:

1. **Constant-`v` local sigmoids** (`Var(o_c) ≈ 0`): eject from attention and merge into the Stage 3d local-circuit pool.
2. **Destructive writers** (`w_o` strongly negatively aligned with an existing upstream stream `s` while `w_v` reads `s`): lift as `(- s (fetch K s))` (`high-pass~`, `exclude-self`).
3. **Group remaining OV units across all heads in layer `l`** sharing a functionally equivalent kernel `K`:
   - **Co-gated multi-D bundle** (open or shared gate, writing into a shared subspace `U_B`): lifts to `(fetch K val)` — including `vec` fetches such as `(mean (one-hot in))` and rank-compressed simplex codes (`reverse`, `hop4`), verified via `E_s → O_bank` and downstream readability rather than requiring full-rank `O_bank → one_hot`. A shared `pos`-only gate wraps the circuit in `(at pos-pred ...)`; a predicate gate wraps it in `(if pred ...)`.
   - **Disjoint binary-gated bank** (`Σ_c g_c ≈ 1` partitioning discrete stream `by`, writing to one shared output subspace): lifts to `(gated-pool K by fn)` (`hist`, `count_prev`).
   - **Continuously gated bilinear bank:**
     - Staggered `x`-gated OV over `(=~ x (key x))` writing a 1D rank-correlated scalar → `(rank~ x)`.
     - Periodic `(cos, sin)` quadrature pairs writing into a shared subspace → `(% (+ a b) p)` (`modadd`).
     - Single named query stream `q` multiplying a single named fetched stream `v` → `(* q (fetch K v))`.

Two differently gated OV bundles inside one head writing to orthogonal subspaces automatically split into two circuits; split or twin heads implementing one bundle unify into one.

#### 3d. MLP Pole-Splitting & Response-Geometry Derivation

1. **`W_U`-null-space temperature units (final layer):** Measure `‖P_{W_U} w_o‖ / ‖w_o‖` from the SVD of `W_U`. Null-space writers whose causal effect runs through final RMSNorm `ρ` lift to `(scale-temp logits T)`.
2. **Pole-split bipolar SwiGLU MLPs:** Split every MLP unit whose `up` changes sign while `gate > 0` into `+up` and `-up` poles before grouping.
3. **Group MLP poles + constant-`v` OV units** by shared `(read_streams, write_subspace)` (or shared downstream reader / `W_U` projection), then derive each bank's symbolic function directly from its response geometry:
   - **Identity readout cleanup:** Reads only one already-known discrete stream `s` and its `W_U` projection preserves `s`'s class map (`hop4` L1 MLPs, `reverse` L1 MLPs) → mark as readout decoding of `s`, not a new computation.
   - **1D scalar `f(s)`** (curve sorted along `s`):
     - Single monotone step → `(< s θ)` / `(> s θ)` (read `θ` at crossing).
     - Single bump/notch → `(< lo s hi)` (read `lo, hi` at half-max crossings).
     - Symmetric U-shape vs. V-shape around `c` (second derivative vs. constant `|f'|`) → `(sq (- s c))` vs. `(abs (- s c))`.
     - 1D → `C`-class readout with contiguous intervals → `(bin s (c_1 ... c_k))` (read `c_m` directly from adjacent class-logit crossover points).
   - **2-stream `f(s1, s2)`:**
     - Linear → fold into affine `+`, `-`, `(* s c)`.
     - Half-space threshold `a·s1 + b·s2 > c` → `<` / `and` / `or`.
     - Pure cross-term (`∂²f / ∂s1 ∂s2 ≈ const`, vanishes on axes) → `(* s1 s2)` (or `xor` on booleans).
     - Piecewise-linear crease along `s1 == s2` → `(min s1 s2)` / `(max s1 s2)`.
     - Periodic harmonics `cos/sin(ω(s1 + s2))` → `(% (+ s1 s2) p)` (read `p` from `ω`).
   - **`vec` stream `v` → `C`-class readout:**
     - Output argmax/argmin matches `argmax_k v_k` / `argmin_k v_k` → `(argmax-vec v)` / `(argmin-vec v)`.
     - Class crossings along `pos` align with `cumsum(v)_k = pos / n` → `cond` over `(cumsum-vec v)` (1-layer `sort`).
   - **Sparse readout-only rules (LM regime):** High sparsity/kurtosis in `W_U @ w_o` (targeting 1–2 named symbols/classes) → `(combine (boost/suppress/copy ...))`.
   - **Anything else** → `(?)`.

---

### Stage 4: Subspace-Targeted Causal Verification & DOF Gate

Before a derived circuit bank `B` (output subspace `U_B`, idealized symbolic value `Y_sym`) is promoted to the Stream Ledger, it must pass three gates; failure emits an honest `(? (in ...) (out ...))`:

1. **Strict DOF compression:** `DOF(shrdlu_expr) < DOF(etaoin_bank_B)`.
2. **Subspace-targeted causal patch:** In `asm.interpret` (which supports `patch`, `patch_B`, `patch_route`, and `bGDN` conv-aware patching across `btga`, `hybrid`, and `bgdn`), replace *only* bank `B`'s contribution inside `U_B` with the linear projection of `Y_sym` into `U_B`, leaving all other units and orthogonal subspaces untouched, and measure agreement and KL on the model's final logits.
3. **Freedom-matched control:** Beat a control with the same degrees of freedom patched into the same subspace `U_B` (e.g. wrong-stream threshold, permuted discrete kernel, wrong conv lag, or mean-ablated patch).

---

### Stage 5: Dead-Stream Pruning & Macro Folding

Walk backwards from `readout` to drop lifted streams unused by the final output, collapse identity cleanup MLPs (`hop4`, `reverse`), fold core forms into standard macros (`diff`, `prefix-sum`, `step-index`, `reset-count`, `latch`, `latch~`, `mean`, `frac`, `hist-of`, `quantize`, `causal-count`, `gather`, `exists?`, `prefix-or`, `prefix-or~`, `first-where`, `last-where`, `argmax-of`, `max-of`, `max~`, `high-pass~`, `cov~`, `exclude-self`, `sq`, `even?`, `odd?`), and emit:

- The standalone `.shrdlu` program (containing no layer, head, unit, or slot references).
- An optional provenance sidecar mapping each `shrdlu` binding back to its `etaoin` unit IDs, subspace basis `U_B`, DOF ratio, and causal verification scores.

---

## Unified S/R/Ledger, Streaming N-Gram Mining, Native v4 Lifters & Prompt Zooids

To scale from tiny algorithmic models to full language models without maintaining separate decompilers, the decompiler splits cleanly across `decompile_ledger.py` (Ledger + Block AttnRes routers), `decompile_lifters.py` (Dual S/R-Lens specialized v4 lifters + shared `LiftContext`), `stream_mine.py` (streaming corpus activation & n-gram miner), and `decompile.py` (unified driver), built on one Stage 1 **signed RelP unit circuit graph** (`unit_graph.trace_listing(..., signed=True)` with exact RMSNorm radial-projection Jacobians, exact `bGDN` Q/K L2-norm ballast RelP, and centered Block AttnRes `route_bank` edges) and **dual RelP-linearized S/R lenses** (`lens.fit_rs_lenses`: `polar(S)` for input space `(in V)` and `read_metric(R, Σ, W̄_Uᵀ W̄_U)` for output space `(out C)`, using Haar-orthonormal Hutchinson probes at large `d`):

1. **RelP-guided Ledger → S/R handoff & per-unit cross-layer composition:** Stage 2A's Typed Stream Ledger fuses Stage 1's real incoming RelP shares with residual variance attribution and Block AttnRes bank-weighted routing, handing verified Ledger streams — plus any already-committed upstream `PeeledCircuit` streams (`seed_streams`) and residual injections (`inject_resid`) from bottom-up peeling — into Stage 2B's v4 lifters. Per-unit vectorized upstream matching (`_per_unit_upstream_candidates`) combines weight-space cosine `|W_read @ S_dirs^T|` and activation correlation `|A_tr^T @ S_tr|` weighted by `sqrt(bank_route_w)` across up to `1,024` upstream streams, enabling deep `L2..L(L-1)` circuits to compose `(and up_a up_b)`, `(and up_a (in? in ...))`, and `(if up_a up_b 0.0)` over committed lower-layer circuits.
2. **Zero-extra-forward-pass streaming corpus & n-gram miner (`tga_algzoo/stream_mine.py`):** Streams large token corpora (`65k–131k+` tokens, `return_hidden=True`, zero `[B, T, V]` logit allocations, chunked `inject_fn` with Pass-1 calibration memoization) to harvest per-unit moments, sparse firing rates, active document indices for rare-tail stratification, lag-`0..3` unigram triggers (`lag_triggers`), and exact corpus-precision n-grams (`ngram_triggers`: adjacent bigrams `(1, 0)`, skip-bigrams `(2, 0)`/`(3, 0)`, shifted bigrams `(2, 1)`, and trigrams `(2, 1, 0)`) using overflow-proof per-unit presorted aggregation (`merge_stream_stats` updates only upper layers after band-local simplify).
3. **Native `shrdlu` v4 lifters (`decompile_lifters.py`):**
   - **Split SwiGLU & MLP lifters:** Token predicates (`=`, `in?`), amplitude-tiered `case`, bipolar `(cond ...)`, multi-lag & mined n-gram conjunctions (`ngram?`, `and`, `or`), ordered/circular value manifolds (`_detect_value_manifold`), tokenizer structural classes, and `R->R` draft refinements (`(vote (in? top ...) ...)` + conditional `(and (in? top ...) pred_in)`).
   - **Native `bGDN` & `bTGA` lifters:** Per-channel multi-tap convs (`prev`, `ngram?`), `β ∈ (1, 2)` reflections (`prefix-parity`), resetting counters (`since`), latches (`latch`/`latch~`), associative dicts (`dict-lookup`, `scan-dict`, `scan-dict~` with dynamic `α_t`), ungated & `W_g`-gated `ema` (`(if (in? in T_g) (ema dec ...) 0.0)`), `bTGA` `lookup-last`, `exists?`/`frac`, non-stopword induction, `W_g`-gated OV channels, `R->R` draft copy-suppression (`(= top (at j in))`), and dynamic Block AttnRes routers (`if` / `if~`).
   - **Polysemantic & superposed banks:** Vectorized BLAS orthogonal matching pursuit cracks multi-concept units into disjoint `<= 8`-branch `(cond ...)` circuits (`poly-branch`), while complete-linkage activation clustering (`subspace-bank`) captures multi-unit cooperative subspaces.
4. **Prompt-level siphonophore zooids (`decompile_prompt`):** Runs exact single-prompt (`B == 1`) signed RelP tracing for a target token/margin plus backward `target_site` traces on intermediate residual-stream R-lens flips (*zooids*), merges active units into joint `(R, S, downstream-read)` representations, verifies circuit-vs-random unit ablation margin drop on the prompt, and emits a standalone v4 `.shrdlu` prompt circuit.

---

## Bottom-Up Iterative Peeling (`peel.py`), Multi-Domain Probes (`probes.py`) & `shrdlu_opt.py`

For models too large to decompile in one pass, `tga_algzoo/peel.py` turns decompilation into a persistent, multi-session Ghidra-style workflow partitioning the model into `M_k(x) = P_sym^(k)(x) + M_rem^(k)(x)`:

- **Persistent hybrid checkpoints (`DecompileCheckpoint.save` / `.load`):** Stores the growing pure symbolic v4 `program.shrdlu` (with `(tokenizer "ID")` and lossless string literals, optionally split under `modules/`), the shrinking remainder `etaoin` listing (`remainder.etaoin` when compact + lossless `remainder.npz`), human-readable `bridges.etaoin` + float32 `bridges.npz` sidecar projections feeding downstream unpeeled layers via `interp.interpret(..., inject_resid=...)` (including frozen-`W_E`/`W_U` low-DOF `tok_scalar` / `tok_proj` bridges and tangent-projected post-draft `r-refine` / `copy-suppress` bridges), and `checkpoint.json`. Each v4 score term (`vote`/`copy`) is bound directly to its committed `PeeledCircuit`.
- **Pure KL + tail-KL verification (`tga_algzoo/metrics_kl.py`) & anti-leak gates (`peel_step`, `bounded_circuit_search`):**
  - All logit-to-logit fidelity gates use exact FP32/FP64 mean KL and worst-1% tail KL ($\mathrm{CVaR}_{99}$) directly from post-final-norm hidden states (`return_hidden=True`, `cand_reads` cross-width support, reusable `hidden_lse`/`cand_lse`), never allocating `[B, T, V]` logit tensors for `out >= 4096`.
  - Dense `embed(d)` / wide bridges are banned (`max_bridge_features <= 16`). Every Tier-1 commit must pass held-out subspace `R²` (`min_tier1_r2 = 0.15`), beat per-unit held-out mean-ablation against a freshly updated hybrid reference (`tier1_beat_mean_ablate = True`), and stay within the progressive cumulative `(max_cum_kl, max_cum_tail_kl, max_step_kl_inc)` budget against the *original* unpeeled model.
  - Disjoint circuits commit in unit-disjoint batches with per-item diagnostic filtering (bisecting only on cross-item interaction or budget limits), followed by end-of-band per-site joint bridge recalibration (`_recalibrate_site_bridges`) weighted by downstream R-lens/read/router importance (`_build_site_metric_factors`).
- **Bottom-up decompile–simplify–rare-tail loop (`peel_loop` + `prune_dead_remainder`):** Sweeps layer bands bottom-up (`L0..1 → L2..3 → ...`), threading committed `seed_streams` and chunked `eval_inject_chunk` injections into each downstream band. After each band, `prune_dead_remainder` runs an exact 0-ULP cascade clearing dead OV/MLP reads, dead heads (`Q`/`K`/`B`/`gamma`/`alpha`/`beta`/convs), and dead routers; `peel_rare_tail=True` mines stratified rare-unit train/val batches from `x_stream` guarded by held-out general prose; optional `run_simplify_remainder=True` runs band-local `simplify(..., layers=(lo, hi), compact=False, coarse_frac_r0=0.0)` and incrementally re-mines only upper layers via `merge_stream_stats`.
- **Multi-domain algorithmic probes (`tga_algzoo/probes.py`, `peel_with_probes`, `peel_from_prompt`):** Generic prose hides low-frequency algorithmic circuits under high-frequency lexical RelP. `probes.build_probe_batches` supplies self-contained `code`, `math`, `structured` (JSON/HTML/Markdown/SQL), `induction`, `multilingual`, and `syntax` batches; `peel_with_probes` discovers circuits on each probe domain while gating every commit against **both** the probe's held-out split **and** a held-out general-prose guard slice (`x_eval_guard`).
- **Exact v4 `shrdlu` optimizer (`tga_algzoo/shrdlu_opt.py`):** Applies strictly semantics-preserving algebraic rewrites, constant folding, exact CSE, single-use trivial rule inlining, dead-binding pruning, linting (`lint_shrdlu`), and section-grouped pretty-printing (`prettify_shrdlu`).
