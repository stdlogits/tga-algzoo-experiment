# Decompiler (`clean.etaoin → shrdlu`)

*Implementation: `tga_algzoo/decompile/` (`__init__.py`, `dual_lens.py`, `prompt.py`, `ledger/`, `lifters/`, `peel/`), `tga_algzoo/analysis/` (`stream_mine.py`, `lens.py`, `probes.py`, `relp.py`, `unit_graph.py`), `rslens.kl`, and `tga_algzoo/shrdlu/opt.py` across `btga`, `hybrid`, and `bgdn` (including heterogeneous `(H_l, D_l)` and `block-routing` models).*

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

Inside a `bTGA` head `h`, K neurons and Q neurons are separate units coupled by the bilinear routing matrix `B_h`. Partition all active pairs `(i, j)` with `|B_{h,ij}| > 0` by their `(query_stream, key_stream)` pair from Stage 2 and sum each group into its **head-summed bilinear score surface**, then row-center over valid keys (`S_c = S_grp - mean_valid_k(S_grp)`) to eliminate the softmax-invariant per-query shift `c(q_i)` before geometric factoring:

$$F(u, v) = \sum_{(i, j) \in \text{group}} \gamma_i \, B_{h,ij} \, q_i(u) \, k_j(v)$$

Summing over `(i, j)` handles rectangular/asymmetric `B_h` banks (`14 Q × 2 K` in `sort`, `10 Q × 5 K` in `reverse`) and low-rank bilinear matching (`D < V`) automatically without inspecting single wires in isolation. Factor `F(u, v)` directly by its structure:

| Structure of `F(u, v)` | Derived `shrdlu` score factor |
|---|---|
| 0 active wires, or `Var_v(F) ≈ 0` | `uniform` |
| Whole-head or per-group batch-invariant attention (`pos_R2 >= 0.90..0.92`) | Positional discrete factor on `pos`/`step` (`<>`, `=`, relative lag, band) |
| Constant in `u` (`Var_u(F) ≈ 0`, or `Tq == 1` with negligible `q` dependence) | `(at j f(v))` — 1D function or monotone `argmax`/`argmin`-preserving score of key stream `v` |
| Discrete × discrete (including secondary K/Q tie-breaker streams): single peak per row `argmax_v F(u, v) = π(u)` | `(= u (at j v))` if `π = id`; affine/mod `π` (`n - 1 - pos`, `pos - c`, `(pos + c) mod n`); constant `(= (at j pos) c_0)` |
| Discrete × discrete: unique minimum per row on `π(u)` | `(<> u (at j v))` (or `-select` when paired with negated OV write) |
| Discrete × discrete: triangular step or band | `(< (at j v) u)`, `(<= (at j v) u)`, `(between? (- u w) (at j v) u)` |
| Discrete × discrete: sparse non-bijective relation | `(paired? (vec k...) (vec v...) u (at j v))` |
| Discrete × discrete: `log A(i, j)` linear in `i - j` | `(* (- lam) (- u (at j v)))` |
| Continuous × continuous (on row-centered `S_c`): width-free Gaussian/Laplace ridge in `v - u` | `(=~ u (at j v))` (or `(- 1.0 (=~ ...))`) |
| Continuous × continuous: width-free monotone ramp/step in `v - u`, or bilinear product | `(<~ u (at j v))` / `(< u (at j v))` / `(* u (at j v))` |
| Mixed `int` (`pos`) × `real` (`x`): rank-to-position match, causal window extremum, or bilinear | `(= pos (at j (rank x)))`, `(if (between? (- pos w-1) (at j pos) pos) (at j x) -inf)`, `(* (real pos) (at j x))` |
| Unstructured | `(?)` |

For **multi-factor heads** (`S_h = F_1 + F_2 + ...`), compare row-centered dynamic ranges `Δ(F_1)` vs. `Δ(F_2)` (ignoring minor unfactored tie-breaker channels whenever the factored groups reproduce `A_h` within `TV <= 0.14`):
- Dominant binary `F_1` (`Δ(F_1) ≫ Δ(F_2)`) → `(if F_1 F_2 -inf)` (or `(and F_1 F_2)` when both are boolean).
- Comparable soft scales → `(+ F_1 F_2)` or `(+ (* 100.0 F_1) F_2)`.

**Hard vs. soft & polarity:** Read directly from `A_h`'s concentration (evaluated strictly on matching queries when `F` is a boolean filter so absent-key `'none` queries do not turn hard `lookup` into soft `attend~`) and whether `A_h` places mass `≈ 0` on `argmax(score)` while its OV write carries negative alignment with the transported subspace.

#### 3b. `bGDN` Delta-Rule Physics, Sub-Head Splitting, and Recurrent State Lifting

Inside a `bGDN` head `h`, the state update is $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ with routed readout $o_t = \mathrm{RMSNorm}_D(S_t (B_h^\top q_t))$. Stage 3b first computes the **true DeltaNet effective recurrence** — steady-state key self-similarity $k_{\text{const}} = \mathrm{median}_t(k_t \cdot k_{t-1})$ and effective decay $\rho_{\text{eff}} = \mathrm{median}_t(\alpha_t(1 - \beta_t(k_t \cdot k_{t-1})^2))$ — and splits active OV channels before lifting:

0. **Per-channel NoPE positional splitting (`pos_cols` vs. `dyn_cols`):** On NoPE models (`not pos_embed`), OV channels with batch-invariance `pos_R2 >= 0.82` are split off from input-dependent channels (`dyn_cols`) so multi-job heads never get collapsed as one primitive. `pos_cols` lifts directly to:
   - `(step-index)` when nearest-centroid position accuracy `>= 0.85` (marked `is_pos_clock=True`),
   - `(= (% step 2) 0)` (with optional 4-tap conv startup phase at `t = 0, 1`) when `rho_eff < -0.50` (`a ≈ 1, b ≈ 2`),
   - 4-tap conv zero-padding prefix clocks `(min step k)` (`k ∈ {1, 2, 3}`, bounded `k+1` states),
   - or 1D positional predicates / decays `(scan~ rho 1.0)`.
1. **Generalized stateless causal conv (`α ≈ 0` OR constant-key `β ≈ 1` so `|ρ_eff| < 0.12`):** When `I - β k k^T` erases the previous state on every step, the recurrence collapses to a stateless causal conv — lifted per channel group from `v_conv` as `(prev s k)`, `(- (prev s k1) (prev s k2))`, rectified 1D curves, or 2-tap linear combos.
2. **Negative-eigenvalue reflections & finite-group actions (`β > 1.25`):** Attributes the generator stream from `b_read` *or* directly from `k` (when `β ≈ 2` is constant and `k(in)` carries the Householder reflection normal $I - 2 k_g k_g^\top$). Lifts `(prefix-parity pred)` and finite-group `(scan-group op elem)` (`s3-mul`, `d4-mul`, `(mod+ G)`).
3. **Associative key-value dict (`scan-dict` / `scan-dict~` / `dict-lookup`):** Projects `k` and `B_h^T q` onto conv-attributed `(k_stream, q_stream)` (including non-diagonal `B_h` key remapping, dynamic partial decay `α_t`, and `'overwrite`/`'add`/`'flip` modes).
4. **Latches, reset-counts, salience-gated extrema & effective-decay scans:**
   - Binary reset `α` or modulated `β` → `(latch ...)`, `(since ...)`, or `output_norm`-snapped `(prefix-any? ...)`.
   - Continuous `x`-correlated `β_t`/`α_t` → closed-form salience-gated `(latch~ (<~ θ x) x)` (legal on all architectures including `bgdn`) and causal `(max-of x)` / `(- (max-of (- x)))` on `hybrid`.
   - Effective-decay `ρ_eff` scans (`eff_dec = rho_eff_med` when `k_const > 0.80`, handling tiny-`β` + `output_norm` exact cumsums as well as moderate-`β` EMAs): multi-channel causal `(hist v)` / `(prefix-sum (one-hot v dom))`, `output_norm`-curved integer `(prefix-count (= v k))` (`domain = T+1`), signed balance scans, and `(ema dec ...)`.
5. **Post-gate `W_g` wrapping & gated-real bridge:** When `W_g` cleanly binary-gates a `bGDN` (or `bTGA`) real-valued circuit on predicate `p`, Stage 3b/3c wraps it as `(if p inner 0.0)`, and Stage 4's linear bridge includes both `[1_p, 1_p · inner]` so nonzero pre-gate offsets `o = a·inner + b` verify cleanly without bias distortion.
6. **Pre-`RMSNorm_D` `out_raw` lifting & patching, spectral operator analysis, conv Jacobians, and sub-head splitting (`decompile_composite.py`):**
   - `bGDN` candidates are scored in both post-norm `o` and pre-`RMSNorm_D` `out_raw`, and Stage 4 can fit the linear bridge in `out_raw` before passing through the listing's exact zero-parameter `RMSNorm_D` (strictly when `W_g` is constant on the train split, using only train-mean constants for the gate and non-patched channels so zero validation leakage occurs).
   - Empirical transition matrices $T_g = \mathbb{E}_{x=g}[\alpha(I - \beta k k^\top)]$ are checked for orthogonality + determinant sign homomorphism $\det(T_g) < 0$ (`prefix-parity`), finite-group actions (`scan-group`), and idempotence (`prefix-any?`), while weight-active 4-tap convs (`>= 10%` tap energy) check local pairwise comparators (`<`, `max`, `min`, `abs diff`) and rectified `max(0, ±x)`. Remaining unclaimed multi-channel heads split by `(v_stream, conv_lag_signature)`.

#### 3e. Separable Multi-Layer Composite Peeling, Sub-Subspace Peeling & Stage 2A Peel-Simplify Loop

When early layers compute unnamed intermediate bases (e.g. soft order states, depth bases, or trig products) that downstream layers consume cleanly:
- **Separable multi-layer composite peeling (`decompile/ledger/composite.py`):** On `L >= 1`, unfactored `bTGA` attention distributions (`A_h`, row-centered `logA_c`) and pooled hole-reading banks are inspected against already-verified non-hole ledger streams and real internal attention/recurrence evidence (e.g. `running_max`, iterated max-peeling for `2nd_argmax` and `median`, `rank`, `window-argmax`, `nearest_smaller`, `induction`, `prev_same`, `kv_overflow`, `dyck` balance automaton, `count-of`/`count_prev`, `prefix-count`, `cumsum` sort, and `modadd` $\mathbb{Z}_p$ sums). Upstream holes feeding a verified composite bank via RelP edges (and feeding no remaining hole) are promoted to verified `feeder` status only if jointly mean-ablating them strictly past the composite bank preserves held-out KL/tail-KL.
- **Multi-head & coupled subgraph patching (`_try_lift_bgdn_layer_joint`, `verify_multi_site_patch`):** Unfactored multi-head `bGDN` layers with genuine operator/recurrence evidence (orthogonal/reflection `T_g` or `alpha >= 0.85` retention) can lift jointly across heads (e.g. split-irrep `scan-group`, multi-head `prefix-sum`, or NoPE `step-index`), verified end-to-end through downstream layers. Same-layer coupled sublayers (`l attn + l mlp`) or intermediate-layer coupled subgraphs (`next_sub != "output"`) can patch jointly via `verify_multi_site_patch` (supporting both standard residual and Block AttnRes) against an identical joint-permuted control — never bundling unexplained early-layer holes directly at `"output"`.
- **Fixed rank-1 curved 1D bridges:** For 1D continuous/monotonic streams (`bank_dof >= 3*d + 10`), Stage 4 compares linear `[s, 1]` against a rank-1 smooth 3-term basis `w · (a·s + b·silu(s) + c·s²) + b0` strictly on an internal train CV split (`[:h] → [h:vs]`), applying the exact same rank-1 curved basis to the freedom-matched control and charging the `+2` scalar DOF honestly in `program_dof`.
- **Stream merging & sub-subspace peeling:** Same-expression aliases in the same Block AttnRes bank merge variance in `build_nr_map_tr`, bidirectional disjoint `(if (= v k) (frac (= v k)) 0.0)` fragments consolidate into `(count-of v)` without mutating prior streams, and multi-dim banks failing whole-bank patching can peel a rank-`r` verified subspace `U_sym` (`delta_bank = delta_proj + delta_perp`, fit strictly on train) into a verified stream `s_sym` plus a companion residual hole `s_res` (retaining causally active residual units on `s_res`).
- **Stage 2A peel-simplify loop (`_lift_ledger_peel_loop`, `ledger_peel_rounds = 2`):** When Round 1 leaves holes on a tractable model, Round 2 prunes causally redundant hole units strictly on the train split (`x[:vs]`) plus a fast zero-coarse-drop `simplify` pass anchored to original train logits, refits `rs_lenses` and RelP edges, re-lifts, and accepts Round 2 only on strict train-split improvement and held-out fidelity against the original unpruned listing.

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
2. **Zero-extra-forward-pass streaming corpus & n-gram miner (`tga_algzoo/analysis/stream_mine.py`):** Streams large token corpora (`65k–131k+` tokens, `return_hidden=True`, zero `[B, T, V]` logit allocations, chunked `inject_fn` with Pass-1 calibration memoization) to harvest per-unit moments, sparse firing rates, active document indices for rare-tail stratification, lag-`0..3` unigram triggers (`lag_triggers`), and exact corpus-precision n-grams (`ngram_triggers`: adjacent bigrams `(1, 0)`, skip-bigrams `(2, 0)`/`(3, 0)`, shifted bigrams `(2, 1)`, and trigrams `(2, 1, 0)`) using overflow-proof per-unit presorted aggregation (`merge_stream_stats` updates only upper layers after band-local simplify).
3. **Native `shrdlu` v4 lifters (`decompile/lifters/`):**
   - **Split SwiGLU & MLP lifters (`lifters/mlp.py`):** Token predicates (`=`, `in?`), amplitude-tiered `case`, bipolar `(cond ...)`, multi-lag & mined n-gram conjunctions (`ngram?`, `and`, `or`), ordered/circular value manifolds (`_detect_value_manifold`), tokenizer structural classes, and `R->R` draft refinements (`(vote (in? top ...) ...)` + conditional `(and (in? top ...) pred_in)`).
   - **Native `bGDN` & `bTGA` lifters (`lifters/bgdn.py`, `lifters/btga.py`, `lifters/routers.py`):** Per-channel multi-tap convs (`prev`, `ngram?`), data-driven effective decay `ρ_eff` & structural-class EMAs (`(ema dec ...)`), delimiter `since` counters, signed balanced depth counters (`(prefix-sum (cond ...))` / `(scan~ dec (cond ...))`), `β ∈ (1, 2)` reflections (`prefix-parity`), latches (`latch`/`latch~`), raw-token & semantic/upstream-keyed associative dicts (`dict-lookup`, `scan-dict`, `scan-dict~` with dynamic `α_t`), `bTGA` `lookup-last`, `exists?`/`frac`, non-stopword induction, `W_g`-gated OV channels, `R->R` draft copy-suppression (`(= top (at j in))`), and dynamic Block AttnRes routers (`if` / `if~`).
   - **Polysemantic & RelP-community superposed banks (`lifters/mlp.py`):** Vectorized BLAS orthogonal matching pursuit cracks multi-concept units into disjoint `<= 8`-branch `(cond ...)` circuits (`poly-branch`), while `subspace-bank` combines complete-linkage activation clustering with within-layer and adjacent cross-layer Stage-1 signed RelP-community clustering (unit-std SVD + per-unit participation pruning so unrelated passenger units are never swallowed).
4. **Prompt-level siphonophore zooids (`decompile/prompt.py`):** Runs exact single-prompt (`B == 1`) signed RelP tracing (reusing caller `prepared` + `inject_resid`, and hidden-space `target_pos`-only projection for `out >= 4096`) for a target token/margin plus backward `target_site` traces on intermediate residual-stream R-lens flips (*zooids*), merges active units into joint `(R, S, downstream-read)` representations, verifies circuit-vs-random unit ablation margin drop on the prompt, and emits a standalone v4 `.shrdlu` prompt circuit.

---

## Bottom-Up Iterative Peeling (`peel.py`), Multi-Domain Probes (`probes.py`) & `shrdlu_opt.py`

For models too large to decompile in one pass, `tga_algzoo/decompile/peel/` turns decompilation into a persistent, multi-session Ghidra-style workflow partitioning the model into `M_k(x) = P_sym^(k)(x) + M_rem^(k)(x)`:

- **Persistent hybrid checkpoints (`DecompileCheckpoint.save` / `.load`):** Stores the growing pure symbolic v4 `program.shrdlu` (with `(tokenizer "ID")` and lossless string literals, optionally split under `modules/`), the shrinking remainder `etaoin` listing (`remainder.etaoin` when compact + lossless `remainder.npz`), human-readable `bridges.etaoin` + float32 `bridges.npz` sidecar projections feeding downstream unpeeled layers via `interp.interpret(..., inject_resid=...)` (including frozen-`W_E`/`W_U` low-DOF `tok_scalar` / `tok_proj` bridges and tangent-projected post-draft `r-refine` / `copy-suppress` bridges), and `checkpoint.json`. Each v4 score term (`vote`/`copy`) is bound directly to its committed `PeeledCircuit`.
- **Pure KL + tail-KL verification (`rslens.kl`) & anti-leak gates (`peel_step`, `bounded_circuit_search`):**
  - All logit-to-logit fidelity gates use exact FP32/FP64 mean KL and worst-1% tail KL ($\mathrm{CVaR}_{99}$) directly from post-final-norm hidden states (`return_hidden=True`, `cand_reads` cross-width support, reusable `hidden_lse`/`cand_lse`), never allocating `[B, T, V]` logit tensors for `out >= 4096`.
  - Dense `embed(d)` / wide bridges are banned (`max_bridge_features <= 16`). Acceptance is governed by three unified knobs on `PeelConfig`: (1) the fidelity–coverage dial `max_cum_kl` (or dimensionless `kl_frac` of base entropy $H(p_{\text{orig}})$), from which `max_cum_tail_kl` (`10×`), `max_step_kl_inc` (`0.20×`), `probe_max_kl_inc` (`0.20×`), and simplify budgets derive; (2) the mechanistic-validity bar `min_explained = 0.15` ($f_{\text{expl}} \equiv 1 - \mathrm{KL}_{\text{sym}} / \mathrm{KL}_{\text{mean}} \approx R^2_{M_{\text{site}}}$), from which Tier-1/Tier-2/backbone/recruitment/subspace $R^2$ floors and held-out mean-ablation & weight-space causal beats derive; and (3) parameter-free MDL (`expr_dof < bank_dof`) and held-out mean-ablation/control beats (`tier1_beat_mean_ablate = True`). Per-unit distortion is capped by a scale-invariant rate-distortion multiplier $\lambda = c \cdot (\text{max\_cum\_kl} / N_{\text{live}})$ (tighter in Pass-1 backbone, relaxed in Pass 2).
  - Disjoint circuits commit in unit-disjoint batches with per-item diagnostic filtering (bisecting only on cross-item interaction or budget limits), followed by end-of-band per-site joint bridge recalibration (`_recalibrate_site_bridges`) weighted by downstream R-lens/read/router importance (`_build_site_metric_factors`).
- **Bottom-up decompile–simplify–rare-tail loop (`peel_loop` + `prune_dead_remainder`):** Sweeps layer bands bottom-up (`L0..1 → L2..3 → ...`), threading committed `seed_streams` and chunked `eval_inject_chunk` injections into each downstream band. After each band, `prune_dead_remainder` runs an exact 0-ULP cascade clearing dead OV/MLP reads, dead heads (`Q`/`K`/`B`/`gamma`/`alpha`/`beta`/convs), and dead routers; `peel_rare_tail=True` mines stratified rare-unit train/val batches from `x_stream` guarded by held-out general prose; optional `run_simplify_remainder=True` runs band-local `simplify(..., layers=(lo, hi), compact=False, coarse_frac_r0=0.0)` and incrementally re-mines only upper layers via `merge_stream_stats`.
- **Multi-domain algorithmic probes & active prompt-zooid discovery (`tga_algzoo/analysis/probes.py`, `peel_with_probes`, `peel_from_prompt`, `peel_active_discover`):** Generic prose hides low-frequency algorithmic circuits under high-frequency lexical RelP. `probes.make_probe_batches` supplies self-contained `code`, `math`, `structured` (JSON/HTML/Markdown/SQL), `induction`, `multilingual`, and `syntax` batches; `peel_with_probes` discovers circuits on each probe domain while gating every commit against **both** the probe's held-out split **and** a held-out general-prose guard slice (with per-domain cumulative KL rollback on `x_general[vs:]`). `peel_active_discover` automates multi-round corpus peeling (`peel_loop`) → domain probe peeling (`peel_with_probes`) → active high-residual prompt-zooid discovery (`peel_from_prompt`) → fidelity-guarded inter-round simplification.
- **End-to-end export (`tga_algzoo/models/decompile_export.py`, `tga-algzoo decompile-export`):** Runs `simplified.etaoin → decompile → shrdlu.opt.simplify_shrdlu → transpile.shrdlu_to_py.verify_detranspiled` in parallel across exported cells, writing `program.shrdlu`, verified `program.py`, `decompile.json`, and an aggregated `decompile_index.json` scoreboard.
- **Exact v4 `shrdlu` optimizer (`tga_algzoo/shrdlu/opt.py`):** Applies strictly semantics-preserving algebraic rewrites, constant folding, exact CSE, single-use trivial rule inlining, dead-binding pruning, linting (`lint_shrdlu`), and section-grouped pretty-printing (`prettify_shrdlu`).
