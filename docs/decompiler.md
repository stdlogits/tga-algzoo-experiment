# Decompiler design (`clean.etaoin → shrdlu`)

*Status: design draft (parked pending architecture exploration). Not yet implemented.*

The **decompiler** translates a simplified [etaoin](etaoin.md) listing into a symbolic [shrdlu](shrdlu.md) circuit program:

```text
weights --disassembler--> raw.etaoin --simplifier--> clean.etaoin --decompiler--> prog.shrdlu
```

Its core design constraint is **derivation-first, zero search**: it does not enumerate a menu of candidate `shrdlu` expressions and pick whichever correlates best with activations. Instead, it follows the weights and unit geometry directly — projecting read vectors onto upstream writers, grouping cooperating units into sub-head or cross-head circuits *before* naming them, deriving each circuit's symbolic form algebraically from its actual score surface or 1D/2D response geometry, and using subspace-targeted causal patching strictly as a **falsification gate**. Anything that cannot be derived cleanly or fails verification is emitted honestly as `(?)`.

---

## Non-negotiable invariants

1. **No candidate-menu sweeps.** Enumerating template expressions against activations fails to generalize to unseen circuits and explodes combinatorially with depth and width (especially toward ~300M-parameter models). Weights tell you which 1–2 upstream streams a unit reads; geometry tells you what function a unit bank computes.
2. **Circuit-centric, neither head-centric nor unit-assembly.** Cooperating unit banks are formed from weight/gate/subspace structure across heads and inside heads *before* lifting. Two independent OV jobs inside one head split into two circuits; a logical operation split across heads unifies into one.
3. **Strict DOF compression.** A lifted `shrdlu` expression is valid only if it has strictly fewer degrees of freedom than the `etaoin` unit bank it explains. A 1:1 re-encoding of MLP units as `max(0, w·x + b)` lines or opaque truth tables is rejected and emitted as `(?)`.
4. **Label-free.** Task targets are never read during decompilation. Readout geometry comes solely from `W_U` (`reads`) and forward traces on unlabeled inputs.
5. **Pre-gate vs. post-gate separation.** TGA's per-channel sigmoid output gates routinely mix a query-side gate `g(r̂_i)` with a clean transported quantity `o = A @ v` (e.g., in simplified `dyck`, pre-gate `o` matches prefix balance with `R² = 1.000` while post-gate `g · o` has `R² = 0.47`; in `modadd`, pre-gate `o` carries `tok[0]` at `R² = 0.991` while post-gate `g · o` computes bilinear Fourier quadrature). OV units must factor `w_g` and `w_v` separately before combining.

---

## The 5-stage pipeline

```mermaid
flowchart LR
    A["clean.etaoin"] --> B["1. Stream Ledger<br/>(per-writer Δ_s)"]
    B --> C["2. Read Attribution<br/>(w · Δ_s / ρ)"]
    C --> D["3. Type, Pole-Split & Group<br/>(QK / OV / MLP banks)"]
    D --> E["4. Causal Gate<br/>(subspace patch vs. control + DOF)"]
    E -->|"pass"| F["5. Prune & Fold<br/>(prog.shrdlu + sidecar)"]
    E -->|"fail"| G["Honest hole (?)"]
    G --> F
```

### Stage 1: Typed Stream Ledger

Walking layers `0 → L-1`, the decompiler maintains a ledger of known streams `s`, each recording:

- Its `shrdlu` name and structural type (`real`, `bool`, `enum`/`pos`, `vec`, `phase`, `logits`).
- Its **exact residual contribution** `Δ_s(x) ∈ R^{B × T × d}` produced by its writer bank (plus discrete prototypes `E_s` for `enum`/`pos`/`vec`, 1D direction + affine calibration for `real`/`bool`, or 2D planes for `phase`).

At Layer 0, the ledger starts with `{tok (or x), pos, one}` read directly from `embed`. After each layer, every verified circuit appends its `Δ_new(x)` to the ledger.

Tracking per-writer contributions `Δ_s(x)` rather than assuming orthogonal static residual slots is essential: in tight simplified models (e.g. 7-unit `dyck`, 5 active slots), Layer 0 attention writes prefix balance straight back into the same slot that carries `tok`. Weight-times-writer projections handle slot reuse cleanly.

*Scaling to ~300M models:* Nothing in Stages 2–5 assumes a small discrete vocabulary. At LM scale, Layer 0's ledger swaps in R-lens / sparse feature streams without changing the rest of the pipeline.

---

### Stage 2: Weight-Driven Read Attribution

Before interpreting any unit weight vector `w ∈ R^d` (`w_q`, `w_k`, `w_g`, `w_v`, `w_u`), compute its effective read variance `Var(w · (Δ_s(x) / ρ(x)))` across every stream `s` currently in the ledger (where `ρ(x)` is the pre-sublayer RMSNorm scale).

In $O(N_{\text{units}} \cdot K_{\text{streams}})$ linear algebra — with zero search — every weight vector narrows from all `d` residual dimensions down to the **1–2 specific upstream streams** it actually reads (plus the constant bias `one`):

- `reverse` L0: `w_q, w_k` read only `pos`; `w_v` reads only `tok`.
- `hop4` L0: `w_q` reads `tok`, `w_k` reads `pos`, `w_v` reads `tok`.
- `dyck` L0: `w_v` puts 98% of its variance on `tok`.

---

### Stage 3: Unit Typing, Pole-Splitting, and Circuit Grouping

Cooperating units are grouped into candidate circuits *before* lifting, and each circuit's symbolic form is derived algebraically from its weights and response geometry.

#### 3a. Attention Kernels (Algebraic Factoring of `S_h`)

Inside head `h`, partition active QK channels by their `(query_stream, key_stream)` pair from Stage 2 and sum each group into its **head-summed score surface**:

$$F(u, v) = \sum_{c \in \text{group}} \gamma_c \cdot q_c(u) \cdot k_c(v)$$

Factor `F(u, v)` directly by its structure (even when head dimension `D < V`, as in low-rank bilinear equality):

| Structure of `F(u, v)` | Derived `shrdlu` score factor |
|---|---|
| 0 channels, or `Var_v(F) ≈ 0` | `uniform` |
| Constant in `u` (`Var_u(F) ≈ 0`) | `(key f(v))` — 1D function of key stream `v` |
| Discrete × discrete: single peak per row `argmax_v F(u, v) = π(u)` with clean margin | `(= u (key v))` if `π = id`; `(= (expr u) (key v))` for simple affine/mod `π` (`n - 1 - pos`, `pos - 1`, `(pos + c) mod n`); `(= (key pos) c_0)` for constant `π` |
| Discrete × discrete: unique minimum per row on `π(u)` | `(<> u (key v))` (or `-select` when paired with negated OV write) |
| Discrete × discrete: triangular step (`v < u`, `v <= u`) or band (`u - w <= v <= u`) | `(< (key v) u)`, `(<= (key v) u)`, `(<= (- u w) (key v) u)` |
| Discrete × discrete: `log A(i, j)` linear in `i - j` | `(ema~ lam)` |
| Discrete × discrete: rank-1 binary outer product `a(u) · b(v)` | `(when a(u) (key b(v)))` |
| Continuous × continuous: rotate to `(u - v, u + v)` — ridge peaked at `u - v ≈ 0` | `(=~ u (key v))` (width from peak FWHM); inverted ridge → `(<>~ u (key v))` |
| Continuous × continuous: monotone ramp/step in `v - u` | `(<~ u (key v))` / `(>~ u (key v))` |
| Unstructured | `(?)` |

For **multi-factor heads** (`S_h = F_1 + F_2 + ...`), compare dynamic ranges `Δ(F_1)` vs. `Δ(F_2)`:
- Dominant binary `F_1` (`Δ(F_1) ≫ Δ(F_2)`) → `(where F_1 F_2)` when empty-`F_1` routes to self/default, or `(lex F_1 F_2)` for pure priority tie-breaking.
- Comparable soft scales → `(+ F_1 (* F_2 c))`.

**Hard vs. soft & polarity:** Read directly from `A_h`'s concentration (mass on argmax/tie-set vs. smooth entropy) and whether `A_h` places mass `≈ 0` on `argmax(score)` while its OV write carries negative alignment with the transported subspace (`-select` / `-select~`).

#### 3b. OV Typing & Sub-Head / Cross-Head Grouping

Type each active OV unit by factoring `w_g` and pre-gate `o_c = A_h @ (w_v · r̂)` separately:

1. **Constant-`v` local sigmoids** (`Var(o_c) ≈ 0`): eject from attention and merge into the Stage 3c local-circuit pool.
2. **Destructive writers** (`w_o` strongly negatively aligned with an existing upstream stream `s` while `w_v` reads `s`): lift as `(- s (fetch K s))` (`high-pass~`, `exclude-self`).
3. **Group remaining OV units across all heads in layer `l`** sharing a functionally equivalent kernel `K`:
   - **Co-gated multi-D bundle** (open or shared gate, writing into a shared subspace `U_B`): lifts to `(fetch K val)` — including `vec` fetches such as `(mean (one-hot tok))` and rank-compressed simplex codes (`reverse`, `hop4`), verified via `E_s → O_bank` and downstream readability rather than requiring full-rank `O_bank → one_hot`. A shared `pos`-only gate wraps the circuit in `(at pos-pred ...)`; a predicate gate wraps it in `(if pred ...)`.
   - **Disjoint binary-gated bank** (`Σ_c g_c ≈ 1` partitioning discrete stream `by`, writing to one shared output subspace): lifts to `(gated-pool K by fn)` (`hist`, `count_prev`).
   - **Continuously gated bilinear bank:**
     - Staggered `x`-gated OV over `(=~ x (key x))` writing a 1D rank-correlated scalar → `(rank~ x)`.
     - Periodic `(cos, sin)` quadrature pairs writing into a shared subspace → `(% (+ a b) p)` (`modadd`).
     - Single named query stream `q` multiplying a single named fetched stream `v` → `(* q (fetch K v))`.

Two differently gated OV bundles inside one head writing to orthogonal subspaces automatically split into two circuits; split or twin heads implementing one bundle unify into one.

#### 3c. MLP Pole-Splitting & Response-Geometry Derivation

1. **`W_U`-null-space temperature units (final layer):** Measure `‖P_{W_U} w_o‖ / ‖w_o‖` from the SVD of `W_U`. Null-space writers whose causal effect runs through final RMSNorm `ρ` lift to `(scale-temp logits T)`.
2. **Pole-split bipolar SwiGLU MLPs:** Split every MLP unit whose `up` changes sign while `gate > 0` into `+up` and `-up` poles before grouping. (In empirical audits, 35–80% of active simplified MLPs are bipolar even on algorithmic tasks such as `big_hist`, `greater_before`, and `prefix_parity`, as well as ~31% in the character LM probe.)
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
2. **Subspace-targeted causal patch:** In `asm.interpret`, replace *only* bank `B`'s contribution inside `U_B` with the linear projection of `Y_sym` into `U_B`, leaving all other units and orthogonal subspaces untouched, and measure agreement and KL on the model's final logits.
3. **Freedom-matched control:** Beat a control with the same degrees of freedom patched into the same subspace `U_B` (e.g. wrong-stream threshold, permuted discrete kernel, or mean-ablated patch).

---

### Stage 5: Dead-Stream Pruning & Macro Folding

Walk backwards from `readout` to drop lifted streams unused by the final output, collapse identity cleanup MLPs (`hop4`, `reverse`), fold core forms into standard macros (`mean`, `frac`, `hist-of`, `quantize`, `causal-count`, `gather`, `exists?`, `prefix-or`, `prefix-or~`, `first-where`, `last-where`, `argmax-of`, `max-of`, `max~`, `high-pass~`, `cov~`, `exclude-self`, `sq`, `even?`, `odd?`), and emit:

- The standalone `.shrdlu` program (containing no layer, head, unit, or slot references).
- An optional provenance sidecar mapping each `shrdlu` binding back to its `etaoin` unit IDs, subspace basis `U_B`, DOF ratio, and causal verification scores.

---

## Open design forks (to resolve when implementing)

1. **Read-side attribution weighting (`RMSNorm`):** Using `Var(w · (Δ_s / ρ))` accounts for RMSNorm exactly and avoids cancellation errors between correlated writers, whereas pure weight inner products (`W_read · W_write`) are data-free. Combining weight inner products with `Δ_s / ρ` variance verification is the default plan.
2. **Multi-layer gradual refinement:** When a deep model refines a single continuous quantity across multiple layers (e.g. `big_2nd_argmax` refining `rank~` across L0 → L1 → L2), decide whether Stage 5 emits each layer's verified step (`rk0`, `rk1`, `rk2`) or collapses redundant refinement steps whenever one `(rank~ x)` causally explains the combined subspace.
3. **Default `(?)` strictness:** Pick default causal-patch thresholds (e.g. `KL <= 0.10`, agreement `>= 0.95`, and clear margin over the freedom-matched control) plus a diagnostic mode to inspect borderline derivations.
