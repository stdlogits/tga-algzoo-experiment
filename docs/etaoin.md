# etaoin: an assembly language for TGA

**etaoin** is an exact, unit-by-unit assembly language for Triply Gated Attention (TGA) models (`arch="tga"`), written as s-expressions in `.etaoin` files. Because TGA applies elementwise SiLU, per-channel sigmoid output gates, and headwise RMSNorm, every QK channel, OV unit, and SwiGLU unit sits in a privileged basis and can be written as a single line without approximation.

Its name comes from *etaoin shrdlu* — the first two columns of a Linotype keyboard (which cast one line of type at a time) and the namesake of Terry Winograd's Lisp program SHRDLU. Here, **etaoin** sits next to the weights and **shrdlu** is the high-level program language being designed above it:

```text
shrdlu  --compiler-->   etaoin  --assembler-->        weights
shrdlu  <--decompiler-- etaoin  <--simplifier-- etaoin  <--disassembler-- weights
```

- **Assembler & disassembler** (`tga_algzoo/asm.py`, `tga_algzoo/frame.py`, built): pure notation changes and exact inverses — no idealizations.
- **Simplifier** (`tga_algzoo/simplify.py`, built): the one stage that trades accuracy for size (pruning, merging, gate snapping, sparsification, rounding) while reporting exact fidelity cost.
- **Compiler & decompiler** (planned): translate between etaoin's exact weights and [shrdlu](shrdlu.md), the high-level circuit language (e.g., reading `sigmoid(80 (x - 0.5))` as `x > 0.5`).

---

## A worked example

A hand-compiled listing for `hist` (`n = 6`, vocab `4`). The attention weights are exact; the MLP uses placeholder constants `a`, `b`, `c` to illustrate the structure (`tests/test_asm.py` fills them in and verifies the counts in `(d 5)`–`(d 8)`).

```scheme
(tga (n 6) (readout all)
     (h 1 10) (mlp 4) (tok 4) (out 7)
     (d 10))                   ; (d 0) one, (d 1)–(d 4) is v, (d 5)–(d 8) freq v, (d 9) cnt

(embed
  (tok 0 (+ (* 30 (d 0)) (d 1)))
  (tok 1 (+ (* 30 (d 0)) (d 2)))
  (tok 2 (+ (* 30 (d 0)) (d 3)))
  (tok 3 (+ (* 30 (d 0)) (d 4))))

(L 0 attn
  (h 0                                       ; no qk forms: uniform 1/6 attention
    (ov 0 (* 3 (d 0)) (d 1) (* 57 (d 5)))    ; (d 5) ≈ count of 0s
    (ov 1 (* 3 (d 0)) (d 2) (* 57 (d 6)))
    (ov 2 (* 3 (d 0)) (d 3) (* 57 (d 7)))
    (ov 3 (* 3 (d 0)) (d 4) (* 57 (d 8)))))

(L 0 mlp
  (mlp 0 (- (* a (d 1)) (* b (d 0))) (* c (d 5)) (d 9))
  (mlp 1 (- (* a (d 2)) (* b (d 0))) (* c (d 6)) (d 9))
  (mlp 2 (- (* a (d 3)) (* b (d 0))) (* c (d 7)) (d 9))
  (mlp 3 (- (* a (d 4)) (* b (d 0))) (* c (d 8)) (d 9)))

(readout
  (out 3 (- (* 6 (d 9)) (* 0.3 (d 0))))      ; 2c·(d 9) − c², peaks at (d 9) = c
  ...)
```

How this computes the histogram:

1. **Embedding:** Token `v` writes `30 (d 0) + (d (v+1))`, so every position has RMS $\rho = \sqrt{(30^2 + 1)/10} \approx 9.49$. After pre-attention RMSNorm (`r / ρ`), `(d 0)` reads `3.16` and `(d (v+1))` reads `1/9.49 ≈ 0.105` where token `v` occurs.
2. **Attention:** Omitting all `qk` forms zeroes attention logits, giving uniform `1/6` attention. Each `ov` unit has gate `sigmoid(3 × 3.16) ≈ 1`, averages `1/9.49` over the 6 tokens (`count(v) / 56.95`), and writes along `57 (d (v+5))`, placing `count(v)` into `(d 5)`–`(d 8)` to within `< 0.01`.
3. **MLP & readout:** Each `mlp` unit gates on one token indicator `(d (v+1))` to copy its count from `(d (v+5))` into `(d 9)`. The readout scores each class `c` quadratically via `2c·(d 9) − c²` (using `(d 0)` for the constant offset).

---

## Language reference

### Syntax and vectors

Listings are sequences of s-expressions (numbers, symbols, parenthesized lists, and `;` line comments, which the reader discards).

Residual directions are **unnamed slots** `(d 0)` through `(d d-1)`. Choosing the basis is structural; naming what a direction represents is interpretation and belongs in the decompiler (or comments).

A **vector expression** is a slot `(d i)`, a scalar product `(* s v)`, a sum/difference `(+ ...)`, `(- ...)`, or `0` for the zero vector. The disassembler prints every vector in one canonical shape: `0`, a single term, or `(+ t ...)` of signed terms with zero terms and unit coefficients (`1`) omitted. Numbers print as the shortest decimal that round-trips to the exact same `float32`. Unit forms stay on one line up to 100 columns, otherwise one operand per line.

### Header and blocks

A listing starts with a `(tga ...)` header declaring shapes and flags, followed by `(embed ...)`, layer blocks `(L l attn (h k ...))` and `(L l mlp ...)`, and `(readout ...)`:

- `(n N)` — sequence length.
- `(readout last)` or `(readout all)` — whether to predict at the final position only (in which case the last layer runs at the final position only) or at every position.
- `causal` — optional flag enabling the causal attention mask.
- `(h H D)` — `H` attention heads of width `D` each (`H × D = d`; each head has `D` QK channels and `D` OV units).
- `(mlp M)` — `M` SwiGLU units per layer (`0` for attention-only models).
- `(tok V)` or `val` — discrete vocabulary of size `V`, or a continuous scalar input.
- `(out C)` — number of output classes.
- `(d d)` — residual width.

Any omitted form takes its default: zero vectors and `γ = 1`.

### Execution semantics

Before every sublayer (`L l attn`, `L l mlp`, and `readout`), the residual `r` is RMS-normalized to `r / ρ` where $\rho = \sqrt{\operatorname{mean}(r^2) + 10^{-6}}$. All learned RMSNorm gains are folded directly into the read vectors. Within a sublayer, every unit reads the same normalized residual in parallel, and all writes add back into `r`.

| Form | Computes |
|---|---|
| `(tok v vec)` | Adds `vec` at positions with discrete token `v` |
| `(val vec)` | Adds `x · vec` for continuous input `x` |
| `(pos t vec)` | Adds `vec` at position `t` |
| `(qk c q k γ)` | `q̃ = γ · RMSNorm(SiLU(q))`, `k̃ = RMSNorm(SiLU(k))` (RMS over the head's `D` channels); adds `q̃ · k̃ / √D` to the head's attention logits |
| `(ov c gate v write)` | Adds `sigmoid(gate) · (Σ_s A_{t,s} · v_s) · write` to `r` |
| `(mlp c gate up write)` | Adds `SiLU(gate) · up · write` to `r` |
| `(out c read)` | Computes logit for class `c` |

In all unit forms (`ov`, `mlp`), the gate read comes first, and `c` indexes the unit/channel. Form locations map directly to `unit_graph.py` names: `(qk 3 ...)` and `(ov 3 ...)` inside `(L 0 attn (h 0 ...))` are `L0 QK 0.3` and `L0 OV 0.3`; `(mlp 5 ...)` inside `(L 0 mlp ...)` is `L0 MLP 5`.

---

## Gauges and the canonical frame

### Weight symmetries

A TGA model's outputs are unchanged under four transformations:

1. **Residual rotation:** Rotating every read and write by the same orthogonal matrix `R` leaves `ρ` unchanged (exact once RMSNorm gains are folded in).
2. **Global residual scale:** Scaling all embeddings and writes together (exact up to `ε = 1e-6`).
3. **Per-unit rescaling:** Scaling an OV unit's `v` read by `α` and its `write` by `1/α` (or an MLP unit's `up` read by `α` and `write` by `1/α`). QK reads cannot be rescaled because SiLU is not homogeneous.
4. **Permutations:** Reordering QK channels (with their `γ`) or OV units within a head, reordering heads, or reordering MLP units.

### Choosing the canonical frame (`frame.py`)

Because the residual basis is arbitrary up to rotation, the disassembler chooses an orthonormal frame purely from model structure:

1. **Measure on fixed inputs:** Run the listing on deterministic task inputs (`frame.inputs(cfg)`, `n = 4096`) so all weights are invariant to per-unit rescaling.
2. **Build trace-1 channel matrices (`d × d`):**
   - **Writers:** Constant embedding mean (`one`), centered `token`/`x` and `pos` embeddings, and each layer's total `attn` and `mlp` writes (second moments).
   - **Readers:** Each layer's `q`, `k`, OV `gate`, `v`, MLP `gate`, `up`, and `out`, formed as $\sum \text{imp}^2 \, \hat{v}\hat{v}^\top$ over unit-norm read vectors weighted by unit importance (RMS score term for QK; RMS activation × write norm for OV/MLP; `1` for readout).
3. **Jointly diagonalize:** Find the orthogonal rotation `Q` that makes all writer and reader matrices as diagonal as possible at once via cyclic Jacobi sweeps (Cardoso–Souloumiac, numba-compiled). A pair of slots is rotated only if it raises the objective by `> 1e-7`, well above float32 rounding. Already-canonical or interchangeable slots therefore stay fixed, making the frame **idempotent**: disassembling an assembled canonical listing reproduces it identically.
4. **Order and orient:** Sort slots by their *first writer* (the earliest writer holding at least `10%` of the slot's writer shares), breaking ties by residual energy. Flip each slot's sign so its residual mean (or skew, if `|mean| ≤ 1e-3`) is positive.
5. **Comment each slot:** Prepend `; (d i)  w: ...  r: ...` listing the top writers and readers whose share on slot `i` is at least `min(0.1, 4/d)`.

### Reading slot comments

For example, the `d = 10` `2nd_argmax` twin opens with:

```scheme
; (d 0)  w: x 1.00 L0 attn 0.97 one 0.67  r: L0 v 0.81 L0 k 0.71 L1 k 0.70 L0 q 0.58
; (d 1)  w: one 0.28  r: L0 gate 0.81 L0 q 0.40 L0 k 0.27 L1 v 0.17
; (d 2)  w: -  r: -
; (d 3)  w: L1 attn 0.34 pos 0.21  r: L1 q 0.77 L1 k 0.13
```

Here `(d 0)` is the value channel (written by `x` and overwritten with 97% of `L0 attn`'s energy, then read by `L0` and `L1 k`), `(d 1)` carries the constant read by `L0 gate`, `(d 3)` carries `77%` of `L1 q`'s read, and `(d 2)` is unused above the threshold.

Joint diagonalization outperforms simpler frames: first-writer blocks hide cross-layer reuse (past layer 0, writers mostly write into earlier blocks), global quartimax groups slots less cleanly by communication paths, and orthogonal ICA mixes position codes. At wider `d ≥ 16`, every orthogonal frame still leaves roughly half the slots nonzero in each vector — making wide listings short is the simplifier's job, not the frame's.

---

## CLI, API, and interpreter

### Command line

```bash
tga-algzoo disasm runs/<run>/checkpoint.pt --out model.etaoin
tga-algzoo simplify runs/<run>/checkpoint.pt --out clean.etaoin --keep 0.985 --json report.json
tga-algzoo asm model.etaoin --task hist --out runs/<run>/assembled.pt
tga-algzoo circuit model.etaoin --task hist --out circuit.png
```

### Python API (`tga_algzoo.asm`, `tga_algzoo.frame`)

- `asm.parse(text)` / `asm.format_listing(lst)` — parse and pretty-print `Listing` objects.
- `asm.assemble(lst, task)` — build a `TGATransformer` with slot `j` at coordinate `j` and all RMSNorm gains set to `1` (`task` supplies task metadata and is checked against the header).
- `asm.disassemble(model, Q=None, *, x=None)` — convert a model to a `Listing` in the canonical frame (measured on `x` or `frame.inputs(cfg)`), or in a custom orthonormal frame `Q` (`Q = np.eye(d)` uses model coordinates).
- `asm.reframe(lst, Q)` — rotate an existing `Listing` into another orthonormal frame `Q`.
- `frame.slot_comments(lst, x)` / `frame.disassembly(model)` — generate slot comments or a full commented canonical listing.

### Interpreter (`asm.interpret`)

`asm.interpret(lst, x, *, ablate=None, patch=None, block=None, base=None, dtype=torch.float64)` executes a listing unit by unit and returns a `Run` containing:

- `logits`: `[B, T, out]` (`readout all`) or `[B, out]` (`readout last`).
- `units` & `writes`: lazy mappings computed on first access, keyed by `unit_graph.py` names (`L0 QK 0.3`, `L0 OV 0.3`, `L0 MLP 5`, `token`/`x`, `pos`).
- `resid` & `layers`: pre-norm residuals at each read site (`L0 attn`, `L0 mlp`, ..., `output`) and per-layer attention/unit caches.

Interventions for circuit tracing (`unit_graph.py` runs directly on the interpreter):

- `ablate={unit: value}` — replace a unit's activation (e.g., with `asm.unit_means(run)` for mean ablation).
- `patch={(unit, side): {writer: write}}` — replace chosen writers' contributions for one specific read (`q`, `k`, `gate`, `v`, `up`, or `("output", "read")`).
- `block={layer: mask}` — mask out chosen `(query, key)` attention pairs before softmax.
- `base=prev_run` — reuse all sites prior to the first site whose `ablate`/`patch`/`block` differs from `prev_run`, avoiding redundant work during greedy circuit search.

---

## Verification and scope

Checked by `tests/test_asm.py` (random multi-head/multi-layer/causal/continuous models) and a sweep across 596 trained models (all 116 × 5 AlgZoo twins + 16 sequence-task models, plus 4-layer `d = 64, 128` models):

- **Exact round-trip:** Printed listings parse back to identical `float32` arrays, and `disassemble(assemble(P), I)` reproduces `P` byte for byte.
- **Canonical idempotence:** Disassembling an assembled canonical listing reproduces it identically on all tested models (running in `≤ 1.1 s`, `0.2 s` at `d = 64`, `0.7 s` at `d = 128`).
- **Numerical equivalence:** `assemble(disassemble(W))` and `interpret` match `W`'s logits to `float32` rounding (`≤ 2e-4` of logit scale) across canonical, identity, and random frames; ablation and read-patching match direct model hooks to `~1e-6`.

**Current limitations:**

- Covers `arch="tga"` with `eps = 1e-6` only; grouped-query attention (`n_kv_heads < n_heads`) is not yet supported.
- Writer and reader matrices in `frame.py` are grouped per layer; per-head or per-unit grouping is an open refinement.
