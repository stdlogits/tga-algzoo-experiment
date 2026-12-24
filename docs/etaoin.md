# etaoin: an assembly language for bTGA, Hybrid, and bGDN

**etaoin** is an exact, unit-by-unit assembly language for Bilinear Triply Gated Attention (`btga`), Hybrid (`hybrid`: `bgdn` on layers `0..L-2`, NoPE causal `btga` on layer `L-1`), and pure Bilinear Gated DeltaNet (`bgdn`) models, written as s-expressions in `.etaoin` files.

Because SiLU, the per-head normalizations, the causal depthwise convolutions, and the per-channel sigmoid output gates all act on one channel at a time, **K neurons, Q neurons, OV units, SwiGLU MLP units, and bGDN recurrence controls (`alpha`, `beta`)** each sit in a privileged basis and can be written as single lines without approximation. Inside each head, the bilinear routing matrix `B_h` wires Q neurons to K neurons (`q_h @ B_h`), making K and Q separate units that interact explicitly.

Its name comes from *etaoin shrdlu* — the first two columns of a Linotype keyboard and the namesake of Terry Winograd's SHRDLU. Here, **etaoin** sits next to the weights and [shrdlu](shrdlu.md) is the higher-level circuit language above it:

```text
shrdlu  --compiler-->   etaoin  --assembler-->        weights
shrdlu  <--decompiler-- etaoin  <--simplifier-- etaoin  <--disassembler-- weights
```

- **Assembler, disassembler & interpreter** (`tga_algzoo/asm.py`, `tga_algzoo/frame.py`): pure notation changes and exact inverses — no idealizations.
- **Unit circuit graphs** (`tga_algzoo/unit_graph.py`, `tga_algzoo/figures.py`): greedy mean ablation and causal path patching laid out left-to-right as `k -> q -> ov -> mlp`.
- **Simplifier** (`tga_algzoo/simplify.py`): trades accuracy for sparsity while reporting exact fidelity cost (being ported to `btga`/`hybrid`/`bgdn`).
- **Compiler & decompiler** (planned; see [decompiler.md](decompiler.md)): translate between `etaoin` and `shrdlu`.

---

## A worked example

A hand-compiled `btga` listing for `hist` (`n = 6`, vocab `4`). The attention weights are exact; the MLP uses placeholder constants `a`, `b`, `c` (`tests/test_asm.py` fills them in and verifies the counts in `(d 5)`–`(d 8)`).

```scheme
(btga (n 6) (readout all)
      (h 1 10) (mlp 4) (tok 4) (out 7)
      (d 10))                   ; (d 0) one, (d 1)–(d 4) is v, (d 5)–(d 8) freq v, (d 9) cnt

(embed
  (tok 0 (+ (* 30 (d 0)) (d 1)))
  (tok 1 (+ (* 30 (d 0)) (d 2)))
  (tok 2 (+ (* 30 (d 0)) (d 3)))
  (tok 3 (+ (* 30 (d 0)) (d 4))))

(L 0 btga
  (h 0                                       ; no k/q forms: uniform 1/6 attention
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
2. **Attention:** Omitting all `k` and `q` forms zeroes attention logits, giving uniform `1/6` attention. Each `ov` unit has gate `sigmoid(3 × 3.16) ≈ 1`, averages `1/9.49` over the 6 tokens (`count(v) / 56.95`), and writes along `57 (d (v+5))`, placing `count(v)` into `(d 5)`–`(d 8)` to within `< 0.01`.
3. **MLP & readout:** Each `mlp` unit gates on one token indicator `(d (v+1))` to copy its count from `(d (v+5))` into `(d 9)`. The readout scores each class `c` quadratically via `2c·(d 9) − c²`.

---

## Language reference

### Syntax and vectors

Listings are sequences of s-expressions (numbers, symbols, parenthesized lists, and `;` line comments, which the reader discards).

- Residual directions are **unnamed slots** `(d 0)` through `(d d-1)`.
- Bilinear QK routing vectors (rows of `B_h`) are linear combinations of key channels `(k 0)` through `(k D-1)`.
- A **vector expression** over `(sym i)` is `(sym i)`, a scalar product `(* s v)`, a sum/difference `(+ ...)`, `(- ...)`, or `0`. The disassembler prints every vector in one canonical shape (`0`, a single term, or `(+ t ...)` with unit coefficients omitted) using the shortest decimal that round-trips to the exact same `float32`. Unit forms stay on one line up to 100 columns, otherwise one operand per line.
- Causal depthwise convolution kernels in `bgdn` layers print as `(conv w_0 ... w_{K-1})` in oldest-to-newest order (`w_{K-1}` multiplies lag `0`, matching PyTorch `Conv1d`).

### Header and blocks

A listing opens with `(btga ...)`, `(hybrid ...)`, or `(bgdn ...)`, followed by `(embed ...)`, layer blocks `(L l btga ...)` or `(L l bgdn ...)` and optional `(L l mlp ...)`, and `(readout ...)`:

- `(n N)` — sequence length.
- `(readout last)` or `(readout all)` — predict at the final position only (the last layer's query/OV/MLP run at the last position only) or at every position.
- `causal` — enables causal masking (always set for `hybrid` and `bgdn`).
- `nope` — disables learned positional embeddings (always set for `hybrid` and `bgdn`, optional for `btga`).
- `(h H D)` — `H` heads of width `D` each (`H × D = d`).
- `(mlp M)` — `M` SwiGLU units per layer (`0` for MLP-free models).
- `(conv K)` — causal depthwise conv width (required for `hybrid` and `bgdn`).
- `(tok V)` or `val` — discrete vocabulary of size `V`, or a continuous scalar input.
- `(out C)` — number of output classes.
- `(d d)` — residual width.

Omitted unit forms take their defaults: zero read/write/conv vectors, `γ = 1`, `A_log = dt_bias = 0`, and identity routing `B_h = I` (row `c` defaults to `(k c)`).

### Execution semantics

Before every sublayer (`L l btga|bgdn`, `L l mlp`, and `readout`), the residual `r` is RMS-normalized to `r / ρ` where $\rho = \sqrt{\operatorname{mean}(r^2) + 10^{-6}}$. Pre-sublayer RMSNorm gains are folded directly into read vectors, and for `bgdn` layers `output_norm` is folded directly into OV writes.

#### Embeddings and readout

| Form | Computes |
|---|---|
| `(tok v vec)` | Adds `vec` at positions with discrete token `v` |
| `(val vec)` | Adds `x · vec` for continuous input `x` |
| `(bias vec)` | Adds constant `vec` at every position (continuous `hybrid`/`bgdn` NoPE models) |
| `(pos t vec)` | Adds `vec` at position `t` (when `nope` is absent) |
| `(out c read)` | Computes logit for class `c` from `r_final / ρ` |

#### `btga` layer: `(L l btga (h h ...))`

| Form | Computes |
|---|---|
| `(k c read)` | Key neuron `k_c = RMSNorm(SiLU(read · r̂))_c` (RMS over head's `D` channels) |
| `(q c read [γ] [route])` | Query neuron `q_c = γ · RMSNorm(SiLU(read · r̂))_c`; row `c` of `B_h` (`route` in `(k j)` basis, default `(k c)`) routes `q_c` into scores `S_{t,s} = (1/√D) Σ_{i,j} B_h[i,j] q_{t,i} k_{s,j}` |
| `(ov c gate v write)` | Adds `sigmoid(gate · r̂_t) · (Σ_s A_{t,s} · (v · r̂_s)) · write` to `r_t` |

#### `bgdn` layer: `(L l bgdn (h h ...))`

| Form | Computes |
|---|---|
| `(alpha read A_log dt_bias)` | Head decay `α_t = exp(-exp(A_log) · softplus(read · r̂_t + dt_bias)) ∈ (0, 1)` |
| `(beta read)` | Head update rate `β_t = 2 · sigmoid(read · r̂_t) ∈ (0, 2)` (allowing negative eigenvalues `1 - β_t`) |
| `(k c read (conv ...))` | Key neuron `k_c = L2Norm(SiLU(conv(read · r̂)))_c` (per-head L2 norm) |
| `(q c read (conv ...) [route])` | Query neuron `q_c = L2Norm(SiLU(conv(read · r̂)))_c`; `route` gives row `c` of `B_h` (`q_routed = q @ B_h`) |
| `(ov c gate v (conv ...) write)` | Value `v_c = SiLU(conv(v · r̂))`; delta-rule state `S_t = α_t S_{t-1} + β_t k_t (v_t - (α_t S_{t-1})^T k_t)^T`, readout `o_t = RMSNorm(S_t^T (q_routed_t / √D))`; adds `sigmoid(gate · r̂_t) · o_{t,c} · write` to `r_t` |

#### MLP layer: `(L l mlp ...)`

| Form | Computes |
|---|---|
| `(mlp c gate up write)` | Adds `SiLU(gate · r̂_t) · (up · r̂_t) · write` to `r_t` |

Form locations map directly to `unit_graph.py` unit names: `L0 K 0.3`, `L0 Q 0.3`, `L0 ALPHA 0`, `L0 BETA 0`, `L0 OV 0.3`, and `L0 MLP 5`.

---

## Gauges and the canonical frame

### Weight symmetries

Outputs are unchanged under:

1. **Residual rotation:** Rotating every residual read and write by the same orthogonal matrix `R` leaves `ρ` unchanged (leaving `B_h`, `γ`, `conv`, `A_log`, `dt_bias` fixed).
2. **Global residual scale:** Scaling all embeddings and writes together (exact up to `ε = 1e-6`).
3. **Per-unit rescaling:** Scaling `v` and `write` inversely on `btga` OV units, `up` and `write` inversely on MLP units, or `read` and `conv` inversely on `bgdn` `q`/`k`/`v` channels.
4. **Permutations:** Reordering heads, MLP units, OV units (with `v_conv`), or K/Q units (permuting `B_h`'s columns/rows accordingly).

### Choosing the canonical frame (`frame.py`)

The disassembler chooses an orthonormal frame purely from model structure:

1. **Measure on fixed inputs** (`frame.inputs(cfg)`, `n = 4096`) for unit-scale invariance.
2. **Build trace-1 channel matrices (`d × d`):**
   - **Writers:** Constant embedding mean (`one`), centered `token`/`x` and `pos`, and each layer's mixer (`L{l} btga` / `L{l} bgdn`) and MLP (`L{l} mlp`) second moments.
   - **Readers:** Each layer's `q` (weighted by `rms(q) · ‖B_h[i,:]‖`), `k` (weighted by `rms(k) · ‖B_h[:,j]‖`, floored at `1` for `bgdn` state updates), `bgdn` `alpha`/`beta` (weighted by `std(α)`, `std(β)`), OV `gate` and `v`, MLP `gate` and `up`, and `out`.
3. **Jointly diagonalize** via cyclic Jacobi sweeps (Cardoso–Souloumiac, numba-compiled), rotating a pair only when it raises the objective by `> 1e-7` so canonical listings are **idempotent**.
4. **Order and orient** slots by first writer (≥ 10% writer share), breaking ties by residual energy, and flip signs so mean (or skew) is positive.
5. **Comment each slot** with `; (d i)  w: ...  r: ...`.

---

## CLI, API, and interpreter

### Command line

```bash
tga-algzoo disasm runs/<run>/checkpoint.pt --out model.etaoin
tga-algzoo asm model.etaoin --task hist --out runs/<run>/assembled.pt
tga-algzoo circuit model.etaoin --task hist --out circuit.png
```

### Python API (`tga_algzoo.asm`, `tga_algzoo.frame`)

- `asm.parse(text)` / `asm.format_listing(lst)` — parse and pretty-print `Listing` objects.
- `asm.assemble(lst, task)` — build the exact `BTGATransformer`, `HybridTransformer`, or `BGDNTransformer` (`slot j` at coordinate `j`, folded norm gains set to `1`).
- `asm.disassemble(model, Q=None, *, x=None)` — convert a model to a `Listing` in the canonical frame or custom orthonormal frame `Q` (`Q = np.eye(d)` uses model coordinates).
- `asm.reframe(lst, Q)` — rotate an existing `Listing` into another orthonormal frame `Q`.
- `frame.slot_comments(lst, x)` / `frame.disassembly(model)` — generate slot comments or a full commented canonical listing.

### Interpreter (`asm.interpret`)

`asm.interpret(lst, x, *, ablate=None, patch=None, block=None, patch_B=None, patch_route=None, base=None, dtype=torch.float64)` runs a listing unit by unit and returns a `Run` (`logits`, lazy `units` and `writes`, `resid`, and `layers`).

Interventions used by `unit_graph.py` (supporting `k -> q -> ov -> mlp` circuit tracing):

- `ablate={unit: value}` — replace a unit's activation (`K`, `Q`, `ALPHA`, `BETA`, `OV`, `MLP`).
- `patch={(unit, side): {writer: write}}` — replace chosen residual writers for one read side (`k`, `q`, `a`, `b`, `gate`, `v`, `up`, or `("output", "read")`; propagates through causal conv on `bgdn` `k`/`q`/`v`).
- `patch_B={(l, h, i, j): value}` — override a single bilinear routing entry `B_h[i, j]` (used with `0.0` to score `K h.j -> Q h.i` edges).
- `patch_route={(l, h, c): pre_gate_o}` — override pre-gate routed output for one OV unit (used to score `Q / ALPHA / BETA -> OV` edges).
- `block={layer: mask}` — mask chosen `(query, key)` pairs before softmax on `btga` layers.
- `base=prev_run` — reuse all sites prior to the first site whose interventions differ.
