# etaoin: an assembly language for bTGA, Hybrid, and bGDN

**etaoin** is an exact, unit-by-unit assembly language for Bilinear Triply Gated Attention (`btga`), Hybrid (`hybrid`: `bgdn` on layers `0..L-2`, NoPE causal `btga` on layer `L-1`), and pure Bilinear Gated DeltaNet (`bgdn`) models, written as s-expressions in `.etaoin` files.

Because SiLU, the per-head normalizations, the causal depthwise convolutions, and the per-channel sigmoid output gates all act on one channel at a time, **K neurons, Q neurons, OV units, SwiGLU MLP units, and bGDN recurrence controls (`alpha`, `beta`)** each sit in a privileged basis and can be written as single lines without approximation. Inside each head, the bilinear routing matrix `B_h` wires Q neurons to K neurons (`q_h @ B_h`), making K and Q separate units that interact explicitly.

Its name comes from *etaoin shrdlu* — the first two columns of a Linotype keyboard and the namesake of Terry Winograd's SHRDLU. Here, **etaoin** sits next to the weights and [shrdlu](shrdlu.md) is the higher-level circuit language above it:

```text
python/rust  --transpiler-->  shrdlu  --compiler-->  etaoin  --assembler-->  weights
python/rust  <--detranspiler--  shrdlu  <--decompiler-- etaoin  <--simplifier--  etaoin  <--disassembler--  weights
```

- **Assembler, disassembler & interpreter** (`tga_algzoo/etaoin/asm.py`, `tga_algzoo/etaoin/interp.py`, `tga_algzoo/etaoin/frame.py`): pure notation changes and exact inverses — no idealizations.
- **Unit circuit graphs** (`tga_algzoo/analysis/unit_graph.py`, `tga_algzoo/models/figures.py`): greedy mean ablation and signed RelP causal path tracing laid out left-to-right as `k -> q -> ov -> mlp`.
- **Simplifier** ([simplifier.md](simplifier.md), `tga_algzoo/etaoin/simplify/`): bottom-up `etaoin → etaoin` pruning, snapping, and merging across `btga`, `hybrid`, and `bgdn`.
- **Compiler & decompiler** ([compiler.md](compiler.md), [decompiler.md](decompiler.md)): mechanistic translation between `etaoin` and `shrdlu`.
- **Transpiler & detranspiler** ([transpiler.md](transpiler.md), draft): translation between Python/Rust and `shrdlu`.

---

## A worked example

An illustrative 2-layer `hybrid` listing (`1` block of `2` layers: `L 0` `bgdn` + `L 1` `btga`, `n = 6`, `d = 4`, `2` heads of width `2`) exercising every `etaoin` form (`tests/test_asm.py` parses, assembles, and checks round-trip equivalence on this exact listing):

```scheme
(hybrid (n 6) (readout last) (blocks 1 2)
        (h 2 2) (mlp 2) (conv 4) val (out 6)
        (d 4))                   ; (d 0) one/bias, (d 1) x, (d 2) state, (d 3) score

(embed
  (val (d 1))
  (bias (* 2 (d 0))))

(L 0 attn
  (h 0
    (alpha (+ (* 0.5 (d 0)) (* -0.2 (d 1))) 1.2 -3.5)
    (beta (+ (* -1.5 (d 0)) (* 2 (d 1))))
    (k 0 (d 1) (conv 0 0 -0.5 1))
    (k 1 (+ (d 0) (* -0.5 (d 1))) (conv 0.25 0.5 0.75 1))
    (q 0 (d 0) (conv 0 0 0 1) (+ (* 0.9 (k 0)) (* -0.4 (k 1))))
    (q 1 (d 1) (conv 0 0 0.5 1))
    (ov 0 (* 2 (d 0)) (d 1) (conv 0 0 0 1) (d 2))
    (ov 1 (+ (d 0) (d 1)) (d 1) (conv 0 0 -1 1) (* 0.5 (d 3))))
  (h 1))

(L 0 mlp
  (mlp 0 (+ (* -1 (d 0)) (* 2 (d 2))) (d 1) (d 3))
  (mlp 1 (* -1 (d 2)) (d 0) (* 0.5 (d 3))))

(L 1 attn
  (h 0
    (k 0 (d 3))
    (k 1 (+ (d 1) (* -0.5 (d 2))))
    (q 0 (d 0) 2.5 (+ (* 1.2 (k 0)) (* -0.3 (k 1))))
    (q 1 (d 2) 0.8)
    (ov 0 (* 3 (d 0)) (d 1) (d 2))
    (ov 1 (+ (* 2 (d 0)) (d 3)) (d 2) (d 3)))
  (h 1))

(L 1 mlp
  (mlp 0 (d 3) (d 2) (d 3)))

(readout
  (out 0 (+ (* 2 (d 2)) (* -1 (d 3))))
  (out 1 (* 1.5 (d 3))))
```

Reading it top to bottom:

1. **Header & `embed`:** Declares a causal NoPE `hybrid` model with `(blocks 1 2)` (`1` block of `2` layers: `1` `bgdn` + `1` `btga`), `conv` width `4`, and continuous `val` input. Each position initializes to `x · (d 1) + 2 · (d 0)`, where `(bias ...)` keeps `|x|` visible after Layer 0 RMSNorm. Discrete / positional `btga` models instead use `(in v vec)` and `(pos t vec)` inside `(embed ...)`.
2. **`L 0 attn` (`bgdn`):** Head `0` declares its scalar recurrence controls (`alpha` with `A_log = 1.2`, `dt_bias = -3.5`, and `beta`), two `k` neurons and two `q` neurons with 4-tap causal conv kernels (oldest tap to lag `0`), and two gated `ov` units with `v_conv`. `q 0` explicitly routes across both keys via `B_0[0, :] = 0.9 (k 0) − 0.4 (k 1)`, while `q 1` omits its route and defaults to identity `(k 1)`. Empty `(h 1)` defaults to zero reads/writes and `B_1 = I`.
3. **`L 1 attn` (`btga`):** Head `0` uses separate `k` and `q` neurons without convolutions: `q 0` carries query gain `γ = 2.5` and bilinear routing `1.2 (k 0) − 0.3 (k 1)`, while `q 1` carries `γ = 0.8` and default identity routing `(k 1)`.
4. **MLPs & `readout`:** SwiGLU `(mlp c gate up write)` units act identically after either mixer; omitted units (like `mlp 1` in `L 1` and `out 2`–`out 5`) default to zero.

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
- `bidirectional` — disables causal masking on `btga` (all architectures default to causal).
- `ape` — enables learned absolute positional embeddings on `btga` (all architectures default to NoPE, leaving room for future schemes like `rope` or `alibi`).
- `(blocks B K)` — uniform block layout of `B` blocks × `K` layers (`L = B · K`) with banked depth-routed residuals (Block AttnRes) closing a bank every `K` layers. Each routed sublayer (`l > 0` attn, every `mlp`, and `readout`) takes `(router query (bias b0 ...))`, defaulting to uniform `query = 0`, `bias = 0` when omitted. On `hybrid` listings, each block consists of `K − 1` `bgdn` layers followed by `1` `btga` layer, so layer blocks print concisely as `(L l attn ...)` without repeating per-layer mixer tags.
- `(h H D)` — `H` heads of width `D` each (uniform across mixers). When `bgdn` and `btga` layers use different head geometries (such as `2×H / 0.5×D` bGDN), declare each mixer kind once in the header as `(bgdn H_g D_g) (btga H_a D_a)` (with `H × D` free to differ from `d`).
- `(mlp M)` — `M` SwiGLU units per layer (`0` for MLP-free models).
- `(conv K)` — causal depthwise conv width (required for `hybrid` and `bgdn`).
- `(in V)` or `val` — discrete vocabulary of size `V`, or a continuous scalar input.
- `(out C)` — number of output classes.
- `(d d)` — residual width.

Omitted unit forms take their defaults: zero read/write/conv vectors, uniform zero router `(router 0 (bias 0 ...))`, `γ = 1`, `A_log = dt_bias = 0`, and identity routing `B_h = I` (row `c` defaults to `(k c)`).

### Execution semantics

Before every sublayer (`L l btga|bgdn|attn`, `L l mlp`, and `readout`), the residual `r` is RMS-normalized to `r / ρ` where $\rho = \sqrt{\operatorname{mean}(r^2) + 10^{-6}}$. Pre-sublayer RMSNorm gains are folded directly into read vectors, per-branch scales (`branch_scale * attn_scale`, `branch_scale * mlp_scale`) and `bgdn` `output_norm` are folded directly into OV/MLP writes, and the readout width multiplier (`mup_ratio`) is folded directly into `readout`.

#### Embeddings and readout

| Form | Computes |
|---|---|
| `(in v vec)` | Adds `vec` at positions with discrete input token `v` |
| `(val vec)` | Adds `x · vec` for continuous input `x` |
| `(bias vec)` | Adds constant `vec` at every position (continuous `hybrid`/`bgdn` NoPE models) |
| `(pos t vec)` | Adds `vec` at position `t` (when `ape` is set) |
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
2. **Build trace-1 channel matrices (`d × d`), weighted by RelP (`relp.py`):**
   - **Writers:** Constant embedding mean (`one`), centered `token`/`x` and `pos`, and each layer's mixer (`L{l} btga` / `L{l} bgdn`) and MLP (`L{l} mlp`) unit writes weighted by RelP attribution (falling back to forward activation RMS when the readout is zero).
   - **Readers:** Each layer's `q`, `k`, `bgdn` `alpha`/`beta`, OV `gate` and `v`, MLP `gate` and `up` weighted by RelP attribution, plus `out`. Because RelP is strictly invariant under orthogonal residual rotations, dead or readout-orthogonal junk units drop out without twisting the frame.
3. **Jointly diagonalize** via cyclic Jacobi sweeps (Cardoso–Souloumiac, numba-compiled), rotating a pair only when it raises the objective by `> 1e-7` so canonical listings are **idempotent**.
4. **Order and orient** slots by first writer (≥ 10% writer share), breaking ties by residual energy, and flip signs so mean (or skew) is positive.
5. **Comment each slot** with `; (d i)  w: ...  r: ...`.

---

## CLI, API, and interpreter

### Command line

```bash
tga-algzoo disasm runs/<run>/checkpoint.pt --out model.etaoin
tga-algzoo simplify runs/<run>/checkpoint.pt --out clean.etaoin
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
