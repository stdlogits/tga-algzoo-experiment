# Compiler (`shrdlu → etaoin`)

*Implementation: `tga_algzoo/compile.py` (`compile_program`, `project_combine_targets`), lowering `btga`, `hybrid`, and `bgdn` [shrdlu](shrdlu.md) programs directly to exact [etaoin](etaoin.md) listings.*

The **compiler** translates a `shrdlu` circuit program into a compact, naturalistic `etaoin` listing that assembles directly into a working PyTorch model via `asm.assemble`:

```text
python/rust  --transpiler-->  shrdlu  --compiler-->  etaoin  --assembler-->  weights
python/rust  <--detranspiler--  shrdlu  <--decompiler-- etaoin  <--simplifier--  etaoin  <--disassembler--  weights
```

Compilation is **deterministic and zero-search**: it does not tune weights with SGD or search over candidate architectures. Instead, it expands macros, schedules data dependencies into minimal layers, allocates a superposed residual stream with live-range slot reuse, and lowers each circuit into the same compact unit-bank motifs that simplified trained `btga` / `hybrid` / `bgdn` models learn.

Exact `etaoin → shrdlu → etaoin` identity round-tripping is not required: decompiling a trained model and recompiling its `shrdlu` program acts as higher-order structural simplification, often emitting a smaller, cleaner listing than local `etaoin → etaoin` pruning.

---

## Compilation pipeline

```mermaid
flowchart LR
    A["prog.shrdlu"] --> B["1. Macro Expansion<br/>& Type/Range Analysis"]
    B --> C["2. Superposed Embedding<br/>& Live-Range Slot Allocator"]
    C --> D["3. Algebraic & Trained-Model<br/>Lowering Passes"]
    D --> E["4. Head Packing, Q/K Fusion<br/>& RMSNorm Calibration"]
    E --> F["model.etaoin"]
```

### 1. Macro expansion, typing, and zero-unit linear folding

Standard `shrdlu` macros (`diff`, `prefix-sum`, `step-index`, `reset-count`, `latch`, `latch~`, `mean`, `frac`, `hist-of`, `quantize`, `gather`, `exists?`, `prefix-or`, `in?`, `attend`, `first-where`, `last-where`, `argmax-of`, `max-of`, `sq`, `even?`, `odd?`, etc.) expand into core forms. The compiler then tracks each `LinearStream`'s structural type (`real`, `bool`, `enum`, `pos`, `vec`, `logits`), active domain, and `(layer_ready, sublayer_ready)` schedule:

- **0-unit linear operations:** `+`, `-`, `(* s c)`, `(/ s c)`, `not`, `(one-hot s)`, `(cumsum-vec v)`, constant `(vec-ref v i)`, and pure functions of `pos` (when `pos_embed` is present) consume **zero** attention or MLP units — they fold directly into downstream read vectors.
- **Disjoint boolean sums (`in?`, `or`):** On discrete streams, membership predicates like `(in? in (2 5))` or disjoint `or`s sum the corresponding simplex/one-hot basis vectors in **0 units** rather than allocating MLP threshold cascades.
- **Lazy lag folding (`shift`):** On `hybrid`/`bgdn`, `(shift k expr)` stays lazy whenever its consumer is a `bGDN` head (`kv-store`, `kv-get`, or multi-tap `v_conv`), folding directly into `k_conv` / `q_conv` / `v_conv` taps with 0 extra layers.

### 2. Residual-stream geometry: natural norms, superposition, and dead-slot reuse

Real trained models never inflate a giant anchor coordinate (`12×` norm spike) or waste one orthogonal residual slot per temporary variable. The compiler mirrors that directly:

- **Natural $O(1)$ embedding geometry (`_etf_frame`):** Discrete `in` and `pos` embeddings are packed onto unit-norm equiangular tight frames (Welch/ETF superposition when the number of symbols exceeds the base width, simplex otherwise) alongside a natural unit anchor slot `one_slot`, keeping pre-sublayer RMSNorm $\rho = O(1)$.
- **Always-on superposition & $M > d$ `cond` packing:** Mutually exclusive multi-branch `cond` / `case` outputs (`≥ 4` branches) pack into a Welch/ETF superposed output frame (`_emit_step_mlp_vec`), compressing residual width well below naive orthogonal one-hot allocation.
- **Live-range slot allocator:** Tracks last-use AST liveness across expressions and reuses dead residual slots across non-overlapping layers, keeping `d` close to the problem's true bottleneck width.

### 3. Trained-model-inspired lowering passes

Each `shrdlu` primitive lowers to the compact unit motif observed in simplified trained models:

| `shrdlu` motif | Compiled realization |
|---|---|
| `uniform` pooling (`mean`, `frac`, `hist-of`, `mean (one-hot in)`) | **0 Q/K channels**, `bTGA` uniform OV bundle (`hist` / `since_zero` use concave piecewise-linear readouts with **0 MLPs**) |
| Local discrete threshold at `attn` (`(< a b)` on `btga`) | **1 constant-`v` OV sigmoid unit** (`_emit_const_v_ov_step`): 0 Q/K, 0 MLPs, half a layer shallower than an MLP threshold |
| Multi-tap lag linear combo (`(- x (shift 1 x))` on `bgdn`/`hybrid`) | **1 stateless `K`-tap `bGDN` `v_conv` head** (`_try_compile_bgdn_conv_linear`), 0 MLPs |
| Hard boolean latch (`(accum (if w 0 1) (if w v 0))`) | **1-channel `RMSNorm_D` `bGDN` latch**: `α = 0` on write, `α = 1` on hold, **1 OV channel, 0 MLPs** |
| Associative map (`kv-store` / `kv-get`) | **1 `bGDN` layer** with `β ≈ 1` overwrite, conv-aligned `(k, v, q)`, `B_h` bijection, and **simplex-packed `V_out - 1` OV channels** |
| Parity / finite group (`toggle`, `scan-group`) | **1 `bGDN` layer** with negative-eigenvalue Householder reflection (`α = 1, β = 2`) |
| Attention routing (`=`, `<>`, `<`, `where`, `lex`, `steer`, `=~`, `rank~`) | `bTGA` separate Q/K banks wired via `B_h`; `-select`/`-select~` negate score and write |
| Local nonlinearities (`abs`, `min`, `max`, `(* a b)`, `xor`, `bin`, `cond`, `(% (+ a b) p)`) | 1–4 SwiGLU MLP units (`(% (+ a b) p)` uses $O(K)$ Fourier clock quadrature instead of $O(p^2)$ lookup) |
| Probabilistic readout (`combine`, `scale-temp`) | Sparse readout writes (or `project_combine_targets(W_U, targets, weight)` for fixed/tied `W_U`); `scale-temp` emits 1 `W_U`-null-space MLP unit |

### 4. Finalization: head packing, Q/K fusion, and RMSNorm calibration

Before emitting the `Listing`, `_finalize` runs three exact structural optimizations:
1. **Compatible head packing (`_merge_compatible_heads`):** Merges `bTGA` heads sharing identical `(q_reads, k_reads, gammas, B_entries)` (especially `uniform` 0-QK / constant-`v` OV heads) and compatible non-`RMSNorm_D`-coupled `bGDN` heads into fewer heads.
2. **Within-head Q/K channel fusion (`_fuse_head_qk`):** Deduplicates identical Q or K read vectors inside each head and folds their combined coefficients directly into `B_h`, shrinking `Q`/`K` unit counts without changing attention scores.
3. **Exact `RMSNorm` / `rho` calibration:** Compensates each layer's read scales for the exact pre-sublayer `ρ` (and `bGDN` `RMSNorm_D` scale `1/√D`) so compiled programs match `shrdlu.eval_program` cleanly out of the box.

---

## Python API

```python
from tga_algzoo import asm, compile as shrdlu_compile, shrdlu

src = """
(hybrid (n 13) (in 8) (out 4) (readout last) causal nope
  (define k (shift 2 in))
  (define v (shift 1 in))
  (kv-get (kv-store (if (< k 4) k 'none) (- v 4)) in))
"""
lst = shrdlu_compile.compile_program(src)
model = asm.assemble(lst, task="kv_overwrite")

# Project sparse `(combine ...)` target boosts onto a fixed/tied unembedding matrix W_U:
w_resid = shrdlu_compile.project_combine_targets(W_U, targets=[42, 99], weight=1.5)
```
