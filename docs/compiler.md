# Compiler (`shrdlu v4 → etaoin`)

*Implementation: `tga_algzoo/compile.py` (`compile_program`, `compile_file`, `verify_compiled`, `project_combine_targets`), lowering `btga`, `hybrid`, and `bgdn` [shrdlu v4](shrdlu.md) programs directly to exact [etaoin](etaoin.md) listings with multi-block `(blocks B K)` scheduling and Block AttnRes routers.*

The **compiler** translates a `shrdlu` v4 circuit program into a compact, naturalistic `etaoin` listing that runs directly in `asm.interpret` and assembles into a PyTorch model via `asm.assemble`:

```text
python/rust  --transpiler-->  shrdlu  --compiler-->  etaoin  --assembler-->  weights
python/rust  <--detranspiler--  shrdlu  <--decompiler-- etaoin  <--simplifier--  etaoin  <--disassembler--  weights
```

Compilation is **deterministic and zero-search**: it does not tune weights with SGD or search over candidate architectures. Instead, it expands v4 macros, analyzes input usage and equivalence classes, schedules multi-block DBC dependencies, allocates minimal residual width with Block AttnRes slot reuse, and lowers each circuit into compact unit-bank motifs matching simplified trained `btga` / `hybrid` / `bgdn` models.

---

## Compilation pipeline

```mermaid
flowchart LR
    A["prog.shrdlu"] --> B["1. Macro Expansion<br/>& Static Validation"]
    B --> C["2. Usage-Driven Input<br/>Representations"]
    C --> D["3. Multi-Block DBC<br/>Unit-Bank Lowering"]
    D --> E["4. Head Packing, Q/K Fusion,<br/>Block AttnRes & Calibration"]
    E --> F["model.etaoin"]
```

### 1. Macro expansion, typing, and zero-unit linear folding

Standard v4 macros (`cond`, `case`, `<>`, `<=`, `>=`, `or`, `min`, `abs`, `argmin`, `none?`, `cumsum`, `dot`, `one-hot`, `bin`, `cur-pos`, `cur-len`, `window`, `ngram?`, `prefix-sum`, `prefix-count`, `prefix-any?`, `prefix-parity`, `step-index`, `since`, `latch`, `latch~`, `ema`, `dict-lookup`, `mean`, `sum`, `frac`, `count`, `exists?`, `gather`, `lookup`, `lookup-last`, `argmax-of`, `max-of`, `rank`, `kth-largest`, `prev-same`, `window-argmax`, `ptr-hop`, `hist`, `count-of`, `mode`, `cdf`, `vote`, `->`, `in?`, `between?`) expand into core forms and pass `shrdlu.check_program`.

Zero-unit operations fold directly into downstream read vectors:
- Affine ops (`+`, `-`, `(* x c)`, `(/ x c)`, unary `-`, 1-arg `(+ v)`), casts (`real`, `int`), intrinsics (`len`, `domain`), `not`, `(vec ...)`, `(one-hot tok [C])`, `(cumsum v)`, constant `(ref v i)`, `(vote cond targets [w])`, `(div in p)` / `(% in p)` on discrete streams, and disjoint boolean combinations (`in?`, `or`).
- Nested `if` chains (from `cond`/`case`) returning distinct output classes emit a **0-MLP linear precedence readout**; `(bin x cutpoints)` with constant increasing cutpoints and `(since reset?)` emit **0-MLP concave piecewise-linear readouts**; final `(< a b)` on `(out 2)` (`majority`) emits a **0-MLP linear readout**.

### 2. Usage-driven input representations

Before lowering, `_analyze_input_usage` selects the minimal natural $O(1)$ geometry for `in` and `pos`:

- **Equivalence-class quotient (`embed`):** Automatically merges input tokens that no AST occurrence distinguishes (`since_zero` collapses `{1..3}` to 1 class; `flip_flop` collapses `{2..7}` to 1 class in a 3-class `(val, is_write)` layout with `d = 3`).
- **Direct Fourier circle embeddings:** When `in` is used solely inside modular addition `(% (+ ... ...) p)` (`modadd`), tokens embed directly onto 2 harmonics `(cos(2πk·in/p), sin(2πk·in/p))` (`4` slots for any `p`).
- **Binary hypercube `{-1, +1}^b` vs. simplex vs. Welch ETF:** Wide discrete lookup streams (`kv_overflow`, `hop4`, `hop8`, `reverse`) use `b = ceil(log2 V)` hypercube bits, giving `O(log V)` (`2b`) Q/K equality channels and `b` OV channels. Continuous-score `argmax-of` uses simplex or Welch ETF so soft attention averaging preserves argmax order.
- **Dead-input omission:** Unused `pos` under `ape` allocates 0 slots.

### 3. Multi-block DBC lowering & Block AttnRes routers

| `shrdlu` v4 mechanism | Compiled DBC realization |
|---|---|
| `(prev expr [k] [pad])`, linear lag combos, `(ngram? pat x)` | Lazy `bGDN` `q_conv`/`k_conv`/`v_conv` folding (0 extra layers); multi-tap conv linear filter (`v_conv`, 0 MLPs); 1-channel `bGDN` `K*V`/gate `ngram?` detector (0 MLPs); `ape` `gather` on `btga`. |
| `(prefix-parity pred)` / `(prefix-any? pred)` / `(since reset?)` | 1-layer `bGDN`: Householder `β = 2` reflection (`prefix-parity`), **0-MLP `bGDN` `output_norm`** (`prefix-any?`), and 0-MLP concave resetting counter (`since`). |
| `(scan decay val [init])` / `(scan~ ...)` / `(step-index)` | Exact-constant-reference `bGDN` linear/EMA scan (`S_ref(t) = βR` via 2-tap impulse conv, exact differential `SiLU(v) - SiLU(-v) = v`, scalar & `vec`); **0-MLP continuous monotonic `bGDN` clock** when `(step-index)` is used as an attention tie-breaker (`kv_overflow`), or telescoping ETF `pos` for `argmax`. |
| `(scan-dict decay key val [mode])` + `(ref d q [default])` | 1-layer `bGDN` with conv-aligned `(k, v, q)`, `'overwrite` (`β = 1`, simplex-packed `V - 1` OV channels), `'add`, `'flip` (`β = 2` Householder), dynamic `decay`/reset (`α_t`), composite 2-element `vec` keys, and `(case q ...)` remapping folded directly into `B_h` (0 MLPs). |
| `(scan-group group elem [init])` | `(mod+ p)` (Householder for `p = 2`, centered prefix-sum + bounded mod for `p >= 3`) and semidirect-product `bGDN` decomposition for non-Abelian `s3-mul` ($D_3$) and `d4-mul` ($D_4$). |
| `(attend (j) score val [default])` / `(attend~ ...)` + `(at j expr)` | Uniform 0-QK pooling; masked `(if pred score -inf)` + same-head OV match detector for `default`/`'none`; `O(log V)` hypercube equality; direct `Q --B_h--> K` bilinear/dot wires; 1 signed `B_h` matrix for `paired?` and arbitrary positional relations; anti-pointers `(- (attend (j) (- sc) ...))`; **0-QK gated OV** (`count-of`/`hist`) and **0-QK staggered-threshold gated OV** (`rank`/`2nd_argmax`); calibrated `1/√D_h` unit-temperature softmax for `attend~`. |
| Local math, `if` / `if~`, LM score scaling | Exact 2-unit SwiGLU `*`; 1-unit OV sigmoid `<~`; **1-unit `W_U`-null-space `ρ`-modulation** for final `(* scores conf)`; honest hole `(? ...)` lowers to typed zeros. |
| **Multi-block `(blocks B K)`** | `hybrid` automatically schedules arbitrary `bGDN` ↔ `bTGA` interleavings across `B` blocks of period `K >= 2` (or honors an explicit `(blocks B K)` header). |
| **Block AttnRes routers** | **Static overwrite routers** `(router 0 (bias -15 ... 15))` give 0-unit, 0-interference full-width slot reuse across layers (`reverse`, `hop4`, `hop8` stays constant `d = 10`). **Dynamic routers** `(router q b)` select banks dynamically in 0 MLPs (`flip_flop` runs in `d = 3`, 1 OV channel, 0 MLPs). |

### 4. Finalization: head packing, Q/K fusion, slot packing, and calibration

1. **Compatible head packing (`_merge_compatible_heads`):** Merges `bTGA` and compatible `bGDN` heads sharing identical kernels.
2. **Within-head Q/K fusion (`_fuse_head_qk`):** Deduplicates identical Q/K read vectors and folds combined weights into `B_h`.
3. **Liveness & Block AttnRes slot packing (`_pack_residual_slots`):** Eliminates dead slots and reuses physical slots via static overwrite routers (when safe) or margin-bounded readout coalescing.
4. **Independent per-mixer geometry & exact `RMSNorm` calibration:** Emits minimal `d = packed_d` with independent `(H_btga, D_btga)` and `(H_bgdn, D_bgdn)`, compensating every layer and deferred `W_U`-null-space `ρ`-modulation unit for exact pre-sublayer `ρ` and `bGDN` `1/√D`.

---

## Python API

```python
from tga_algzoo import asm, compile as shrdlu_compile

src = """
(hybrid (n 13) (in 8) (out 4) (readout last)
  (define k (prev in 2))
  (define v (prev in 1))
  (ref (scan-dict 1 (if (< k 4) k 'none) (- v 4)) in))
"""
lst = shrdlu_compile.compile_program(src)
metrics = shrdlu_compile.verify_compiled(src, lst)     # {"agree": 1.0}
model = asm.assemble(lst, task="kv_overwrite")

# Compile directly from a `.shrdlu` file:
lst_from_file = shrdlu_compile.compile_file("program.shrdlu")

# Project sparse `(vote ...)` target boosts onto a fixed/tied unembedding matrix W_U:
w_resid = shrdlu_compile.project_combine_targets(W_U, targets=[42, 99], weight=1.5)
```
