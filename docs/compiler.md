# Compiler (`shrdlu v4 → etaoin`)

*Implementation: `tga_algzoo/shrdlu/compile/` (`ir.py`, `alloc.py`, `lower.py`, `scans.py`, `attend.py`, `passes.py`, `__init__.py`; `compile_program`, `compile_file`, `verify_compiled`, `project_combine_targets`), lowering `btga`, `hybrid`, and `bgdn` [shrdlu v4](shrdlu.md) programs directly to exact [etaoin](etaoin.md) listings with multi-block `(blocks B K)` scheduling and Block AttnRes routers.*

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
- Affine ops (`+`, `-`, `(* x c)`, `(/ x c)`, unary `-`, 1-arg `(+ v)`), casts (`real`, `int`), intrinsics (`len`, `domain`), `not`, `(vec ...)`, `(one-hot tok [C])`, `(cumsum v)`, constant `(ref v i)`, `(vote cond targets [w])`, `(div in p)` / `(% in p)` on discrete streams, power-of-2 hypercube MSB comparisons (`(< k 2^m)`), and disjoint boolean combinations (`in?`, `or`).
- Nested `if` chains (from `cond`/`case`) returning distinct output classes emit a **0-MLP linear precedence readout** (with a 1-unit zero-cancellation `SiLU(au)*(au)` MLP for integer equality `(= d 0)`); `(bin x cutpoints)` with constant **or dynamic non-decreasing** cutpoints (e.g. `(* (cdf in) n)` in `sort`) and `(since reset?)` emit **0-MLP concave piecewise-linear readouts**; final `(< a b)` on `(out 2)` (`majority`) emits a **0-MLP linear readout**; and `(prev-same s pos 'none)` emits a **0-MLP linear `'none` logit** `(M_win + 0.5) + (fetched_pos - pos)`.

### 2. Usage-driven input representations

Before lowering, `_analyze_input_usage` selects the minimal natural $O(1)$ geometry for `in`, `x`, and `pos`:

- **Low-drift scalar value embedding (`VAL_EMBED_AMP = 0.04`):** Keeps per-token `RMS(r)` uniform across `x^2` so continuous comparisons, `argoutlier`, `2nd_argmax`, `argmedian`, `median`, `running_max`, and `rank` avoid RMSNorm scale drift.
- **Equivalence-class quotient (`embed`):** Automatically merges input tokens that no AST occurrence distinguishes (`since_zero` collapses `{1..3}` to 1 class; `flip_flop` collapses `{2..7}` to 1 class in a 3-class `(val, is_write)` layout with `d = 3`).
- **Direct single-harmonic Fourier circle & 2D group embeddings:** Modular addition (`modadd`) embeds directly onto `(cos(2π·in/p), sin(2π·in/p))` (`2` slots for any `p`); non-Abelian group scans (`s3-mul`, `d4-mul`) embed directly onto 2D `(f_t, signed_u_t)`.
- **2D unit circle `S^1`, binary hypercube `{-1, +1}^b`, and Thomson spherical codes:**
  - `pos` uses the 2D unit circle `(cos θ_t, sin θ_t)` (`2` slots, `2` OVs) for both bijective permutations (`reverse`, `rotate`) and value-only `pos` (`argoutlier`, `2nd_argmax`, `n <= 16`), and `b = ceil(log2 n)` binary hypercube bits when used in general positional relations (`window_argmax`, `prev_same`, `hopK`).
  - Lookup-only `in` uses binary hypercube `{-1, +1}^b` (`4 <= V < 12`: `kv_overwrite`, `induction`, `reverse`, `hopK`), 2D circle `S^1` (`12 <= V <= 24`: `kv_overflow`), or Thomson `S^{m-1}` codes (`V > 24`).
  - Causal `count_prev` embeds `pos` directly as RMSNorm-precompensated `logit((t+1)/(n+1))` in 1 slot.
- **Dead-input omission & anchor dropping:** Unused `pos` under `ape` allocates 0 slots, and unused `slot 0` anchor is dropped whenever non-anchor embeddings have constant positive norm (`reverse`, `hop2`/`4`/`8`).

### 3. Multi-block DBC lowering & Block AttnRes routers

| `shrdlu` v4 mechanism | Compiled DBC realization |
|---|---|
| `(prev expr [k] [pad])`, linear lag combos, `(ngram? pat x)` | Lazy `bGDN` `q_conv`/`k_conv`/`v_conv` folding (0 extra layers); compact **`O(d)` residual-basis `bGDN` shift** (constant-norm or low-rank, never `O(V)`); multi-tap `v_conv` linear filter (0 MLPs); norm-referenced 1-channel `bGDN` `ngram?` detector (0 MLPs); `ape` `gather` on `btga`. |
| `(prefix-parity pred)` / `(prefix-any? pred)` / `(since reset?)` | 1-layer `bGDN`: Householder `β = 2` reflection (`prefix-parity`), **0-MLP causal `bTGA` `(prefix-any? (< d c))`** (`dyck`, 0 L0 MLPs) or `bGDN` `output_norm` (`prefix-any?`), and 0-MLP concave resetting counter (`since`). |
| `(scan decay val [init])` / `(scan~ ...)` / `(step-index)` | Exact-constant-reference `bGDN` linear/EMA scan (`S_ref(t) = βR` via 2-tap impulse conv, exact single-OV or differential `SiLU(v) - SiLU(-v) = v`); **1-head `bGDN` 2D unit-circle positional curve** `P[t] ∈ S^1` (`2` OVs, 0 MLPs, `argmax`), or anchor-free monotonic clock (`kv_overflow`). |
| `(scan-dict decay key val [mode])` + `(ref d q [default])` | 1-layer `bGDN` with conv-aligned `(k, v, q)`, binary hypercube `in` with 1-channel exact one-hot `SiLU(18*(dot(bit, C[c]) - (b - 1)))`, **exact symmetric `{-0.25, +0.25}^b` SiLU values** (`b = ceil(log2 V_out)` OVs, constant norm → `{-1, +1}^b`, zero on `'none`), 0-MLP composite hypercube keys, `'add`, `'flip` (`β = 2`), dynamic `decay`/reset (`α_t`), and `case` folded into `B_h`. |
| `(scan-group group elem [init])` | `(mod+ p)` (Householder for `p = 2`, centered prefix-sum + bounded mod for `p >= 3`) and semidirect-product `bGDN` decomposition for `s3-mul` / `d4-mul` with **1-MLP high-bias multiply** and **idle-`bTGA` 1-OV sigmoid step offloading** (`s3_compose: L=3, d=6, u=14, mlp=1`). |
| `(attend (j) score val [default])` / `(attend~ ...)` + `(at j expr)` | Uniform 0-QK pooling; masked `(if pred score -inf)` with **masked `pos_M` pruning** (zeroing & shifting `pos_inner_sc` off `pos_pred`, pruning `q 0`) and **0-MLP linear `out_none`** (`prev_same`); small-α signed SiLU `O(log V)` hypercube & `S^1` equality; direct `Q --B_h--> K` bilinear wires; 2-layer/3-layer 0-MLP `x_max`-masked peeling (`kth-largest 2/3`, `argmedian`, `median`); 0-QK gated OV (`hist`, `count_prev`, `sort`); `B = 8` (`b = 3` bits) coarse-to-fine quantile-binned `rank` (`4` MLPs); calibrated `1/√D_h` unit-temperature softmax for `attend~`. |
| Local math, `if` / `if~`, LM score scaling | **High-bias 1-MLP bilinear multiply** `SiLU(c + a) * b` (`c = 14.0`, giving 4-MLP Karatsuba on `modadd` and 1-MLP sign-flip on `s3_compose`); exact 2-unit SwiGLU `*` for unbounded reals; 1-OV sigmoid `<~`; **1-unit `W_U`-null-space `ρ`-modulation** for final `(* scores conf)`; honest hole `(? ...)` lowers to typed zeros. |
| **Multi-block `(blocks B K)` & Block AttnRes** | Automatic `(blocks B K)` scheduling on `hybrid` and per-layer `K = 1` blocks on multi-layer `btga`. **Static overwrite routers** (`reverse`, `hopK`, `argmax`, `kv_overwrite`, `kv_overflow`, `modadd`, `argoutlier`, `2nd_argmax`), **partial-bank dropping** (`[0, -15, 0]` on `L1 mlp` & `readout` keeping `bank_0` live for `rank`), and **dynamic routers** (`flip_flop`: `d = 3`, `1` OV, `0` MLPs). |

### 4. Finalization: head packing, Z-transform merging, Q/K fusion, slot packing, and calibration

1. **Compatible head packing & Z-transform inverse-filter merge (`_merge_compatible_heads`):** Merges identical-kernel heads and folds stateless lag-`k` spherical-code `bGDN` shifts (`(prev in)`) into an existing constant-decay (`r = 1 - β`) `bGDN` head via the exact Z-transform inverse filter `v_conv = [..., -r, +1, ...]` (`kv_overflow: H = 2, u = 14`).
2. **Within-head Q/K fusion & dead-unit pruning (`_fuse_head_qk`, `_prune_dead_units`):** Deduplicates identical Q/K read vectors, folds weights into `B_h`, and prunes zero-write units and unused non-reference Q/K channels.
3. **Liveness & Block AttnRes slot packing (`_pack_residual_slots`):**
   - **Static overwrite readout reuse:** Final-block readout slots overwrite `bank_0` with zero interference.
   - **High-gain dead `bank_0` reuse:** Intermediate discrete/hypercube layer outputs reuse dead `bank_0` slots at `w = 15.0` while dropping intermediate banks `1..l-1` via `attn_router` (`hop4`/`hop8`/`hopK` stay at constant `d = 6`).
   - **Partial-bank dropping:** Reuses dead intermediate banks `b_old >= 1` while keeping `bank_0` live by dropping `b_old` via `-15.0` bias on `mlp_router` and `readout_router` (`rank: d = 9`).
   - **Integer-margin & partial-group coalescing:** Coalesces integer-margin (`margin >= 0.5`) and low-sensitivity readout slots into dead `bank_0` slots (`hist: d = 4`, `count_prev: d = 5`, `sort: d = 5`, `prev_same: d = 7`, `dyck: d = 4`).
4. **Independent per-mixer geometry & exact `RMSNorm` calibration:** Emits minimal `d = packed_d` with independent `(H_btga, D_btga)` and `(H_bgdn, D_bgdn)`, compensating every layer (using active-bank `r_sq` under high-gain reuse and excluding small writes) and deferred `W_U`-null-space `ρ`-modulation units for exact `RMSNorm` and `bGDN` `1/√D`.

---

## 25-task Compiler v4 benchmark (`n = 4096`, float32 `asm.interpret` & `asm.assemble`)

Every task below compiles deterministically from `shrdlu v4` to `.etaoin`, round-trips through `asm.parse`, matches `asm.assemble` PyTorch execution (`torch.allclose` & exact `argmax` equality), and uses **0 search**:

| Task | Arch | `L` | `d` | `H` | Units (`u`) | OV | MLP | `B` nnz | Accuracy / $R^2$ (`n=4096`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prefix_parity` | `hybrid` | 2 | 3 | 1 | 3 | 1 | 0 | 1 | 1.0000 |
| `flip_flop` | `hybrid` | 2 | 3 | 1 | 3 | 1 | 0 | 1 | 1.0000 |
| `since_zero` | `hybrid` | 2 | 4 | 1 | 4 | 2 | 0 | 1 | 1.0000 |
| `dyck` | `hybrid` | 2 | 4 | 2 | 9 | 3 | 1 | 2 | 1.0000 |
| `kv_overwrite` | `hybrid` | 2 | 4 | 1 | 10 | 2 | 0 | 4 | 1.0000 |
| `induction` | `hybrid` | 2 | 5 | 1 | 10 | 2 | 0 | 4 | 1.0000 |
| `kv_overflow` | `hybrid` | 2 | 6 | 2 | 14 | 6 | 0 | 4 | 1.0000 |
| `argmax` | `hybrid` | 2 | 4 | 2 | 9 | 4 | 0 | 2 | 0.9998 |
| `running_max` | `hybrid` | 2 | 3 | 1 | 4 | 1 | 0 | 1 | 1.0000 ($R^2$) |
| `mode` | `hybrid` | 2 | 4 | 1 | 3 | 3 | 0 | 0 | 1.0000 |
| `s3_compose` | `hybrid` | 3 | 6 | 3 | 14 | 9 | 1 | 2 | 1.0000 |
| `hist` | `btga` | 1 | 4 | 1 | 4 | 4 | 0 | 0 | 1.0000 |
| `count_prev` | `btga` | 1 | 5 | 1 | 4 | 4 | 0 | 0 | 1.0000 |
| `argoutlier` | `btga` | 2 | 5 | 2 | 7 | 3 | 0 | 2 | 1.0000 |
| `2nd_argmax` | `btga` | 2 | 5 | 2 | 10 | 3 | 0 | 3 | 0.9976 |
| `window_argmax` | `btga` | 1 | 5 | 1 | 21 | 3 | 0 | 22 | 1.0000 |
| `reverse` | `btga` | 1 | 5 | 1 | 7 | 3 | 0 | 2 | 1.0000 |
| `hop2` | `btga` | 1 | 6 | 1 | 9 | 3 | 0 | 3 | 1.0000 |
| `hop4` | `btga` | 2 | 6 | 2 | 18 | 6 | 0 | 6 | 1.0000 |
| `hop8` | `btga` | 3 | 6 | 3 | 27 | 9 | 0 | 9 | 1.0000 |
| `sort` | `btga` | 1 | 5 | 1 | 3 | 3 | 0 | 0 | 1.0000 |
| `modadd` | `btga` | 1 | 6 | 1 | 8 | 2 | 4 | 1 | 1.0000 |
| `majority` | `btga` | 1 | 3 | 1 | 1 | 1 | 0 | 0 | 1.0000 |
| `rank` | `btga` | 2 | 9 | 4 | 44 | 24 | 4 | 8 | 0.9933 |
| `prev_same` | `btga` | 1 | 7 | 1 | 18 | 3 | 0 | 17 | 1.0000 |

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
