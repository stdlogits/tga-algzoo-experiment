# shrdlu: a circuit language for bTGA, Hybrid, and bGDN (v3 draft)

**shrdlu** is a Scheme-like symbolic language for expressing what a model computes, one **circuit** at a time. It sits above [etaoin](etaoin.md) (exact, unit-by-unit assembly for `btga`, `hybrid`, and `bgdn`) and is co-designed with the simplifier, compiler, and decompiler:

```text
shrdlu  --compiler-->   etaoin  --assembler-->        weights
shrdlu  <--decompiler-- etaoin  <--simplifier-- etaoin  <--disassembler-- weights
```

Programs open with their target architecture — `(btga ...)`, `(hybrid ...)`, or `(bgdn ...)` — matching `etaoin`. The simplifier (`tga_algzoo/simplify.py`) and unit circuit tracer (`tga_algzoo/unit_graph.py`) work across all three architectures; the compiler and decompiler (`docs/decompiler.md`) are not yet built. This v3 draft is grounded in an empirical survey of hundreds of simplified `btga` and `hybrid` models across ARC's AlgZoo twins and the 75-cell algorithmic census (`d = 2` through `d = 128`, including bilinear `B_h` routing, causal convolutions, delta-rule associative memory, negative-eigenvalue state transitions, and NoPE position synthesis), and is aimed at scaling to ~300M-parameter models.

---

## Design principles

Earlier iterations exposed three failure modes that v3 is built to avoid:

- **Not opaque vectors (v0):** dumping fitted matrices, dense logit vectors, raw RNN state transition matrices, or lookup tables just reimplements the neural network. Every shrdlu form is a structured, interpretable symbolic operation, with an explicit hole `(?)` for anything that cannot be read.
- **Not head-centric or search-based (v1):** in `bTGA` and `bGDN`, elementwise SiLU, per-head norms, depthwise causal convs, per-channel sigmoid output gates, and per-head recurrence controls (`alpha`, `beta`) make individual **K neurons, Q neurons (wired to K via `B_h`), OV units, SwiGLU MLP units, and `alpha`/`beta` controls** privileged. A single head routinely mixes unrelated factors or splits OV channels into distinct jobs, while one logical circuit routinely spans multiple heads. Compilation and decompilation must be **mechanistic translations**, not program search.
- **Not unit-by-unit assembly (v2):** writing one line per unit reproduces `etaoin`. A logical match (`pos == ptr`), proximity kernel (`x_q ≈ x_k`), associative KV table, Householder sign-flip, or class decoder is realized by a *cooperating bank of units*, and should read as one expression.

From these follow four rules:

1. **Firmly at the circuit layer:** shrdlu expresses *what* each circuit computes over typed streams — above layers, heads, units, and residual slots. Hardware provenance (which `etaoin` units implement a circuit) belongs in tooling/sidecars for verification, not in shrdlu syntax.
2. **Hard vs. soft marked in the symbol itself:** hard (sharp, exact) operations are unadorned (`select`, `=`, `<>`, `<`, `>`, `when`, `accum`, `latch`, `kv-store`, `toggle`); soft operations carry a **`~` suffix** (`select~`, `=~`, `<>~`, `<~`, `>~`, `ema~`, `accum~`, `latch~`, `rank~`, `max~`, `prefix-or~`), and anti-pointer polarity carries a **`-` prefix** (`-select`, `-select~`). Hard is ideal; soft primitives are allowed where a mechanism genuinely depends on softness, but every `~` primitive is a named mathematical kernel/estimator with 0–1 scalar parameters — never a raw neuron activation (`silu`, `sigmoid`, `rmsnorm`), lookup table, or dense weight matrix — and every lifted circuit must strictly compress the degrees of freedom of the `etaoin` unit bank it replaces (anything that does not compress stays in `(?)`).
3. **Few primitives, many macros — with an efficiency rule:** an interpretable circuit earns its own primitive if `bTGA` or `bGDN` can implement it **strictly more efficiently** (fewer layers or asymptotically fewer units) than naively stacking other primitives. Everything else is a Scheme macro.
4. **Scheme-like syntax:** uniform s-expressions (`define`, `let`, `let*`, `lambda`, `if`, `cond`, `case`, word booleans `not`/`and`/`or`/`xor`, chained `<`/`<=`/`>`/`>=`, predicates ending in `?`, no keyword arguments), sharing `asm.py`'s s-expression reader with `etaoin`.

---

## Worked examples

Each example reflects the actual circuit discovered by simplified trained `btga` and `hybrid` models in this repository.

### `bGDN` & `hybrid` circuits (NoPE, causal)

**Prefix parity (`prefix_parity`, `hybrid` `d = 8`, 6 simplified units, L1 dead)** — 1-layer negative-eigenvalue Householder reflection (`α = 1`, `β = 2` on `tok = 1`) with head `RMSNorm_D` normalizing the single OV channel to exact `±2`:
```scheme
(hybrid (n 8) (in 2) (out 2) (readout all) causal nope
  (toggle (= in 1) #f))
```

**Flip-flop latch (`flip_flop`, `hybrid` `d = 8`, 6 simplified units)** — L0 `bGDN` hard-resets (`α = 0, β = 2`) on write tokens `{0, 1}` and holds (`α = 1, β = 0`) on ignore tokens `{2..7}`:
```scheme
(hybrid (n 8) (in 8) (out 3) (readout all) causal nope
  (latch (< in 2) in 'none))
```

**Steps since zero (`since_zero`, `hybrid` `d = 8`, 26 simplified units)** — resetting causal accumulator (`α = 0` on `tok = 0`, `α = 1` otherwise):
```scheme
(hybrid (n 8) (in 4) (out 9) (readout all) causal nope
  (reset-count (= in 0)))             ; expands to (accum (if (= in 0) 0 1) (if (= in 0) 0 1))
```

**Associative KV overwrite (`kv_overwrite`, `hybrid` `d = 32`, 16 simplified units, L1 dead)** — solved in **1 layer of `bGDN`**: causal conv aligns `(key, val)` via `k_conv` at lag 2 and `v_conv` at lag 1, delta-rule `β ≈ 1` overwrites old entries, and a 4-wire `B_h` bijection reads out at lag 0:
```scheme
(hybrid (n 13) (in 8) (out 4) (readout last) causal nope
  (define k (shift 2 in))
  (define v (shift 1 in))
  (kv-get (kv-store (if (< k 4) k 'none) (- v 4)) in))
```

**Associative KV overflow (`kv_overflow`, `hybrid` `d = 8`, 40 simplified units, L0 + L1)** — when 10 pairs overflow `bGDN`'s `D = 4` state capacity, L0 `bGDN` collapses its recurrence (`α ≈ 0`) into a pure lag-1 `v_conv` shift and hands off exact content-addressed retrieval to L1 `bTGA`:
```scheme
(hybrid (n 21) (in 20) (out 10) (readout last) causal nope
  (define prev-k (shift 1 in))
  (- (fetch (select (= in (key prev-k))) in) 10))
```

**1-layer induction (`induction`, `hybrid` `d = 32`, L1 dead)** — causal conv replaces the previous-token head, writing `(shift 1 in) -> tok` directly into `bGDN`'s associative state and querying with `in` in 1 layer:
```scheme
(hybrid (n 6) (in 4) (out 5) (readout all) causal nope
  (kv-get (kv-store (shift 1 in) in) in 'none))
```

**NoPE argmax (`argmax`, `hybrid` `d = 8`, 45 simplified units)** — without positional embeddings, L0 `bGDN` synthesizes `pos` from scratch (`step-index`), and L1 `bTGA` attends sharply to `argmax(x)` (`0.99` weight) to fetch it:
```scheme
(hybrid (n 8) val (out 8) (readout last) causal nope
  (define pos (step-index))
  (fetch (select (key x)) pos))
```

**Running maximum (`running_max`, `hybrid` `d = 8`, 57 simplified units)** — L0 `bGDN` runs a salience-gated soft latch (`latch~`, dropping `α` and spiking `β` on large `x`) feeding L1 `bTGA`'s sharp key-only selection:
```scheme
(hybrid (n 8) val (out 1) (readout all) causal nope
  (define base (latch~ (max 0 x) x))
  (fetch (select (key (- x base))) x))
```

**Non-Abelian group composition (`s3_compose`, `hybrid` `d = 32`)** — L0 `bGDN` composes $S_3$ permutations via near-Householder reflections (`β ∈ [1.70, 2.00]` across all 6 group elements):
```scheme
(hybrid (n 8) (in 6) (out 6) (readout all) causal nope
  (scan-group s3-mul in))
```

### `bTGA` circuits (non-causal & causal, learned `pos`)

**Histogram (`hist`, `btga` `d = 8`, 23 simplified units)** — `V` gated uniform-OV units fuse counting and selection, followed by a scalar bin bank:
```scheme
(btga (n 6) (in 4) (out 7) (readout all)
  (define freq (hist-of in))
  (quantize (* freq n) 6))             ; expands to (bin (* freq n) (0.5 1.5 2.5 3.5 4.5 5.5))
```

**Mode (`mode`, `hybrid` `d = 32`, 10 simplified units, L0 dead)** — open uniform-OV units pool the full count vector (`vec`), then reduce by `argmax-vec`:
```scheme
(hybrid (n 6) (in 4) (out 4) (readout last) causal nope
  (argmax-vec (mean (one-hot in))))
```

**Discrete sort (`sort`, `btga` `d = 32`, 58 simplified units)** — count vector → 0-unit linear `cumsum-vec` → threshold comparison against `pos` (with `B_h` wiring `14` Q neurons to just `2` K neurons in L0):
```scheme
(btga (n 6) (in 4) (out 4) (readout all)
  (define cdf (cumsum-vec (mean (one-hot in))))
  (cond ((< pos (* (vec-ref cdf 0) n)) 0)
        ((< pos (* (vec-ref cdf 1) n)) 1)
        ((< pos (* (vec-ref cdf 2) n)) 2)
        (else 3)))
```

**Second argmax (`2nd_argmax`, `btga`)** — soft proximity-based rank proxy, chained comparison (1-sublayer 2-unit band), sharp pointer readout (MLP-free models also use `-select` for anti-pointer positions):
```scheme
(btga (n 8) val (out 8) (readout last)
  (define rk  (rank~ x))
  (define is2 (< 0.5 rk 1.5))          ; 0 = largest; isolates rank 1
  (fetch (select (key is2)) pos))
```

**Outlier position (`argoutlier`, `btga`)** — uniform mean, two-sided SwiGLU quadratic, and a hard anti-pointer (`-select`: attends *away* from the outlier, paired with negated position writes):
```scheme
(btga (n 6) val (out 6) (readout last)
  (define mu   (mean x))
  (define dev2 (sq (- x mu)))
  (fetch (-select (key dev2)) pos))
```

**Sliding-window argmax (`window_argmax`, `btga`)** — chained query/key range mask combined with a key-only score:
```scheme
(btga (n 8) val (out 8) (readout all)
  (fetch (select (where (<= (- pos 2) (key pos) pos) (key x))) pos))
```

**Balanced brackets (`dyck`, `hybrid` `d = 8`, 28 simplified units)** — causal running depth + prefix-OR of underflow:
```scheme
(hybrid (n 8) (in 2) (out 3) (readout all) causal nope
  (define bal (prefix-sum (if (= in 0) 1 -1)))
  (define brk (prefix-or~ (< bal 0)))
  (cond (brk       'broken)
        ((= bal 0) 'balanced)
        (else      'open)))
```

**Modular addition (`modadd`, `btga` `d = 32`)** — static positional copy + Fourier clock quadrature:
```scheme
(btga (n 2) (in 17) (out 17) (readout last)
  (define a (gather 0 in))
  (% (+ a in) 17))
```

**Pointer doubling (`hop8`, `btga` `d = 32`)** — 3 sequential address gathers (`f -> f^2 -> f^4 -> f^8`) using non-diagonal `B_h` routing:
```scheme
(btga (n 8) (in 8) (out 8) (readout all)
  (define f2 (gather in in))
  (define f4 (gather f2 f2))
  (gather f4 f4))
```

**Distinct token count (`count_distinct`, `btga` `readout last`)** — position-scoped `(at ...)` scratchpad registers at non-readout positions `0..4`:
```scheme
(btga (n 6) (in 6) (out 7) (readout last)
  (define p0 (at (< pos 5) (exists? (= in 0))))
  (define p3 (at (< pos 5) (exists? (= in 3))))
  (define p1 (at (= pos 5) (exists? (= in 1))))
  (define p2 (at (= pos 5) (exists? (= in 2))))
  (define p4 (exists? (= in 4)))
  (define p5 (exists? (= in 5)))
  (define cnt (+ p1 p2 p4 p5 (fetch (select (key (< pos 5))) (+ p0 p3))))
  (quantize cnt 6))
```

**Language-model circuit fragment (`hybrid` causal LM)** — combines `bGDN` sentence-reset state, strictly-past associative lookup (`shift 1` on `k` and `v`), `bTGA` conditional induction with `'none` sink, sparse evidence rules, and a null-space entropy/temperature neuron:
```scheme
(hybrid (n 256) (tokenizer "example/tokenizer") (readout all) causal nope
  (define prev (shift 1 in))
  (define sent-ctx (latch (= in ".") in))
  (define past-mem (kv-store (shift 1 prev) (shift 1 in) 0.99))
  (define logits
    (combine
      (copy     (kv-get past-mem in))                             ; strictly-past bGDN lookup
      (copy     (fetch (select (where (= prev (key in)) (key (step-index))))
                       in 'none))                                 ; bTGA conditional induction
      (suppress (fetch (ema~ 0.3) in))                            ; local repetition penalty
      (boost    (in? in (" of" " for")) (out (" course" "course")) 0.2)
      (? (in in prev sent-ctx) (out logits))))                    ; remaining dense LM weights
  (scale-temp logits (if (= in " ") 1.8 1)))                  ; null-space entropy neuron
```

---

## Data model and syntax

### Program structure

A `.shrdlu` file contains one top-level architecture form (plus optional `define-syntax` macros):

```scheme
(btga   (n N) <input> (out C) (readout last|all) [causal] [nope] body ...)
(hybrid (n N) <input> (out C) (readout last|all) causal nope     body ...)
(bgdn   (n N) <input> (out C) (readout last|all) causal nope     body ...)
```

- `<input>` is `(in V)` for discrete tokens in `0..V-1` (binding input stream `in`), `(tokenizer "ID")` when input and output share a named tokenizer (replacing both `(in V)` and `(out C)` and enabling lossless double-quoted string token literals like `" of"`), or `val` for continuous scalars (binding `x`).
- `n` is always bound to the sequence length.
- **`pos` binding depends on `nope`:** when positional embeddings are present (`btga` without `nope`), `pos` is a free Layer-0 input stream bound to `0..n-1`. Under `nope` (`hybrid`, `bgdn`, or NoPE `btga`), `pos` is **not** pre-bound — a program that uses positions must explicitly synthesize them (e.g., `(define pos (step-index))` via a `bGDN` accumulator/decay clock), making the unit cost of position synthesis visible.
- When `causal` is present, all attention kernels restrict keys to `j ≤ i` and all `bGDN` shifts/recurrences are strictly causal.
- Standard Scheme binding and branching forms are available: `define`, `let`, `let*`, `lambda`, `if`, `cond`, `case`. The final expression in the body is the program's output.

### Streams and structural types

Every value in shrdlu is a **stream** — one value per token position `0..n-1` — with one of seven structural types (inferred from expressions; used by the compiler for subspace allocation and by the decompiler for subspace grouping):

| Type | Meaning | Typical residual / state geometry |
|---|---|---|
| `real` | Continuous scalar (`x`, `bal`, `rk`) | 1D direction |
| `bool` | Binary flag (`#t` / `#f`; `1` / `0` in arithmetic) | 1D bimodal direction (or `±√D` after `bGDN` `RMSNorm_D`) |
| `enum` / `pos` | Discrete symbol or index in `0..C-1` | Simplex or low-D geometric code (`rank ≤ C - 1`) |
| `vec` | Fixed map over a finite domain (`one-hot`, `hist`, `cdf`) | $K$-D linear subspace |
| `phase` | Angle on a circle (`(cos ωa, sin ωa)`) | 2D periodic plane per harmonic |
| `store` | Bounded-capacity associative key→value state (`kv-store`) | `bGDN` recurrent state matrix $S_t \in \mathbb{R}^{D \times D}$ |
| `logits` | Additive log-odds distribution over output classes | Unembedding readout projection |

### Operand conventions

- **Stream first, constant second:** binary stream-by-constant arithmetic writes the stream first — `(* x c)`, `(/ x c)`, `(% x c)` (e.g., `(* freq n)`).
- **Explicit `(key expr)` inside attention scores:** inside `select`, `select~`, `-select`, or `-select~`, bare stream names *always* evaluate at query position `i`, while **`(key expr)`** evaluates `expr` at key position `j`. There is no implicit positional query-vs-key convention:
  - `(< (key pos) pos)` means strictly earlier keys `j < i`.
  - `(<= (- pos 2) (key pos) pos)` means keys in `[i - 2, i]` (chained comparisons work naturally).
  - `(= in (key pos))` (`hop`: `in_i == j`) vs. `(= pos (key in))` (`position_of`: `i == in_j`).
  - `(= (key in) 0)` tests `in_j == 0` at the key; `(= in 0)` tests `in_i == 0` at the query.
  - `(=~ x (key x))` softly scores keys with `x_j ≈ x_i`; `(<~ (key x) x)` softly scores keys with `x_j < x_i`.
  - `(when close? (key open?))` scores keys when `close?` holds at query `i` and `open?` holds at key `j`.
  - `(select (key is2))` scores key `j` solely by `is2_j`.
- **Naming modifiers:** `~` suffix = **soft** (finite-temperature / smooth kernel / continuous decay); `-` prefix = **anti-pointer** (inverted attention score paired with negated write).

---

## Core primitives

Every primitive below corresponds directly to a recurring unit-bank motif in trained `bTGA` / `bGDN` models and earns primitive status because the architecture implements it more efficiently than stacking simpler primitives.

### 1. Attention kernels and score factors (`bTGA`)

Because `bTGA` wires separate Q and K neurons through per-head bilinear matrices `B_h` (`q_h @ B_h @ k_hᵀ`), a single head can reuse a small K bank across many Q neurons (e.g. `14 Q × 2 K` in `sort`) and express non-symmetric discrete permutations without duplicating keys. At `shrdlu`'s circuit layer, `q(u)ᵀ B_h k(v)` is still a score surface $F(u, v)$, so the attention kernel primitives stay compact:

| Form | Kind | Semantics | `bTGA` realization |
|---|---|---|---|
| `(select score)` | **Hard** | Winner-take-all softmax (high temperature); ties split uniformly | Sharp `bTGA` head |
| `(select~ score [temp])` | **Soft** | Structured finite-temperature weighted distribution | Moderate-temperature `bTGA` head |
| `(-select score)` | **Hard anti** | Anti-pointer: minimizes `score` instead of maximizing, paired with negated write (valid on zero-sum/simplex codes like `pos`, `in`) | Inverted sharp Q/K/`B_h` + negated OV write |
| `(-select~ score [temp])` | **Soft anti** | Soft anti-pointer: softly attends away from `score`, paired with negated write (pairs with `select~` for antithetic covariance `cov~`) | Inverted soft Q/K/`B_h` + negated OV write |
| `(ema~ lam)` | **Soft decay** | Causal exponential moving average `∝ exp(-lam · (i - j))` over `j ≤ i` | 1 `bTGA` head with staggered `=~ pos (key pos)` bands (or 1 `bGDN` head via `accum~`) |
| `uniform` | **Exact mean** | Uniform weights (`1/n`, or `1/(pos+1)` when causal); equivalent to `(select 0)` | 0 Q/K channels |

Inside `select`, `select~`, `-select`, or `-select~`, `score` is composed from **score factors** using `+`, `-`, `(* s c)`, **`(where pred score)`** (excludes keys where `pred` fails; if no key passes `pred`, the kernel has an empty match and `fetch` returns its `default`, realized via OV output gates or a BOS sink in deep causal LMs), and **`(lex s1 s2 ...)`** (lexicographic priority: maximize `s1` first, break ties by `s2`, etc.):

| Form | Hard / Soft | Semantics | Why primitive (`bTGA` efficiency) |
|---|---|---|---|
| `(key expr)` | Inherits kernel | Evaluates `expr` at key position `j` (sharp priority under `select`, soft ramp/tilt under `select~`) | 1 K neuron + 1 constant Q neuron wired via `B_h`; gives `argmax`, `max~`, `exists?`, recency, prefix-OR |
| `(= a b)` / `(=~ a b [w])` | Hard / Soft | Exact equality `a == b` vs. smooth proximity kernel `a ≈ b` (optional width `w`) | 1 sublayer: `B_h` bilinear matching across `rank ≤ D` Q/K neurons (`=`, including arbitrary discrete permutations in 0 extra layers); staggered SiLU Q/K bands (`=~`) |
| `(<> a b)` | Hard | Exact inequality `a ≠ b` (soft `(<>~ a b [w])` is sugar for `(- (=~ a b [w]))`) | 1 sublayer: negated `B_h` matching / self-suppression |
| `(< a b ...)` / `(<~ a b)` | Hard / Soft | Exact (possibly chained) order relation (`<`, `<=`, `>`, `>=`) vs. smooth order ramp (`<~`, `>~`) | 1 head: triangular/band `B_h`-wired SiLU Q/K bank |
| `(when q? (key k?))` | Hard | Asymmetric conjunction `q?_i ∧ k?_j` (for soft attention use `(select~ (when ...))`) | 1 Q neuron + 1 K neuron + 1 `B_h` wire (`SiLU(q?) · B · SiLU(k?)`) |
| `(steer q k [w])` | Inherits kernel | **Split-Q/K bilinear routing factor** `w · q_i · k_j`: evaluates `q` on the query side and `k` on the key side directly (generalizes `when` to boolean, continuous, and named representation streams; multiple `steer` factors compose with `+`, `-`, `where`, and `lex`) | Directly mirrors `bTGA`/`bGDN` split `Q_i --B_{h,ij}--> K_j` routing without exposing unit indices |

Because bilinear terms sum inside a head (`Σ γ_i B_{h,ij} q_i k_j`), `+` and `lex` compose independent factors in one head for free, and one K neuron can serve multiple Q factors simultaneously.

### 2. Attention readout and gated pooling (`bTGA`)

| Form | Kind | Semantics | Why primitive (`bTGA` efficiency) |
|---|---|---|---|
| `(fetch kernel val [default])` | Inherits kernel | Attention-weighted transport of `val` over `kernel`; returns `default` when `where` matches no key (or when guarded off by an enclosing `if`). Supports destructive subtraction `(- s (fetch ...))` into an existing stream (temporal high-pass / self-subtraction). | Co-gated OV bundle(s) writing to one output subspace; unifies redundant twins and OV-gate-muxed heads |
| `(gated-pool kernel by fn)` | Inherits kernel | For each value `c` of discrete stream `by` (evaluated at query `i`), when `by_i == c` pool `(fn c)` (evaluated at key `j`) over `kernel` into one shared stream | **TGA-native:** fuses pooling and per-case selection into `|V|` gated OV units (0 Q/K channels under `uniform`) |
| `(rank~ x)` | **Soft** | Continuous rank estimate of `x_i` among attended keys (respects `causal`) | **TGA-native:** 1 attention sublayer combining `(select~ (=~ x (key x)))` with staggered `x_i`-gated OV calibration (`2nd_argmax`, `argmedian`, `median`, `rank`, `argsort`, `greater_before`) |

*Fused gated-bilinear fetch (efficiency rule & guardrail):* When a local symbolic stream multiplies a remote fetch — `(* q-expr (fetch kernel k-expr))` — `bTGA` fuses the multiply into **1 attention sublayer (0 MLPs)** via continuous/positional OV sigmoid gates. To prevent Failure Mode 1, both `q-expr` and `k-expr` must be named symbolic streams; unnamed low-rank bilinear projections stay in `(?)`.

### 3. Causal shifts and recurrent state (`bGDN`)

In `hybrid` and `bgdn` models, `bGDN` layers combine short depthwise causal convolutions (`conv` of width `K`, typically 4) with a gated delta-rule recurrence $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$, $\beta_t \in (0, 2)$, bilinear query routing $o_t = \mathrm{RMSNorm}_D(S_t (B_h^\top q_t))$, and per-channel sigmoid output gates. Four compact primitives capture the exact mechanisms observed in simplified `hybrid`/`bgdn` models **without** exposing raw state matrices:

| Form | Hard / Soft | Semantics | Why primitive (`bGDN` efficiency) |
|---|---|---|---|
| `(shift k expr [pad])` | **Hard** | Causal lag `k` (`1 ≤ k < conv_size`): evaluates `expr` at `t - k`, returning `pad` (default `0` / `'none`) when `t < k`. | **0 extra layers:** 1 causal `conv` tap. Gives local finite differences `(- x (shift 1 x))` (`2nd_argmax`), 0-attention previous-token copying (`kv_overflow`), `(k, v)` pair alignment (`kv_overwrite`, `induction`), and strictly-past-only state lookups (`kv-store` on `(shift 1 k)` and `(shift 1 v)`). |
| `(accum decay val)` / `(accum~ decay val)` | Hard / Soft | Causal gated accumulation $s_t = \text{decay}_t \cdot s_{t-1} + \text{val}_t$ (starting from `0`). Hard `accum` uses binary/exact `decay ∈ {0, 1}` (prefix sum, NoPE `step-index`, resettable counters like `since_zero`, and exact latches); soft `accum~` uses continuous/constant decay `α_t ∈ (0, 1)` (causal EMA, recency-weighted context, salience-gated `latch~`). | **1 `bGDN` head, 1 layer:** directly realized by `alpha` decay + `k ≈ const` accumulation (`flip_flop`, `since_zero`, `running_max`, NoPE `argmax` position synthesis). |
| `(kv-store key val [decay])` + `(kv-get store query [default])` | Hard (soft if `decay < 1`) | Bounded-capacity associative map (`store` type) updated causally with delta-rule overwrite: writing `(key, val)` replaces any prior entry for `key` (passing `'none` as `key` skips writing; optional `decay ∈ (0, 1]` defaults to `1`). `(kv-get store query [default])` retrieves the latest value for `query`. | **1 `bGDN` layer (vs. 2 layers in attention):** delta-rule `β ≈ 1` overwrite + conv alignment + `B_h` routing solves `kv_overwrite` (16 units) and `induction` in 1 layer up to head capacity `D` (beyond `D`, `hybrid` spills to `shift` + `bTGA` as in `kv_overflow`). Shifting both `key` and `val` by `(shift 1 ...)` gives strictly-past-only lookup (zero self-interference at step `t`). |
| `(toggle flip? [init])` | **Hard** | Boolean state that flips whenever `flip?` holds (`s_t = s_{t-1} xor flip?_t`). | **1 `bGDN` layer, 6 units (impossible in $O(1)$-layer attention):** negative-eigenvalue Householder reflection (`α = 1`, `β = 2` on `flip?` ⇒ `1 - β = -1`), with head `RMSNorm_D` acting as a free exact `sign()` normalizer (`prefix_parity`). |
| `(scan-group op elem [init])` | **Hard** | Causal running product in a small named finite group `op` (`s3-mul`, `z-add`, `d4-mul`, etc.): $s_t = s_{t-1} \circ \text{elem}_t$. | **1–2 `bGDN` layers (impossible in $O(1)$-layer attention):** negative-eigenvalue orthogonal transitions `I - β k kᵀ` (`β ∈ (1, 2]`) compose non-Abelian group elements in $S_t$ (`s3_compose`). |

*Failure-Mode-1 guardrail for `bGDN` state:* Raw matrix recurrences (`S_t = A_t S_{t-1} + ...`), unfactored `conv` weight vectors, dense continuous `α`/`β` tables, and raw `RMSNorm_D` calls are **never** valid `shrdlu` expressions. Every `bGDN` circuit must lift to `shift`, `accum`/`accum~` (or `latch`/`latch~`), `kv-store`/`kv-get`, `toggle`, or a named finite `scan-group` with strictly fewer degrees of freedom than the underlying `etaoin` units; anything else stays in `(?)`. Likewise, general unbounded stacks are **not** a primitive — bounded LIFO tasks (`dyck2`, `bracket_match`) are expressed by the mechanisms models actually build (shallow `shift`/erase-on-pop state composed with prefix-sum cancellation via `mean`/`prefix-sum`, or `(?)` where superposed).

### 4. Local and vector (`vec`) circuits

Local circuits act independently at each position and lower to SwiGLU MLP units, 0-unit linear maps, and/or constant-`v` OV units (which act as local sigmoid neurons):

| Form | Semantics | Why primitive (efficiency) |
|---|---|---|
| `+`, `-`, `(* x c)`, `(/ x c)` | Affine combinations and constant scaling (componentwise on `vec`) | **0 units** (folded into downstream read vectors); when `pos_embed` is present, pure functions of `pos` (`(/ k (+ pos 1))`, `(% pos 2)`) are likewise **0 units** |
| `(one-hot s)` | Lifts discrete `enum`/`pos` stream `s` (domain `0..C-1`) to a `C`-dim `vec` | **0 units** (discrete embeddings already span a simplex/one-hot subspace; enables 0-QK `(mean (one-hot in))` count vectors) |
| `(cumsum-vec v)` | Cumulative prefix sum along a `vec`'s coordinates (`cdf[k] = Σ_{j ≤ k} v[j]`) | **0 units** (fixed triangular linear map folded into downstream read vectors; gives 1-layer discrete `sort`) |
| `(vec-ref v i)` | Extracts coordinate `i` of a `vec` stream | **0 units** for constant `i`; dynamic discrete `i` lowers to `|V|` gated units (or fuses via `gated-pool`) |
| `(argmax-vec v)`, `(argmin-vec v)` | Index of the largest/smallest entry of a `vec` → `enum` | **1 sublayer:** pairwise/winner MLP bank or direct linear readout on the `vec` subspace (`mode`) |
| `=`, `<>`, `<`, `<=`, `>`, `>=` | Equality, inequality, and order predicates → `bool`; order ops are **variadic / chained** (`(< lo x hi)` tests a band) | 2-arg takes **1 threshold unit**; 3-arg band `(< lo x hi)` takes **1 sublayer** (2 opposite-sided threshold units summed into one residual direction — naive `and` takes 2 layers) |
| `not`, `and`, `or`, `xor` | Boolean negation, $k$-ary conjunction/disjunction, and exclusive-or | `not` is **0 units**; $k$-ary `and`/`or` take **1 threshold unit**; `xor` takes **1 sublayer** via 2–4 quadrant-signed SwiGLU units |
| `(abs x)`, `(min a b)`, `(max a b)` | Local magnitude and pairwise extrema | **1 sublayer:** 1–2 SwiGLU units (`max(a, b) = a + SiLU(b - a)`, `abs(x) = SiLU(x) + SiLU(-x)`) |
| `(* a b)` | Dynamic bilinear product of two streams | **1 sublayer:** 2–4 quadrant-signed SwiGLU units `SiLU(±a) · (±b)` (or fused into 1 OV sublayer when one operand is a `fetch`) |
| `(% expr p)` | Remainder modulo constant `p` (alias `modulo`) | **0 units** on `pos` (with `pos_embed`); **1–2 sublayers, $O(K)$ units** for modular sums `(% (+ a b) p)` via Fourier clock quadrature (vs. $O(p^2)$ lookup) |
| `(bin x (c1 c2 ... ck))` | Discretizes scalar `x` into integer class `0..k`, returning the number of cutpoints with `x >= c_m` | **1 sublayer:** bank of overlapping threshold/bump MLP + constant-`v` OV units (naive binary tree takes $O(\log C)$ layers) |

*Note on dynamic division and lookup tables:* General `(/ a b)` between two arbitrary runtime continuous streams is **not** a primitive. Arbitrary multi-input lookup tables are deliberately excluded: small explicit finite branching uses `cond` / `case`, while opaque multi-input truth tables stay in `(?)`.

### 5. Distributions and temperature (probabilistic outputs)

Language models construct calibrated probability distributions rather than single deterministic classes. Two constrained primitives express these circuits cleanly **without** allowing Failure Mode 1 weight dumps:

| Form | Semantics | Realization & Failure-Mode-1 guardrail |
|---|---|---|
| `(combine [base] rule ...)` | Sums symbolic evidence into a `logits` stream, optionally starting from a base `logits` stream `base` (e.g., a draft distribution refined by late output-space `R→R` rules reading `(argmax-vec draft)` or `(vec-ref draft c)`). Rules are `(boost cond (out target) [w])`, `(suppress cond (out target) [w])`, and `(copy stream [w])`; inside a refinement `(combine draft ...)` block, `out` is bound to the current output-space prediction (`(argmax-vec draft)`), so early/mid rules map `in -> out` and late refinement rules map `out -> out`. | Additive MLP/OV writes into the readout subspace. **Guardrail:** every `cond` must be an interpretable circuit/predicate, and every `target` must be a **sparse named symbol, named token class, or copied stream** (at most one scalar weight `w`) — dense $V$-dimensional fitted logit vectors are forbidden and must stay in `(?)`. |
| `(scale-temp logits T)` | Divides readout `logits` by positive scalar stream `T` (entropy / confidence calibration). | **1 null-space MLP unit** inflating `ρ = RMS(r_final)` orthogonal to `W_U` (scales all $V$ logits simultaneously). **Guardrail:** restricted strictly to readout `logits`; intermediate continuous `ρ`-dewarping is a low-level numerical artifact handled in the simplifier/decompiler, never in `shrdlu`. |

### 6. Named representations, position scoping, and honest holes

| Form | Semantics |
|---|---|
| `(define-rep name expr)` | Binds a reusable symbolic **representation** (concept/token set, composed stream, or readout-null routing predicate) that downstream `steer`, `kv-store`/`kv-get`, and `combine` rules read or write. **Guardrail:** `expr` must be a valid low-DOF symbolic expression or honest `(?)` — never a raw vector or dense table. |
| `(at pos-pred expr)` | Evaluates/writes `expr` only at positions satisfying `pos-pred` (otherwise inactive). Captures non-readout scratchpads (`count_distinct`) and checkpoint registers cleanly without per-position lookup tables. |
| `(? (in s1 ...) (out type))` | **Honest hole:** an opaque sub-circuit with known typed input streams and output type, used whenever real units are superposed, dense/polysemantic, or fail causal verification. |

---

## Standard macros

Everyday algorithmic idioms are thin Scheme macros over the core primitives — keeping the compiler and decompiler small while keeping programs expressive:

```scheme
;; Arithmetic and predicate helpers
(define-syntax even?
  (syntax-rules () ((_ x) (= (% x 2) 0))))

(define-syntax odd?
  (syntax-rules () ((_ x) (= (% x 2) 1))))

(define-syntax sq
  (syntax-rules () ((_ x) (* x x))))

(define-syntax diff
  (syntax-rules ()
    ((_ x)   (- x (shift 1 x)))
    ((_ k x) (- x (shift k x)))))

(define-syntax quantize
  (syntax-rules ()
    ((_ x kmax) (bin x (0.5 1.5 ... (- kmax 0.5))))))        ; expands to kmax half-integer cuts

;; Causal state helpers (bGDN-native)
(define-syntax prefix-sum
  (syntax-rules () ((_ val) (accum 1 val))))

(define-syntax step-index
  (syntax-rules () ((_) (- (accum 1 1) 1))))                 ; 0, 1, ..., n-1 under NoPE

(define-syntax reset-count
  (syntax-rules ()
    ((_ reset?) (accum (if reset? 0 1) (if reset? 0 1)))))

(define-syntax latch
  (syntax-rules ()
    ((_ write? val)      (accum (if write? 0 1) (if write? val 0)))
    ((_ write? val init) (let ((seen (prefix-or write?)))
                           (if seen (latch write? val) init)))))

(define-syntax latch~
  (syntax-rules ()
    ((_ gate val) (accum~ (- 1 gate) (* gate val)))))        ; salience-gated soft latch

;; Pooling, counting, high-pass, and antithetic covariance
(define-syntax mean
  (syntax-rules () ((_ val) (fetch uniform val))))

(define-syntax frac
  (syntax-rules () ((_ pred) (fetch uniform (if pred 1 0)))))

(define-syntax hist-of
  (syntax-rules ()
    ((_ s) (gated-pool uniform s (lambda (c) (if (= s c) 1 0))))))

(define-syntax causal-count
  (syntax-rules ()
    ((_ pred kmax)
     (let ((f (frac pred)))
       (bin f ((/ 0.5 (+ pos 1)) ... (/ (- kmax 0.5) (+ pos 1))))))))

(define-syntax high-pass~
  (syntax-rules () ((_ lam val) (- val (fetch (ema~ lam) val)))))

(define-syntax cov~
  (syntax-rules ()
    ((_ s v) (+ (fetch (select~ (key s)) v)
                (fetch (-select~ (key s)) v)))))

(define-syntax exclude-self
  (syntax-rules () ((_ vec-dist) (- vec-dist (one-hot pos))))) ; 0-QK self-subtraction on a position vec

;; Selection, score sugar, extrema, pointers, existence, and parallel prefix scan
(define-syntax <>~
  (syntax-rules ()
    ((_ a b)   (- (=~ a b)))
    ((_ a b w) (- (=~ a b w)))))

(define-syntax exists?
  (syntax-rules () ((_ pred) (fetch (select (key pred)) pred #f))))

(define-syntax prefix-or
  (syntax-rules () ((_ flag) (exists? flag))))               ; under causal mask

(define-syntax prefix-or~
  (syntax-rules () ((_ flag) (> (fetch (select~ (key flag)) (if flag 1 0)) 0))))

(define-syntax in?
  (syntax-rules ()
    ((_ x (c1 c2 ...)) (or (= x c1) (= x c2) ...))))         ; discrete membership class

(define-syntax attend
  (syntax-rules ()
    ((_ q? k? val)     (fetch (select (where (steer q? k?) 1)) val 'none))
    ((_ q? k? val def) (fetch (select (where (steer q? k?) 1)) val def))))

(define-syntax attend~
  (syntax-rules ()
    ((_ q? k? val)     (fetch (select~ (where (steer q? k?) 1)) val 'none))
    ((_ q? k? val def) (fetch (select~ (where (steer q? k?) 1)) val def))))

(define-syntax -attend
  (syntax-rules ()
    ((_ q? k? val)     (fetch (-select (where (steer q? k?) 1)) val 'none))
    ((_ q? k? val def) (fetch (-select (where (steer q? k?) 1)) val def))))

(define-syntax -attend~
  (syntax-rules ()
    ((_ q? k? val)     (fetch (-select~ (where (steer q? k?) 1)) val 'none))
    ((_ q? k? val def) (fetch (-select~ (where (steer q? k?) 1)) val def))))

(define-syntax gather
  (syntax-rules () ((_ addr val) (fetch (select (= addr (key pos))) val))))

(define-syntax argmax-of
  (syntax-rules () ((_ score val) (fetch (select (key score)) val))))

(define-syntax argmin-of
  (syntax-rules () ((_ score val) (fetch (select (- (key score))) val))))

(define-syntax max-of
  (syntax-rules () ((_ x) (fetch (select (key x)) x))))

(define-syntax max~
  (syntax-rules () ((_ x) (fetch (select~ (key x)) x))))

(define-syntax first-where
  (syntax-rules ()
    ((_ pred val default)
     (fetch (select (where (key pred) (- (key pos)))) val default))))

(define-syntax last-where
  (syntax-rules ()
    ((_ pred val default)
     (fetch (select (where (key pred) (key pos))) val default))))

(define-syntax scan
  (syntax-rules ()
    ((_ op x) (scan-tree op x 1))))                          ; expands to O(log n) Blelloch tree of gathers + op
```

---

## Co-design: simplifier, compiler, and decompiler

The goal of the full pipeline is to produce **close mechanistic approximations of actual trained models** — or of sparse subnetworks of them that preserve behavior — with every approximation's cost measured explicitly.

### 1. The simplifier bridge (`etaoin → etaoin`)

Raw trained models carry substantial structural slack: dead layers (`L1` in `prefix_parity`, `kv_overwrite`, and `induction`; `L0` in `mode`), redundant twin heads, duplicate OV/Q/K/MLP units, dead `B_h` cross-wires, unused older conv taps, constant `alpha`/`beta` controls, and arbitrary per-unit gauges.

The **simplifier** (`tga_algzoo/simplify.py`, CLI `tga-algzoo simplify`) is a deterministic, zero-search `etaoin → etaoin` pipeline across `btga`, `hybrid`, and `bgdn` that strips a raw listing down to a clean sparse submodel while reporting exact fidelity (`agreement`, mean `KL`, and worst-1% `CVaR_99` tail `KL`) against the original logits via `asm.interpret`:

- **Stage 0 (`canonicalize`):** Exact gauge normalization (`‖B_h[c]‖ = 1` on `btga`, unit-norm `q`/`k` folded into `conv` on `bgdn`, unit-norm `v`/`up`, positive dominant write sign, centered classification readout).
- **Repeat until converged:**
  - **Stage 1 (`relp`):** Shared RelP attribution (`tga_algzoo/relp.py`, aligned to `neuron-lens` rules: LN rule on pre-sublayer and `bgdn` output norms, SiLU identity, `β = 0.5` half rule on elementwise gates, exact derivatives on Q/K norms, bilinear `B_h`, softmax, `alpha`/`beta`, and delta-rule recurrence, plus exact final-norm sensitivity and `CVaR_99` tail aggregation).
  - **Stages 2a–2b (`coarse_drop` → `unit_drop`):** RelP-ordered removal of unused/constant `pos` (folding discrete constant `pos` into `embed`), dead sublayers (including cancelling pairs), uniform heads, and dead heads, followed by per-sublayer RelP bisection over OV (with `bGDN` `RMSNorm_D` write-scale compensation), K, Q, individual `B_h` wires (with `btga` `gamma` compensation), and MLPs.
  - **Stages 3a–3d (`snap_units` → `realign_subsets` → `merge_heads` → `merge_units`):** Snap always-closed units, key-constant `btga` K channels, constant-open OV/MLP gates, constant `btga` Q queries, constant `bgdn` `alpha`/`beta` controls, unused `bgdn` older conv taps, and constant pre-conv `bgdn` Q/K channels; kurtosis-guarded SVD realignment of structurally constant-open OV & MLP subsets; generalized TV twin-head merging (`btga`); within-head OV/Q/K (including `bgdn` Q merging into `B_h` rows and shared-write OV merging) and within-layer MLP functional merges.
  - **Stages 4a–4b (`reframe_slots` → `sparsify_compact`):** RelP-weighted active-subspace canonical re-framing and dead-slot bisection, then relative weight sparsification (including `bgdn` `B_h` rows) and index compaction.
- **Stage 5 (`round`):** Clean decimal rounding (`sigfigs`).

This cleanly separates two error budgets:
- **Simplifier cost (`raw.etaoin → clean.etaoin`):** how much fidelity was traded for sparsity and deduplication.
- **Idealization cost (`clean.etaoin → prog.shrdlu → compiled.etaoin`):** how faithfully the symbolic `shrdlu` program matches the simplified mechanism.

### 2. Compiler (`shrdlu → etaoin`)

Compilation is deterministic, zero-search **macro expansion → subspace allocation → naturalistic unit-bank lowering**, targeting the compact mechanisms that real simplified `btga` / `hybrid` / `bgdn` models learn:

1. **Macro expansion & scheduling:** Expand macros into the core DAG and schedule circuits into minimal `bGDN` / `bTGA` / MLP rounds — fusing enclosing `if` guards, `at` predicates, and symbolic `(* a (fetch kernel b))` products into OV/MLP gates; folding affine ops, `one-hot`/`cumsum-vec`/`vec-ref`, and (when `pos_embed` is present) pure functions of `pos` into read vectors; and lowering `shift` directly into `bGDN` causal conv taps (`k_conv`, `q_conv`, `v_conv`).
2. **Subspace allocation:** Allocate compact residual subspaces per live typed stream (width 1 for `real`/`bool`, simplex/low-D `≤ C - 1` for `enum`/`pos`, `C` or `C - 1` for `vec`, `2K` for `phase`, and a `W_U`-null-space slot for `scale-temp`), reusing dead subspaces when width is constrained.
3. **Unit-bank lowering:** Emit exact `etaoin` forms mirroring how real simplified models realize each primitive:
   - **`bTGA` attention:** `uniform` → 0 Q/K; `key` or `when` → 1 Q, 1 K, 1 `B_h` wire; `=`/`<>` → compact Q/K banks wired via `B_h`; `=~` / `<~` / `>~` / `ema~` → staggered SiLU Q/K banks; `fetch` → co-gated OV units (`-select` negates score and write); `gated-pool` → `|V|` gated OV units; `rank~` → `=~` Q/K + staggered `x`-gated OV.
   - **`bGDN` shifts & state:** `shift` → causal conv tap (`α → 0` when stateless); `accum`/`accum~`/`latch`/`latch~` → `alpha`/`beta` controls + aligned `k`/`q`; `kv-store`/`kv-get` → `β ≈ 1` delta-rule head with conv-aligned `(k, v, q)` and `B_h` routing; `toggle` → `α = 1`, `β = 2` on `flip?` with 1 OV channel normalized by `RMSNorm_D`; `scan-group` → negative-eigenvalue Householder/orthogonal state transitions.
   - **Local & readout:** `and`/`or`/2-arg comparisons → 1 MLP; chained 3-arg comparisons and `abs`/`min`/`max` → 1–2 SwiGLU MLPs; `xor` and local `(* a b)` → 2–4 quadrant SwiGLU MLPs; `bin`/`argmax-vec`/`cond`/`case` → threshold/winner MLP bank; `(% (+ a b) p)` → Fourier clock + quadrature bank; `combine` → sparse readout writes; `scale-temp` → 1 `W_U`-null-space MLP unit.

Compiled listings assemble directly into exact checkpoints via `asm.assemble`. Exact `etaoin → shrdlu → etaoin` identity round-tripping is not required: decompiling and recompiling can produce a cleaner, smaller listing than local `etaoin → etaoin` simplification.

### 3. Decompiler (`clean.etaoin → shrdlu`)

Decompilation is **derivation-first** (no candidate-menu sweeps or program search), reading circuits directly from simplified weights, conv taps, `alpha`/`beta` controls, `B_h` score surfaces, unit poles, and subspaces, and using subspace-targeted causal patching strictly as a falsification gate. See [docs/decompiler.md](decompiler.md) for the full 5-stage design.

---

## Boundary cases and open questions

Empirical inspection surfaced several edge cases deliberately left outside the v3 core for now:

- **Tight-width superposition & dense LM feature clouds:** When `d` is smaller than a task's natural geometry (`modadd` at `d = 8`, `kth_one` at `d = 8`, `s3_compose` at `d = 8`), or when an LM mixes dense polysemantic directions, units do not separate into sparse symbolic circuits. Honest `(?)` is preferred over a weight dump.
- **Bounded stack hacks & cancellation tricks:** On `dyck2` (`n = 8`) and `bracket_match` (`n = 8`), 2-layer `hybrid` models solve depth-4 LIFO order with 100% accuracy in ~40 units without a general stack: L0 `bGDN` uses `conv` + `β > 1` erase-on-pop for depths 1–3 and writes popped payloads to the stream, while L1 **uniform** `bTGA` recovers the bottom stack element by **conservation-of-mass cancellation** (`sum(pushed) - sum(popped)`). The cancellation step is already expressible via `mean`/`prefix-sum`, while the shallow erase-on-pop state stays in `(?)` unless a clean general stack primitive emerges at larger depth/scale.
- **BOS attention sinks in deep causal `bTGA`:** While tiny models absorb no-op attention into per-channel sigmoid output gates, deeper causal `bTGA` layers also use `pos = 0` (BOS) as a default sink for conditional induction. Both mechanisms lower to and lift from the same `default` branch of `(fetch (select (where ...)) val 'none)`.
- **300M stream discovery & depth routing:** On toy models, input streams (`in`/`x`, `pos`) are small and complete; on a 300M language model, the residual carries sparse concepts and syntactic roles (and architectures with routed depth residuals reference earlier layer banks directly — which at `shrdlu`'s circuit layer is simply lexical scoping via `define`/`let`). Bridging v3's Layer-0 ledger to `neuron-lens`-style sparse feature streams is the main open question for scaling the decompiler.
