# shrdlu: a circuit language for TGA (v3 draft)

**shrdlu** is a Scheme-like symbolic language for expressing what a model computes, one **circuit** at a time. It sits above [etaoin](etaoin.md) (exact, unit-by-unit assembly) and is co-designed with the simplifier, compiler, and decompiler:

```text
shrdlu  --compiler-->   etaoin  --assembler-->        weights
shrdlu  <--decompiler-- etaoin  <--simplifier-- etaoin  <--disassembler-- weights
```

Programs open with their target architecture — `(tga ...)` here, leaving room for `(gdn ...)` or `(hybrid ...)` later, just as `etaoin` does. The simplifier (`tga_algzoo/simplify.py`) is built; the compiler and decompiler are not yet built. This v3 draft is grounded in an empirical survey of ~55 trained TGA models (including 40 post-simplification audits) — from `d = 8` census organisms and 4-layer `d = 128` algorithmic models through adversarial probes (non-Abelian groups, continuous geometry, associative recall) and a 4-layer causal character-level language model — and aimed at scaling to ~300M-parameter models.

---

## Design principles

Earlier iterations exposed three failure modes that v3 is built to avoid:

- **Not opaque vectors (v0):** dumping fitted matrices, dense logit vectors, or lookup tables just reimplements the neural network. Every shrdlu form is a structured, interpretable symbolic operation, with an explicit hole `(?)` for anything that cannot be read.
- **Not head-centric or search-based (v1):** TGA's elementwise SiLU, per-channel sigmoid output gates, and headwise RMSNorm make individual QK channels, OV units, and SwiGLU MLP units privileged. A single head routinely sums unrelated QK factors or splits OV channels into distinct jobs, while a single logical operation routinely spans multiple heads (via OV-gate multiplexing or redundant twins). Compilation and decompilation must be **mechanistic translations**, not program search.
- **Not unit-by-unit assembly (v2):** writing one line per unit reproduces `etaoin`. A logical match (`pos == ptr`), proximity kernel (`x_q ≈ x_k`), histogram count (`hist`), or class decoder is realized by a *cooperating bank of units*, and should read as one expression.

From these follow four rules:

1. **Firmly at the circuit layer:** shrdlu expresses *what* each circuit computes over typed streams — above layers, heads, units, and residual slots. Hardware provenance (which `etaoin` units implement a circuit) belongs in tooling/sidecars for verification, not in shrdlu syntax.
2. **Hard vs. soft marked in the symbol itself:** hard (sharp, exact) operations are unadorned (`select`, `=`, `<>`, `<`, `>`, `when`); soft operations carry a **`~` suffix** (`select~`, `=~`, `<>~`, `<~`, `>~`, `ema~`, `rank~`, `max~`, `prefix-or~`), and anti-pointer polarity carries a **`-` prefix** (`-select`, `-select~`). Hard is ideal; soft primitives are allowed where a mechanism genuinely depends on softness, but every `~` primitive is a named mathematical kernel/estimator with 0–1 scalar parameters — never a raw neuron activation (`silu`, `sigmoid`, `rmsnorm`), lookup table, or dense weight matrix — and every lifted circuit must strictly compress the degrees of freedom of the `etaoin` unit bank it replaces (anything that does not compress stays in `(?)`).
3. **Few primitives, many macros — with an efficiency rule:** an interpretable circuit earns its own primitive if TGA can implement it **strictly more efficiently** (fewer layers or asymptotically fewer units) than naively stacking other primitives. Everything else is a Scheme macro.
4. **Scheme-like syntax:** uniform s-expressions (`define`, `let`, `let*`, `lambda`, `if`, `cond`, `case`, word booleans `not`/`and`/`or`/`xor`, chained `<`/`<=`/`>`/`>=`, predicates ending in `?`, no keyword arguments), sharing `asm.py`'s s-expression reader with `etaoin`.

---

## Worked examples

Each example reflects the actual circuit discovered by simplified trained TGA models in this repository, independent of width (`d = 8` through `d = 128`).

**Histogram (`hist`)** — zero QK channels; $V$ gated uniform-OV units fuse counting and selection, followed by a scalar bin bank:
```scheme
(tga (n 6) (tok 4) (out 7) (readout all)
  (define freq (hist-of tok))
  (quantize (* freq n) 6))             ; expands to (bin (* freq n) (0.5 1.5 2.5 3.5 4.5 5.5))
```

**Mode (`mode`)** — zero QK channels in L0; open uniform-OV units pool the full count vector (`vec`), then reduce by `argmax-vec` (`27` simplified units):
```scheme
(tga (n 6) (tok 4) (out 4) (readout last)
  (argmax-vec (mean (one-hot tok))))
```

**Discrete sort (`sort`, 1-layer)** — uniform count vector → 0-unit linear `cumsum-vec` → 4 MLP threshold units comparing `cdf[v]` against `pos` (`30` simplified units, 1 layer):
```scheme
(tga (n 6) (tok 4) (out 4) (readout all)
  (define cdf (cumsum-vec (mean (one-hot tok))))
  (cond ((< pos (* (vec-ref cdf 0) n)) 0)
        ((< pos (* (vec-ref cdf 1) n)) 1)
        ((< pos (* (vec-ref cdf 2) n)) 2)
        (else 3)))
```

**Second argmax (`2nd_argmax`)** — soft proximity-based rank proxy, chained comparison (1-sublayer 2-unit band), sharp pointer readout (`d = 8`, `d = 32`, and `d = 64, L = 4` all learn this; MLP-free twins use `-select` for anti-pointer positions):
```scheme
(tga (n 8) val (out 8) (readout last)
  (define rk  (rank~ x))
  (define is2 (< 0.5 rk 1.5))          ; 0 = largest; isolates rank 1
  (fetch (select (key is2)) pos))
```

**Outlier position (`argoutlier`)** — uniform mean, two-sided SwiGLU quadratic, and a hard anti-pointer (`-select`: attends *away* from the outlier, paired with negated position writes):
```scheme
(tga (n 6) val (out 6) (readout last)
  (define mu   (mean x))
  (define dev2 (sq (- x mu)))
  (fetch (-select (key dev2)) pos))
```

**Closest pair (`closest_pair`)** — coarse-to-fine `=~` proximity kernel with 0 positional QK channels; self is cancelled locally on the position `vec` instead of burning $O(n)$ QK channels on `(<> pos (key pos))`:
```scheme
(tga (n 8) val (out 8) (readout all)
  (argmax-vec (exclude-self (fetch (select~ (=~ x (key x))) (one-hot pos)))))
```

**Sliding-window argmax (`window_argmax`)** — chained query/key range mask combined with a key-only score:
```scheme
(tga (n 8) val (out 8) (readout all)
  (fetch (select (where (<= (- pos 2) (key pos) pos) (key x))) pos))
```

**Induction (`big_induction`, non-causal `L = 4, d = 128`)** — filtered equality + recency tie-break returning `'none` on empty match, followed by shifted positional gather gated on `<> prev 'none`:
```scheme
(tga (n 12) (tok 8) (out 9) (readout all)
  (define prev
    (fetch (select (where (and (< (key pos) pos) (= tok (key tok)))
                          (key pos)))
           pos
           'none))
  (if (<> prev 'none)
      (gather (+ prev 1) tok)
      'none))
```

**Balanced brackets (`dyck`, causal)** — uniform causal mean for `depth / (pos + 1)`, local underflow flag, 1-channel soft key-only prefix-OR (`7` simplified units total):
```scheme
(tga (n 8) (tok 2) (out 3) (readout all) causal
  (define bal (mean (if (= tok 0) 1 -1)))
  (define brk (prefix-or~ (< bal 0)))
  (cond (brk       'broken)
        ((= bal 0) 'balanced)
        (else      'open)))
```

**Modular addition (`modadd`, `d = 32`)** — static positional copy + Fourier clock quadrature:
```scheme
(tga (n 2) (tok 17) (out 17) (readout last)
  (define a (gather 0 tok))
  (% (+ a tok) 17))
```

**Pointer doubling (`hop8`)** — 3 sequential address gathers (`f -> f^2 -> f^4 -> f^8`):
```scheme
(tga (n 8) (tok 8) (out 8) (readout all)
  (define f2 (gather tok tok))
  (define f4 (gather f2 f2))
  (gather f4 f4))
```

**Distinct token count (`count_distinct`, `readout last`)** — position-scoped `(at ...)` scratchpad registers at non-readout positions `0..4`, packing 6 `exists?` checks into 2 layers × 2 heads:
```scheme
(tga (n 6) (tok 6) (out 7) (readout last)
  (define p0 (at (< pos 5) (exists? (= tok 0))))
  (define p3 (at (< pos 5) (exists? (= tok 3))))
  (define p1 (at (= pos 5) (exists? (= tok 1))))
  (define p2 (at (= pos 5) (exists? (= tok 2))))
  (define p4 (exists? (= tok 4)))
  (define p5 (exists? (= tok 5)))
  (define cnt (+ p1 p2 p4 p5 (fetch (select (key (< pos 5))) (+ p0 p3))))
  (quantize cnt 6))
```

**Language-model circuit fragment (causal character LM)** — combines symbolic evidence rules (bigram suppression, indentation continuation, induction copy, EMA repetition penalty) with a null-space entropy/temperature neuron:
```scheme
(tga (n 64) (tok 80) (out 80) (readout all) causal
  (define prev (gather (- pos 1) tok))
  (define logits
    (combine
      (suppress (and (= prev #\*) (= tok #\*)) #\*)        ; avoid '***' after '**'
      (boost    (and (= prev #\newline) (= tok #\space)) #\space)
      (copy     (fetch (select (= prev (key tok))) tok))   ; induction copy
      (suppress (fetch (ema~ 0.3) tok))                    ; local repetition penalty
      (? (in tok prev) (out logits))))                     ; remaining dense LM weights
  (scale-temp logits (if (= tok #\space) 1.8 1)))          ; null-space entropy neuron
```

---

## Data model and syntax

### Program structure

A `.shrdlu` file contains one top-level architecture form (plus optional `define-syntax` macros):

```scheme
(tga (n N) <input> (out C) (readout last|all) [causal]
  body ...)
```

- `<input>` is `(tok V)` for discrete tokens in `0..V-1` (binding input stream `tok`), or `val` for continuous scalars (binding `x`).
- `pos` is always bound to position indices `0..n-1`, and `n` to the sequence length.
- When `causal` is present, all attention kernels restrict keys to `j ≤ i`.
- Standard Scheme binding and branching forms are available: `define`, `let`, `let*`, `lambda`, `if`, `cond`, `case`. The final expression in the body is the program's output.

### Streams and structural types

Every value in shrdlu is a **stream** — one value per token position `0..n-1` — with one of six structural types (inferred from expressions; used by the compiler for subspace allocation and by the decompiler for subspace grouping):

| Type | Meaning | Typical TGA residual geometry |
|---|---|---|
| `real` | Continuous scalar (`x`, `bal`, `rk`) | 1D direction |
| `bool` | Binary flag (`#t` / `#f`; `1` / `0` in arithmetic) | 1D bimodal direction |
| `enum` / `pos` | Discrete symbol or index in `0..C-1` | Simplex or low-D geometric code (`rank ≤ C - 1`) |
| `vec` | Fixed map over a finite domain (`one-hot`, `hist`, `cdf`) | $K$-D linear subspace |
| `phase` | Angle on a circle (`(cos ωa, sin ωa)`) | 2D periodic plane per harmonic |
| `logits` | Additive log-odds distribution over output classes | Unembedding readout projection |

### Operand conventions

- **Stream first, constant second:** binary stream-by-constant arithmetic writes the stream first — `(* x c)`, `(/ x c)`, `(% x c)` (e.g., `(* freq n)`).
- **Explicit `(key expr)` inside attention scores:** inside `select`, `select~`, `-select`, or `-select~`, bare stream names *always* evaluate at query position `i`, while **`(key expr)`** evaluates `expr` at key position `j`. There is no implicit positional query-vs-key convention:
  - `(< (key pos) pos)` means strictly earlier keys `j < i`.
  - `(<= (- pos 2) (key pos) pos)` means keys in `[i - 2, i]` (chained comparisons work naturally).
  - `(= tok (key pos))` (`hop`: `tok_i == j`) vs. `(= pos (key tok))` (`position_of`: `i == tok_j`).
  - `(= (key tok) 0)` tests `tok_j == 0` at the key; `(= tok 0)` tests `tok_i == 0` at the query.
  - `(=~ x (key x))` softly scores keys with `x_j ≈ x_i`; `(<~ (key x) x)` softly scores keys with `x_j < x_i`.
  - `(when close? (key open?))` scores keys when `close?` holds at query `i` and `open?` holds at key `j`.
  - `(select (key is2))` scores key `j` solely by `is2_j`.
- **Naming modifiers:** `~` suffix = **soft** (finite-temperature / smooth kernel / continuous approximation); `-` prefix = **anti-pointer** (inverted attention score paired with negated write).

---

## Core primitives

Every primitive below corresponds directly to a recurring unit-bank motif in trained TGA models and earns primitive status because TGA implements it more efficiently than stacking simpler primitives.

### 1. Attention kernels and score factors

Kernels are first-class values passed to `fetch` or `gated-pool`:

| Form | Kind | Semantics | TGA realization |
|---|---|---|---|
| `(select score)` | **Hard** | Winner-take-all softmax (high temperature); ties split uniformly | Sharp QK head |
| `(select~ score [temp])` | **Soft** | Structured finite-temperature weighted distribution | Moderate-temperature QK head |
| `(-select score)` | **Hard anti** | Anti-pointer: minimizes `score` instead of maximizing, paired with negated write (valid on zero-sum/simplex codes like `pos`, `tok`) | Inverted sharp QK + negated OV write |
| `(-select~ score [temp])` | **Soft anti** | Soft anti-pointer: softly attends away from `score`, paired with negated write (also pairs with `select~` for antithetic continuous covariance `cov~`) | Inverted soft QK + negated OV write |
| `(ema~ lam)` | **Soft decay** | Causal exponential moving average `∝ exp(-lam · (i - j))` over `j ≤ i` | 1 head: staggered `=~ pos (key pos)` bands (avoids RMSNorm saturation on long contexts) |
| `uniform` | **Exact mean** | Uniform weights (`1/n`, or `1/(pos+1)` when causal); equivalent to `(select 0)` | 0 QK channels |

Inside `select`, `select~`, `-select`, or `-select~`, `score` is composed from **score factors** using `+`, `-`, `(* s c)`, **`(where pred score)`** (excludes keys where `pred` fails; if no key passes `pred`, the kernel has an empty match and `fetch` returns its `default`), and **`(lex s1 s2 ...)`** (lexicographic priority: maximize `s1` first, break ties by `s2`, etc., without needing a magic margin constant):

| Form | Hard / Soft | Semantics | Why primitive (TGA efficiency) |
|---|---|---|---|
| `(key expr)` | Inherits kernel | Evaluates `expr` at key position `j` (sharp priority under `select`, soft ramp/tilt under `select~`) | 1 QK channel (`q ≈ const`); gives `argmax`, `max~`, `exists?`, recency, prefix-OR |
| `(= a b)` / `(=~ a b [w])` | Hard / Soft | Exact equality `a == b` vs. smooth proximity kernel `a ≈ b` (optional width `w`) | 1 sublayer: `|V|` 1-hot or rank-`D` bilinear QK (`=`, incl. 0-cost discrete `tok` maps); 3–7 staggered SiLU QK bands (`=~`) |
| `(<> a b)` | Hard | Exact inequality `a ≠ b` (soft `(<>~ a b [w])` is standard sugar for `(- (=~ a b [w]))`) | 1 sublayer: negated equality / self-suppression QK bank |
| `(< a b ...)` / `(<~ a b)` | Hard / Soft | Exact (possibly chained) order relation (`<`, `<=`, `>`, `>=`) vs. smooth order ramp (`<~`, `>~`; no `<=~`/`>=~` since boundary equality has measure zero on a smooth ramp) | 1 head: staggered-threshold triangular SiLU QK bank |
| `(when q? (key k?))` | Hard | Asymmetric conjunction `q?_i ∧ k?_j` (e.g., `(when close? (key open?))` in `dyck2`; for soft attention use `(select~ (when ...))`) | 1 QK channel (`SiLU(q?) · SiLU(k?)`); asymmetric query-key predicate without an equality table |

Because QK channels sum linearly inside a head, `+` and `lex` compose independent factors in one head for free.

### 2. Attention readout and TGA-native gated pooling

| Form | Kind | Semantics | Why primitive (TGA efficiency) |
|---|---|---|---|
| `(fetch kernel val [default])` | Inherits kernel | Attention-weighted transport of `val` over `kernel`; returns `default` when `where` matches no key (or when guarded off by an enclosing `if`). Supports destructive subtraction `(- s (fetch ...))` into an existing stream (temporal high-pass / self-subtraction). | Co-gated OV bundle(s) writing to one output subspace; unifies redundant twins and OV-gate-muxed heads |
| `(gated-pool kernel by fn)` | Inherits kernel | For each value `c` of discrete stream `by` (evaluated at query `i`), when `by_i == c` pool `(fn c)` (evaluated at key `j`) over `kernel` into one shared stream (works over `uniform` as in `hist`, or `select~` as in `twosum_mod11`) | **TGA-native:** fuses pooling and per-case selection into `|V|` gated OV units (0 QK channels under `uniform`) |
| `(rank~ x)` | **Soft** | Continuous rank estimate of `x_i` among attended keys (respects `causal`) | **TGA-native:** 1 attention sublayer combining `(select~ (=~ x (key x)))` with staggered `x_i`-gated OV calibration (`2nd_argmax`, `argmedian`, `median`, `rank`, `argsort`, `greater_before`) |

*Fused gated-bilinear fetch (efficiency rule & guardrail):* When a local symbolic stream multiplies a remote fetch — `(* q-expr (fetch kernel k-expr))`, such as `(* x (fetch ... x))` in `paired_dot`, `(* (mean x) (+ pos 1))` in `cumsum`, or query-gated group actions in `s3_prefix` — TGA fuses the multiply directly into **1 attention sublayer (0 MLPs)** via continuous/positional OV sigmoid gates. To prevent Failure Mode 1, `shrdlu` only allows this when both `q-expr` and `k-expr` are themselves named symbolic streams; unnamed low-rank bilinear projections stay in `(?)`.

### 3. Local and vector (`vec`) circuits

Local circuits act independently at each position and may be lowered to SwiGLU MLP units, 0-unit linear maps, and/or constant-`v` OV units (which act as local sigmoid neurons in TGA):

| Form | Semantics | Why primitive (TGA efficiency) |
|---|---|---|
| `+`, `-`, `(* x c)`, `(/ x c)` | Affine combinations and constant scaling (works componentwise on `vec`) | **0 units** (folded into downstream read vectors); any pure function of `pos` (e.g., `(/ k (+ pos 1))`, `(% pos 2)`) is likewise **0 units** via `pos` embeddings |
| `(one-hot s)` | Lifts discrete `enum`/`pos` stream `s` (domain `0..C-1`) to a `C`-dim `vec` | **0 units** (discrete embeddings already span a simplex/one-hot subspace; enables 0-QK `(mean (one-hot tok))` count vectors) |
| `(cumsum-vec v)` | Cumulative prefix sum along a `vec`'s coordinates (`cdf[k] = Σ_{j ≤ k} v[j]`) | **0 units** (fixed triangular linear map folded into downstream read vectors; gives 1-layer discrete `sort`) |
| `(vec-ref v i)` | Extracts coordinate `i` of a `vec` stream | **0 units** for constant `i` (linear coordinate projection); dynamic discrete `i` lowers to `|V|` gated units (or fuses via `gated-pool`) |
| `(argmax-vec v)`, `(argmin-vec v)` | Index of the largest/smallest entry of a `vec` → `enum` | **1 sublayer:** pairwise/winner MLP bank or direct linear readout on the `vec` subspace (`mode`, `closest_pair`) |
| `=`, `<>`, `<`, `<=`, `>`, `>=` | Equality, inequality, and order predicates → `bool`; order ops are **variadic / chained** (`(< lo x hi)` tests a band) | 2-arg takes **1 threshold unit** (including causal rational `(<= frac (/ k (+ pos 1)))` without multiplying by `pos + 1`); 3-arg band `(< lo x hi)` takes **1 sublayer** (2 opposite-sided threshold units summed into one residual direction — naive `and` of two steps takes 2 layers) |
| `not`, `and`, `or`, `xor` | Boolean negation, $k$-ary conjunction/disjunction, and exclusive-or | `not` is **0 units** (sign flip); $k$-ary `and`/`or` take **1 threshold unit** (`Σ b > k - 0.5` or `> 0.5`); `xor` takes **1 sublayer** via 2–4 quadrant-signed SwiGLU units (`prefix_parity`, vs. 2 layers naively) |
| `(abs x)`, `(min a b)`, `(max a b)` | Local magnitude and pairwise extrema | **1 sublayer:** 1–2 SwiGLU units (`max(a, b) = a + SiLU(b - a)`, `abs(x) = SiLU(x) + SiLU(-x)`) |
| `(* a b)` | Dynamic bilinear product of two streams | **1 sublayer:** 2–4 quadrant-signed SwiGLU units `SiLU(±a) · (±b)` (or fused into 1 OV sublayer when one operand is a `fetch`) |
| `(% expr p)` | Remainder modulo constant `p` (alias `modulo`) | **0 units** on `pos` (`(% pos 2)`); **1–2 sublayers, $O(K)$ units** for modular sums `(% (+ a b) p)` via Fourier clock quadrature (vs. $O(p^2)$ lookup); XOR tree / periodic bins for small-`p` counts |
| `(bin x (c1 c2 ... ck))` | Discretizes scalar `x` into integer class `0..k`, returning the number of cutpoints with `x >= c_m` (cutpoints sit *between* discrete values, e.g., half-integers `(0.5 1.5 ...)`) | **1 sublayer:** bank of overlapping threshold/bump MLP + constant-`v` OV units (naive binary tree takes $O(\log C)$ layers) |

*Note on dynamic division and lookup tables:* General `(/ a b)` between two arbitrary runtime continuous streams is **not** a primitive — TGA has no cheap exact dynamic divider outside constant/`pos` denominators (which fold into weights). Likewise, arbitrary multi-input lookup tables are deliberately excluded: small explicit finite branching uses `cond` / `case`, while opaque multi-input truth tables stay in `(?)`.

### 4. Distributions and temperature (probabilistic outputs)

Language models construct calibrated probability distributions rather than single deterministic classes. Two constrained primitives express these circuits cleanly **without** allowing Failure Mode 1 weight dumps:

| Form | Semantics | TGA realization & Failure-Mode-1 guardrail |
|---|---|---|
| `(combine rule ...)` | Sums symbolic evidence into a `logits` stream. Rules are `(boost cond target [w])`, `(suppress cond target [w])`, and `(copy stream [w])`. | Additive MLP/OV writes into the readout subspace. **Guardrail:** every `cond` must be an interpretable circuit/predicate, and every `target` must be a **sparse named symbol, named token class, or copied stream** (at most one scalar weight `w`) — dense $V$-dimensional fitted logit vectors are forbidden and must stay in `(?)`. |
| `(scale-temp logits T)` | Divides readout `logits` by positive scalar stream `T` (entropy / confidence calibration). | **1 null-space MLP unit** inflating `ρ = RMS(r_final)` orthogonal to `W_U` (`neuron-lens` §9; scales all $V$ logits simultaneously). **Guardrail:** restricted strictly to readout `logits`; intermediate continuous `ρ`-dewarping (`cumsum`/`cummax`) is a low-level numerical artifact handled in the simplifier/decompiler, never in `shrdlu`. |

### 5. Position scoping and honest holes

| Form | Semantics |
|---|---|
| `(at pos-pred expr)` | Evaluates/writes `expr` only at positions satisfying `pos-pred` (otherwise inactive). Captures non-readout scratchpads (`count_distinct`) and checkpoint registers (`prefix_parity`, non-causal `flip_flop`, `kv_recall`) cleanly without per-position lookup tables. |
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

(define-syntax quantize
  (syntax-rules ()
    ((_ x kmax) (bin x (0.5 1.5 ... (- kmax 0.5))))))        ; expands to kmax half-integer cuts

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

Raw trained models carry substantial structural slack that does not change the underlying algorithm: idle layers (`L1` in `big_induction`, `L2`–`L3` in `big_sort`, `L1`/`L3` in `big_hist`), 100%-redundant twin heads (`big_2nd_argmax` L3, `big_induction` L2), duplicate OV units (`big_hist`), small dense weight noise across unused slots, and arbitrary per-unit `α` vs. `1/α` gauges.

The **simplifier** (`tga_algzoo/simplify.py`, CLI `tga-algzoo simplify`) is a deterministic, zero-search `etaoin → etaoin` pipeline that strips a raw listing down to a clean, decompilable sparse submodel while reporting exact fidelity (`agreement`, mean `KL`, and worst-1% `CVaR_99` tail `KL`) against the original logits via `asm.interpret`:

- **Stage 0 (`canonicalize`):** Exact gauge normalization (unit-norm `v`/`up`, positive dominant write sign, centered classification readout).
- **Repeat until converged:**
  - **Stage 1 (`relp`):** Single forward + RelP backward pass (`neuron-lens` LN, SiLU identity `σ(g)`, and `β = 0.5` half rules, exact final-norm sensitivity for `W_U`-null-space temperature neurons, adaptive-temperature softmax for saturated pointer heads, key-centered QK scoring for static positional heads, and `CVaR_99` tail aggregation for rare branches).
  - **Stages 2a–2b (`coarse_drop` → `unit_drop`):** RelP-ordered removal of unused `pos`, dead sublayers (including cancelling pairs), uniform QKs, and dead heads, followed by per-sublayer RelP bisection (with RMS energy-ratio `γ` compensation on pruned QK channels).
  - **Stages 3a–3d (`snap_units` → `realign_subsets` → `merge_heads` → `merge_units`):** Snap always-closed units and key-constant QK channels to `0`, and constant-open OV/MLP gates & constant-Q queries to 1-term reads on `one_slot`; kurtosis-guarded SVD realignment of structurally constant-open OV & MLP subsets (zero extra open-gate thresholds); generalized TV twin-head merging (cross-head overlap folding `A`, behavioral-equivalence collapse `Y_C ≈ α Y_B`, constant-open sub-bundle SVD, and free-slot migration); within-head OV/QK and within-layer MLP functional merges.
  - **Stages 4a–4b (`reframe_slots` → `sparsify_compact`):** Active-subspace canonical re-framing and dead-slot bisection, then relative weight sparsification and index compaction.
- **Stage 5 (`round`):** Clean decimal rounding (`sigfigs`).

This cleanly separates two distinct error budgets:
- **Simplifier cost (`raw.etaoin → clean.etaoin`):** how much agreement was traded for sparsity and deduplication.
- **Idealization cost (`clean.etaoin → prog.shrdlu → compiled.etaoin`):** how faithfully the symbolic `shrdlu` program matches the simplified mechanism (measured both behaviorally on inputs and structurally against `clean.etaoin`).

At 300M scale, the simplifier plays the exact same role as **sparse circuit extraction**: isolating the behavior-relevant submodel into a lean `.etaoin` listing before decompilation.

### 2. Compiler (`shrdlu → etaoin`)

Compilation is deterministic, zero-search **macro expansion → subspace allocation → naturalistic unit-bank lowering**, targeting the compact mechanisms that real simplified TGA models actually learn (avoiding synthetic scaffolding like giant constant anchor slots or bloated staircase approximations):

1. **Macro expansion & scheduling:** Expand macros into the core DAG and schedule circuits into minimal attention/MLP rounds — fusing enclosing `if` guards, `at` position predicates, and symbolic `(* a (fetch kernel b))` products directly into OV sigmoid gates or MLP gates, and folding affine ops, `one-hot`/`cumsum-vec`/`vec-ref`, and pure functions of `pos` (including 0-cost discrete `tok` permutations inside `=`) into read vectors / embeddings.
2. **Subspace allocation:** Allocate compact residual subspaces per live typed stream (width 1 for `real`/`bool`, simplex/low-D `≤ C - 1` for `enum`/`pos`, `C` or `C - 1` for `vec`, `2K` for `phase`, and a `W_U`-null-space slot when `scale-temp` is used), working with TGA's natural RMSNorm geometry and reusing dead subspaces when width is constrained.
3. **Unit-bank lowering:** Emit exact `etaoin` forms mirroring how real simplified TGA models realize each primitive:
   - `uniform` → 0 QK; `key` or `when` → 1 QK; `=`/`<>` → compact simplex/bilinear QK; `=~` / `<~` / `>~` / `ema~` → staggered SiLU QK bank.
   - `fetch` → `dim(val)` co-gated OV units (`-select`/`-select~` negates both score and write); `gated-pool` → `|V|` gated OV units writing to one slot; `(* a (fetch ... b))` → continuous/positional gated-OV bank (0 MLPs); `rank~` → `=~` QK bank + staggered `x`-gated OV bank.
   - `and`/`or`/2-arg comparisons → 1 MLP (or constant-`v` OV); chained 3-arg comparisons (`< lo x hi`) and `abs`/`min`/`max` → 1–2 SwiGLU MLPs; `xor` and local `(* a b)` → 2–4 quadrant SwiGLU MLPs; `bin`/`argmax-vec`/`cond`/`case` → small threshold/winner MLP bank; `(% (+ a b) p)` → Fourier clock embeddings + quadrature OV/MLP bank; `combine` → sparse readout writes; `scale-temp` → 1 `W_U`-null-space MLP unit.

Compiled listings assemble directly into exact `TGATransformer` checkpoints via `asm.assemble`. Exact `etaoin → shrdlu → etaoin` identity round-tripping is not required: decompiling and recompiling a model can legitimately produce a smaller, cleaner implementation than local `etaoin → etaoin` simplification.

### 3. Decompiler (`clean.etaoin → shrdlu`)

Decompilation is **derivation-first** (no candidate-menu sweeps or program search), reading circuits directly from simplified weights, unit poles, subspaces, and geometry:

1. **Per-unit functional typing & pole-splitting:**
   - Classify each QK channel (`static-pos`, `key-only`, `bilinear`) and each OV unit (`transport`, `guarded`, `gated-bilinear`, `erasure`/negative-copy, `local-sigmoid` — treating `local-sigmoid` alongside MLP units).
   - **Pole-split bipolar SwiGLU MLPs** (`+` and `-` poles of `up`, matching `neuron-lens`) *before* grouping: both in real LMs (~31% of MLPs in our character-LM probe) and in simplified algorithmic models (`big_hist`, `greater_before`, `prefix_parity`), opposite signs of `up` multiplex distinct behaviors onto one unit.
   - Detect **`W_U`-null-space temperature units** via norm-vs-direction causal decomposition (units whose write lies in `W_U`'s bottom singular vectors and whose effect runs through `ρ = RMS(r_final)`).
2. **Subspace-first circuit derivation:**
   - **Write-side grouping (OV + MLP poles):** Cluster unit poles writing into a shared output subspace (or feeding the same downstream read subspace) into candidate banks: disjointly gated cases (`hist`, OV-gate-muxed heads, chained-comparison bands, `bin`), co-gated multi-D transport bundles (`hop8`, `mean (one-hot tok)`), destructive negative writers into an existing upstream subspace (`high-pass~`, `exclude-self`), and quadrature cancellation pairs (`modadd`).
   - **QK score-factor derivation:** Inside each head, project `(w_q, w_k)` onto upstream writer subspaces and factor the actual bilinear score surface `S_h(u, v) = Σ_c γ_c q_c(u) k_c(v)` directly into static-pos, key-only, equality/permutation, order, or smooth proximity factors — recognizing `=` and 0-cost discrete `tok` permutations from the **head-summed** score matrix `S(a, b)` even when `D < V` (`set_intersect`, `twosum_mod11`).
3. **Subspace-targeted verification, lifting, and macro folding:**
   - **Verify causally** in `asm.interpret` by patching *only* the derived circuit's output subspace against a freedom-matched control.
   - Lift verified circuits to core forms, fold standard macros for readability, and emit `(?)` for any unit group that fails derivation, fails verification, or violates the sparsity guardrails.

---

## Boundary cases and open questions

Empirical inspection surfaced several edge cases deliberately left outside the v3 core for now:

- **Tight-width superposition & dense LM feature clouds:** When `d` is smaller than a task's natural geometry (`modadd` at `d = 8`, `kth_one` at `d = 8`), or when an LM mixes hundreds of weak, dense polysemantic directions, units do not separate into sparse symbolic circuits. Honest `(?)` is preferred over a weight dump.
- **Exotic small-`n` compression tricks:** A few small-`n` models invent clever hacks that don't clearly generalize — `inversions` L1 encodes sub-counts into key logits against position-signed values; 2-layer `dyck2` at `n = 8` uses soft exponential recency over opposite-parity opens as an analog stack (switching to genuine long-range opener matching at `n = 16, L = 3`); `rule110_2step` collapses 2 CA steps into 0 L0 MLPs + irregular position-specific 2-hop relays + a 5-bit truth table. These stay in `(?)` unless they recur at larger scale.
- **No BOS-sink primitive needed:** Across all 16 heads of our causal TGA LM probe, BOS (`j = 0`) attention mass stayed `≤ 0.024` — TGA's per-channel sigmoid output gates absorb the no-op role natively.
- **300M stream discovery:** On toy models, input streams (`tok`/`x`, `pos`) are small and complete; on a 300M language model, the residual carries sparse concepts and syntactic roles. Bridging v3's stream-discovery step to `neuron-lens`-style R/S-lens reads and sparse feature subspaces is the main open question for scaling the decompiler.
