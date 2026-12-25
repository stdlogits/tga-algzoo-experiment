# shrdlu (v4): a circuit language for bTGA, Hybrid, and bGDN

**shrdlu** is a Scheme-like symbolic language for expressing what a model computes, one **circuit** at a time. It sits between human programming languages and [etaoin](etaoin.md) (exact, unit-by-unit assembly for `btga`, `hybrid`, and `bgdn`, including multi-block DBC with Block AttnRes):

```text
python/rust  --transpiler-->  shrdlu  --compiler-->  etaoin  --assembler-->  weights
python/rust  <--detranspiler--  shrdlu  <--decompiler-- etaoin  <--simplifier--  etaoin  <--disassembler--  weights
```

v4 is a clean-sheet redesign built directly around the full DBC architecture (`bGDN` with `K`-tap causal convs, `β ∈ (0, 2)` negative eigenvalues, `B_h`, and per-head `output_norm`; `bTGA` with split Q/K neurons wired via `B_h` and per-channel sigmoid output gates; and **Block AttnRes** residual routing). Every non-local operation belongs to one of three cohesive sequence mechanisms — **local history** (`prev`), **causal scans** (`scan`, `scan~`, `scan-dict`, `scan-dict~`, `scan-group`), and **global attention** (`attend`, `attend~`, `at`) — over **5 structural types** (`real`, `bool`, `int`, `vec`, `dict`), backed by a lean, zero-`lambda` standard macro library.

---

## Design principles

Every form in shrdlu v4 obeys four rules:

1. **Firmly at the circuit layer (avoiding all three failure modes):**
   - *No neural-network dumps (FM1):* raw weight matrices, dense $V$-dim float tables, raw RNN transition matrices, unfactored conv kernels, and bare `silu`/`sigmoid`/`rmsnorm` calls are forbidden. Anything that cannot be expressed cleanly with strict DOF compression stays in an honest hole `(? ...)`.
   - *No head-level or search-based abstractions (FM2):* Q neurons, K neurons (wired through `B_h`), OV units, SwiGLU MLP units, `alpha`/`beta` controls, and Block AttnRes routers sit in privileged bases; one head can serve multiple factors and one circuit can span multiple heads.
   - *No unit-by-unit assembly (FM3):* hardware indices (layers, heads, units, slots) never appear in `.shrdlu` source; provenance belongs in tooling sidecars.
2. **Hard vs. soft marked in the symbol itself:** exact/sharp operations are unadorned (`scan`, `scan-dict`, `attend`, `if`, `=`, `<`); soft operations carry a **`~` suffix** (`scan~`, `scan-dict~`, `attend~`, `if~`, `=~`, `<~`) and share the exact same argument shape as their hard counterparts.
3. **Minimal orthogonal core, lean macro library:** a form earns core-primitive status *only* when DBC implements it strictly more efficiently (fewer layers or asymptotically fewer units) than composing other primitives. Zero-cost derived ops (`<>`, `<=`, `>`, `>=`, `or`, `min`, `abs`, `argmin`, `cumsum`, `bin`) and high-reuse algorithmic patterns live in the standard macro library.
4. **Uniform Scheme syntax with associative `vec` folds:** s-expressions (`define`, `let`, `let*`, `if`, `cond`, `case`, word booleans `not`/`and`/`or`, predicates ending in `?`, threading pipe `->`), sharing `asm.py`'s s-expression reader with `etaoin` (no `lambda` needed). Operators are **never variadic**: associative folds (`+`, `*`, `max`, `min`, `and`, `or`) take either **two operands** `(op a b)` or **one `vec` operand** `(op v)` to reduce across its elements, while comparisons (`=`, `<>`, `<`, `<=`, `>`, `>=`, plus `=~`, `<~` with optional width `[w]`) are non-chaining binary ops.

---

## Worked examples

How real algorithmic tasks and LM fragments read in v4 (all architectures default to causal + NoPE; `btga` opts into `bidirectional` and/or `ape`):

### `bGDN` & `hybrid` circuits

**Prefix parity (`prefix_parity`, 1 `bGDN` layer, 3–4 units)** — negative-eigenvalue Householder reflection (`β = 2`) from $S_{-1} = 0$ (`S_t ∈ {0, 2}`, snapped by `output_norm`):
```scheme
(hybrid (n 8) (in 2) (out 2) (readout all)
  (prefix-parity (= in 1)))
```

**Flip-flop latch (`flip_flop`, 1 `bGDN` layer + dynamic Block AttnRes router)** — `bGDN` holds state on ignore tokens while a Block AttnRes router selects `in` directly on write tokens (`0` MLPs):
```scheme
(hybrid (n 8) (in 8) (out 2 none) (readout all)
  (latch (< in 2) in 'none))
```

**Steps since zero (`since_zero`, 1 `bGDN` layer)** — resetting causal scan (`α = 0` on zero):
```scheme
(hybrid (n 8) (in 4) (out 9) (readout all)
  (since (= in 0)))
```

**Balanced brackets (`dyck`, multi-block `hybrid`, 0-MLP hard `prefix-any?`)** — `bGDN` `output_norm` lowers `(> (scan ...) 0)` directly in 1 OV channel, and multi-block `hybrid` freely places MLPs or `bGDN` after `bTGA`:
```scheme
(hybrid (n 8) (in 2) (out (broken open balanced)) (readout all)
  (define d (prefix-sum (if (= in 0) 1 -1)))
  (cond ((prefix-any? (< d 0)) 'broken)
        ((= d 0)               'balanced)
        (else                  'open)))
```

**Associative KV overwrite (`kv_overwrite`, 1 `bGDN` layer)** — `prev` folds directly into `k_conv` (lag 2) and `v_conv` (lag 1), `β ≈ 1` overwrites old entries in the `dict`, and `ref` reads out via `B_h` at lag 0:
```scheme
(hybrid (n 13) (in 8) (out 4) (readout last)
  (define k (prev in 2))
  (define v (prev in 1))
  (ref (scan-dict 1 (if (< k 4) k 'none) (- v 4)) in))
```

**1-layer induction (`induction`, 1 `bGDN` layer):**
```scheme
(hybrid (n 6) (in 4) (out 4 none) (readout all)
  (dict-lookup (prev in) in in 'none))
```

**Associative KV overflow (`kv_overflow`, 2-layer `hybrid`)** — when pairs exceed `bGDN`'s state capacity, L0 shifts `prev` via `v_conv` and L1 `bTGA` retrieves via compressed binary-code `B_h`:
```scheme
(hybrid (n 21) (in 20) (out 10) (readout last)
  (- (lookup-last (prev in) in in) 10))
```

**NoPE argmax (`argmax`, 2-layer `hybrid`)** — L0 `bGDN` synthesizes a monotonic clock, L1 `bTGA` attends sharply to `argmax(x)`:
```scheme
(hybrid (n 8) val (out 8) (readout last)
  (argmax-of x (step-index)))
```

**Running maximum (`running_max`, causal `hybrid` scalar regression):**
```scheme
(hybrid (n 8) val (out real) (readout all)
  (max-of x))
```

**Mode (`mode`, 1-layer uniform pooling):**
```scheme
(hybrid (n 6) (in 4) (out 4) (readout last)
  (mode in))                           ; expands to (argmax (mean (one-hot in 4)))
```

**Non-Abelian & cyclic group scans (`s3_compose` / running sum mod `p`, 1–2 `bGDN` layers):**
```scheme
(hybrid (n 8) (in 6) (out 6) (readout all)
  (scan-group s3-mul in))
```

### `bTGA` circuits (`bidirectional` / `ape`)

**Histogram (`hist`, 0-QK gated OV fusion):**
```scheme
(btga (n 6) (in 4) (out 7) (readout all) bidirectional ape
  (count-of in))
```

**Outlier position (`argoutlier`, threading pipe `->`):**
```scheme
(btga (n 6) val (out 6) (readout last) bidirectional ape
  (-> x (- (mean x)) (abs) (argmax-of pos)))
```

**Second argmax (`2nd_argmax`):**
```scheme
(btga (n 8) val (out 8) (readout last) bidirectional ape
  (kth-largest 2 x))
```

**Sliding-window argmax (`window_argmax`):**
```scheme
(btga (n 8) val (out 8) (readout all) bidirectional ape
  (window-argmax 3 x))
```

**Reverse (`reverse`, non-diagonal `B_h` permutation + Block AttnRes overwrite):**
```scheme
(btga (n 6) (in 6) (out 6) (readout all) bidirectional ape
  (gather in (- (- n 1) pos)))
```

**Pointer doubling (`hop8`, 3 layers reusing the same `d` slots via overwrite routers):**
```scheme
(btga (n 8) (in 8) (out 8) (readout all) bidirectional ape
  (ptr-hop 8 pos in))
```

**Discrete sort (`sort` — vocabulary-polymorphic via `bin` + `cdf`):**
```scheme
(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape
  (bin pos (* (cdf in) n)))
```

**Modular addition (`modadd`, direct Fourier circle embeddings):**
```scheme
(btga (n 2) (in 17) (out 17) (readout last) bidirectional ape
  (% (+ (gather in 0) in) 17))
```

**Language-model circuit fragment (`hybrid` causal LM — pure `vec` score algebra + dynamic dict decay):**
```scheme
(hybrid (n 256) (tokenizer "example/tokenizer") (readout all)
  (define prev-tok (prev in))
  (define sent-end (= in "."))
  (define sent-ctx (latch (= prev-tok ".") in))
  (define past-mem (scan-dict~ (if sent-end 0.5 0.99) (prev in 2) (one-hot (prev in 1))))
  (define draft
    (-> (ref past-mem in)                                                         ; strictly-past decaying bGDN dict
        (+ (one-hot (lookup-last (prev in 2) (prev in 1) in 'none)))              ; strictly-past bTGA induction
        (- (ema 0.7 (one-hot in)))                                                ; local repetition penalty
        (+ (vote (ngram? (vec " of" " the") in) (vec " same" " first") 0.3))      ; 2-gram conv detector
        (+ (vote (in? in (vec " of" " for")) (vec " course" "course") 0.2))       ; sparse token-class boost
        (+ (? (from in prev-tok sent-ctx) (type (vec out))))))                    ; remaining dense LM weights
  (define top (argmax draft))
  (* (+ draft                                                                     ; late output-space refinement
        (vote (= top " the") (vec " a") -0.4))
     (if (= in " ") 0.55 1)))                                                     ; confidence scaling (1 null-space MLP)
```

---

## Data model and syntax

### Program header & architecture legality

A `.shrdlu` file contains one top-level architecture form:

```scheme
(btga   (n N) <input> [<output>] (readout last|all) [bidirectional] [ape] [(blocks B K)] body ...)
(hybrid (n N) <input> [<output>] (readout last|all)                       [(blocks B K)] body ...)
(bgdn   (n N) <input> [<output>] (readout last|all)                       [(blocks B K)] body ...)
```

- **`<input>`:** `(in V)` for discrete tokens in `0..V-1` (binding `in` with `(domain in) = V`), `(tokenizer "ID")` when inputs are tokenized (enabling string token literals like `" of"` and defaulting `<output>` to the tokenizer's vocabulary unless overridden), or `val` for continuous scalars (binding `x`).
- **`<output>`** (required unless `(tokenizer "ID")` is used; all discrete forms bind `out` to the output class count):
  - `(out C)` — `C` discrete integer classes `0..C-1` (`out = C`).
  - `(out C none)` — `C + 1` classes (`0..C-1` plus `'none` at index `C`; `out = C + 1`).
  - `(out (sym0 sym1 ...))` — named discrete classes bound to `0..C-1` (`'sym0 = 0`, `'sym1 = 1`, ...; `out = C`).
  - `(out real)` — continuous scalar regression (`median`, `running_max`).
- **`n`** is always bound to the sequence length.
- **Multi-block `(hybrid ...)`:** allows arbitrary interleaving of `bGDN` and `bTGA` phases across multi-block DBC schedules. Optional `(blocks B K)` pins block count `B` and period `K`; omitted by default so programs stay hardware-agnostic.
- **Architecture legality:**

| Header | Masking & `pos` | Allowed non-local core forms |
|---|---|---|
| `btga` | Causal & NoPE by default; optional `bidirectional` and `ape` (`pos` bound iff `ape` is set; leaves room for `rope`/`alibi`) | `attend`, `attend~`, `at`; `prev` and `(cur-pos)` require `ape` (compile-time error on NoPE `btga`). `scan*` forbidden. |
| `hybrid` | Causal & NoPE (`pos` unbound) | `prev`, `scan`, `scan~`, `scan-dict`, `scan-dict~`, `scan-group`, `attend`, `attend~`, `at`. |
| `bgdn` | Causal & NoPE (`pos` unbound) | `prev`, `scan`, `scan~`, `scan-dict`, `scan-dict~`, `scan-group`. `attend*` / `at` forbidden. |

- **Binding & branching forms:** `define`, `let`, `let*`, `if`, `cond` (`(cond (test expr) ... (else expr))`), and `case`:
  ```scheme
  (case expr (k0 e0) ((vec k1 k2) e1) (else e2))
  ```
  Both `cond` and `case` require an `else` branch (every expression yields a total stream). Each `case` branch matches a single literal `k0` or a `vec` of literals `(vec k1 k2)` (lowering to `B_h` key remapping in 0 MLPs when used inside `(ref dict ...)`). The final body expression is the program's output: returning an `int`/`bool`/`real` emits a deterministic output, while returning a `vec` of length `out` emits output log-odds directly.

### Reader & lexical rules

`shrdlu` shares `asm.py::read()` with `etaoin`:
- **Symbol literals `'sym`:** `'none`, `'overwrite`, `'add`, `'flip`, and declared output labels like `'broken` are atomic symbol tokens (not a general Scheme `(quote ...)` reader macro — `'(a b)` is not valid; use `(vec a b)`).
- **Numbers & `-inf`:** whole-number literals (e.g. `0`, `1`, `4`) are read as polymorphic numeric atoms typed as `int` or `real` by context; `-inf` parses as IEEE `-∞` (used for attention masking).
- **Booleans & strings:** `#t` / `#f` are boolean literals; double-quoted strings `" of"` are token literals when `(tokenizer "ID")` is present.

### Streams and the 5 structural types

Every value in shrdlu is a **stream** (one value per token position `0..n-1`) with one of **5 structural types** (inferred statically; no phantom `kernel`, `logits`, `enum`, `pos`, or `phase` types):

| Type | Meaning | Typical DBC geometry |
|---|---|---|
| `real` | Continuous scalar (`x`, `d`, `rk`) | 1D direction |
| `bool` | Binary flag (`#t` / `#f`; promotes to `1` / `0` in arithmetic) | 1D bimodal direction (or exact `±1` via `bGDN` `output_norm`) |
| `int` | Discrete integer, token, or position with static domain `0..C-1` (plus optional sentinel `'none`); intermediate arithmetic may produce signed integers | Quotient, binary hypercube `{-1,+1}^k`, Welch ETF, simplex, or Fourier circle `(cos ωa, sin ωa)` depending on use |
| `vec` | Fixed-length 1D array/vector of scalars (`real`, `bool`, or `int`; no 2D nested `vec`s) — including tuples, local windows, histograms, CDFs, and output score vectors of length `out` | $K$-D linear / superposed subspace (or readout projection `W_U`) |
| `dict` | Bounded-capacity causal associative key→value dictionary (`scan-dict` / `scan-dict~`) | `bGDN` recurrent state matrix $S_t \in \mathbb{R}^{D \times D}$ |

**Omitted defaults & `'none` sentinel rules:**
- `prev`, `ref`, `attend`, and `latch` share one uniform omitted-default table: **`'none`** for `int`, **`0`** for `real` and `vec` (zero vector), **`#f`** for `bool`.
- `'none` represents missing/unwritten `int` values (out-of-bounds `prev`, missed `dict`/`attend` lookup, or skipped `scan-dict` write). `(= 'none 'none)` is `#t`, `(= x 'none)` tests for `'none` (macro `(none? x)`, which statically folds to `#f` on non-`int` types `real`/`bool`/`vec`), all order comparisons (`<`, `<=`, `>`, `>=`) involving `'none` evaluate to `#f`, and arithmetic (`+`, `-`, `*`, `/`, `div`, `%`, `max`, `min`) on `'none` propagates `'none`.
- Numeric casts `(real x)` (`int`/`bool` → `real`; identity on `real`/`vec` of `real`) and `(int x)` (exact integer-valued `real` → `int`) are 0-unit static type conversions used so exact counts (`count`, `count-of`, `rank`, `bin`) cleanly carry type `int`.

### Conventions

- **Argument order:** data/container first for element & lookup ops (`+`, `*`, `%`, `div`, `prev`, `ref`, `gather`, `in?`, `bin`); config/parameter first for combinators (`scan`, `scan~`, `scan-dict`, `scan-dict~`, `scan-group`, `window`, `ema`, `kth-largest`, `ptr-hop`); `(k v q [def])` uniformly across all lookup forms (`lookup`, `lookup-last`, `dict-lookup`); optional arguments always last.
- **Explicit binders:** `(vec-of (i C) body)` binds static coordinate `i ∈ 0..C-1`; `(attend (j) score val [default])` binds opaque attended position handle `j`, valid only in `(at j expr)`. Bare names always evaluate at the current position.
- **Associative `vec` folds (no variadics):** `+`, `*`, `max`, `min`, `and`, and `or` take either **two operands** `(op a b)` or **one `vec` operand** `(op v)` (`(+ (vec)) = 0`, `(* (vec)) = 1`, `(and (vec)) = #t`, `(or (vec)) = #f`). Comparisons (`=`, `<>`, `<`, `<=`, `>`, `>=`, plus `=~`, `<~` with optional `[w]`) are non-chaining binary ops (`=` also compares two equal-length `vec`s to `bool`). Unary `(- x)` negates scalars and `vec`s. Binary arithmetic (`+`, `-`, `*`, `/`) broadcasts symmetrically across `vec`+`vec`, `vec`+scalar, and scalar+`vec`; `if` branches must match in type/length.
- **Hard vs. soft `~` symmetry:** every soft primitive ends in `~` (`scan~`, `scan-dict~`, `attend~`, `if~`, `=~`, `<~`) and has the exact same argument shape as its hard counterpart.

---

## Core primitives

Every non-local primitive belongs to one of three sequence-access mechanisms — **local history** (`prev`), **causal scans** (`scan*`), and **global attention** (`attend*`, `at`) — followed by **vectors, local math, and control**.

### 1. Local history (`bGDN` `K`-tap causal conv)

| Form | Kind | Semantics | DBC realization |
|---|---|---|---|
| `(prev expr [k] [pad])` | **Hard** | Value of `expr` from `k` positions earlier (compile-time constant `k >= 0`, default `k = 1`; `(prev expr 0 pad) = expr`). For $t < k$, uses `pad` (uniform omitted-default table). Works on scalars and `vec`s. | **0 extra layers on `bGDN`:** linear combinations of `(prev x i)` (`i < conv_size`) fold directly into `q_conv`, `k_conv`, or `v_conv`; conjunctions of matches (`ngram?`) fold into 1 conv + SiLU neuron. On `btga`, requires `ape` and lowers to `(gather expr (- pos k) pad)`. |

### 2. Causal scans (`bGDN` `alpha`, `beta ∈ (0, 2)`, `B_h`, `output_norm`)

All causal running state shares one `scan*` family (accumulating from `0` to `t`):

| Form | Kind | Semantics | `bGDN` realization |
|---|---|---|---|
| `(scan decay val [init])` / `(scan~ decay val [init])` | Hard / Soft | Causal gated linear scan $s_t = \text{decay}_t \cdot s_{t-1} + \text{val}_t$ (`s_{-1} = init`, default `0`), working uniformly on **scalars and `vec`s** with **`decay ∈ [-1, 1]`**. Hard `scan` uses discrete `decay ∈ {-1, 0, +1}`; soft `scan~` uses continuous `decay ∈ [-1, 1]` over `real` / `vec` of `real`. Bounded integer-valued `scan`s (e.g. `prefix-count`) may be used as `dict` keys. | **1 `bGDN` head, 1 layer:** `α_t (1 - β_t)` spans `[-1, +1]` continuously via `α ∈ [0,1]` and `β ∈ [0,2]`. Non-zero `init` shifts state from hardware $S_{-1} = 0$ (e.g. `prefix-parity` runs $S_t \in \{0, 2\}$). Compiler folds `output_norm` onto `(> (scan ...) 0)` / `(< (scan ...) 0)` for 0-MLP checks. |
| `(scan-dict decay key val [mode])` / `(scan-dict~ decay key val [mode])` | Hard / Soft | Causal associative `dict` scan from `(key, val)` writes. `key` must be `int` or `vec` of `int`/`bool`; writes are skipped whenever `key` is `'none` **or is a `vec` containing `'none`**. Step `t` first applies retention $S_{t-1} \leftarrow \text{decay}_t \cdot S_{t-1}$ (hard `decay ∈ {0, 1}` where `0` clears before writing; soft `decay ∈ [0, 1]`, constant or data-dependent, on `real` / `vec` of `real` values), then updates `key` under `mode`: `'overwrite` (default, `β = 1`, `d_t[k] = v_t`, unwritten → omitted default), `'add` (`real`/`vec`/`int` values, `d_t[k] = d_{t-1}[k] + v_t`, unwritten → `0`), or `'flip` (`real`/`vec` values, `β = 2` Householder reflection `d_t[k] = 2·v_t - d_{t-1}[k]`, unwritten → `0`, so `v = 0.5` flips `0 ↔ 1`). Read via `(ref d q [default])` (`default` applies on unwritten `'overwrite` keys; `'add`/`'flip` start at `0`). | **1 `bGDN` layer:** conv-aligned `(k, v, q)` + dynamic `α_t` reset/decay + delta-rule `β ∈ {1, 2}` (`'add` realized with small `β` and scaled `v/β`) + `B_h` key remapping (via `case` on `q`). |
| `(scan-group group elem [init])` | **Hard** | Causal running product $s_t = s_{t-1} \circ \text{elem}_t$ (`init` defaults to group identity `0`) in a named finite group: `(mod+ p)` (`0..p-1`), `s3-mul` ($A_3$-first one-line permutations `0=(0,1,2), 1=(1,2,0), 2=(2,0,1), 3=(1,0,2), 4=(2,1,0), 5=(0,2,1)` with `(a ∘ b)(i) = a(b(i))`), `d4-mul` (`0..3 = r^k`, `4..7 = s·r^k`, `r^4 = s^2 = e`, `rs = sr^{-1}`). | **1–2 `bGDN` layers:** orthogonal/Householder transitions `I - β k kᵀ` (`β ∈ (1, 2]`) compose cyclic rotations and non-Abelian groups in $S_t$. |

*Guardrail:* raw matrix recurrences, unfactored conv weight vectors, dense continuous `α`/`β` tables, and bare `RMSNorm_D` calls are never valid `shrdlu`.

### 3. Global attention (`bTGA` split-Q/K bilinear routing)

| Form | Kind | Semantics | `bTGA` realization |
|---|---|---|---|
| `(attend (j) score val [default])` / `(attend~ (j) score val [default])` | Hard / Soft | Attends across all valid positions `j` (causal by default; all `0..n-1` under `bidirectional`) using scalar `score` (`'none` forbidden in `score`; use `(if pred score -inf)` to mask), returning the attention-weighted `val` (or `default` / uniform type default when every `j` evaluates to `-inf`). Hard `attend` is winner-take-all: averages tied winners on `real` and `vec` of `real`, and breaks ties by **smallest `j`** on discrete types (`int`, `bool`, and `vec` of `int`/`bool`) so `val`'s type is always preserved (`score = 0` is uniform mean on `real` / `vec` of `real`). Soft `attend~` is unit-temperature softmax `softmax(score)` over `real` / `vec` of `real` (scale `score` with `(* score β)` or `(/ score t)` for any temperature). Anti-pointers negate `score` and the `attend` output (`(- (attend (j) (- sc) ...))`). | Co-gated OV bundle(s) + split Q/K neurons wired via `B_h`. Separable `(i, j)` `val` expressions (`(* q-pred (at j v))`, `(if (= s (at j s)) 1.0 0.0)`, `(if (< (at j x) x) 1.0 0.0)`) and enclosing `(ref (attend ...) by)` lower directly into gated OV units in **0 extra MLPs**. |
| `(at j expr)` | Scope form | Inside `attend` / `attend~`, evaluates `expr` at attended position `j` (while bare names always evaluate at the current position). `j` is an **opaque handle** valid only as the first argument to `at` — never a bare `int` — so NoPE models cannot leak `pos`. Nests lexically across nested `attend` forms. | Separates Q-side reads (`expr`) from K-side / V-side reads (`(at j expr)`). |

Inside `attend` / `attend~`, `score` is built purely from ordinary operators:
- **Bilinear Q/K wires:** `(* q (at j k))` or `(dot q (at j k))` lower directly to `Q --B_h--> K` wires.
- **Comparisons & relations:** `=`, `<`, `=~`, `<~`, and `(paired? (vec a0 ...) (vec b0 ...) q (at j k))` (plus derived macros `<>`, `<=`, `>`, `>=`) lower to rectangular signed `B_h` over compressed binary/ETF codes or staggered SiLU Q/K bands (`0` MLPs).
- **Masking:** `(if pred score -inf)` masks non-matching keys (falling back to `default` if all are `-inf`).

### 4. Vectors, indexing, local math, and control (SwiGLU MLP + OV + Block AttnRes)

| Form | Semantics | Realization & efficiency |
|---|---|---|
| `(vec e0 e1 ...)` | Fixed-length 1D `vec` literal over explicit scalar expressions. **FM1 guardrail:** large literal arrays of raw float weights are forbidden. | **0 units** (packs existing slots into a contiguous view). |
| `(vec-of (i C) body)` | Static-domain 1D `vec` comprehension evaluating scalar `body` for `i = 0..C-1` (e.g. `(vec-of (c out) (if (= c tok) 1 0))`, `(vec-of (i 3) (prev x i))`). | **0 units** (lifts discrete streams / sparse output token sets directly into linear / `W_U` subspaces, or unrolls parallel element ops). |
| `(len v)`, `(domain s)` | Static compile-time integer intrinsics: length of `vec` `v`, domain size `C` of `int` `s`. | **0 units** (compile-time constant). |
| `(real x)`, `(int x)` | Numeric type conversions: `(real x)` promotes `int`/`bool` → `real` (identity on `real` / `vec` of `real`); `(int x)` narrows an exact integer-valued `real` → `int`. | **0 units** (static type conversion). |
| `(ref container key [default])` | Unified lookup over **`vec`** (extract coordinate `key`, 0 units for constant `key`, fuses `(ref (attend ...) by)` into `|V|` gated OV units in 0 Q/K under uniform score) and **`dict`** (query `bGDN` associative state `container` at `key`, optional `default`; discrete key remappings like `(ref d (case q ...))` fold into `B_h` in 0 MLPs). | **0 units** (const `vec` index), gated OV fusion (`vec` attend), or `bGDN` `B_h` readout (`dict`). |
| `(argmax v)` | Index of largest coordinate of `vec` `v` (smallest index on tie) → `int`. | **0 units** at final readout (`W_U` argmax) or 1 sublayer internally. |
| `+`, `-`, `(* x c)`, `(/ x c)` | Affine combinations & constant scaling (elementwise on `vec`s; `(+ v)` sums `v`; unary `(- x)` negates scalars and `vec`s). | **0 units** (folded into read vectors). Pure functions of `pos` (under `ape`) are also **0 units**. |
| `*`, `/` | Dynamic product `(* a b)` (scalar×scalar, elementwise `vec`×`vec`, `vec`×scalar `(* scores conf)`, 1-arg `vec` product `(* v)`, or bilinear Q/K inside `attend`) and dynamic division `(/ a b)`. | 2–4 SwiGLU units (1 collinear SwiGLU for `(* x x)`); fuses into OV gate when one factor is an `attend`; **1 `W_U`-null-space MLP unit** when scaling final output scores (`ρ`-modulation). |
| `(div a p)`, `(% a p)` | Floor integer division and Euclidean remainder (`0..p-1`) by positive integer constant `p`. | **0 units** on `pos` or `embed` quotient; **$O(K)$ Fourier clock units** for modular sums `(% (+ a b) p)`. |
| `max` | Binary `(max a b)` or 1-arg `vec` maximum `(max v)`. | **1 sublayer:** 1–2 SwiGLU units (or tree/attention for wide `vec`s). |
| `=`, `<` | Binary equality (scalars, or equal-length `vec`s elementwise) and strict order → `bool`. | **1 sublayer:** 1–2 threshold units (constant-`v` OV at `attn` or SwiGLU at `mlp`). |
| `(=~ a b [w])`, `(<~ a b [w])` | Soft proximity `exp(-((a - b) / w)^2) ∈ (0, 1]` and soft order `sigmoid((b - a) / w) ∈ (0, 1)` (default `w = 1`; doubles as a `[0, 1]` soft gate for `if~`/`latch~`). | Staggered SiLU Q/K bands inside `attend` or smooth SwiGLU bump locally. |
| `(paired? ks vs a b)` | Finite discrete relation: `#t` iff `(a, b) = (ref ks m, ref vs m)` for some index `m` (`ks`, `vs` are parallel 1D constant `vec`s, e.g. `(paired? (vec "(" "[") (vec ")" "]") q (at j k))`). | **1 signed `B_h` matrix (0 MLPs)** inside `attend`; 1 sublayer locally. |
| `not`, `and` | Unary `not` (0 units); binary `(and a b)` or 1-arg `vec` fold `(and v)`. | SwiGLU / constant-`v` OV. |
| `(if cond a b)` / `(if~ gate a b)` | Hard conditional branch (`cond`, `case` expand to nested `if`; matching branch types) or soft convex blend `gate · a + (1 - gate) · b` (`gate ∈ [0, 1]`, `real` / `vec` of `real` branches). | **0 MLPs & 0 OV units** via a dynamic Block AttnRes router when `a` and `b` live in different residual banks; otherwise OV gate or MLP. |

### 5. Honest hole

| Form | Semantics |
|---|---|
| `(? (from s1 ...) (type T))` | Opaque sub-circuit with known typed inputs and output type `T` (`real`, `bool`, `(int C)`, `(vec N)`, or `dict`), used whenever real units are dense, polysemantic, or fail strict DOF / causal verification. |

---

## Standard macro library

A lean, hygienic, zero-`lambda` set of Scheme macros expanding into the core:

### Derived core operators & `vec` helpers (0 extra units)
```scheme
;; Comparisons, logic & extrema (strictly binary comparisons; `or` and `min` also accept 1-arg `vec`)
(<> a b)                      ; => (not (= a b))
(> a b)                       ; => (< b a)
(<= a b)                      ; => (and (vec (not (none? a)) (not (none? b)) (not (< b a))))
(>= a b)                      ; => (and (vec (not (none? a)) (not (none? b)) (not (< a b))))
(or a b)                      ; => (not (and (not a) (not b)))
(or v)                        ; => (not (and (vec-of (i (len v)) (not (ref v i)))))
(min a b)                     ; => (- (max (- a) (- b)))
(min v)                       ; => (- (max (- v)))
(abs x)                       ; => (max x (- x))
(argmin v)                    ; => (argmax (- v))
(none? x)                     ; => (= x 'none)

;; Vector helpers (compile-time unrolled over `vec-of`, `ref`, `len`)
(cumsum v)                    ; => (vec-of (i (len v)) (+ (vec-of (k (+ i 1)) (ref v k))))
(dot u v)                     ; => (+ (* u v))
(one-hot tok [C])             ; => (vec-of (c C) (if (= c tok) 1.0 0.0))     ; real 0/1 vec; default C = out
(bin x cutpoints)             ; => (+ (vec-of (m (len cutpoints)) (if (>= x (ref cutpoints m)) 1 0)))  ; -> int
```

### Position, local history & causal scans
```scheme
;; Architecture-aware position & prefix length (`cur-pos` errors on NoPE `btga`)
(cur-pos)                     ; => pos (when ape) | (step-index) (on hybrid/bgdn)
(cur-len)                     ; => n (when bidirectional) | (+ (cur-pos) 1) (otherwise)

;; Local causal windows (fold into bGDN convs)
(window k x)                  ; => (vec-of (i k) (prev x i))                  ; scalar x only; [x_t, ..., x_{t-k+1}]
(ngram? pat x)                ; => (and (vec-of (i (len pat)) (= (prev x (- (- (len pat) 1) i)) (ref pat i))))
                              ;    `pat` is oldest-to-newest `vec` (left-to-right text order, matching `etaoin` conv)

;; Running state & associative `dict` (over `scan` / `scan~` / `scan-dict`)
(prefix-sum x)                ; => (scan 1 x)
(prefix-count pred)           ; => (scan 1 (if pred 1 0))
(prefix-any? pred)            ; => (> (scan 1 (if pred 1 0)) 0)               ; 0-MLP via bGDN output_norm
(prefix-parity pred)          ; => (> (scan (if pred -1 1) 0 -1) 0)           ; Householder β=2 (S_t in {0, 2})
(step-index)                  ; => (- (scan 1 1) 1)                           ; 0..n-1 on hybrid/bgdn
(since reset?)                ; => (scan (if reset? 0 1) (if reset? 0 1))
(latch write? val [init])     ; => (ref (scan-dict 1 (if write? 0 'none) val) 0 init)  ; 1 bGDN head, all types
(latch~ gate val)             ; => (scan~ (- 1 gate) (* gate val))            ; gate in [0, 1]
(ema decay val)               ; => (scan~ decay (* (- 1 decay) val))          ; works on scalar & vec
(dict-lookup k v q [def])     ; => (ref (scan-dict 1 k v) q def)
```

### Attention, search, pointers & histograms
```scheme
;; Pooling, selection, extrema, rank & pointers (over `attend`; prefix-scoped when causal)
(mean x)                      ; => (attend (j) 0 (real (at j x)))
(sum x)                       ; => (* (mean x) (cur-len))
(frac pred)                   ; => (mean (if pred 1.0 0.0))
(count pred)                  ; => (int (* (frac pred) (cur-len)))            ; -> int
(exists? pred)                ; => (attend (j) (if (at j pred) 0 -inf) #t #f)
(gather arr idx [def])        ; => (attend (j) (if (= idx (at j (cur-pos))) 0 -inf) (at j arr) def)
                              ;    compiler folds (gather arr (cur-pos)) => arr (0 layers)
(lookup k v q [def])          ; => (attend (j) (if (= q (at j k)) 0 -inf) (at j v) def)
(lookup-last k v q [def])     ; => (attend (j) (if (= q (at j k)) (at j (cur-pos)) -inf) (at j v) def)
(argmax-of score val)         ; => (attend (j) (at j score) (at j val))
(max-of x)                    ; => (argmax-of x x)
(rank x)                      ; => (int (* (attend (j) 0 (if (< (at j x) x) 1.0 0.0)) (cur-len)))  ; -> int, 0 = min
(kth-largest k x)             ; => (attend (j) (if (= (at j (rank (- x))) (- k 1)) 0 -inf) (at j (cur-pos))) ; bidirectional only
(prev-same s val [def])       ; => (attend (j) (if (and (< (at j (cur-pos)) (cur-pos)) (= s (at j s))) (at j (cur-pos)) -inf) (at j val) def)
(window-argmax k x)           ; => (attend (j) (if (between? (- (cur-pos) (- k 1)) (at j (cur-pos)) (cur-pos)) (at j x) -inf) (at j (cur-pos)))
(ptr-hop k ptr next-ptr)      ; => compile-time binary exponentiation over `gather`:
                              ;    k=0: ptr
                              ;    k even: (let ((f2 (gather next-ptr next-ptr))) (ptr-hop (div k 2) ptr f2))
                              ;    k odd:  (ptr-hop (- k 1) (gather next-ptr ptr) next-ptr)

;; Histograms & output score helpers (prefix-scoped when causal)
(hist s)                      ; => (mean (one-hot s (domain s)))
(count-of s)                  ; => (int (* (attend (j) 0 (if (= s (at j s)) 1.0 0.0)) (cur-len)))  ; -> int, 0-QK gated OV
(mode s)                      ; => (argmax (hist s))
(cdf s)                       ; => (cumsum (hist s))
(vote cond targets [w])       ; => (* (vec-of (c out) (if (in? c targets) 1.0 0.0)) (if cond w 0.0))  ; default w = 1.0
```

### Functional
```scheme
(-> x (f a) (g b))            ; => (g (f x a) b)                              ; thread-first pipe
(in? x vals)                  ; => (or (vec-of (i (len vals)) (= x (ref vals i))))  ; `vals` is a `vec`
(between? lo x hi)            ; => (and (<= lo x) (<= x hi))
```

---

## Compiler alignment (v4 targets)

`shrdlu` v4 is co-designed with the v4 mechanistic compiler ([compiler.md](compiler.md)) so compiled listings match or beat real simplified DBC models without search:

- **Multi-block DBC & Block AttnRes routers:** arbitrary `(blocks B K)` scheduling with `2×H / 0.5×D` head geometry; static overwrite routers `(router 0 (bias -15 15))` for 0-unit full-width slot reuse across layers; dynamic routers `(router q b)` for 0-MLP `(if cond early late)` and `(if~ gate early late)` across banks.
- **Usage-driven `int` representations:** automatic equivalence-class quotient in `embed` (`flip_flop`, `since_zero`), direct Fourier circles for modular arithmetic (`modadd`), and binary hypercube `{-1, +1}^k` / Welch ETF superposed codes for discrete streams (`kv_overflow`, `hop4`, `reverse`).
- **Low-rank rectangular `B_h` factorization:** `O(log V)` Q/K channels for `=` on hypercube codes, and direct signed rectangular `B_h` compilation for `paired?`, permutations, and windows.
- **Full `bGDN` & OV-gate lowering:** `output_norm` for 0-MLP `(> (scan ...) 0)` / `(< (scan ...) 0)`, continuous monotonic clocks for NoPE `step-index`, full `q_conv`/`k_conv`/`v_conv` folding for `prev`/`window`/`ngram?`, `(ref (attend ...))` & `(if (= s (at j s)) 1 0)` OV-gate fusion, 1-unit `W_U`-null-space score scaling for `(* scores conf)`, and post-compile 0-KL canonicalization + minimal-width pruning.
