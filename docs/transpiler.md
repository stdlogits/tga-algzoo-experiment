# Transpiler & Detranspiler (`python ↔ shrdlu v4`)

*Status: Python direction implemented and verified for **shrdlu v4** (`tga_algzoo/transpile/py_to_shrdlu.py`, `tga_algzoo/transpile/shrdlu_to_py.py`, `tests/test_transpile.py`); Rust target planned.*

[shrdlu](shrdlu.md) is the circuit-level intermediate representation sitting between human programming languages and neural-network assembly ([etaoin](etaoin.md)). The **transpiler** and **detranspiler** complete the two-way tower:

```text
python/rust  --transpiler-->  shrdlu  --compiler-->  etaoin  --assembler-->  weights
python/rust  <--detranspiler--  shrdlu  <--decompiler-- etaoin  <--simplifier--  etaoin  <--disassembler--  weights
```

- **Detranspiler (`shrdlu v4 → python`, `detranspile.py`):** turns a checked `shrdlu.Program` (after `shrdlu_opt.simplify_shrdlu`) into clean, standalone Python 3 code with **zero runtime dependency on `tga_algzoo`, `torch`, `etaoin`, or hidden weights** (Python stdlib only).
- **Transpiler (`python → shrdlu v4`, `transpile.py`):** lowers a bounded, statically analyzable subset of Python (via `ast`) into validated **shrdlu v4** (pure core forms + standard macros, zero legacy v3 forms), which `compile.compile_program` and `asm.assemble` turn directly into `btga`, `hybrid`, or `bgdn` weights.

Keeping `shrdlu` as the typed circuit IR gives both directions one architecture-aware boundary where exact optimizations (`shrdlu_opt.py`), causal verification (`decompile.py`, `peel.py`), and mechanistic compilation (`compile.py`) live once.

---

## 1. Detranspiler (`shrdlu v4 → python`)

The detranspiler lowers every shrdlu v4 core form and standard macro while preserving idiomatic control flow:

- **Single-pass streaming loop fusion:** causal programs without `attend*` (`bgdn` and `bGDN`-spine `hybrid` circuits like `prefix_parity`, `flip_flop`, `since_zero`, `dyck`, `dyck2`, `kv_overwrite`, `induction`, `s3_compose`, `count_distinct`) fuse into one `for t, tok in enumerate(tokens):` loop with $O(1)$ per-token state.
- **Sequence-array SSA:** programs using `attend` / `attend~` (including `btga` bidirectional/APE algorithms and `hybrid` LM circuits) emit clean per-stream loops and comprehensions, hoisting independent non-local subexpressions inside `(at j ...)` and supporting lexically nested `attend`.
- **Exact v4 semantics:**
  - All architectures default to causal + NoPE; `btga` emits `bidirectional=True` and/or `ape=True` only when set.
  - All five `<output>` forms: `(out C)`, `(out C none)` (`out=(C, 'none')`), `(out (sym0 ...))` (hoisted uppercase constants `BROKEN = 0`, ...), `(out real)` (`out='real'`), and `(tokenizer "ID")` (sparse `dict[str, float]` score vectors over tokens so standalone Python executes without hardcoding vocabulary size).
  - Exact `'none` sentinel rules: `None` comparisons (`<`, `<=`, `>`, `>=`) return `False`, `(= 'none 'none)` returns `True`, and arithmetic propagates `None`.
  - Exact `scan-dict` / `scan-dict~` semantics: retention/reset (`decay = 0` clears before step `t`'s write), composite tuple keys skipping writes whenever any element is `None`, and all three modes (`'overwrite`, `'add`, `'flip`).
  - Exact hard `attend` tie-breaking: smallest `j` on discrete types (`int`, `bool`, `vec` of `int`/`bool`) vs. uniform average of tied winners on `real` / `vec` of `real`; unit-temperature softmax for `attend~`.
  - Honest holes `(? (from s1 ...) (type T))` lower to an explicit `opaque_hole(inputs=(...), out_type=...)` stub — never hidden weights.

### Mapping `shrdlu v4` forms to Python

| `shrdlu v4` form | Standalone Python |
|---|---|
| `(prev x [k] [pad])` | `x[t - k] if t >= k else pad` |
| `(window k x)` / `(ngram? pat x)` | `[x[t - i] if t >= i else pad for i in range(k)]` / `t >= k - 1 and x[t - k + 1 : t + 1] == pat` |
| `(scan d v [init])` / `(scan~ d v [init])` | `s = init; ... s = d * s + v` (scalar or `vec`) |
| `(prefix-sum x)` / `(prefix-count p)` / `(prefix-any? p)` / `(prefix-parity p)` | `s += x` / `if p: cnt += 1` / `if p: seen = True` / `if p: parity = not parity` |
| `(since rst)` / `(latch w v [init])` / `(latch~ g v)` / `(ema d v)` | `cnt = 0 if rst else cnt + 1` / `if w: state = v` / affine blend recurrences |
| `(scan-dict[~] d k v [mode])` + `(ref mem q [def])` | `dict` with decay/reset, `None`/tuple-`None` skip, `'overwrite`/`'add`/`'flip`, and `.get(q, def)` |
| `(scan-group (mod+ p)\|s3-mul\|d4-mul elem)` | `state = (state + elem) % p` / `s3_mul(state, elem)` ($A_3$-first table) / `d4_mul(state, elem)` |
| `(attend[~] (j) score val [def])` + `(at j e)` | Explicit `for j in range(n)` (or `range(t + 1)`) scoring loop with exact tie-breaking / softmax |
| `(gather arr idx [def])` / `(ptr-hop k ptr nxt)` | `arr[idx]` (with bounds/default) / `for _ in range(k): cur = [nxt[i] for i in cur]` |
| `(lookup k v q [def])` / `(lookup-last k v q [def])` / `(prev-same s v [def])` | `next((v[j] for j in [reversed(]range(...)[)] if ...), def)` |
| `(argmax-of sc v)` / `(max-of x)` / `(rank x)` / `(kth-largest k x)` / `(window-argmax k x)` | `max(..., key=...)`, `sum(1 for j in ... if x[j] < x[t])`, window argmax |
| `(vec ...)` / `(vec-of (i C) body)` / `(ref v i)` / `(argmax v)` / `(cumsum v)` / `(dot u v)` / `(bin x cuts)` | Native lists, comprehensions, indexing, `max(range(len(v)), key=...)`, `sum(...)` |
| `(one-hot tok [C])` / `(vote cond targets [w])` | Dense 0/1 list (finite `out`) or sparse `dict[Tok, float]` (tokenizer LM) |
| `(paired? ks vs a b)` / `(in? x vals)` / `(between? lo x hi)` | `(a, b) in zip(ks, vs)` / `x in vals` / `lo <= x <= hi` |
| `(if c a b)` / `(if~ g a b)` / `(cond ...)` / `(case ...)` | `a if c else b` / convex blend / `if`/`elif`/`else` |
| `(? (from s1 ...) (type T))` | `opaque_hole(inputs=(s1, ...), out_type=...)` |

---

## 2. Transpiler (`python → shrdlu v4`)

A Python function specifies its v4 architecture header via `@shrdlu_program(...)` (defaulting to causal + NoPE on all three architectures):

```python
@shrdlu_program(
    arch="hybrid",              # "btga" | "hybrid" | "bgdn"
    n=8,                        # sequence length
    vocab=None,                 # int V for (in V); omit with val=True for continuous `val`
    out=2,                      # int C, (C, "none"), ("lbl0", ...), "real", or None (with tokenizer)
    out_none=False,             # shorthand for (out C none) when out=C
    readout="all",              # "all" | "last"
    bidirectional=False,        # btga only
    ape=False,                  # btga only
    blocks=None,                # optional (B, K)
    tokenizer=None,             # optional tokenizer ID string
    val=False,                  # True for continuous scalar input `val`
)
```

### Supported Python subset

1. **Local math, vectors & control flow:** binary arithmetic (`+`, `-`, `*`, `/`, `//` → `div`, `%` → `%`, integer `**`, `abs`, `min`, `max`), strictly binary comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`), chained `lo <= x <= hi` → `(between? lo x hi)`, membership `x in (...)` → `(in? x (vec ...))`, `(a, b) in zip(ks, vs)` → `(paired? ks vs a b)`, `if`/`elif`/`else` → `if`/`cond`, Python 3.10+ `match`/`case` → `case`, list/tuple literals → `vec`, `[body for i in range(C)]` → `vec-of`, `[f(v) for v in vec]` → elementwise `vec-of`, `sum(v)`/`math.prod(v)`/`all(v)`/`any(v)` → 1-arg `vec` folds.
2. **Causal streaming loops (`for tok in tokens:` / `for t, tok in enumerate(tokens):`):**
   - Lookback registers (`prev2 = prev1; prev1 = tok`) and lag indexing (`tokens[t - k] if t >= k else pad`) → `(prev ...)`.
   - Window / n-gram checks → `(window k x)`, `(ngram? pat x)`.
   - Linear affine recurrences (`s = d * s + v`) → `(prefix-sum ...)`, `(prefix-count ...)`, `(ema ...)`, `(latch~ ...)`, `(scan ...)`, `(scan~ ...)`.
   - Boolean parity (`p = not p` / `p ^= cond`) → `(prefix-parity cond)`, OR (`if c: seen = True`) → `(prefix-any? c)`, resetting counters → `(since rst)`, conditional latches → `(latch w v [init])`.
   - Group scans (`s3_mul`, `d4_mul`, `(s + elem) % p`) → `(scan-group ...)`.
   - Associative dicts (`mem = {}`) with overwrite, add (`mem[k] = mem.get(k, 0) + v`), flip (`2 * v - mem.get(k, 0.0)`), composite tuple keys `mem[(k1, k2)]`, resets (`mem.clear()`), decays, and both read-after-write and read-before-write → `(scan-dict[~] ...)` + `(ref ...)`.
   - LM score dictionaries (`logits = {}`, `logits[tgt] = logits.get(tgt, 0.0) + w`, `for tgt in targets: ...`, `{k: v * scale for k, v in logits.items()}`) → pure v4 `vec` score algebra using `(one-hot ...)`, `(vote ...)`, `+`, `-`, `*`, `/`.
3. **Attention & sequence reductions (`[... for t in range(n)]` and `for t in range(n):`):**
   - `arr[idx]` → `(gather arr idx [def])`; `for _ in range(K): cur = [nxt[p] for p in cur]` → `(ptr-hop K cur nxt)`.
   - `sum(...) / n`, `sum(1 for j in ... if pred)`, `any(...)`, `max(...)`, `max(rng, key=lambda j: ...)`, `next((... for j in [reversed(]rng[)] if ...), def)` → `(attend ...)` and standard attention macros.
   - Explicit nested `for j in range(...):` scoring loops and `_attend_hard` / `_attend_soft` → `(attend ...)` / `(attend~ ...)`.

### Explicit rejections (`TranspileError` with `.lineno` and `.reason`)

- Unbounded loops (`while`), recursion, dynamic list mutation (`pop`, `clear`, `extend`, `insert`, `remove`, `sort`, `reverse`, conditional or repeated `append`), nested dicts (`d[k] = {}`, `d[k1][k2] = v`), non-constant `//` or `%` divisors, unsupported statements (`try`/`except`, `class`, `yield`, `with`, `async`), removed v3 flags (`causal`, `nope`), and illegal architecture combinations (`bidirectional`/`ape` on `hybrid`/`bgdn`).
- Every transpiled program is statically validated with `shrdlu.check_program(prog) == []` and never emits variadic ops, variadic comparisons, or legacy v3 forms.

---

## 3. Verification & API

1. **Detranspiler exactness (`shrdlu v4 → python`):** `detranspile.verify_detranspiled(prog, x)` executes the standalone Python in a clean namespace and verifies bit-for-bit / `< 1e-5` agreement against `shrdlu.eval_program(prog, x)`.
2. **Transpiler exactness (`python → shrdlu v4`):** `transpile.transpile(fn_or_src)` lowers Python to checked shrdlu v4 matching direct Python execution under `shrdlu.eval_program`.
3. **Full round-trip (`shrdlu v4 → python → shrdlu v4`):** detranspiling any hole-free (or hole-annotated) v4 program and re-transpiling back preserves exact `shrdlu.eval_program` semantics across algorithmic tasks and LM score-algebra circuits.

### CLI & Python API

```bash
# Detranspile a .shrdlu v4 program to standalone Python
tga-algzoo detranspile program.shrdlu -o program.py [--no-simplify]

# Transpile a @shrdlu_program Python file to .shrdlu v4 (and optionally compile to .etaoin)
tga-algzoo transpile algo.py -o algo.shrdlu [--compile algo.etaoin]
```

```python
from tga_algzoo import detranspile, transpile

py_src = detranspile.detranspile(prog, func_name="run")
report = detranspile.verify_detranspiled(prog, x)

prog2 = transpile.transpile(py_src)
prog3, listing = transpile.compile_python(py_src)
```
