# Transpiler & Detranspiler (`python ↔ shrdlu`)

*Status: Python direction implemented and verified (`tga_algzoo/transpile.py`, `tga_algzoo/detranspile.py`, `tests/test_transpile.py`); Rust target planned.*

[shrdlu](shrdlu.md) is the circuit-level intermediate representation sitting between human programming languages and neural-network assembly ([etaoin](etaoin.md)). The **transpiler** and **detranspiler** complete the two-way tower:

```text
python/rust  --transpiler-->  shrdlu  --compiler-->  etaoin  --assembler-->  weights
python/rust  <--detranspiler--  shrdlu  <--decompiler-- etaoin  <--simplifier--  etaoin  <--disassembler--  weights
```

- **Detranspiler (`shrdlu → python/rust`, `detranspile.py`):** turns a decompiled (or hand-written) `.shrdlu` circuit program into idiomatic, runnable, human-readable Python (and later Rust) source code — separating stateful/algorithmic control flow from declarative soft-evidence rule tables and marking unlifted holes cleanly.
- **Transpiler (`python/rust → shrdlu`, `transpile.py`):** lowers a clean, statically analyzable subset of Python (and later Rust) into `.shrdlu`, which `compile.py` and `asm.assemble` turn directly into a working `btga`, `hybrid`, or `bgdn` checkpoint.

Keeping `shrdlu` as the typed circuit IR rather than compiling Python directly to `etaoin` (or decompiling `etaoin` directly to Python) gives both directions one clean, architecture-aware boundary where exact optimizations (`shrdlu_opt.py`), causal verification (`decompile.py`, `peel.py`), and structural lowering (`compile.py`) live once.

---

## 1. Detranspiler (`shrdlu → python/rust`)

The detranspiler takes a simplified, checked `shrdlu.Program` (after `shrdlu_opt.simplify_shrdlu`) and emits standalone, executable code with **zero dependency on `etaoin` or hidden tensor weights**.

### Mapping `shrdlu` primitives to Python (and Rust)

| `shrdlu` form | Idiomatic Python | Idiomatic Rust (future) |
|---|---|---|
| `(define-rep p (in? in (" of" " for")))` | Named set constant `OF_FOR = {" of", " for"}` + `p = [t in OF_FOR for t in toks]` | `const OF_FOR: &[&str] = &[" of", " for"];` |
| `(shift k x)` | `x[t - k] if t >= k else pad` | `if t >= k { x[t - k] } else { pad }` |
| `(accum 1 v)` / `(accum~ d v)` | `s = 0.0; for t in range(n): s = d * s + v[t]` | `let mut s = 0.0; for t in 0..n { s = d * s + v[t]; }` |
| `(latch w v init)` | `state = init; ... if w[t]: state = v[t]` | `let mut state = init; if w[t] { state = v[t]; }` |
| `(toggle flip? init)` | `parity ^= flip[t]` | `parity ^= flip[t]` |
| `(scan-group op x)` | `state = op(state, x[t])` | `state = op(state, x[t])` |
| `(kv-store k v)` + `(kv-get st q d)` | `mem = {}; ... pred = mem.get(q[t], d); if k[t] is not None: mem[k[t]] = v[t]` | `HashMap<Tok, Val>` lookup + overwrite |
| `(fetch (select (where pred score)) val d)` | Explicit argmax scan over `j <= t` (causal) or `0..n` (bidirectional) matching `pred(t, j)` | `Iterator::max_by` over valid `j` |
| `(fetch (select~ score) val)` | Softmax-weighted helper `soft_fetch(scores, val)` | `soft_fetch(&scores, &val)` |
| `(gated-pool uniform by fn)` / `(mean ...)` | Group-conditional average / running prefix mean | Typed helper over slice `0..=t` |
| `(cond ...)` / `(bin x cuts)` / `(% x p)` | Native `if / elif / else`, `bisect_right(cuts, x)`, `x % p` | Native `match`, `partition_point`, `x % p` |
| `(combine [base] (boost/suppress/copy ...))` | **Declarative weighted rule table** `RULES = [Rule(pred, targets, weight), ...]` + `apply_rules(logits, ...)` | Static `&[Rule]` table + `apply_rules(&mut logits)` |
| `(scale-temp logits T)` | `logits /= T[t]` | `for v in &mut logits { *v /= t_val; }` |
| `(? (in s1 ...) (out type))` | Explicit `opaque_hole(inputs=(s1, ...), out_type=...)` (honest placeholder — never hidden weights) | `opaque_hole!((s1, ...), OutType)` |

### Handling `combine` without turning code into spaghetti

For algorithmic tasks (AlgZoo, census, code/math subcircuits), detranspiled code is pure control flow, loops, counters, hash maps, and arithmetic. For language models, a substantial share of the model is genuinely an additive soft-evidence ensemble over token classes. Rather than emitting hundreds of nested `if` branches:

1. **Hoist token classes** into readable top-level constants (`PREPOSITIONS = {" of", " for", ...}`, `PLURAL_PRONOUNS = {" they", " you", " we", ...}`).
2. **Emit `(combine ...)` as a declarative rule table** grouped cleanly into *Stage 1: input & state rules (`in -> out`)* and *Stage 2: draft refinement (`out -> out`)*, evaluated by a 10-line `score_next_token(...)` driver.
3. **Optional deterministic hardening pass (`harden=True`):** when a group of mutually exclusive rules has a dominant margin over competing rules (e.g., deterministic syntax completions), optionally lower that group into an explicit `if / elif` or `match` block while keeping genuinely probabilistic evidence in the rule table.
4. **Loop fusion for causal `hybrid`/`bgdn` programs:** adjacent causal recurrences (`shift`, `accum`, `latch`, `toggle`, `kv-store`/`kv-get`) fuse cleanly into a single streaming `for t, tok in enumerate(tokens):` step function — turning a `hybrid` LM's `bGDN` spine into an actual $O(1)$-per-token stateful Python/Rust state machine!

### Illustrative detranspiled Python output

```python
# Detranspiled from shrdlu (hybrid, causal, nope, tokenizer="EleutherAI/gpt-neox-20b")
PAST_VERBS = frozenset({" was", " did", " had", " said", " would", " been", " read"})
PLURAL_SUBJ = frozenset({" they", " you", " we", " people", " would"})
SINGULAR_VERBS = (" was", " is", "'m", " am", " speaks", " isn")

def step_stream(tokens: list[str]) -> list[dict[str, float]]:
    ctx_was_did = 0.0
    bigram_mem: dict[str, str] = {}
    prev_tok: str | None = None
    outputs: list[dict[str, float]] = []

    for tok in tokens:
        ctx_was_did = 0.579 * ctx_was_did + (1.0 if tok in PAST_VERBS else 0.0)
        mem_pred = bigram_mem.get(tok)
        if prev_tok is not None:
            bigram_mem[prev_tok] = tok

        logits: dict[str, float] = {}
        if mem_pred is not None:
            logits[mem_pred] = logits.get(mem_pred, 0.0) + 1.5
        if tok in PLURAL_SUBJ:
            for tgt in SINGULAR_VERBS:
                logits[tgt] = logits.get(tgt, 0.0) - 1.284
        # Remaining unpeeled capacity stays explicit:
        # opaque_hole(inputs=(tok, ctx_was_did), out_type="vocab")
        outputs.append(logits)
        prev_tok = tok
    return outputs
```

---

## 2. Transpiler (`python/rust → shrdlu`)

The forward transpiler lowers a **bounded, sequence-parallel / streaming subset** of Python (via `ast`, later Rust via `syn` or tree-sitter) into valid `.shrdlu` so you can write readable Python/Rust algorithms and compile them directly into `btga` / `hybrid` / `bgdn` weights.

### Supported Python subset (v1 target)

A program specifies its architecture metadata via a decorator or signature (e.g. `@shrdlu_program(arch="hybrid", n=16, vocab=8, out=4, readout="all", causal=True, nope=True)`):

1. **Elementwise operations & local control flow:** arithmetic (`+`, `-`, `*`, `/`, `%`, `abs`, `min`, `max`), chained comparisons (`lo < x < hi`), booleans (`not`, `and`, `or`, `^`), `if`/`elif`/`else` expressions and statements (lowered via SSA phi-merging into `if`/`cond`), set membership (`tok in {0, 1}` → `(in? in (0 1))`).
2. **Causal streaming loops (`for t, tok in enumerate(tokens):`):**
   - Bounded lookback `tokens[t - k]` (`k < conv_size`) → `(shift k in)`.
   - Linear recurrence `s = alpha * s + val` → `(accum alpha val)` / `(accum~ alpha val)`.
   - Conditional latch `if write_cond: state = val` → `(latch write_cond val init)`.
   - Boolean flip `if cond: flag = not flag` → `(toggle cond init)`.
   - Bounded dictionary `mem[key] = val; x = mem.get(query, None)` → `(kv-store key val)` + `(kv-get mem query 'none)`.
3. **Sequence reductions & attention comprehensions:**
   - `sum(f(x[j]) for j in ...) / len(...)` → `(mean ...)`.
   - `any(pred(j) for j in range(t + 1))` → `(prefix-or ...)`.
   - `max((score(t, j), val[j]) for j in ... if pred(t, j))` → `(fetch (select (where pred score)) val)`.
   - `tokens[addr[t]]` → `(gather addr in)`.
4. **Probabilistic scoring:** helper `Rule` tables / `logits[tgt] += w` blocks → `(combine (boost ...) (suppress ...) (copy ...))` + `logits /= temp` → `(scale-temp logits temp)`.

### Explicit non-goals (rejected cleanly at transpile time)

To keep the compiler honest and prevent hidden Turing-machine bloat:
- No unbounded `while` loops, arbitrary recursion, dynamic list growth, or pointer aliasing.
- No nested dictionaries of unbounded depth or dynamic float-by-float division (`a / b` with two runtime continuous streams).
- Any unsupported Python construct fails fast with a clear diagnostic pointing to the line and explaining why it does not map to a bounded-depth `bTGA` / `bGDN` circuit.

---

## 3. Verification & round-trip invariants

Every transpiled or detranspiled program can be checked mechanically without human guesswork:

1. **Detranspiler exactness (`shrdlu → python`):** For any hole-free `shrdlu.Program`, `detranspile.verify_detranspiled(prog, x)` verifies that executing the generated standalone Python on batches `x` matches `shrdlu.eval_program(prog, x)` **bit-for-bit** (exact integer/argmax agreement and `< 1e-5` float tolerance).
2. **End-to-end forward compilation (`python → shrdlu → etaoin → weights`):** `transpile.compile_python(src_or_fn)` lowers Python to `shrdlu`, compiles to `etaoin`, and assembles into PyTorch weights matching direct Python execution, `shrdlu.eval_program`, and `asm.interpret`.
3. **Full loop (`weights → ... → python → shrdlu → etaoin → weights`):** For hole-free programs (including all 20 standalone programs in `docs/shrdlu.md`), detranspiling to Python and re-transpiling back to `shrdlu` preserves exact behavior while remaining readable at every layer.

### CLI & Python API

```bash
# Detranspile a .shrdlu program to standalone Python
tga-algzoo detranspile program.shrdlu -o program.py [--harden] [--no-simplify]

# Transpile a @shrdlu_program Python file to .shrdlu (and optionally compile to .etaoin)
tga-algzoo transpile algo.py -o algo.shrdlu [--compile algo.etaoin]
```

```python
from tga_algzoo import detranspile, transpile

py_src = detranspile.detranspile(prog, func_name="run", harden=False)
report = detranspile.verify_detranspiled(prog, x)

prog2 = transpile.transpile(py_src)
prog3, listing, model = transpile.compile_python(py_src)
```
