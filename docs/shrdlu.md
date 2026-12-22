# shrdlu: a small Scheme for TGA programs (sketch)

A design sketch by a9lim and Claude; nothing here is built yet. [etaoin.md](etaoin.md) describes
etaoin, the assembly language shrdlu compiles to, the five programs around both, and where the
two names come from. Programs are `.shrdlu` files.

shrdlu is the language a person reads: what the compiler takes in and the decompiler gives back. A
program says what every position computes, in terms of the other positions. It is written as a
Lisp, in Scheme's style, because the programs that handle it work on trees: the compiler
rewrites shrdlu patterns into etaoin patterns, the decompiler searches for the smallest program that
explains a listing, and size is a count of nodes. An s-expression makes the tree the text.
etaoin is written in s-expressions too, so one reader handles both.

## Examples

Each of these matches its task in `tasks.py` on 1,000 or more random inputs.

```scheme
(define (hist x)
  (each i (count j (= (x j) (x i)))))

(define (second-argmax x)
  (let* ((beaten (each i (count j (> (x j) (x i))))))
    (find (j (= (beaten j) 1)))))

(define (dyck x)                         ; 0 = "(", 1 = ")"
  (let* ((step   (each i (if (= (x i) 0) 1 -1)))
         (depth  (each i (sum (j (<= j i)) (step j))))
         (broken (each i (any (j (<= j i)) (< (depth j) 0)))))
    (each i (cond ((broken i)      0)    ; dipped below zero
                  ((= (depth i) 0) 2)    ; balanced
                  (else            1))))) ; open

(define (induction x)
  (let* ((prev (each i (if (> i 0) (x (- i 1)) none))))
    (each i (last (j (and (<= j i) (= (prev j) (x i)))) (x j) none))))

(define (sort x)
  (let* ((rank (each i (count j (or (< (x j) (x i))
                                    (and (= (x j) (x i)) (< j i)))))))
    (each i (the (j (= (rank j) i)) (x j)))))

(define (longest-cycle x)                ; answers length - 1, as the task does
  (let* ((far  (iterate n (p (each i i)) (each i (p (x i)))))             ; n steps along x
         (low  (iterate n (m (each i i)) (each i (min (m i) (m (x i))))))  ; smallest node met
         (cyc  (each i (any j (= (far j) i))))                            ; i lies on a cycle
         (size (each i (count j (and (cyc j) (= (low j) (low i)))))))
    (- (maximum (j (cyc j)) (size j)) 1)))
```

Sizes, in nodes: hist 9, second-argmax 17, induction 29, sort 31, dyck 45, longest-cycle 58.

## Forms

| form | meaning |
|---|---|
| `(define (name x) body)` | a program over the input stream `x` |
| `(let* ((a e) (b e)) body)` | names streams, each able to use the ones before it |
| `(each i e)` | a stream: `e` at every position `i` |
| `(s e)` | stream `s` at position `e`; a gather when `e` isn't `i` |
| `(count j p)` | how many positions `j` satisfy `p` |
| `(sum j e)`, `(any j p)`, `(all j p)`, `(maximum j e)`, `(minimum j e)` | reductions over `j` |
| `(avg j e)`, `(avg-by j s e)` | the mean of `e`, or its average weighted by exp(`s`) |
| `(the (j p) e)`, `(find (j p))` | `e` at the one `j` satisfying `p`, or that `j` itself |
| `(first (j p) e d)`, `(last (j p) e d)` | `e` at the first or last `j` satisfying `p`, else `d` |
| `(iterate k (s init) step)` | `s` starts as `init` and is replaced by `step` k times |
| `+ - * = < > <= >= and or not max min if cond` | per-position arithmetic and logic |
| `n`, `none`, numbers | the length, the "no answer" value, constants |

A reduction's binder can carry a condition that limits which `j` count: `(sum (j (<= j i))
(step j))` sums `step` over the positions up to `i`. In a selection the binder's condition is
the one being selected on. `maximum` and `minimum` reduce over positions; `max` and `min`
compare two values, as in Haskell.

- **Streams and heads.** `each` binds the position doing the computing; a reduction or selection
  binds the positions it reads. Each one becomes roughly one attention head, and per-position
  arithmetic becomes MLP units.
- **The query/key split.** A head's logit is Σ_c q_c(i) k_c(j), so a condition has to split into
  parts that mention only `i` (query features) and parts that mention only `j` (key features),
  joined by comparisons. In `(> (x j) (x i))` the split is visible in the tree. The compiler
  checks it there, and the decompiler builds conditions that way.
- **Soft and hard.** `(avg-by j s e)` is what a head literally computes, a softmax-weighted
  average. `maximum`, `the` and `last` are its hard limits: as the scale of `s` grows, the
  average moves onto the top-scoring position (with `s` = 1, 4 and 50 times x on
  [0.1, 0.5, 0.9, 0.3], it gives 0.54, 0.77 and 0.90). A soft head can be written as itself
  instead of as a table, and whether to print the soft form or its limit comes down to agreement.
- **No tables.** Per-position choices are `if` and `cond`, and every branch counts toward size, so
  a table would show up as a huge program rather than a short one.
- **Types are inferred**: `count` gives 0 to n, comparisons give booleans, `find` gives a
  position, and the input type comes from the task.
- **Bounded.** There is no recursion and no unbounded loop; `iterate` runs a fixed number of
  times and unrolls into that many rounds of layers. So shrdlu is not Turing complete, by design: the
  depth of a program sets how many layers it needs.
- **Size** is the number of atoms in the tree, not counting `else`.

## Open

- Whether `the` should check that exactly one position matches, or take the attention-weighted
  mix when several do.
- `iterate` over several streams at once; longest-cycle uses two separate iterations instead.
- Which per-position functions beyond arithmetic belong (`abs`, `floor`, `mod`), given what MLP
  units can make cheaply.
- The catalog that pairs each shrdlu form with its etaoin pattern, which the compiler applies forward and
  the decompiler backward: drafted in [catalog.md](catalog.md), with proposals for shrdlu at its
  end (reductions over values, `abs` and `mod`, `the` as the average over matches).
