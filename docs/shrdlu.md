# shrdlu: a small Scheme for TGA programs (sketch)

A design sketch by a9lim; nothing here is built yet. [etaoin.md](etaoin.md) describes
etaoin, the assembly language shrdlu compiles to, the five programs around both, and where the
two names come from. Programs are `.shrdlu` files.

shrdlu is the language a person reads: what the compiler takes in and the decompiler gives back. A
program says what every position computes, in terms of the other positions. It is written as a
Lisp, in Scheme's style, because the programs that handle it work on trees: the compiler
rewrites shrdlu patterns into etaoin patterns, the decompiler searches for the cheapest program
that explains a listing, and size is a count of nodes. An s-expression makes the tree the text.
etaoin is written in s-expressions too, so one reader handles both.

## Examples

Each of these matches its task in `tasks.py` at four lengths up to 9, on every input where there
are few enough and on 1,000 random ones otherwise.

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

(define (sort x)                         ; the smallest value with more than i tokens at or below it
  (each i (minimum (v values (< i (count j (<= (x j) v)))) v)))

(define (count-distinct x)
  (count (v values) (any j (= (x j) v))))

(define (argsort x)                      ; continuous x, so no ties
  (let* ((rank (each i (count j (< (x j) (x i))))))
    (each i (find (j (= (rank j) i))))))

(define (rotate x)
  (each i (x (mod (+ i (x 0)) n))))

(define (argoutlier x)                   ; the token farthest from the mean
  (let* ((mean (avg j (x j)))
         (dist (each i (abs (- (x i) mean)))))
    (find (j (= (dist j) (maximum k (dist k)))))))

(define (longest-cycle x)                ; answers length - 1, as the task does
  (let* ((far  (iterate n (p (each i i)) (each i (p (x i)))))             ; n steps along x
         (low  (iterate n (m (each i i)) (each i (min (m i) (m (x i))))))  ; smallest node met
         (cyc  (each i (any j (= (far j) i))))                            ; i lies on a cycle
         (size (each i (count j (and (cyc j) (= (low j) (low i)))))))
    (- (maximum (j (cyc j)) (size j)) 1)))
```

Sizes, in nodes: hist 9, count-distinct 9, rotate 9, sort 14, second-argmax 17, argsort 19,
argoutlier 23, induction 29, dyck 45, longest-cycle 58.

## Forms

| form | meaning |
|---|---|
| `(define (name x) body)` | a program over the input stream `x` |
| `(let* ((a e) (b e)) body)` | names streams, each able to use the ones before it |
| `(each i e)` | a stream: `e` at every position `i` |
| `(s e)` | stream `s` at position `e`; a gather when `e` isn't `i` |
| `(count j p)` | how many `j` satisfy `p` |
| `(sum j e)`, `(any j p)`, `(all j p)`, `(maximum j e)`, `(minimum j e)` | reductions over `j` |
| `(avg j e)`, `(avg-by j s e)` | the mean of `e`, or its average weighted by exp(`s`) |
| `(the (j p) e)`, `(find (j p))` | `e` at the one `j` satisfying `p`, or that `j` itself |
| `(first (j p) e d)`, `(last (j p) e d)` | `e` at the first or last `j` satisfying `p`, else `d` |
| `(iterate k (s init) step)` | `s` starts as `init` and is replaced by `step` k times |
| `+ - * mod abs = < > <= >= and or not max min if cond` | per-position arithmetic and logic |
| `n`, `none`, numbers | the length, the "no answer" value, constants |

The first thing in a reduction or a selection is its binder, which says what the variable
ranges over:

| binder | ranges over |
|---|---|
| `j` | every position |
| `(j p)` | the positions satisfying `p` |
| `(v values)` | every value an input token can take, in increasing order |
| `(v values p)` | the values satisfying `p` |

So `(sum (j (<= j i)) (step j))` sums `step` over the positions up to `i`, and `(minimum (v values
p) v)` is the smallest value satisfying `p`. In a selection the binder's condition is the one
being selected on. A value binder needs a discrete input, and `each` binds positions only.
`maximum` and `minimum` reduce over a binder; `max` and `min` compare two values, as in Haskell.
`(mod a b)` lies in 0 to b − 1, as Scheme's `modulo` does for a positive b.

- **Streams and heads.** `each` binds the position doing the computing; a reduction or selection
  binds the positions it reads. Each one becomes roughly one attention head, and per-position
  arithmetic becomes MLP units.
- **Values are slots, not heads.** A value binder reads no positions. Its variable becomes one
  slot per value, and reducing over it is work for the MLP or the readout. In sort, the count
  mentions `v` but not `i`, so one uniform head computes it for every `v` at once (a cumulative
  histogram), and the program that reads as two nested reductions is one layer.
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
  a table shows up as a huge program rather than a short one.
- **Types are inferred**: `count` gives 0 to n, comparisons give booleans, `find` gives a
  position, and the input type comes from the task.
- **Bounded.** There is no recursion and no unbounded loop; `iterate` runs a fixed number of
  times and unrolls into that many rounds of layers. So shrdlu is not Turing complete, by design: the
  depth of a program sets how many layers it needs.
- **Size** is the number of atoms in a program's body, not counting `else`.
- **Cost ranks programs.** Among programs that explain a listing equally well, the decompiler
  prefers the one that is cheapest for TGA to compute, by the [catalog](catalog.md)'s count of
  layers, QK channels, OV units, MLP units and slots, and size breaks ties. Size alone would
  call `(<= j i)` simpler than `(= (x j) 0)`, though without the causal mask the first is a step
  that takes about n channels and the second takes two. A program doesn't say how its streams are
  encoded (a rank as one number or as a one-hot), because that is how rather than what. So its
  cost is that of the cheapest encodings the compiler could choose.

## Open

- **How cost adds up:** one number from layers, channels, units and slots.
- **Cost doesn't rule out tables.** Any function of a one-hot stream is a free read in TGA, so
  only size charges for a table of the token's value. If size only breaks ties, a table that
  saves one unit beats a short program. Our leaning is to add size to cost, so that a program
  pays for its nodes as well as its units.
- **How to write a similarity kernel.** `(avg-by j s e)` needs a score that peaks smoothly where
  two values are equal. `abs` has a kink there, so `(- (abs (- (x j) (x i))))` isn't it.
- **Nothing matches, or several do:** what `the`, `find`, `maximum` and `minimum` give when no
  `j` satisfies the condition, and whether `the` should check that exactly one does or take the
  attention-weighted mix.
- **The causal mask.** It could be inferred: a program whose binders all keep j ≤ i compiles to a
  causal listing, where prefix reductions and key-only `last` are cheap. One that mixes prefix
  and global binders can't be causal.
- **`iterate` over several streams at once.** longest-cycle uses two separate iterations instead.
- **`floor`.** No task so far has needed it.
