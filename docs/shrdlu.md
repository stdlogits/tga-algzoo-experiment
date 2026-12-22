# shrdlu: a small Scheme for TGA programs

The reader and interpreter are in `tga_algzoo/shrdlu.py`, and `programs/` has 32 programs, each tested
against its task. [compiler.md](compiler.md) covers the compiler and the decompiler, and
[etaoin.md](etaoin.md) describes etaoin, the assembly language shrdlu compiles to, the five programs
around both, and where the two names come from. Programs are `.shrdlu` files.

shrdlu is the language a person reads: what the compiler takes in and the decompiler gives back. A
program says what every position computes, in terms of the other positions. It is written as a
Lisp, in Scheme's style, because the programs that handle it work on trees: the compiler
rewrites shrdlu patterns into etaoin patterns, the decompiler names what the units of a listing compute
and puts the names together, and size adds up over the nodes. An s-expression makes the tree the text.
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
    (each i (last (j (& (<= j i) (= (prev j) (x i)))) (x j) none))))

(define (sort x)                         ; the smallest value with more than i tokens at or below it
  (each i (minimum (v values (< i (count j (<= (x j) v)))) v)))

(define (count-distinct x)
  (count (v values) (any j (= (x j) v))))

(define (argsort x)                      ; continuous x, so no ties
  (let* ((rank (each i (count j (< (x j) (x i))))))
    (each i (find (j (= (rank j) i))))))

(define (rotate x)
  (each i (x (% (+ i (x 0)) n))))

(define (argoutlier x)                   ; the token farthest from the mean
  (let* ((mean (average j (x j)))
         (dist (each i (abs (- (x i) mean)))))
    (find (j (= (dist j) (maximum k (dist k)))))))

(define (longest-cycle x)                ; answers length - 1, as the task does; for up to 16 nodes
  (repeat 4 ((p   x           (each i (p (p i))))                   ; 1, 2, 4, 8, then 16 steps along x
             (low (each i i)  (each i (min (low i) (low (p i))))))  ; the smallest node met on the way
    (let* ((cyc (each i (any j (= (p j) i)))))                      ; i lies on a cycle
      (- (maximum (j (cyc j)) (count k (& (cyc k) (= (low k) (low j))))) 1))))
```

Sizes (see [below](#two-golfers)): hist 9, count-distinct 9, rotate 10, sort 14, second-argmax 18,
argsort 19, argoutlier 23, induction 31, longest-cycle 51, dyck 55.

## Forms

| form | meaning |
|---|---|
| `(define (name x) body)` | a program over the input stream `x` |
| `(let* ((a e) (b e)) body)` | names streams, each able to use the ones before it |
| `(each i e)` | a stream: `e` at every position `i` |
| `(each (v values) e)` | a list: `e` for every value `v`, read as `(s v)` |
| `(s e)` | stream `s` at position `e`; a gather when `e` isn't `i` |
| `(count j p)` | how many `j` satisfy `p` |
| `(sum j e)`, `(prod j e)`, `(any j p)`, `(all j p)`, `(maximum j e)`, `(minimum j e)` | reductions over `j` |
| `(average j e)`, `(average-by j s e)` | the mean of `e`, or its mean weighted by exp(`s`) |
| `(the (j p) e)`, `(find (j p))` | `e` at the `j` that matches `p` best, or that `j` itself |
| `(first (j p) e d)`, `(last (j p) e d)` | `e` at the first or last `j` satisfying `p`, else `d` |
| `(repeat k ((s init step) ...) e)` | each `s` starts as its `init`; k times over, all of them are replaced by their `step` at once; then `e` |
| `(repeat k (s init) step)` | the same for one stream, which is the result |
| `+ - * / % abs = != < > <= >= & \| ! max min avg if cond` | per-position arithmetic and logic |
| `sq sqrt exp log` | square, square root, exponential, natural log |
| `(near a b)` | 1 where `a` equals `b`, falling smoothly to 0: exp(−(a − b)²/2) |
| `(below a b)`, `(above a b)` | a soft `<` and `>`: `below` is 1/(1 + exp(a − b)), and `(above a b)` is `(below b a)` |
| `(? L1 H0)` | a hole: units the decompiler couldn't read. A program with one can't run |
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
being selected on. A value binder needs a discrete input. `each` takes a variable and no condition.

Most reductions have a per-position partner that does the same to two values: `sum` and `+`,
`prod` and `*`, `average` and `avg`, `maximum` and `max`, `minimum` and `min`, `any` and `|`, `all` and `&`. The long
word reads other positions or values, and the short one or the symbol doesn't.

Every symbol is per-position work, and so are the words `abs`, `sq`, `sqrt`, `exp`, `log`,
`near`, `below`, `above`, `max`, `min`, `avg`, `if` and `cond`. The other words bind positions or
values, or name streams. On booleans `&` and `|` are and and or, as in torch, `!` is not, and `!=` is
xor. `/` is ordinary division, and `(% a b)` lies in 0 to b − 1.
(Scheme quotes names between bars, so a Scheme highlighter may trip on `|`.)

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
- **Soft and hard.** `(average-by j s e)` is what a head literally computes, a softmax-weighted
  average. `maximum`, `the` and `last` are its hard limits: as the scale of `s` grows, the
  average moves onto the top-scoring position (with `s` = 1, 4 and 50 times x on
  [0.1, 0.5, 0.9, 0.3], it gives 0.54, 0.77 and 0.90). A soft head can be written as itself
  instead of as a table, and whether to print the soft form or its limit comes down to agreement.
- **Nothing to reduce.** When no `j` satisfies the condition, `sum` and `count` give 0, `prod` gives 1,
  `any` is false and `all` is true, by definition. `maximum` gives the lowest value `e` can take and `minimum` the highest, which is
  what trained models answer ([census.md](census.md#later-checks)). An `average` of nothing, and a
  `maximum` or `minimum` of nothing over real numbers, has no agreed answer, so a program that can
  meet one says what it wants with an `if`.
- **The best match.** `the` and `find` do what trained heads do, since a softmax always spends all of
  its attention. If several `j` match, `the` is the mean of `e` over them, and `find` is any one of
  them. If none does, they take the closest: for `(= (rank j) 1)`, the ranks nearest 1. Values with
  no order, such as one-hot tokens, all miss equally, so the mean is then over every `j`. Put another
  way, `(the (j (= a b)) e)` is the hard limit of `(average-by j (near a b) e)` as its score is scaled up.
- **Other means.** A head computes an average, so `average` is a word of its own, though it could be
  spelled as a sum over a count. The other means are an average with a function before it and the
  inverse after, and are written that way:

  ```scheme
  (sqrt (average j (sq (x j))))      ; root mean square
  (exp (average j (log (x j))))          ; geometric mean
  (/ 1 (average j (/ 1 (x j))))          ; harmonic mean
  ```

  Of two values, the first two are `(sqrt (avg (sq a) (sq b)))` and `(sqrt (* a b))`.
- **Soft comparisons.** `near`, `below` and `above` have a fixed width, and scaling both sides narrows
  it: `(near (* 9 a) (* 9 b))` approaches `(= a b)`, and `(below (* 9 a) (* 9 b))` approaches `(< a b)`,
  except that a tie gives 1/2.
- **Comparing two tokens.** On continuous values, trained heads score how near two tokens are, not
  which is larger, so `(average-by j (* 8 (near (x j) (x i))) e)` is what a comparison task's first layer
  usually says. The factor sets how sharp the head is, and scaling both values sets how wide `near`
  is. [census.md](census.md) has the evidence for this and for the best match.
- **Types are inferred**: `count` gives 0 to n, comparisons give booleans, `find` gives a
  position, and the input type comes from the task.
- **Streams that repeat together.** Some loops only work if two streams grow at once. To count the steps
  to the end of a list in log n rounds, each round doubles the link and adds up the count the link
  skips over:

  ```scheme
  (define (length x)                     ; size 27, for lists of up to 8 steps
    (repeat 3 ((p x                      (each i (p (p i))))
               (d (each i (!= (x i) i))  (each i (+ (d i) (d (p i))))))
      d))
  ```

  With one stream at a time, both had to be packed into one number, at size 59. The compiler turns this
  into 17 units in 4 layers, right on every list of 6 tokens. Trained list-length models seem to grow
  the two [together as well](linked-lists.md#lists-with-an-end). longest-cycle went from size 59 to 51 the
  same way, and from n rounds to 4.
- **Bounded.** There is no recursion and no unbounded loop; `repeat` runs a fixed number of
  times and unrolls into that many rounds of layers. So shrdlu is not Turing complete, by design: the
  depth of a program sets how many layers it needs.

## Two golfers

The compiler and the decompiler each make one thing small, and each in the language it writes:

- The **compiler** looks for the listing with the fewest units: QK channels, OV units and MLP
  units, counted alike, as the circuits count them. Fewer layers breaks a tie.
- The **decompiler** reads a program out of a listing's weights, and says it as shortly as it can.

**What explains means.** A program explains a listing if it gives the listing's answers and says where
its heads look. Having the same answers isn't enough. Both of these are the most common value, the
smallest of those tied:

```scheme
(define (mode x)                         ; size 21: the value that no other value outnumbers
  (first (v values (all (u values) (<= (count j (= (x j) u)) (count j (= (x j) v))))) v none))

(define (mode x)                         ; size 22: look for a token that holds it
  (let* ((hist (each i (count j (= (x j) (x i))))))
    (minimum (j (= (hist j) (maximum k (hist k)))) (x j))))
```

The first is shorter, but only the second has a head that looks for a token, as the census's mode
models do in layer 1. If a listing's circuit needs that head, the first doesn't explain it. Length
only chooses among programs that fit the mechanism.

The decompiler checks this by swapping: every head gets the attention the program implies, all at
once, and 99% of the answers have to stay the same. [compiler.md](compiler.md#the-swap-test) says what
that test can tell apart and what it can't.

One program has many listings, so the catalog holds patterns the compiler never picks, for the
decompiler to recognize. A program also doesn't say how its streams are encoded (a rank as one
number or as a one-hot), because that is how rather than what: the compiler takes whichever
encoding needs the fewest units.

**Round trips.** A program compiled and decompiled again computes the same thing but need not read
the same, and neither need a listing. Each step can only shrink its own side, though: compiling a
decompiled listing never takes more units than the listing had, and decompiling a compiled program
never gives a longer one. So going back and forth settles on a pair that does round-trip. The
units a trained listing loses on the way measure what training spent beyond the least it needed.
(This is our synthesis, and it assumes both searches are exact and break ties the same way each
time.)

**When something can't be read.** The decompiler leaves a hole there, `(? L1 H0)`, and says how many of the
answers the named part gives by itself.

**Size.** Each name in a program's body costs 1, and a number costs 1 plus its binary digits, so 17
costs 6. A fraction pays for both its parts, and a minus sign costs 1. Parentheses and `else` are
free. `n` is therefore always cheaper than the length written out.

**No tables.** Per-position choices are `if` and `cond`, and every branch is paid for, so a table is
a long program. A single constant can hold a whole table, though: `(% 33176 (+ (* 6 (x i)) 7))` is
3, 0, 2, 1 for tokens 0 to 3 (Gödel's beta function). Paying for digits makes such constants dear, but
not always dearer than the `cond`: with a division, some tables on six values cost 37 that way and 48
honestly. Finding the constant takes about as many tries as there are tables, so the decompiler
doesn't look. It uses only numbers the task or the listing suggests: up to `n` or the number of
values, or a threshold or scale read off a unit. On three or four values small numbers are enough,
since every table on four values has some arithmetic shorter than its `cond`, so there an arbitrary
function may read as a puzzle.

## Open

- **The causal mask.** It could be inferred: a program whose binders all keep j ≤ i compiles to a
  causal listing, where prefix reductions and key-only `last` are cheap. One that mixes prefix
  and global binders can't be causal.
- **`floor`.** No task so far has needed it.
