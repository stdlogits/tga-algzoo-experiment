# shrdlu: a draft

shrdlu is the language a person reads: what the compiler will take in and the decompiler give back.
[etaoin.md](etaoin.md) describes etaoin, the assembly language on the other side of them. This page is a
design being worked out, and nothing in the repository runs it yet. `programs/` holds 32 programs in an
earlier version of the language, kept as the list of things this one has to be able to say.

## Three layers

| layer | says |
|---|---|
| **etaoin** | what the weights are: every unit, exactly |
| **shrdlu core** | what groups of units do, one line per group |
| **shrdlu macros** | what those lines amount to |

Here is the matching in a trained `hist` model (d 32, seed 0), whose heads look at every token alike:

```scheme
; etaoin: one of its eight units, with 32 numbers in each vector
(ov 2 (+ (* -1.93 (d 0)) (* -3.93 (d 1)) ...) (+ (* 0.23 (d 0)) ...) (+ (* -0.52 (d 0)) ...))

; core
(add (same i) (for v (when (= (x i) v) (average j (= (x j) v)))))   ; L0 OV 0.2 0.5 0.9 0.11 1.0 1.11-1.13

; macros
(count j (= (x j) (x i)))
```

The decompiler has a job between each pair of layers, and so does the compiler going the other way.

- **Reading**, from etaoin to the core, is where a program can be wrong. It drops units that don't matter,
  gives directions names, and takes a sigmoid for a `=` or a `<`. So every core line is a claim about the units
  in its comment, to be checked by changing them and seeing the answers change the way the line says.
- **Folding**, from the core to macros, is algebra, and changes nothing about what a program computes. Mostly it
  is one law: `(for v (when (= a v) (f v)))` is `(f a)`.

A program has to be readable in the core by itself, since it may contain lines that no macro fits.

## The core

All three kinds of TGA unit do the same thing: *if A, then B, added into C*.

| units | A | B | C | line |
|---|---|---|---|---|
| QK | the token asking | the token looked at | a look's score | `(add (to i j) (when A B))` |
| OV | the token asking (the gate) | the tokens looked at, averaged | a feature | `(add (f i) (when A (average (to i j) B)))` |
| MLP | this token (the gate) | this token | a feature | `(add (f i) (when A B))` |

A program is a list of such lines. Many can add to one name, as many units write to one feature, and nothing
is ever overwritten.

**Names.** A program makes up its own names. What follows a name says what it has one of:

| written | is | for example |
|---|---|---|
| `(f i)` | a **feature**: a number at each place | `(up i)`, how many more opens than closes so far |
| `(f i v)` | **marks**: a number at each place for each value, mostly 1 for one value and 0 for the rest | `(p i v)`, whether i points at v |
| `(f i j)` | a **look**: a score for how much place i looks at place j | `(to i j)`, whose name is only a habit of this page |

A look's lines sum to one score for each pair of places, and a softmax over j turns those into weights that sum
to 1. `average` is what uses it. A look is what is left of the head here: it is a thing lines add to, and several
heads can share one.

A few names are given: `(x i)` is the token at place i, `i` is the place itself, `n` is the number of places, and
the answer at i is the `c` with the highest `(out i c)`.

**Letters.** `i` and `j` stand for places, `v` and `u` for values, `t` for cuts of the number line, `c` for
classes. In a line, `i` is the place being worked out and `j` a place it looks at. Under the causal mask `j` stops
at `i`.

**Words.**

| piece | means |
|---|---|
| `(add name e)` | add `e` into a name, at every place |
| `(when a b)` | `b`, as far as `a` holds: `a` times `b`, where `a` is a gate that runs from 0 to 1 |
| `(average j e)` | the mean of `e` over every place `j` |
| `(average (to i j) e)` | the mean of `e` over `j`, each weighted by how much `i` looks at it |
| `(for v e)` | the sum of `e` over every value `v` (or every cut `t`), one term for each |
| `=` `<` `>` | 1 if it holds and 0 if not, for something at one place against a number or a `for`'s letter |
| `+` `-` `*` | arithmetic; `*` only by a number |
| `(? a b ...)` | a [hole](#holes): something made from `a`, `b`, ... that couldn't be read |

**What gets in.** A piece is in the core only if a unit, or the softmax, does it directly. That keeps the core at
ten words and symbols besides the hole, and makes each line something the compiler can lay down as it stands.

**Each side is about one place.** A unit's gate sees only its own token, and what it brings is only about the
tokens looked at. Comparing two tokens therefore takes a `for`, with the shared variable once on each side.

**Questions belong to gates and looks.** What a line brings or adds is linear, so it is made of names, sums, and
marks such as `(= (x j) v)`, which an embedding gives for nothing. Asking whether a computed number is below
zero takes a gate, and so a line of its own.

## Macros

A macro is a word defined by the core lines it expands to. The compiler expands it and the decompiler folds
it back. **What gets in** is any word that makes programs easier to read, once its expansion is known.

| macro | expands to |
|---|---|
| `(! a)` | `(- 1 a)` |
| `(& a b)`, `(\| a b)` | `(> (+ a b) 1.5)`, `(> (+ a b) 0.5)` |
| `(!= a b)`, `(>= a b)`, `(<= a b)` | `(! (= a b))`, `(! (< a b))`, `(! (> a b))` |
| `(min a b)` | `(- a (when (> (- a b) 0) (- a b)))`, and `max` likewise |
| `(cond (a x) (b y) (else z))` | `(+ (when a x) (when (& (! a) b) y) (when (& (! a) (! b)) z))` |
| `(count j p)` | `(* n (average j p))` |
| `(any j p)` | a name for `p`, a look for it, and the average of it there |
| `(f (p i))` | a look at the place `(p i)` names, and `f` brought from there |
| `=`, `<` between two tokens | a `for`, with the variable once on each side |
| `(answer e)` | a score for each class `c`, `(- (* 2 c e) (* c c))`, highest at the class nearest `e` |
| `(repeat r k ...)` | its lines, written out k times |

"And" and "or" are one sum with two thresholds, which is how a single gate does either. In a trained `mode` model
some gates open when the token is a certain value *or* the place is the last.

`first`, `last`, `find`, `maximum` and `%` are in the earlier programs and will come back once their circuits have
been read. `/` between two computed numbers stays out until a model is seen doing it. Both `%` and `/` can also
hide a table inside one constant, which is a reason to want their circuit first.

## Holes

When a group of units can't be read, the program says so where it happens:

```scheme
(add (side i) (? (x i) (to i j)))    ; L0 MLP 3 14    something made from these; what, isn't known
(?)                                  ; L1 MLP 7       not even that
```

A hole gives as much as is known: the name it adds to and the names it reads, if those could be traced. Large
models will have holes for a long time, and a program that is mostly read is worth having. So the decompiler
doesn't stop at one, but it doesn't let one pass quietly either:

- Every program opens with a count of its holes, the share of units in them, and how far the answers fall
  without those units.
- A program with a hole is a partial reading. It doesn't run by itself, and the compiler refuses it.
- Checking the lines that were read may borrow the model's own units for the holes. That score is reported apart
  from a whole program's, beside the same score with the read lines scrambled, because exact weights in a hole can
  carry the answer by themselves.
- A line that fails its check becomes a hole, rather than staying as a doubtful line.

## What the census shows

These are the layer 0 units needed for 99% of the answers in the d 32 census (51 entries, three seeds each).

- **Sides are about one thing.** 61% of query and key sides respond to the token alone or the place alone,
  and 57% of OV gates do. In untrained models it is 9% and 14%.
- **What they ask is simple.** Usually it is one value, one place, or everything on one side of a cut.
- **Gates matter.** Only 6% of OV gates are always open, so `when` is in the core.
- **The shared variable is common, and not only in looks.** Of 125 QK channels that pair a token with a
  place, as pointer chasing does, 124 ask about the same number on both sides. `hist` and `count_prev` do
  their matching in OV units instead: the gate asks "am I v?" and the value brings "is j v?".
- **Many looks don't choose.** 57 of the 259 first-layer heads in use look at every token about equally, and
  70 settle on one or two.

## Programs

Each of these was expanded to the core and run on random inputs of its task (three lengths; `rank` at 6).

**dyck** has the shape of a trained causal model (seed 0: 11 units keep 99% of its answers, and it is right on
every input of length 8). It is exact.

```scheme
(define (dyck x)                                     ; 0 opens, 1 closes
  (add (up i)     (average j (- 1 (* 2 (x j)))))     ; opens less closes so far
  (add (broken i) (any j (< (up j) 0)))              ; more closes than opens, here or earlier
  (answer (cond ((> (broken i) 0.5) 0)
                ((= (up i) 0)       2)
                (else               1))))
```

Its second line expands to three, and each has units in the model:

```scheme
(add (below i)  (when (< (up i) 0) 1))               ; L0 MLP 52       on only below zero
(add (to i j)   (* 30 (below j)))                    ; L1 QK, head 0   all its weight on such tokens, if any
(add (broken i) (average (to i j) (below j)))        ; L1 OV 0.3 0.5 0.15
```

One second-layer MLP unit fires only when the string is balanced and never broke, which is the `cond`'s second
branch. The model differs in the first line: both of its units have a gate that opens only at a close,
`(when (= (x i) 1) ...)`, the only place where a string can break or come into balance. The other two seeds also
have MLP units for "below zero", and gate the balance in their own ways.

**longest-cycle** is written from the task, not from a model. It is exact for up to 8 nodes.

```scheme
(define (longest-cycle x)                            ; answers length - 1
  (add (p 0 i v)  (= (x i) v))                       ; i points at v
  (add (low 0 i)  i)                                 ; the smallest node met so far
  (repeat r 3
    (add (to r i j)       (* 30 (for v (when (p r i v) (= j v)))))      ; look where I point
    (add (p (+ r 1) i v)  (average (to r i j) (p r j v)))               ; point where it points
    (add (met r i)        (average (to r i j) (low r j)))
    (add (low (+ r 1) i)  (min (low r i) (met r i))))
  (add (hit i j)  (* 30 (for v (when (= i v) (p 3 j v)))))              ; look for who ends at me
  (add (cyc i)    (for v (when (= i v) (average (hit i j) (p 3 j v)))))
  (add (mark i v) (when (& (> (cyc i) 0.5) (= (low 3 i) v)) 1))
  (add (len i)    (for v (when (mark i v) (average j (mark j v)))))     ; hist, over cycles
  (add (top i j)  (* 200 (len j)))                                      ; look for the longest
  (add (best i)   (average (top i j) (len j)))
  (answer (- (* n (best i)) 1)))
```

**hist** is the core line above and `(answer (* n (same i)))`. It is exact.

**rank** has a version like `hist`, with stretches of the number line in place of values (`in` is between a
cut and the next):

```scheme
(add (below i) (for t (when (in (x i) t) (average j (< (x j) t)))))
(answer (* n (below i)))
```

It is right for 93% of tokens with 32 cuts, 96% with 64 and 99.3% with 512, while the trained models reach
99.97% with at most 32 OV units a layer. So this is a program for the task, and not how the models do it.
It also breaks a rule of the core, since what it brings asks a question. What can be read there is the first
layer, in which tokens look at tokens near them and bring back which side of a cut those are on:

```scheme
(add (to i j)   (for t (when (> (x i) t) (> (x j) t))))      ; and the same with <
(add (side i)   (for t (when (> (x i) t) (average (to i j) (> (x j) t)))))
(?)                                                          ; L0 MLP, L1
```

Their answer sharpens step by step: a linear read of the residual gives the rank for 43% of tokens at the
input, then about 77%, 95%, 99% and 99.9% after each attention and MLP.

## Open

- **Comparing real numbers finely.** The models' sides are smooth and overlap, and they refine over layers.
  Hard cuts lose that. The norm also bends a value side into a soft cut on the token's own number, which the core
  can't say yet.
- **Mixed codes.** The value sides of `mode` and `sort` hold the histogram as a mix spread over several
  units. A value side is linear, so units whose gates open together can be rotated into each other, and a
  line has to stand for the group.
- **Numbers and marks.** `(low r i)` is a number and `(p r i v)` has a mark for each value. Asking "is it v?"
  is free of a mark and takes MLP units on a number. The core shows which is which, and macros needn't.
- **Rounds.** Since lines only add, `repeat` has to number its names, which is what layers do.
- **How strong a look is.** The 30s and 200 above are written by hand.
- **When a line passes.** How closely the model has to follow a line for it to stay isn't settled.
