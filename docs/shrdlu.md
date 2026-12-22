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
| `(> a t w)`, `(< a t w)` | a soft cut: it goes from 0 to 1 over a stretch about `w` wide |
| `+` `-` `*` | arithmetic; `*` only by a number |
| `(? a b ...)` | a [hole](#holes): something made from `a`, `b`, ... that couldn't be read |

**What gets in.** A piece is in the core only if a unit, or the softmax, does it directly. That keeps the core at
ten words and symbols besides the hole, and makes each line something the compiler can lay down as it stands.

**Each side is about one place.** A unit's gate sees only its own token, and what it brings is only about the
tokens looked at. Comparing two tokens therefore takes a `for`, with the shared variable once on each side.

**Questions belong to gates and looks.** What a line brings or adds is linear, so it is made of names, sums, and
marks such as `(= (x j) v)`, which an embedding gives for nothing. Asking whether a computed number is below
zero takes a gate, and so a line of its own.

**Sharp unless it says how soft.** On whole-number tokens a gate is as good as on or off. On real numbers it
isn't, and the width is part of what a line claims. The [census](#what-the-census-shows) has the comparison.

**A line stands for units that share a gate.** What a unit brings is linear, so units of one head whose gates open
together can be rotated into each other without changing anything. The line is for the group, and says what the group
brings between them.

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
| `(near a b w)` | `(for t (+ (when (> a t w) (> b t w)) (when (< a t w) (< b t w))))`: how many cuts have both on one side |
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
- **Most OV units have a gate to themselves.** In the first seed of each entry, layer 0's 685 OV units make 566
  groups that share a gate, and a group of several units still brings about one thing. Later layers mix more, with
  two or three things to a group.
- **Looks are only so strong.** From the token looked at least to the one looked at most, a score spans about 6 to 9
  in a typical whole-number model and 22 at most. Real-number models reach 51.

Sides can also be tested all at once. Every layer 0 side that is about one thing is swapped for a plain shape, the
rest of the model stays, and we count the answers that don't change:

| each side becomes | whole-number tokens (114 models) | real-number tokens (39) |
|---|---|---|
| on or off | 100% | 82% |
| a stretch with soft ends | | 98.6% |
| the same shapes, given to the wrong units | 55% | 47% |

These are medians. On or off keeps 95% of the answers in 104 of the 114 models, and soft ends do in 31 of the 39,
with `inversions` the worst at 60%. The levels, cuts and widths were fitted to each side's own curve.

## Programs

Each of these was expanded to the core and run as it is written here.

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
(add (to i j)   (* 15 (below j)))                    ; L1 QK, head 0   all its weight on such tokens, if any
(add (broken i) (average (to i j) (below j)))        ; L1 OV 0.3 0.5 0.15
```

One second-layer MLP unit fires only when the string is balanced and never broke, which is the `cond`'s second
branch. The model differs in the first line: both of its units have a gate that opens only at a close,
`(when (= (x i) 1) ...)`, the only place where a string can break or come into balance. The other two seeds also
have MLP units for "below zero", and gate the balance in their own ways.

**longest-cycle** is written from the task, not from a model. It is right on every input of 4 and 5 nodes, and on
6000 random ones each of 6 and 8.

```scheme
(define (longest-cycle x)                            ; answers length - 1
  (add (p 0 i v)  (= (x i) v))                       ; i points at v
  (add (low 0 i)  i)                                 ; the smallest node met so far
  (repeat r 3
    (add (to r i j)       (* 15 (for v (when (p r i v) (= j v)))))      ; look where I point
    (add (p (+ r 1) i v)  (average (to r i j) (p r j v)))               ; point where it points
    (add (met r i)        (average (to r i j) (low r j)))
    (add (low (+ r 1) i)  (min (low r i) (met r i))))
  (add (hit i j)  (* 15 (for v (when (= i v) (p 3 j v)))))              ; look for who ends at me
  (add (cyc i)    (for v (when (= i v) (average (hit i j) (p 3 j v)))))
  (add (mark i v) (when (& (> (cyc i) 0.5) (= (low 3 i) v)) 1))
  (add (len i)    (for v (when (mark i v) (average j (mark j v)))))     ; hist, over cycles
  (add (top i j)  (* 4 (* n (len j))))                                  ; look for the longest
  (add (best i)   (average (top i j) (len j)))
  (answer (- (* n (best i)) 1)))
```

**hist** is the core line above and `(answer (* n (same i)))`. It is exact.

**rank** is where real numbers get hard. Counting the tokens below each cut, as `hist` counts values, needs very
many cuts: it is right for 71% of tokens with 8, 96% with 64 and 99.3% with 512. The trained models reach 99.97%
with at most 32 OV units a layer. They compare each token with the few nearest to it, twice, and all three seeds go
about it the same way:

1. **Look at the tokens near me** (L0, one sharp head, or in seed 1 one for low ranks and one for high). Its channels are cuts, with the query and the key on the same
   side: `near`. What comes back moves a token's rough rank away from its neighbours'.
2. **Which side of my neighbour am I on?** (L0 MLP). Some units flip just as a token passes its neighbour, and don't
   when that neighbour is moved away.
3. **Look at the tokens near me again** (L1, one sharp head), now finely enough that a token mostly looks at the other
   one of a very close pair.
4. The rest of L1, which turns this into the answer, isn't read yet.

Two tests by changing the model support the middle of this. Give a token the MLP part it would have on the other side
of its neighbour, and it rises one rank 41 to 70% of the time while the neighbour falls about as often. Its own number
or its attention part does nothing alone. And with the second look replaced by `near`, tokens in a pair 0.005 apart
stay right 99% of the time in two seeds and 97% in the third, against 37 to 62% with the same look shuffled.

The idea works as a program too:

```scheme
(define (rank x)                                                     ; 8 cuts t in each for
  (add (y 0 i)    (* 0.625 (for t (> (x i) t 2.1))))                 ; a rough rank, 0 to 5
  (add (to 0 i j) (* 5.2 (near (y 0 i) (y 0 j) 0.95)))               ; look at the tokens near me
  (add (y 1 i)    (+ (y 0 i) (* 5.1 (- (y 0 i) (average (to 0 i j) (y 0 j))))))     ; step away from them
  (add (to 1 i j) (* 1.17 (near (y 1 i) (y 1 j) 0.13)))              ; again, more finely
  (add (y 2 i)    (+ (y 1 i) (* 3.7 (- (y 1 i) (average (to 1 i j) (y 1 j))))))
  (answer (+ 0.15 (* 0.94 (y 2 i)))))
```

It is right for 94.5% of tokens with 8 cuts, and for 59% if the same cuts are made sharp. It isn't a reading of the
models. Its nine constants were fitted to the task, and it carries one rough rank from round to round where the models
carry the MLP's answers about neighbours: raising the rank that can be read off a token's residual by a whole step
changes its answer only 10 to 20% of the time.

## Open

- **The rest of `rank`.** Its second-layer MLP and what its second look brings are a hole. The first round looks the
  same in `argsort` and `greater_before`, and what follows it doesn't.
- **What a value side asks.** The norm bends a value side into a soft cut on the token's own number, so what a line
  brings isn't always linear, and the core can't say so yet.
- **Where a width comes from.** A soft cut has a place, a width and two levels, which is enough freedom to fit a
  shape that wasn't understood. Widths that follow from something, such as the distance between cuts, would be better
  than fitted ones.
- **Naming a mixed group.** When a group brings several things, the units don't say which directions to name. In
  `mode` the gates at the last place mostly open together, and what they bring adds up to the whole histogram, so
  `(average j (= (x j) v))` for every `v` says it. Whether there is always such a plain choice isn't known.
- **Numbers and marks.** `(low r i)` is a number and `(p r i v)` has a mark for each value. The writes should tell
  which one a model uses: one shared direction for a number, as in `hist`, and one for each value for marks. This
  hasn't been tried across the census.
- **When a line passes.** Changing the units to do what the line says should keep the answers, and giving the same
  lines to the wrong units should lose them. Both are needed: in `mode` the wrong units keep every answer too, so
  passing there means nothing. How much has to be kept isn't settled, and 95% is a first guess.
