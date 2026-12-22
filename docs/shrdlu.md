# shrdlu: a draft

shrdlu is the language a person reads: what the compiler will take in and the decompiler give back.
[etaoin.md](etaoin.md) describes etaoin, the assembly language on the other side of them. This page is a
design being worked out, and nothing in the repository runs it yet. `programs/` holds 32 programs in an
earlier version of the language, kept as the list of things this one has to be able to say.

## One kind of line

All three kinds of TGA unit do the same thing: *if A, then B, added into C*.

| unit | A | B | C |
|---|---|---|---|
| QK channel | something about the token asking | something about the token looked at | a look's score |
| OV unit | something about the token asking (the gate) | something about the tokens looked at, averaged | a feature |
| MLP unit | something about this token (the gate) | something about this token | a feature |

So a program is a list of lines that add into names:

```scheme
(add (to i j)  (when A B))                  ; QK: i looks at j more
(add (f i)     (when A (average (to i j) B)))  ; OV: bring B from where i looks
(add (f i)     (when A B))                  ; MLP
```

Many lines can add to one name, as many units write to one feature, and nothing is ever overwritten. A
name with two places, like `(to i j)`, is a look: its lines sum to one score, which a softmax turns into
weights. A look is what is left of the head here. It is a thing lines add to, and several heads can share
one.

## Three heights

The same program can be written with one line per unit, with one line per family of units, or as what the
families do. This is the matching in a trained `hist` model (d 32, seed 0), whose heads look at every token
alike:

```scheme
; one line per unit, or per few that say the same
(add (same i) (when (= (x i) 0) (average j (= (x j) 0))))    ; L0 OV 1.11 1.13
(add (same i) (when (= (x i) 1) (average j (= (x j) 1))))    ; L0 OV 0.9 0.11
(add (same i) (when (= (x i) 2) (average j (= (x j) 2))))    ; L0 OV 0.2 1.0 1.12
(add (same i) (when (= (x i) 3) (average j (= (x j) 3))))    ; L0 OV 0.5

; one line per family
(add (same i) (for v (when (= (x i) v) (average j (= (x j) v)))))

; what it does
(count j (= (x j) (x i)))
```

Going from units to a family is where a reading can be wrong, so that step is checked against the model,
and what doesn't fit is a hole. The step from families to what they do is algebra. Mostly it is one law:

```scheme
(for v (when (= a v) (f v)))  =  (f a)
```

Forms like `count`, `any`, `find` and `last` are macros, defined by the lines they expand to. The compiler
expands them and the decompiler folds them back, so a form needs a known circuit before it can join the
language. The middle height has to be readable by itself, since a program may contain families no macro
fits.

## Pieces

| piece | means |
|---|---|
| `(add (name i ...) e)` | adds `e` into a name |
| `(when a b)` | `b`, as far as `a` holds: a gate |
| `(average j e)`, `(average (to i j) e)` | the mean of `e` over every token, or weighted by a look |
| `(for v e)` | a family: the sum of `e` over every value `v`, or every cut `t` of the number line |
| `=` `<` `>` | compare something at one token with a constant, or with a family's variable |
| `&` `!` `+` `-` `*`, numbers, `n` | as usual |
| `(? L0 MLP)` | a hole: units that couldn't be read |

The programs below also use four macros: `in` (between a cut and the next), `min`, `repeat` (its lines
written out once per round) and `answer` (the class nearest a number).

`i` and `j` are places, `v` and `u` values, `t` cuts. Under the causal mask `j` stops at `i`.

**Each side is about one place.** A unit's gate sees only its own token, and what it brings is only about
the tokens looked at. Comparing two tokens therefore always takes a family, with the shared variable
once on each side. `=`, `<` and nearness between two tokens are macros.

## What the census shows

These are the layer 0 units needed for 99% of the answers in the d 32 census (51 entries, three seeds each).

- **Sides are about one thing.** 61% of query and key sides respond to the token alone or the place alone,
  and 57% of OV gates do. In untrained models it is 9% and 14%.
- **What they ask is simple.** Usually it is one value, one place, or everything on one side of a cut.
- **Gates matter.** Only 6% of OV gates are always open, so `when` belongs in the core.
- **The shared variable is common, and not only in looks.** Of 125 QK channels that pair a token with a
  place, as pointer chasing does, 124 ask about the same number on both sides. `hist` and `count_prev` do
  their matching in OV units instead: the gate asks "am I v?" and the value brings "is j v?".
- **Many looks don't choose.** 57 of the 259 first-layer heads in use look at every token about equally, and
  70 settle on one or two.

## Programs

Each of these was run, at the family height, on random inputs of its task (three lengths; `rank` at 6).

**dyck** has the shape of a trained causal model (seed 0: 11 units keep 99% of its answers, and it is right on
every input of length 8). It is exact.

```scheme
(define (dyck x)                                     ; 0 opens, 1 closes
  (add (up i)     (average j (- 1 (* 2 (x j)))))     ; L0 OV    opens less closes so far
  (add (below i)  (when (< (up i) 0) 1))             ; L0 MLP   more closes than opens here
  (add (to i j)   (* 30 (below j)))                  ; L1 QK    look for such a place
  (add (broken i) (average (to i j) (below j)))      ; L1 OV    was there one?
  (add (out i 0)  (broken i))
  (add (out i 1)  (when (& (< (broken i) 0.5) (> (up i) 0)) 1))
  (add (out i 2)  (when (& (< (broken i) 0.5) (= (up i) 0)) 1)))
```

In the model one first-layer MLP unit switches on only below zero, one second-layer head puts all its weight
on such tokens when there are any, and one MLP unit fires only when the string is balanced and never broke. The
third and fourth lines are what `any` expands to. The model differs in the first line: both of its units
have a gate that opens only at a close, `(when (= (x i) 1) ...)`, the only place where a string can break or come
into balance. The other two seeds also have MLP units for "below zero", and gate the balance in their own ways.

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
  (add (mark i v) (when (> (cyc i) 0.5) (= (low 3 i) v)))
  (add (len i)    (for v (when (mark i v) (average j (mark j v)))))     ; hist, over cycles
  (add (top i j)  (* 200 (len j)))                                      ; look for the longest
  (add (best i)   (average (top i j) (len j)))
  (answer (- (* n (best i)) 1)))
```

**hist** is the family line above and `(answer (* n (same i)))`. It is exact.

**rank** has a version like `hist`, with stretches of the number line in place of values:

```scheme
(add (below i) (for t (when (in (x i) t) (average j (< (x j) t)))))
(answer (* n (below i)))
```

It is right for 93% of tokens with 32 cuts, 96% with 64 and 99.3% with 512, while the trained models reach
99.97% with at most 32 OV units a layer. So this is a program for the task, and not how the models do it.
What can be read there is the first layer, in which tokens look at tokens near them and bring back which side
of a cut those are on:

```scheme
(add (to i j)   (for t (when (> (x i) t) (> (x j) t))))      ; and the same with <
(add (side i)   (for t (when (> (x i) t) (average (to i j) (> (x j) t)))))
(? L0 MLP) (? L1)
```

Their answer sharpens step by step: a linear read of the residual gives the rank for 43% of tokens at the
input, then about 77%, 95%, 99% and 99.9% after each attention and MLP.

## Open

- **Comparing real numbers finely.** The models' sides are smooth and overlap, and they refine over layers.
  Hard cuts lose that.
- **Mixed codes.** The value sides of `mode` and `sort` hold the histogram as a mix spread over several
  units. A value side is linear, so units whose gates open together can be rotated into each other, and a
  line has to stand for the group.
- **Numbers and marks.** `(low r i)` is a number and `(p r i v)` has a mark for each value. Asking "is it v?"
  is free of a mark and takes MLP units on a number. The core shows which is which, and the top height
  needn't.
- **Rounds.** Since lines only add, `repeat` has to number its names, which is what layers do.
- **How strong a look is.** The 30s and 200 above are written by hand.
