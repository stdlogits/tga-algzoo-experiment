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
| `(past a t)` | how far a real number `a` is past `t`, from -1 to 1 (see [below](#real-numbers)) |
| `(> a t k)`, `(< a t k)` | a gate on a real number: a sigmoid of `k` times how far it is past `t`, or short of it |
| `+` `-` `*` | arithmetic; `*` only by a number |
| `(? a b ...)` | a [hole](#holes): something made from `a`, `b`, ... that couldn't be read |

**What gets in.** A piece is in the core only if a unit, the softmax or the norm does it directly. That keeps the
core at eleven words and symbols besides the hole, and makes each line something the compiler can lay down as it stands.

**Each side is about one place.** A unit's gate sees only its own token, and what it brings is only about the
tokens looked at. Comparing two tokens therefore takes a `for`, with the shared variable once on each side.

**Questions belong to gates and looks.** What a line brings or adds is linear, so it is made of names, sums, and
marks such as `(= (x j) v)`, which an embedding gives for nothing. Asking whether a computed number is below
zero takes a gate, and so a line of its own.

**A line stands for units that share a gate.** What a unit brings is linear, so units of one head whose gates open
together can be rotated into each other without changing anything. The line is for the group, and says what the group
brings between them.

### Kinds

Nothing in a program declares a type. Every name holds numbers, and the text already says two things about them: what
they are indexed by (places, values, rounds), and what they can be.

| kind | where it comes from | comparing it |
|---|---|---|
| mark | a comparison | it is 0 or 1 |
| whole | a whole-number token, a place, a sum of these, `n` times a step | the line goes midway between two whole numbers |
| step | the average over every token of marks or whole numbers, so a whole number over `n` | midway between two steps |
| real | a real-number token, and most sums with one | there is no gap for a line, so `=` means nothing and `<` is only as sharp as its gate is strong |

The average by a look has the kind of what it looks at, provided the look settles on one token or on several that
agree. The text can't show that it does, so that is something to check by running.

Kinds are what tell the compiler where a line goes and how strong its gate must be, with nothing left to choose.
`(< (up i) 0)` in `dyck` asks about a number that is often exactly 0, so its line belongs half a step lower. For
`hist`, `dyck` and `longest-cycle`, the kinds worked out from the text match the numbers the programs make.

### Numbers and marks

A whole number can be held in two ways, and a program says which. `(f i)` is a **number**: one direction, written as far
along as the value is large. `(f i v)` is **marks**: a spot of its own for each value, so that one linear read can ask
about any of them. Adding, averaging and comparing are cheap on a number, and "is it v?" is free on marks. Marks turn
into a number for nothing, and a number turns into marks only through MLP units.

To tell which a model has, replace what a layer writes about the value with each claim: a straight line in the value,
or the average write for each value. It is a number if the line keeps as many answers as the averages do, and a line
through the values in shuffled order doesn't.

Something between the two is a sum of both. Lines only add, so a program can write a number, and then marks for the
values that stand apart from it.

### Real numbers

A real-number token enters the residual as `x` times one direction, plus its place, and the norm divides that by its
length. So units don't hear `x`. They hear a point on a half circle, at the angle whose tangent is `x` over a scale
that the model has one of (about 0.6 at d 32). `(past a t)` is the sine of the angle from `t` to `a`. It is steep near
zero, where most tokens are, and flat far out.

Every side is a linear read of that point, so it is `past` some cut, times a strength:

- **A value side** brings `past` as it is.
- **A gate** takes a sigmoid of it, which is `(> a t k)`.
- **A query or key side** keeps the part above zero.

A cut therefore has a place and a strength, both of them the unit's own weights, and no width to fit. It is soft
because the point can only be so far past anything.

**What a value side brings is the point itself.** `past` any cut is a mix of the same two numbers, the point's sine
and its cosine, so two averages say how far the tokens looked at are past every cut there is. For real numbers this
does the job that marks do for whole ones.

A computed name goes through the norm too, and is on an arc of its own. Its scale is how large it is beside the rest
of the residual, which a program sets by what it multiplies the name by.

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
| `(near a b)` | in a look, `(for t (when (past a t) (past b t)))`, over cuts spaced evenly in both directions |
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

**Attention brings counts as numbers and pointers as marks.** This is what the first layer's attention writes, with both
heads together (medians, d 32):

| about | models | straight-line share | a number keeps | shuffled | marks keep |
|---|---|---|---|---|---|
| how many tokens match mine, `hist` | 3 | 1.00 | 90% | 56% | 90% |
| ones so far, `prefix_count` | 6 | 0.91 | 77% | 40% | 77% |
| opens less closes, `dyck` | 6 | 0.66 | 90% | 69% | 99% |
| the sorted value, `sort` | 9 | 0.49 | 64% | 56% | 92% |
| where my token points, `hop2` to `hop8` | 23 | 0.15 | 30% | 28% | 100% |

The share is how much of the spread between values a straight line explains. It is 1 for a number, and for full marks
1 over one less than the number of values: 0.2 for 6 values and 0.14 for 8. Eight pointers don't use all of the seven
directions they could, but about five.

- **Layers turn numbers into marks.** In `hist` the share goes 1.00, 0.65, 0.32, 0.15 from the first attention to the
  last MLP, and in `prefix_count` 0.91, 0.52, 0.27, 0.12. The answer is a choice between classes, which is a question
  for marks. In `hist` seed 1 the last MLP adds a flag for the count 1, a flag for the count 3, and little else.
- **Small models mix more.** At d 32, marks for a single variable keep 97% of the answers for 74% of the attention
  layers and MLPs that matter. At d 8 they do for 43%.

Sides can also be tested all at once. Every layer 0 side that is about one thing is swapped for a plain shape, the
rest of the model stays, and we count the answers that don't change:

| each side becomes | numbers fitted | whole-number tokens (114 models) | real-number tokens (39) |
|---|---|---|---|
| on or off | two levels | 100% | 82% |
| `past`, at the strength and place in the unit's weights | none | | 98.7% |
| the same shapes, given to the wrong units | | 55% | 45% |

These are medians. On or off keeps 95% of the answers in 104 of the 114 models, and `past` does in 32 of the 39. It
uses one arc for all places, which isn't enough for `inversions` (39%); with an arc for each place it is exact by
algebra.

- **The norm matters where values are read.** Dividing by one size for all tokens, at one kind of side in one layer,
  changes few answers for queries, keys and gates: at least 36 of the 39 real-number models keep 95%. For first-layer
  value sides only 11 do, and for whole-number models 106 of 114 do.
- **A value side needs the whole point.** In `rank`, value sides that hear only `x` keep 45% of the answers, the sine
  alone 75%, and the sine and cosine 100%.
- **Cuts aren't soft for lack of room.** On six real-number tasks at d 8, 32, 128 and 512, the typical gate has a
  strength of 5.3, 5.2, 5.1 and 5.2, though training leaves it free to grow. What changes is how much one cut matters.
  Sides made on or off keep 30%, 48%, 61% and 68% of the answers, as the gates that ask about the token go from 8 to
  512. `inversions` goes the other way (26%, 28%, 20%, 15%). There is one seed at d 512, two at d 128 and three below.
- **A look's cuts can collapse into one line, in smaller models.** At d 32, in five of the nine `rank`, `argsort` and
  `greater_before` models, both first-layer looks can be swapped for `(* k (near (x i) (x j)))`, with one fitted
  number `k` a head, and 97 to 99.7% of the answers stay. A look taken from another input keeps 37 to 66%. In the
  other four it keeps 54 to 80%. In the one of those that was looked at, `rank` seed 1, the heads split the number
  line, each sharp at its own end. Wider models collapse less: two of four at d 128 keep 99%, and the three at d 512
  keep only 50 to 60%.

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

1. **Look at the tokens near me** (L0, one sharp head, or in seed 1 one for low ranks and one for high). Its channels
   are cuts, with the query and the key on the same side: `near`. What comes back moves a token's rough rank away
   from its neighbours'.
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
(define (rank x)                                                  ; 8 cuts, each way
  (add (near-x i j) (* 1.7 (near (* 0.4 (x i)) (* 0.4 (x j)))))     ; look at the tokens near me
  (add (y i)        (* 5.5 (- (past (* 0.4 (x i)) 0)                ; how far am I past them?
                              (average (near-x i j) (past (* 0.4 (x j)) 0)))))
  (add (near-y i j) (* 4.7 (near (y i) (y j))))                     ; again, by that
  (add (z i)        (- (* 10.1 (past (y i) 0))
                       (* 7.5 (average (near-y i j) (past (y j) 0)))))
  (answer (+ 2.5 (z i))))
```

It is right for 94.5% of tokens, and a third round takes it to 97%. Its constants say how much of each thing is added,
and were fitted to the task. So it isn't a reading of the models, and it differs from them in what it carries from one
round to the next: one rough rank, where the models carry the MLP's answers about neighbours. Raising the rank that
can be read off a token's residual by a whole step changes its answer only 10 to 20% of the time.

## Open

- **The rest of `rank`.** Its second-layer MLP and what its second look brings are a hole. The first round looks the
  same in `argsort` and `greater_before`, and what follows it doesn't.
- **What cuts follow from.** `past` leaves nothing to fit, but a program that lists a place and a strength for every
  cut is still a list. `near` says it in one number for about half of the looks tried at d 32, and for none of the
  three at d 512. What to say when the heads split the line, and what the gates' cuts follow from, isn't known. Giving
  all cuts of a kind one strength keeps 91% of the answers, and rounding their places to 16 around the circle 95%.
- **Naming a mixed group.** When a group brings several things, the units don't say which directions to name. In
  `mode` the gates at the last place mostly open together, and what they bring adds up to the whole histogram, so
  `(average j (= (x j) v))` for every `v` says it. Whether there is always such a plain choice isn't known.
- **What isn't about one thing.** The test for numbers and marks needs to be told what a write is about, and picks from
  a short list. In `rotate`, `count_distinct` and `induction` nothing on it explains the first attention. A decompiler
  has to find the variable from the units' own gates.
- **When a line passes.** Changing the units to do what the line says should keep the answers, and giving the same
  lines to the wrong units should lose them. Both are needed: in `mode` the wrong units keep every answer too, so
  passing there means nothing. How much has to be kept isn't settled, and 95% is a first guess.
