# shrdlu: a draft

shrdlu is the language a person reads: what the compiler will take in and the decompiler give back.
[etaoin.md](etaoin.md) describes etaoin, the assembly language on the other side of them. This page is a
design being worked out, and nothing in the repository runs it yet. `programs/` holds 35 programs written in it.

## A line is a circuit

etaoin says what the weights are, one line per unit. shrdlu says what groups of units compute, one line per
**circuit**: some units, from any heads and layers, whose inputs and output are each one clear thing. What passes
between the units inside a circuit doesn't need a name.

Here is a trained `hist` model (d 32, seed 1), which counts how many tokens share its value:

```scheme
; etaoin: one of the 41 units it needs, with 32 numbers in each vector
(ov 6 (+ (* -2.24 (d 0)) (* -0.85 (d 1)) ...) (+ (* 1.77 (d 0)) ...) (+ (* 0.18 (d 0)) ...))

; shrdlu
(define (hist x)
  (set (same i) (tally j (= (x j) (x i))))    ; L0 OV 0.6 0.8 0.12 1.2 1.12
  (answer (same i)))                          ; L0 MLP (12 units), L1 QK (4), OV (7), MLP (13)
```

A unit is too small to be a line and a head too mixed. The OV unit above says "if my token is 3, how common is
3?", which is a fifth of an idea. A whole head or layer usually carries several things at once: over the census, the
best single variable explains 57% of what a first-layer head writes. The circuit is what lies between, and it doesn't
follow the layers. The second line above runs through both MLPs and the attention between them, all of it about one count.

Every unit that matters belongs to one line, and the comment says which. So a line is a claim about those units, and can
be [checked](#checking-a-line) by changing them.

## Four circuits

| circuit | asks | written | gives |
|---|---|---|---|
| **tally** | how many are like this? | `(tally j (= (x j) (x i)))` | an amount |
| **fetch** | what does that one say? | `(fetch (last j (= (x j) 1)) (up j))` | whatever was there |
| **compare** | is this past that? | `(< (up i) 0)` | yes or no |
| **decode** | which one is it? | `(answer e)` | the same thing, as a one-hot |

Between them, adding is free: anything writes into the residual by adding, and anything reads a sum of what is there.

**Tally.** The look is even, over every place it can see or a stretch of them such as those before me, and OV units do the
asking. The gate asks about my token and the value about theirs, so counting the tokens that match mine takes a unit for
each value: "am I v?" with "is j v?". What arrives is an amount, held as a number.

**Fetch.** The look settles on one place, and the values bring what is there. In pointer chasing each QK channel is an
address: the query says "I hold v" and the key "I'm at place v". What arrives is held the way it was held there,
mostly as a one-hot. When no place fits, the look falls on all of them alike, so a fetch is also how a model asks whether
there is one: in `count_distinct` a head looks for a single value, and brings whether it found it.

**Compare.** An MLP unit or a gate hears one amount less another and changes as that crosses zero. In `sort` each
first-layer MLP unit has a value v, and crosses zero just where the number of tokens at or below v passes my place.
On whole numbers `<` is exactly two units of the shape "how far past", and `=` is three. This is the least settled of the
four. A comparison often has no units to itself, because the look or the answer that uses it can draw the line.

**Decode.** MLP units turn an amount, or a packed code, into one unit per value: "is it 1?", "is it 3?". It changes how
a thing is held and not what it is, so a program writes it only where the answer comes out. One seen elsewhere is
written `(decode e)`.

A program is mostly tallies and fetches, then, with a comparison between them and a decode at the end.

## Writing a program

A program is a list of lines, run in order.

| line | does |
|---|---|
| `(set (f i) e)` | names what a circuit gives: `f` is now `e`, at every place `i` |
| `(update (f i) min e)` | changes `f` in place, here to the smaller of `f` and `e`; also `+`, `max`, `*` |
| `(repeat 3 ...)` | runs its lines three times |
| `(answer e)` | the answer at every place is `e` |

**Names.** A program makes up its own. `(f i)` is a value for each place, `(f v)` one for each value and `(f i v)` one for
each pair. A few are given: `(x i)` is the token at place `i`, `i` is the place itself, `n` is how many places there
are, and `none` is the class for "there isn't one".

**Letters.** `i` is the place being worked out, `j` and `k` are places it looks at, and `v` and `u` are values.

**Picking.** `fetch` takes a place, picked by one of these, then what to bring, then what to say if no place fits:

| picker | picks |
|---|---|
| `(the j p)` | the `j` where `p` holds; if there are several, what they bring is averaged |
| `(last j p)`, `(first j p)` | the latest or earliest of them |
| `(most j a)`, `(most j a p)` | the one where the amount `a` is highest, of all or of those where `p` holds |

`(most v a)` by itself is the value where `a` is highest.

**Tallying.** `(tally j p)` counts the places where `p` holds, and `(tally j a)` adds up an amount over them. `(tally v p)`
counts values instead. That one is only adding, so it costs nothing past `p`.

**Shorthand.** These are words for the four, or for several of them:

| written | means |
|---|---|
| `(f p)`, where `p` is a place | `(fetch (the j (= j p)) (f j))` |
| `(any j p)` | `(> (tally j p) 0)`, or a fetch of `p` itself from where it holds |
| `(average j a)` | `(tally j a)` over how many places there are |
| `(! p)`, `(& p q ...)`, `(\| p q ...)` | not, all of these, any of these: a sum and a `<` |
| `(min a b)`, `(max a b)` | `a` less how far it is past `b`, and the other way round |
| `(* p a)` | `a` where `p` holds, else 0 |
| `(cond (p a) (q b) (else c))` | `a` if `p`, else `b` if `q`, else `c` |

**Numbers.** Whole numbers from the task, like the 17 in `modadd`, are part of what a program says. A number that had to be
fitted isn't, so a program opens with a count of its decimals. None of the 35 has any. A circuit also has a strength, such
as how sharp a look is, and that isn't said: the compiler picks it.

### Types

Nothing in a program declares a type. Each follows from the text.

| type | where it comes from | comparing it |
|---|---|---|
| `bool` | a comparison | it is 0 or 1 |
| `int` | a whole-number token, a place, a tally of bools or ints | the line goes midway between two of them |
| `rational` | an average of these | midway between two steps |
| `float` | a real-number token, and most sums with one | there is no gap for a line, so `=` means nothing and `<` is only as sharp as its gate is strong |

An `int` can be held as a **number**, one direction written as far along as the value is large, or as a **one-hot**, a
spot of its own for each value. Adding and comparing are cheap on a number, and "is it v?" is free on a one-hot. A one-hot
turns into a number for nothing, and a number into a one-hot by a decode. Something between the two is a sum of both.

To tell which a model has, replace what a layer writes about the value with each claim: a straight line in the value, or
the average write for each value. It is a number if the line keeps as many answers as the averages do, and a line
through the values in shuffled order doesn't.

### Real numbers

A real-number token enters the residual as `x` times one direction, plus its place, and the norm divides that by its
length. So units don't hear `x`. They hear a point on a half circle, at the angle whose tangent is `x` over a scale
that the model has one of (about 0.6 at d 32). A gate, query, key or value hears how far that point is past a cut of its
own, as the sine of the angle between them: steep near zero, where most tokens are, and flat far out.

That is why comparing two real tokens is hard. `(tally j (< (x j) (x i)))` is one line, as it is for whole numbers, but a
tally over cuts is right for 71% of tokens with 8 cuts and 96% with 64. The trained `rank` models reach 99.97% by looking
at the few tokens nearest to them, twice.

## What gets in

A word is a circuit here if

- its inputs and output are each one clear thing,
- several unrelated tasks have it, and more than one seed of each,
- a model keeps its answers when the word takes the place of the units, and loses them when it is given another input.

A circuit can also hide the answer. "Sort these" has clear inputs and a clear output, and says nothing. So a line is split
wherever something clear shows up partway, and `rank`, `sort` and the like are programs and never words.

## Holes

When a group of units can't be read, the program says so where it happens:

```scheme
(set (odd i) (? (ones i)))           ; L0 MLP 8 11 25, L1 OV 0.3    something made from the count; how, isn't known
(?)                                  ; L1 MLP 7                     not even that
```

A hole gives as much as is known: the name it makes and the names it hears. Large models will have holes for a long time,
and a program that is mostly read is worth having. So the decompiler doesn't stop at one, but it doesn't let one pass
quietly either:

- Every program opens with a count of its holes, the share of units in them, and how far the answers fall
  without those units.
- A program with a hole is a partial reading. It doesn't run by itself, and the compiler refuses it.
- Checking the lines that were read may borrow the model's own units for the holes. That score is reported apart
  from a whole program's, beside the same score with the read lines scrambled, because exact weights in a hole can
  carry the answer by themselves.
- A line that fails its check becomes a hole, rather than staying as a doubtful line.

## Checking a line

Take a circuit's units out, put what the line says in their place, leave the rest of the model alone, and count the
answers that don't change. Beside it goes the same swap with the line worked out on another input. How strong this is
depends on what had to be fitted:

| swap | fitted | shows |
|---|---|---|
| the look, for exactly the place the line names | nothing | how the circuit picks |
| what the circuit writes, for one vector per value of the line's result | a vector per value | what the circuit depends on |
| the same, with only a direction and an offset | two vectors | that it is held as a number |

The second is the weakest, since a vector per value is a small table. It says that a circuit is about the count, and not that
it counts.

The first can be fooled in two ways, so the look put in also has to go where the trained one goes:

- **It can hand over the answer.** In `2nd_argmax`, sending a first-layer head straight to the second largest token keeps 97%
  of the answers, though the trained head puts only 15% of its weight there.
- **A name found by trying many can be nonsense that fits.** "The latest `j` where `(bad j)` equals my depth" keeps 94 to 100%
  in three `dyck2` models.

## What trained models do

Every look in 153 trained models (d 32: 51 entries of the census, three seeds each) was swapped for an exact one, a head at a
time with nothing fitted. A look has a name here if at least 97% of the answers stay, an even look would lose more, and
at least 70% of the trained look goes to the same places. Below, "nearly" means 90% and 55%.

| look | whole-number tokens | real-number tokens |
|---|---|---|
| goes to a place the program names | 118 | 14 |
| nearly does | 22 | 9 |
| even | 110 | 10 |
| nearly even, or set by the place alone | 71 | 36 |
| stays on its own token | | 16 |
| not read | 59 | 57 |

In 45 models every look is even or goes to a named place. With all of them swapped at once, each still keeps 97% or more of
its answers. 40 of the 45 have a fetch, and with looks taken from another input those keep a median of 31%.

**Fetches use few pickers** (counting the ones that nearly fit):

| goes to | in |
|---|---|
| the place a name holds: `(x (x i))` | the seven pointer tasks |
| a place worked out: `(- i 1)`, `(- (- n 1) i)`, `(% (+ i (x 0)) n)` | `induction`, `reverse`, `modadd`, `rotate` |
| the latest where something holds | `flip_flop`, `induction`, `nearest_smaller`, `prefix_count`, `prefix_parity` |
| the first where something holds | `dyck`, `dyck2`, `position_of` |
| the highest | `argmax`, `window_argmax` |
| the one with a certain rank | `argsort`, `argmedian`, `2nd_argmax` |

**Attention makes the names.** A linear probe of the residual gets 227 of the programs' 267 names right 95% of the time
somewhere in the model (counting each seed, and leaving out the pointer tasks' steps). 206 of them first appear right after an
attention, 12 are there from the start, and 9 appear only after an MLP. Six of those nine are the answers of `prefix_parity`
and `inversions`.

**The last MLP decodes.** It matters in 137 of the models, and in 131 of those the answer could be read before it.

**How many tokens are below me** is made the same way in `rank`, `argsort`, `argmedian` and `2nd_argmax`: by the first
attention and its MLP together. That MLP can be swapped for its average for each rank, and in 11 of the 12 models 94 to 99%
of the answers stay. The looks inside are the ones that aren't read. In most seeds one stays on the asking token and those
near it, and the other is broad.

**Seeds can write different programs.** The pointer tasks add up steps, and there is more than one way to:

| task | the steps each layer reaches |
|---|---|
| `hop4`, `hop8` | 2, 4, 8, by doubling |
| `hop3` | 2, then 3 as `(x (x2 i))` in two seeds and `(x2 (x i))` in one |
| `hop5` | 2, 3, then 5 as 2 + 3 |
| `hop6` | 2, 3, then 3 + 3 in two seeds; 2, 4, then 2 + 4 in one |
| `hop7` | 2, then both 3 and 4, then 3 + 4 |

**Tokens lean on each other's work.** In causal `prefix_count` and `prefix_parity`, some seeds have a 0 look back at the
latest 1, whose answer is the same, rather than count again.

## Programs

These are the readings so far, each with the units of one trained model (d 32).

**sort** is a counting sort. The first attention tallies, and its MLP compares:

```scheme
(define (sort x)
  (set (low v) (tally j (<= (x j) v)))        ; L0 QK (4 units), OV (16)
  (answer (tally v (<= (low v) i))))          ; L0 MLP 7 26 28 30, one v each; the rest decodes
```

**argsort** has the same looks in the second layer of every seed, and an unread first layer:

```scheme
(define (argsort x)
  (set (below i) (tally j (< (x j) (x i))))   ; L0 QK, OV, MLP
  (answer (fetch (the j (= (below j) i)) j))) ; L1 QK, OV
```

**hop3** follows the same pointer twice in this seed. It doesn't double:

```scheme
(define (hop3 x)
  (set (x2 i) (x (x i)))                      ; L0 QK 1.0 1.2 1.6 1.7 1.9 1.12 1.15, OV (9)
  (set (x3 i) (x2 (x i)))                     ; L1 QK (7), OV (8)
  (answer (x3 i)))                            ; L1 MLP (9)
```

**dyck** (0 opens, 1 closes) looks back at the close that came too early:

```scheme
(define (dyck x)
  (set (up i)     (tally j (- 1 (* 2 (x j)))))            ; L0 QK 1.2, OV 1.4 1.15     opens less closes
  (set (bad i)    (< (up i) 0))                           ; L0 MLP 52
  (set (broken i) (fetch (the j (bad j)) (bad j)))        ; L1 QK 0.15, OV 0.3 0.5 0.15
  (answer (cond ((broken i) 0) ((= (up i) 0) 2) (else 1))))    ; L1 MLP 44 55 61
```

**prefix_parity** is half read, in one seed of three:

```scheme
(define (prefix-parity x)
  (set (ones i) (tally j (x j)))                          ; L0 QK, OV
  (set (odd i)  (? (ones i)))                             ; L0 MLP and part of L1
  (answer (fetch (last j (= (x j) 1)) (odd j))))          ; L1 head 0        a 0 has the answer of the latest 1
```

The last two are causal models, where `j` stops at `i`.

## Open

- **Odd or even.** `%` is in three programs. In `prefix_parity` it is the one thing an MLP clearly makes, and how
  isn't read. It may be a fifth circuit.
- **Comparing real numbers.** 40% of the looks in those tasks aren't read, against 16% with whole numbers, and wider models
  aren't clearer: at d 512 the last look of `argsort` and `2nd_argmax` is still exactly the one above, and the first two still
  have no name. How `rank` turns two looks at its neighbours into a rank is only partly read.
- **Whether decode is a circuit or a habit of these models.** Every model here has to give one score per class, so nearly
  all of them end in one. A larger model may have few.
- **Without a mask.** The same task is read less well when the model isn't causal: it has to keep to earlier places by
  itself, and mixes that into its looks.
- **Choosing.** `cond` and `(* p a)` are shorthand here, but almost half of what MLP units write is a real product of two
  things. Picking between two amounts may deserve to be a circuit of its own.
- **Where a circuit ends.** "One clear thing" is judged by whoever reads it. A decompiler needs a test for it.
- **Where names come from.** The looks here were matched to names from a program that was already written. A decompiler has to
  find the names in the units.
