# The compiler and the decompiler

By a9lim. First versions of both are in `tga_algzoo/compile.py` and `tga_algzoo/decompile.py`. The
compiler turns a [shrdlu](shrdlu.md) program into the [etaoin](etaoin.md) listing with the fewest
units it can find. The decompiler turns a listing, compiled or trained, into the shortest shrdlu
program it can find that explains it. The patterns both work from are in the
[catalog](catalog.md).

```bash
tga-algzoo compile programs/reverse.shrdlu --seq-len 6 --vocab 6 --classes 6 --out reverse.etaoin
tga-algzoo decompile reverse.etaoin --name reverse
```

## Compiled and grown, side by side

`(define (reverse x) (each i (x (- n 1 i))))` compiles to one head with two QK channels and one OV
unit. A grown model for the same task (d 8, two layers, 64 units) has four heads. Mean attention
over inputs, queries down and keys across:

```
compiled                       grown, layer 0 head 1             grown, layer 0 head 0
 0   0   0   0   0   1          0    0    0    0    0    1       .14  .16  .13  .22  .15  .21
 0   0   0   0   1   0          0    0    0    0    1    0       .13  .33  .09  .14  .18  .12
 0   0   0   1   0   0          0    0    0   .99   0    0       .15  .11  .24  .18  .13  .19
 0   0   1   0   0   0          0    0   .98  .01   0   .01      .12  .12  .24  .20  .11  .21
 0   1   0   0   0   0          0   .99  .01   0    0    0       .15  .24  .15  .15  .17  .14
 1   0   0   0   0   0          1    0    0    0    0    0       .14  .16  .24  .16  .14  .16
```

Training found the same head, and beside it three with no clear pattern. The compiled head carries
the token as one number, 0 to 5, in one OV unit.

The table sets the compiled size beside the units that three grown models (d 8, from the
[census](census.md)) need to keep 99.9% of their answers, found by greedy mean ablation. The last
column is what the decompiler makes of those models, with no simplifying first.

| task | n, values | compiled: units (QK + OV + MLP) | grown: units needed | grown models read exactly |
|---|---|---|---|---|
| sort | 6, 4 | 3 (0 + 3 + 0) | 15 to 17 | 3 of 3 |
| sort | 6, 6 | 5 (0 + 5 + 0) | 24 to 35 | 3 of 3 |
| sort | 6, 9 | 8 (0 + 8 + 0) | 34 to 44 | 0 of 3 |
| reverse | 6, 6 | 3 (2 + 1 + 0) | 13 to 20 | 3 of 3 |
| mode | 6, 4 | 3 (0 + 3 + 0) | 16 to 26 | 3 of 3 |
| hist | 6, 4 | 4 (0 + 4 + 0) | 17 to 22 | 3 of 3 |
| count_prev, causal | 6, 4 | 4 (0 + 4 + 0) | 22 to 23 | 3 of 3 |
| dyck, causal | 8, 2 | 3 (0 + 2 + 1) | 9 to 20 | 3 of 3 |
| induction, causal | 6, 4 | 10 (5 + 4 + 1) | 29 to 34 | 2 of 3 |
| position_of | 6, 6 | 6 (3 + 2 + 1) | 28 to 43 | 0 of 3 |
| hop2 | 6, 6 | 3 (2 + 1 + 0) | 15 to 23 | 3 of 3 |
| hop4 | 6, 6 | 6 (4 + 2 + 0) | 24 to 44 | 3 of 6 |
| hop8 | 8, 8 | 9 (6 + 3 + 0) | 95 to 96 | 0 of 3 |
| modadd | 2, 17 | 3 (0 + 1 + 2) | 62 to 64 | 0 of 3 |
| prefix_count, causal | 8, 2 | 1 (0 + 1 + 0) | 25 to 31 | 3 of 3 |
| prefix_parity, causal | 8, 2 | 6 (0 + 1 + 5) | 38 to 44 | 3 of 3 |
| majority | 7, 2 | 1 (0 + 1 + 0) | 8 to 17 | 3 of 3 |
| count_distinct | 6, 6 | 11 (0 + 5 + 6) | 24 to 34 | 1 of 3 |
| flip_flop, causal | 8, 8 | 2 (0 + 1 + 1) | 5 to 10 | 3 of 3 |
| since_zero, causal | 8, 4 | 2 (0 + 1 + 1) | 28 to 38 | 3 of 3 |
| rotate | 6, 6 | 7 (3 + 2 + 2) | 49 to 52 | 0 of 3 |
| prev_same, causal | 8, 4 | 8 (7 + 1 + 0) | 30 to 42 | 0 of 3 |
| kth_one | 8, 2 | 20 (3 + 10 + 7) | 43 to 52 | 2 of 3 |

The grown models need about 2 to 30 times the units. Nothing asked them to be small, so this
measures what training spends when units are free. The gap has three sources:

- **More of the same.** reverse, hop2 and the prefix tasks use the compiler's head, or one like it,
  and spread the rest of the work over many units.
- **Softness.** Where the compiler reads exact counts, a grown unit holds a rough one. In one sort
  model the best OV units follow a weighted sum of the counts with R² 0.83 to 0.93, where the
  compiled ones follow it exactly.
- **Another way of computing it.** The compiler does modadd by adding the two numbers and folding
  the sum, in 3 units. Training uses a Fourier embedding and nearly every unit.

**Small isn't cheap.** The compiler counts units and nothing else, so it buys fewer channels with
precision. Of the 16 listings with hard heads, 12 use a QK gain above 600, and prev_same's reaches 89,000.
The largest gain in the census's d 32 models is 18. The listings are still exact as float32 models
where we tested that (12 of them), but a trained model couldn't be expected to look like them.

**What a cap costs.** A gain means different things at different head widths, because the norm spreads
over the channels. The most logits a head can produce, `max |γ| · √D`, doesn't depend on width. The
census's trained models on discrete inputs stay under 41, with a median near 10. Capping the
compiler there, with the right key 8 logits ahead instead of 22:

| task | n, values | uncapped: units, logits | capped at 40 | capped at 400, 14 ahead |
|---|---|---|---|---|
| hop2 | 6, 6 | 3, 45 | 3 | 3 |
| reverse | 6, 6 | 3, 45 | 3 | 3 |
| reverse | 10, 10 | 3, 117 | 5 | 3 |
| hop4 | 6, 6 | 6, 938 | 17 | 9 |
| argmax | 6, 6 | 7, 6,446 | none found | 9 |
| position_of | 6, 6 | 6, 3,200 | none found | 7 |

rotate, hop8, induction, kth_one, mode_by_token and window_argmax found no hard head at any of the
caps, and nearest_smaller and prev_same ran out of time. That is what our patterns and search
could find, not a proof that nothing fits. A pointer is cheap, and an order or a `last` over
a condition is not.

The cost comes from insisting on hard heads, more than from the cap. Training finds prev_same in the
compiler's own 7 + 1 units with 18 logits, and kth_one in its 20 with 3 to 5, by leaving the
attention soft and reading the answer from the average (below).

## The compiler

The program says what each head is for. Every reduction over positions becomes one head, and
everything else happens at one position, in MLP units and the readout. The values are tabulated over
the inputs, so only discrete inputs compile.

- **A reduction that adds up** (`count`, `sum`, `average`, `any`, `all`) is a uniform head with no QK
  channels. It needs one OV unit per independent thing the queries ask of the keys.
- **Or a gated one.** When what a query asks depends on its own token, each OV unit can serve one
  kind of query, with its gate as the switch, and all write one slot. That makes `hist` V OV units
  and no MLP.
- **A reduction that selects** (`the`, `find`, `first`, `last`, `maximum`, `minimum`) is a hard head.
  Small sets of QK channels are tried in order of size. For each, a linear program finds gains
  that put every query's right key 22 logits ahead, or shows that there are none. Matching two
  values takes two channels, with the values on a quarter circle.
- **`first` and `last` over a key-only condition** can also be a weighted sum: an MLP unit writes 2^j
  where the condition holds, and one uniform OV unit adds them up. The largest power present is
  the last match.
- **The readout** only has to put the right class on top. A linear program looks for one with no MLP
  units, then for one with as few as it can find.

The search runs on about 3,000 inputs. The listing is then checked on every input, or on 70,000 random
ones where there are more, and any it gets wrong join the search. Of the 35 listings built so far, up
to 32 units, 34 are right on every input we tried. The other is count_distinct on 9 values, which has
too many inputs to check them all, and missed 5 in 100,000 of a fresh random sample.

It finds small listings, not provably the smallest: the patterns and the search order are ours, and
training beats it on some tasks ([below](#training-below-the-compilers-size)).
`rank` on discrete values doesn't finish, because its linear programs are too large.

## The decompiler

It works up from the heads. For each one it lists short reductions, and keeps those the head could be
computing:

- the keys the reduction picks hold the head's attention (or, for one that adds up, the attention
  is close to even);
- the reduction's value can be read off the OV units, linearly or from the nearest other input;
- it accounts for some of what the head puts out, beyond the token and the position there.

Later layers can build on what earlier ones explain. Then it looks for the shortest expression over
the kept reductions that gives the listing's answers: a reduction, one or two operations on them, or
a few `if` cases.

Two of the rules came from reading models it had missed. In one hop2 model, a head follows the
pointer x_i when the token is 0, 2, 4 or 5, and its neighbour follows it for 0, 1, 3 and 4. Neither
computes `(x (x i))`, but the layer does. So a layer's heads may share a selection, and a head's value
may be read off the whole layer when the head is too narrow to carry it.

**What it reads.** 33 of the 35 compiled listings come back as exact programs, often shorter than
ours: `sort` is `(each i (count (v values) (<= (count j (<= (x j) v)) i)))`, 13 against 14, and
`majority` is `(< 3 (sum j (x j)))`, 8 against 18. 47 of the 72 grown models do too, checked on up to
8,000 inputs each; 22 do not, and 3 ran past two and a half minutes. The rules were tuned on those
72, so we also tried 24 models of the same tasks at
d 32, which it had not seen: 15 read exactly, 4 did not, and 5 ran past our limit of four minutes.
Every reading is in [data/summary/decompiled.json](../data/summary/decompiled.json).

A program is only as general as the inputs it was read on. With as many positions as values, one d 32
sort model read as `(each i (count j (<= (count k (<= (x k) j)) i)))`, where positions j stand in for
values, which fails once there are more values than positions.

**What explains means here.** The bar in [shrdlu.md](shrdlu.md#two-golfers) is that the catalog's
patterns for the program could give the listing's units. The decompiler checks something weaker: how
much of each OV and MLP unit's variance goes away once the token, the position and the program's
reductions there are known. A unit counts as explained at 90%. Scoring a model with another task's
program shows what this can tell apart:

| units explained, of 48 | token and position only | its own program | another task's |
|---|---|---|---|
| hop2 | 4 | 45 | reverse 4 |
| reverse | 0 | 37 | hop2 0 |
| hist | 2 | 46 | mode 48, sort 48 |
| mode | 2 | 48 | hist 3, sort 48 |
| sort, 4 values | 0 | 48 | hist 0, mode 48 |
| count_prev | 3 | 47 | |

It tells pointers from fixed positions, and a count of one's own token from the full histogram. It
can't tell mode from sort, because both programs know the full histogram. So it says what the units
know, not which function of it they compute. Where an exact program leaves many units out
(prefix_parity's third model, 39 of 48), the units carry something the program doesn't mention.

**The swap test.** A stricter check, which the decompiler doesn't run yet: replace every head's
attention with the attention its program implies, all at once, and count the answers that stay
the same. It does tell mode from its neighbours. The listing compiled from `mode_by_token` keeps 29% of
its answers with the program for `mode`. Of the 47 d 8 models that read exactly, 21 keep at least 99%.
Most of the rest lean a little toward some tokens or places, which the programs don't mention.
prefix_parity is the clearest case, at 65 to 84%.

**Without the heads.** How much do the heads tell the search, and how much does it find by itself? We
gave it only a model's answers, on 1,600 inputs, and took the heads' evidence away. For one d 8 model
of each of 22 tasks:

| candidates ranked by | tasks read exactly |
|---|---|
| how much they say about the answers | 19 |
| their size alone | 15 |

Most are the short programs we know: `(each i (x (x (x (x i)))))` for hop4, `(% (sum j (x j)) 17)` for
modadd. Four of the 19 are tasks where the search with heads reads no model at all: modadd, position_of,
prev_same and sort on nine values. It misses dyck and induction, which the heads do lead it to, and
rotate, which neither reads.

So a short program that gives a model's answers is mostly a solution to the task, and says little about
the model. The swap test is what ties it to the heads. We ran it with these programs on the d 8
models the search with heads can't read, beside the same model with every head's attention made even:

| | the program's attention | even attention |
|---|---|---|
| hop4, three models | 1.00, 1.00, .99 | .35 to .37 |
| position_of, three | .95, .88, .97 | .33 to .35 |
| prev_same, three | .45, .45, .43 | .32 to .35 |
| sort on nine values, modadd, count_distinct, kth_one | no better than even | |

The three hop4 models were unread, and the plain program explains them. So searching from the answers
and letting the swap test decide looks like a better order than starting from the heads.

**prefix_parity has two methods.** We flipped one token and let layer 1 see the change through one
place at a time. In three of six models (one d 8, two d 32) the flip travels in the query's own
stream: layer 0 averages the whole prefix, and later units fold that count into a parity. In one of
the three, that alone flips only half the answers. Two more models split the prefix, and the
sixth does both, depending on the place. In the clearest split, at d 32, an early token
finishes the parity of tokens 0 and 1, layer 0 gives each later token the parity of tokens 2 to i, and
layer 1 fetches the first and combines them:

```
share of answers at token 6 that flip when token t is flipped, but only one place passes it on
t                0      1      2      3      4      5
through token 1  .91    .91
through token 6  .00    .00    .84    .84    .81    .81
```

Both are `(% (sum (j (<= j i)) (x j)) 2)`, so the program is right about what is computed and silent
about the split.

When no program gives every answer, or units are left over, `decompile` prints the closest program
with how often it agrees and which units it leaves out.

**What it can't read yet.** modadd's Fourier code isn't in its vocabulary. In prev_same, no head
puts more than 0.4 of its attention on the key the short program names, and in rotate the best head
puts 0.55 to 0.68 there, so both compute the answer at least partly some other way, which we haven't
read. Nor have we read position_of, though its best heads do look at matching keys (0.67 to 0.98).
sort on nine values, hop8 (which reaches only 0.92 accuracy) and some hop4, count_distinct,
induction and kth_one models are unread too. Of the compiled listings it misses dyck, though it reads
the grown ones, and window_argmax, whose condition is longer than it tries.

## Is the simplifier worth building?

Not now. The plan was for a simplifier to prune, round and merge a trained listing before the
decompiler read it. Three results count against it:

- **The decompiler reads most of these trained models without it**, as above.
- **Pruning rarely helps with the rest.** We took the 25 it didn't read, ablated every unit they could
  lose while keeping 99.9% of their answers, and decompiled what was left. One then read exactly, a
  kth_one model, as a program of size 56 where the other two read as 13. Of the 22 that finished both
  ways, 4 agreed better after pruning, 11 the same and 7 worse. What did recover models, at least
  four, was teaching the decompiler that heads can share work.
- **Refitting doesn't uncover anything.** Pruning a grown model and retraining what's left gets close
  to compiled sizes on the easier tasks: 1 unit for majority, 3 for mode, 3 for sort on four values, 4
  for reverse (but 9 to 15 for hop4, and 31 for modadd). The same few units trained from random starts
  do as well, reaching at least 99.9% on 13 of 14 tasks from all three starts. So a small refit is no
  evidence that the small program was in the grown model.

That last result suggests another route, growing models small to begin with. The next section tries
it.

What would change this: a grown model whose program the decompiler states correctly, but which
matches only after its soft heads are hardened. We haven't seen one, and haven't looked for one
directly.

## Models grown small

We trained 23 of the tasks from random starts in the compiler's own shape: the same layers, QK
channels, OV and MLP units, at d 16, three starts each. We also tried two and three times the units.

| units | tasks with a model right on every input | tasks reaching 99.9% |
|---|---|---|
| the compiler's | 11 of 23 | 15 |
| twice | 16 | 21 |
| three times | 17 | 21 |

At the compiler's size, count_prev, dyck, hist, hop2, kth_one, majority, mode, prefix_count and
sort on four values are right on every input from all three starts, reverse from two and prev_same
from one. rotate, hop4 and hop8 fail there, at 53 to 68%.

**They read more easily.** Of the 39 models at the compiler's size that reach 99.9%, 36 read as
programs that agree with them on at least 99.9% of inputs, 29 of those on every input we tried. 33 of
the 36 also keep at least 99% of their answers under the swap test, against 21 of 47 at d 8. The
exceptions are kth_one's three, at 52 to 74%.

One reading found a model's mistake. Both 11-unit count_distinct models read as

```scheme
(max 2 (count (v values) (< 0 (count j (= (x j) v)))))
```

and they are wrong on 6 of the 46,656 inputs: the six where every token is the same, which they call 2.

**Some use the compiler's pattern, and some don't.** hop2 has the compiler's 2 + 1 units in all three
models, but only one follows the pointer everywhere (0.95 of its attention on place x_i for every x_i).
Another puts about half there for four of the six values and is still right on every input. The
decompiler reads the first and misses the other two.

prev_same's one exact model has the compiler's 7 + 1 units and does something else with them. Its
head doesn't pick the latest match. It averages over the matches, leaning toward the later ones,
and its one OV unit lands in a separate range for each answer. For queries holding token 1:

```
latest match at    0           1            2            3          4         5            6         none
OV unit            2.53..2.71  -.59..-.41   -1.41..-1.00  .00..0.02  .38..0.50  -7.25..-2.97  .88..1.04  1.77..1.91
```

This is a soft `last`. By our own check over every set of matches, a tilt of 1 to 2 logits per step is
enough to tell all the latest matches apart by the average alone, for 7 to 14 logits in total at n = 8.
The hard version needs far more. The smallest gap between two answers shrinks with length, on a 0 to
1 scale from 0.063 at n = 8 to 0.030 at n = 12 with a tilt of 1.

### Training below the compiler's size

Can training find anything smaller? We took 18 tasks and trained shapes with fewer units than the
compiled listing, one head a layer at d 16, from 473 random starts of up to 40 seconds each. Right
means right on every input.

| | compiled units | smallest | |
|---|---|---|---|
| kth_one, 8 tokens | 20 | 6 | trained: 1 OV and 2 MLP, then 2 QK and 1 OV |
| dyck, 8 tokens | 3 | 2 | trained: 1 OV and 1 MLP, in one layer or two |
| prefix_parity, 8 tokens | 6 | 5 | trained: 2 OV and 3 MLP, in 1 of 11 starts at that shape |
| flip_flop, 8 tokens | 2 | 1 | built by hand from what training showed; trained ones reach .99998 |

The other 14 had no exact model below the compiler's size. count_distinct (.9999 with 10 units, .9998
with 9) and sort on nine values (.9998 with 7) come close. hop2, reverse and modadd don't: with one
unit fewer they stay under 50%. A run that fails shows only that training didn't find it.

**One unit for flip_flop.** Neither version needs a head that selects. An even average over the prefix is
enough if a bit's value about doubles from place to place, because the latest bit then outweighs all the
earlier ones together. The compiler spends an MLP unit on that growing value. The trained models get it
with no unit at all:

```
place                    0      1      2      3      4      5      6      7
size of token + place   13.8    7.9    4.1    2.1    1.1    .58    .31    3.8
value of a 0             .30    .53   1.07   2.10   3.92   7.62   14.1   1.14
value of a 1            -.32   -.57  -1.06  -2.09  -3.95  -7.71  -14.5  -1.12
value of anything else   .01    .03    .00    .01    .01    .02    .01    .01
```

RMSNorm does it. Each token is divided by its own size, and the sizes halve. All five trained models
that get past 99.9% do this. (The last place is only ever read by itself, so it needs no weight.) By
hand, with the sizes falling by 3, it is right on every input:
[catalog/flip_flop.etaoin](catalog/flip_flop.etaoin). The same trick gives since_zero in one unit too, but only
in float64.

**kth_one as an order statistic.** The compiler counts the ones up to each token and looks up the count
that matches. The 6-unit model we read never counts a prefix. Layer 0 averages the whole input, which
gives roughly the number of ones. Then each query leans toward the ones around where the one it wants
should be, given how many there are. For query 2, which wants the third one:

```
ones in the input                         3      4      5      6      7
where the third one is, on average       5.8    4.4    3.5    2.9    2.4
where the head looks, on average         5.0    4.3    3.7    3.3    2.8
```

The head is soft, under 3 logits, and its one OV unit puts the answers in order along a line:

```
answer        2            3            4            5             6              7             none
OV unit   1.72..2.97   .60..1.25   -.03..0.52   -.75..-.21   -1.79..-.83   -3.64..-2.00   -9.06..-4.96
```

That is the same idea as a [rank from averages](catalog.md), on discrete inputs.

**They fit the length they were trained on.** With 8 binary tokens there are only 256 inputs. We
trained on half of all inputs (at 16 tokens, of a sample of 60,000), 45 seconds a run, three starts
each, and tested on the other half:

| | units | 8 tokens | 12 tokens | 16 tokens |
|---|---|---|---|---|
| dyck, below the compiler | 2 | .983 to .995 | .985 to .988 | .976 to .980 |
| dyck, the compiler's 3 units | 3 | | .9996 to 1 | 1 |
| kth_one, below | 7 | .94 to .97 | .89 to .97 | |
| kth_one, below | 9 | .90 to .98 | .94 to .996 | |
| kth_one, the compiler's shape | 20, 28 | .98 to .99 | .9990 to .9997 | |

The compiler's dyck counts the depth, marks each token where it falls below zero, and averages the marks.
Nothing in that gets finer as the input grows. The 2-unit model has to fit the depth and any earlier
break into one number, and slips. So does kth_one with one soft head. In these two, training trades
units for precision, and the unit count alone doesn't show the price. The compiler makes the same trade
in flip_flop, where the growing value spans a factor of about 2ⁿ. At 16 tokens it switches to a head
that selects, with 3 units.

The compiler has its own trouble with length. It finds no listing for dyck past 10 tokens, though
training gets the same 3 units right at 16. Its prefix_parity grows from 5 MLP units at 8 tokens to 17
at 12, and kth_one at 12 stops with an error.

## Continuous inputs

The compiler takes discrete inputs only, and the decompiler hasn't been tried on others. The
[catalog](catalog.md) describes how the trained models compute a rank. When one is wrong it has almost
always picked the neighbouring rank, so a program can only be held to its answers up to near-ties.
Share of a model's mistakes where the two values are within a tolerance:

| models | right | 0.001 | 0.003 | 0.01 | 0.03 |
|---|---|---|---|---|---|
| argsort, argmedian, 2nd_argmax, d 32 | .9988 to .9995 | .63 to .82 | .74 to .89 | .84 to .94 | .90 to .97 |
| the same, d 8 | .9919 to .9973 | .20 to .41 | .33 to .55 | .49 to .72 | .67 to .87 |
| 2nd_argmax and argmedian twins | .9854 to .9913 | .30 to .44 | .39 to .55 | .49 to .66 | .66 to .79 |

A tolerance of 0.001 covers most of what the d 32 models get wrong. The smaller ones are blurrier.

## Open

What we've decided to build is in [to-do.md](to-do.md), and what we want to test first is in
[to-check.md](to-check.md).
