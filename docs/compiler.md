# The compiler and the decompiler

The compiler (`tga_algzoo/compile.py`) turns a [shrdlu](shrdlu.md) program into the [etaoin](etaoin.md)
listing with the fewest units it can find. The decompiler turns a listing, compiled or trained, into a
short shrdlu program that explains it. It reads the program out of the weights, one layer at a time
(`tga_algzoo/reader.py`). Where that fails, it searches for a program that gives the listing's answers
(`tga_algzoo/decompile.py`). The patterns they work from are in the [catalog](catalog.md).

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

| task | n, values | compiled: units (QK + OV + MLP) | grown: units needed | grown models: right program, explained |
|---|---|---|---|---|
| sort | 6, 4 | 3 (0 + 3 + 0) | 15 to 17 | 3, 1 of 3 |
| sort | 6, 6 | 5 (0 + 5 + 0) | 24 to 35 | 3, 0 of 3 |
| sort | 6, 9 | 8 (0 + 8 + 0) | 34 to 44 | 3, 0 of 3 |
| reverse | 6, 6 | 3 (2 + 1 + 0) | 13 to 20 | 3, 3 of 3 |
| mode | 6, 4 | 3 (0 + 3 + 0) | 16 to 26 | 3, 2 of 3 |
| hist | 6, 4 | 4 (0 + 4 + 0) | 17 to 22 | 3, 1 of 3 |
| count_prev, causal | 6, 4 | 4 (0 + 4 + 0) | 22 to 23 | 3, 3 of 3 |
| dyck, causal | 8, 2 | 3 (0 + 2 + 1) | 9 to 20 | 3, 3 of 3 |
| induction, causal | 6, 4 | 10 (5 + 4 + 1) | 29 to 34 | 2, 2 of 3 |
| position_of | 6, 6 | 6 (3 + 2 + 1) | 28 to 43 | 3, 1 of 3 |
| hop2 | 6, 6 | 3 (2 + 1 + 0) | 15 to 23 | 3, 3 of 3 |
| hop4 | 6, 6 | 6 (4 + 2 + 0) | 24 to 44 | 6, 5 of 6 |
| hop8 | 8, 8 | 9 (6 + 3 + 0) | 95 to 96 | 0, 0 of 3 |
| modadd | 2, 17 | 3 (0 + 1 + 2) | 62 to 64 | 3, 0 of 3 |
| prefix_count, causal | 8, 2 | 1 (0 + 1 + 0) | 25 to 31 | 3, 2 of 3 |
| prefix_parity, causal | 8, 2 | 6 (0 + 1 + 5) | 38 to 44 | 3, 0 of 3 |
| majority | 7, 2 | 1 (0 + 1 + 0) | 8 to 17 | 3, 2 of 3 |
| count_distinct | 6, 6 | 11 (0 + 5 + 6) | 24 to 34 | 3, 0 of 3 |
| flip_flop, causal | 8, 8 | 2 (0 + 1 + 1) | 5 to 10 | 3, 3 of 3 |
| since_zero, causal | 8, 4 | 2 (0 + 1 + 1) | 28 to 38 | 3, 0 of 3 |
| rotate | 6, 6 | 7 (3 + 2 + 2) | 49 to 52 | 3, 0 of 3 |
| prev_same, causal | 8, 4 | 8 (7 + 1 + 0) | 30 to 42 | 3, 0 of 3 |
| kth_one | 8, 2 | 20 (3 + 10 + 7) | 43 to 52 | 3, 0 of 3 |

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

## The reader

This is the first half of the decompiler. A model trained on hop8 with three layers and d 32, read from
its weights (less the heads that look evenly):

```
$ tga-algzoo decompile runs/census_hop8_n8_L3_l_s0/checkpoint.pt --name hop8
; after layer 0 a token holds i, (x i), (x (x i))
;   100.0% of the answers stay (31.5% with them dealt to other inputs), 456 states
;   L0 H0 looks where (= j (x i)) (1.00)
; after layer 1 a token holds i, (x i), (x (x (x (x i))))
;   100.0% of the answers stay (32.7% with them dealt to other inputs), 456 states
;   L1 H0 looks where (= j (x (x i))) (1.00)
; after layer 2 a token holds (x (x (x (x (x (x (x (x i))))))))
;   100.0% of the answers stay (12.6% with them dealt to other inputs), 8 states
;   L2 H1 looks where (= j (x (x (x (x i))))) (1.00)
; with each head looking where the program does, 100.0% of the answers stay (26.2% with even looks alone)
(define (hop8 x) (each i (x (x (x (x (x (x (x (x i))))))))))
```

Each layer doubles the pointer, so three layers follow it eight times. Nothing here was guessed from the
answers.

**How it goes.** Before layer 0 a token holds its place and its value. Then, for each layer:

1. **What each side reads.** One side of a head's QK channels depends only on what one token holds. The
   reader finds the fewest held variables that settle it, up to three together.
2. **Where the head looks.** It compares something about the key with something about the query, a little
   arithmetic on it, or a number: `(= j (% (+ i (x 0)) n))`. It keeps the comparisons, alone or in pairs,
   that best give the way the attention departs from an even look, along with `first` and `last` over
   them. The number in brackets above is the share of that departure they give. So a head that looks
   somewhere only half the time, or only for some tokens, still shows where. A head that adds up says its
   condition in its gates and values, and is read from those.
3. **What it brings.** Each look, with each thing the value units read at the keys, makes candidate
   variables: a fetched value, a sum, a count, or a list of counts by value.
4. **What a token holds next.** The reader picks the fewest and simplest variables, old and new, that settle
   what the later units read. It is scored on inputs that weren't used for the averages.
5. **The state test.** The residual after the layer is replaced by its average over all the tokens that hold
   the same. The answers have to stay. The control deals the variables to other inputs.

At the end it looks for a short expression over what the token holds, and checks it on inputs it
hasn't seen. Then the program has to pass the [swap test](#the-swap-test), or its heads have to weigh
their keys by [short weights](#short-weights).

**What keeps tables out.** A look may have one number picked to fit. The last expression may cost at most
half of the `cond` that would list its value for every state, and has to give at least 99.8% of the
answers, new inputs included. What fails is a hole:

```
$ tga-algzoo decompile runs/census_hop5_n8_L3_s_s0/checkpoint.pt --name hop5
; after layer 0 a token holds at best i, (x i), (the (j (& (= j (x i)) (<= (x j) j))) (x j)), (x (x i))
;   98.9% of the answers stay (55.3% with them dealt to other inputs), 4412 states
;   L0 H0 looks where (= j (x i)) (0.98)
;   L0 H1 looks where (= j (x i)) (0.90)
; not read: (? L0 H0 H1). What is named gives 50.1% of the answers by itself
(define (hop5 x) (each i (? L0 H0 H1)))
```

This model gets 16% of its own task wrong, so there is no short program to find. Below a hole, the
command also prints what the search finds.

**What it reads.** "Right" is a program with no holes, and "explained" one that also passes the state test
at every layer, and the swap test or its version with short weights.

| | models | right | explained | on the models the search also read | the search there |
|---|---|---|---|---|---|
| d 8 | 102 | 77 | 39 (5 by short weights) | 61 right, 35 explained of 69 | 65, 32 |
| d 32 | 102 | 93 | 69 (12) | 21, 15 of 23 | 23, 13 |
| compiled listings | 34 | 32 | 31 | 32, 31 of 34 | 32, 31 |
| trained at the compiler's size | 39 | 33 | 31 | 33, 31 of 39 | 39, 34 |

These are three seeds of 34 tasks at each width. We built the reader on seed 0, and the other two seeds
only turned up a crash to fix. It reads 26, 27 and 24 of the 34 in seeds 0, 1 and 2 at d 8, and 30, 32 and
31 at d 32. Every reading is in [data/summary/readings.json](../data/summary/readings.json).

**Where it stops.** Of the 25 holes at d 8, 11 are hop5 to hop8 models that get 8 to 16% of their own task
wrong. The rest, and all 9 at d 32, are mostly kth_one, dyck without a causal mask, prefix_parity and
induction without one. kth_one shows the difference from the search. The search finds the task's program
for all seven trained models it tried, because it gives every answer, and the swap test then rejects all
seven. The reader doesn't find that program in the weights and prints a hole, and the small kth_one models
really do [something else](how-models-work.md#small-kth_one-leans-and-never-picks).

**Right but not explained.** That is 38 models at d 8 and 24 at d 32. In 36 of those 62 the program's looks
do no better than even ones, so their heads add up, with weights we can't name yet
([what the weights look like](#short-weights)).

**How long it takes** grows with the number of heads and not with the length of the program. At d 32, hop2
and hop4 take 4 to 11 seconds with two layers, and hop5 to hop8 all take 19 to 30 with three.

**What the state test can't say.** A variable can give the answer away. After the last layer it usually is
the answer, and then any right program passes. So the last layer rests on where its heads look, which is
what the swap test asks. For heads that add up, neither says much: sort's layer 0 is shown to hold the
[histogram](how-models-work.md#what-a-token-holds-between-layers) and nothing else that matters, but not
how layer 1 gets the answer from it.

## The search

This is the other half, a second opinion. It runs when the reading has a hole, or with `--search`. It
searches twice, and a test decides.

1. **From the answers alone.** It lists short reductions over positions and keeps the ones that say the
   most about the listing's answers. There is one round per layer, and each round can build on the ones
   before. Then it looks for the shortest expressions over what it kept that give every answer.
2. **The swap test.** That says little about the listing, so each program it finds has to pass: with the
   attention the program implies in every head, 99% of the answers stay the same.
3. **From the heads.** If none passes, it searches again. This time a reduction has to match a head: the
   keys it picks hold the head's attention (or the head attends evenly, for one that adds up), and its
   value can be read off the OV units.

If nothing passes after that, it prints the shortest program that gives the answers and says how many
survive the swap.

**What it reads.** "Right" is a program that gives every answer on up to 8,000 inputs, and "explained"
is one that also passes the swap test. v0.1, which searched from the heads only, had no such test, so
its column counts the right ones.

| | models | v0.1 right | right | explained |
|---|---|---|---|---|
| the d 8 models we tuned on | 72 | 47 | 68 | 32 |
| the same tasks at d 32, held out | 24 | 15 | 24 | 13 |
| compiled listings | 35 | 33 | 33 | 32 |
| models trained at the compiler's size | 39 | 29 | 39 | 34 |

Of v0.1's 47 right programs at d 8, 28 pass. Everything it found is in
[data/summary/decompiled.json](../data/summary/decompiled.json).

The search reads modadd, position_of, prev_same, rotate and sort on nine values, which v0.1 never did.
The search from the heads still finds dyck, induction and hop8, which the first one misses. At d 8 four
models are left without a right program. One is an induction model. Three are hop8, which get 8% of
their own task wrong, so no short program gives their answers. The d 32 hop8 model makes no such
mistakes. It reads as `x` applied eight times, and keeps every answer.

A program is only as general as the inputs it was read on. With as many positions as values, one d 32
sort model reads as `(each i (count j (<= (count k (<= (x k) j)) i)))`, where positions j stand in for
values, which fails once there are more values than positions.

### The swap test

It is in `tga_algzoo/swap.py`. Every head gets the read of the program its own attention is closest to,
or one of two looks that every program has: evenly at every key, or at its own token. Then all heads are
swapped at once. If that fails, each read may also lean, by one fixed weight per key token and one per
key place, because a trained head that counts often favours some of them. The weights are printed.

**A head only gets a look its layer could know.** `(x (x (x i)))` looks at `(x (x i))`, which has to be fetched
first, so no head of layer 0 can have it. Each layer can double how deep the reads go, as hop8 does.

**On duty or silent.** Heads also share a look: for some places and tokens one of them looks where the
program does, and for the rest another. So if leaning fails too, each head is either on duty or silent. A
case is a place and where the program looks from it. In each case a head has to look exactly where the
program does, or give one constant. The control has every head silent in every case. When that keeps as
many answers, the cases give the answers away, as in position_of, and the test doesn't count. With this
rotate at d 32 keeps at least 99.9% of the answers in all three models, where one kept 98.1% before.

**What it can tell apart.** We gave the 30 d 8 models whose own program passes the reads of 27 other
tasks' programs. In 19 of them the heads select something, and there the wrong programs fail, except
where one contains the right reads: hop4's program looks everywhere hop2's does. In the other 11 the
heads only add evenly (count_prev, majority, mode, prefix_count, one dyck and one sort), and all 27
wrong programs pass as well.

So the test is about where heads look, not what they do with it. We print a second number beside it
to show which case we're in: the answers kept with only the two looks every program has. When that
is 99% too, the report says that any program giving the answers would do as well. For those models
"explained" means only that the heads add evenly and the program gives the answers.

It does tell apart two programs with the same answers when one of them selects. The listing compiled
from `mode_by_token` looks for a token that holds the mode. The program for `mode` gives all its
answers, and 36% of them survive the swap.

### Short weights

This is in `tga_algzoo/weights.py`. A head that adds up rarely weighs its keys evenly, and the swap test
then fails for a right program. A head's attention is a softmax of a score, so the reader looks for a
short score. For sort on four values at d 32 it finds one term for each head:

```
; with each head weighing its keys as below, 99.2% stay (96.4% with wrong names, 90.2% with a fixed weight per value and place)
;   L0 H0 weighs by (* -1.8 (* (= i 0) (x j)))
;   L0 H1 weighs by (* 1.4 (* (= i 5) (x j)))
;   L1 H0 weighs by (* -0.31 (abs (- i j)))
;   L1 H1 weighs by (* -0.13 (abs (- i j)))
(define (sort x) (each i (count (v values) (<= (count j (<= (x j) v)) i))))
```

The first token of the answer is the smallest value, and in H0 it leans to small values. The last is the
largest, and in H1 it leans to large ones. On six values, layer 0 weighs by `(- (abs (- i (x j))))` as well: the
token at place i leans to values near i, which is about where the i-th smallest one is.

**What a term can be.** One number times a product of something the query holds and something the key
holds, a comparison between the two, or one of the program's own looks. A QK channel multiplies two ramps,
so ramps like `(max 0 (- j 3))` count as short. A head has at most three terms, on top of the fixed weight
per value and place that the swap test allows. They are fitted on 300 inputs and checked on 4,000.

**Wrong names.** With enough numbers any weights can be fitted. So we fit six more sets of terms with wrong
names: each variable's values are shuffled among themselves, so that 3 may stand for 0. A table fits as
well as before, and "less than" and "near" mean nothing. The names count if they keep 99% of the answers,
no wrong set does, and the best wrong set loses at least twice as many answers. When we put wrong names in the
place of the right ones, they passed once in 432 tries.

**What it explains.** 17 models that failed the swap test: five of the 12 prev_same, whose heads
look softly at every match (`(* 2.9 (= (x j) (x i)))`), seven sort, three prefix_count, a hist and a count_prev.
Not all of them read easily. One prefix_count needs all three terms in each head.

**What is left.** 62 models are right and still not explained:

- *In 32 the names help and aren't enough*, as in sort on nine values. In rotate and the d 8 hop3, heads
  take turns at a look, and one score for all queries can't say that.
- *In 17 wrong names do as well.* In the two count_distinct models we drew, a layer 0 head puts 5 to 7
  logits on one value, so it says whether that value is there at all. Which value a head has is arbitrary,
  and there is no short name for the choice.
- *In 13 they pass and wrong names pass too.* Most of these tasks have two to four values or two places, where
  a name says little more than a table.

**Do the weights matter, or are they only a code?** If a head only has to add up, any weights might do
that the later units can read. We gave layer 0 random weights per value, and let one linear map, fitted on
half the inputs, translate the new sums into the old ones. sort then keeps 78 to 100% of its answers on
the other half, hist 83 to 99% and majority 97 to 100%. With another input's sums, which leave the map
nothing to translate, these three keep 36 to 71%. So much of their weighting is a code. count_distinct
keeps 50 to 70%, against 42 to 49% with nothing to translate, so there the weights do the work. This is
why heads that add up still have to pass the test.

### What isn't explained

Of the search's programs, 36 are right for a d 8 model and fail the test. These numbers were taken
before heads could share a look, which has passed one more since. In 26 of them the program's own reads
hardly help: the same share is kept without them, so the heads lean in a way the program doesn't
mention. We asked what the lean depends on, by letting each weight also depend on the query's place, its
token, or both:

| passes when the weights also depend on the query's | |
|---|---|
| place | position_of (2 of 2), sort (3 of 8) |
| token | prev_same (2 of 3), majority, mode, one hist |
| place and token | since_zero (3 of 3), count_distinct (2 of 3) |
| nothing here | kth_one, prefix_parity, rotate, sort on nine values, and six others |

(modadd passes too, but with two tokens such weights can depend on the whole input, so that says
nothing.) One prefix_count passes with a weight for each pair of key token and
place. So about half of them attend by something fixed about the query and the key, and nothing worked
out from the other tokens. That is a selection, such as "smaller values, for earlier places", and
the program should say it. We don't let the test fit those weights, because a table over pairs of
tokens and places could hide any selection at all.

**rotate, kth_one, argoutlier and inversions** are read one by one in
[how-models-work.md](how-models-work.md). rotate follows its program, but its heads share the cases between
them. The small kth_one models really do something else.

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
about the split, and the swap test shows it: 61 to 84% of the answers survive.

**modadd** adds two numbers by a Fourier code, which the program `(% (sum j (x j)) 17)` doesn't mention.

**Compiled listings.** It misses dyck, though it reads the grown ones, and window_argmax, whose
condition is longer than it tries.

### How far the answers go

How much does the search find by itself? We gave it only a model's answers, on 1,600 inputs, for one d 8
model of each of 22 tasks. It read 19 exactly, and 15 when the candidates were ranked by their size
alone. Most are the short programs we know, such as `(% (sum j (x j)) 17)` for modadd. It read rotate too,
once we ranked a condition that picks one place by what it costs in the program, `(x e)`, and not by the
longer comparison it stands for.

So a short program that gives a model's answers is mostly a solution to the task, and says little about
the model. The swap test is what ties it to the heads.

## Is the simplifier worth building?

Not now. The plan was for a simplifier to prune, round and merge a trained listing before the
decompiler read it. Three results count against it:

- **The decompiler reads most of these trained models without it**, as above.
- **Pruning rarely helps with the rest.** We took the 25 v0.1 didn't read, ablated every unit they could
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

**They read more easily.** Of the 39 models at the compiler's size that reach 99.9%, 34 are explained,
against 32 of 72 at d 8. The exceptions are kth_one's three, at 60 to 76% under the swap, the
prev_same below at 62%, and one hop2 model at 46%.

One reading found a model's mistake. Both 11-unit count_distinct models read as

```scheme
(max 2 (count (v values) (any j (= (x j) v))))
```

and they are wrong on 6 of the 46,656 inputs: the six where every token is the same, which they call 2.

**Some use the compiler's pattern, and some don't.** hop2 has the compiler's 2 + 1 units in all three
models, but only one follows the pointer everywhere (0.95 of its attention on place x_i for every x_i).
Another puts about half there for four of the six values and is still right on every input. With the
program's attention swapped in, two of the three keep every answer and one keeps 46%.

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

The compiler and the decompiler take discrete inputs only. The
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
