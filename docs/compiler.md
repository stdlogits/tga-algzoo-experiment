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
The largest gain in the census's d 32 models is 18. On the same 4 values and 8 positions, the
[catalog](catalog.md)'s hand-built prev_same keeps to that limit and takes 16 units, where the
compiled one takes 8. The listings are still exact as float32 models where we tested that
(12 of them), but a trained model couldn't be expected to look like them. A cap on the gain, or a
price for it, would give sizes that are fairer to compare.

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

It finds small listings, not provably the smallest: the patterns and the search order are ours.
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

That last result suggests another route. Models this small are easy to grow, and a model with three
units has less to explain than one with 64.

What would change this: a grown model whose program the decompiler states correctly, but which
matches only after its soft heads are hardened. We haven't seen one, and haven't looked for one
directly.

## Open

- Soft selections, spread over heads and layers, as in prev_same, position_of and rotate.
- Fourier codes, for modadd.
- A check of "explains" that compares units with the catalog's patterns, rather than with what the
  program's variables determine.
- Whether small grown models (a few units from a random start) read more easily.
- What a listing should pay for large gains.
- Orders between two positions on discrete values, where `rank` doesn't compile.
- Continuous inputs.
