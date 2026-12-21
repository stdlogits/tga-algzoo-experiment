# The census: what trained TGA models compute

By a9lim and Claude. A field guide to the computations small TGA models learn, gathered to
design shrdlu ([shrdlu.md](shrdlu.md)) and the catalog that pairs each shrdlu form with the etaoin
patterns ([etaoin.md](etaoin.md)) that implement it.

## Why

The decompiler will look for the shortest shrdlu program that explains a listing. That finds
what a network does only if shrdlu's sizes match what TGA finds cheap: a natural computation
should be short, and an unnatural one long. The census measures what is natural by training
small models on many tasks and reading how each one computes. A pattern that recurs across tasks
and seeds is a catalog entry, and a recurring pattern that shrdlu can't say briefly asks for a
new form.

The census is also where the catalog's patterns come from. The compiler will emit them, the
simplifier will snap units to them, and the decompiler will read them back, so their shapes are
taken from trained models rather than invented.

## How

`tga_algzoo/census.py` defines the batches. Each entry is a task at one length and vocabulary,
with the shrdlu question it bears on. Each entry is trained at two widths, `s` (d 8) and `l`
(d 32), both with 2 heads and an MLP twice the width, from 3 seeds, for 10,000 steps. Batch 1 has
31 entries and 186 models. Most entries have 2 layers; the pointer-chasing ones also have 3.

```bash
tga-algzoo census train --batches 1      # MPS and CPU workers
tga-algzoo census read --batches 1       # data/summary/census/<run>.json
tga-algzoo census page --batches 1       # every read as markdown
tga-algzoo census table --batches 1      # one row per entry, and a tally of head kinds
```

A read has three parts.

- **The circuit**: `unit_graph`'s greedy mean ablation, keeping 0.97 agreement.
- **Each head**, read three ways:
  - *Relations*: which named relations between the query i and key j catch its attention
    beyond what uniform attention would. These are the conditions a shrdlu binder states:
    `j < i`, `x_j = x_i`, `j = x^2(i)`, `j = last (j <= i & x_j = 0)`, `j = answer`, and so on.
    Each comes with the mass it catches, the mean number of keys it picks out, and how evenly
    the head spreads over those keys (1 is an average, near 0 is a pick).
  - *Off itself*: for a head that puts much of its attention on its own token, where the rest
    goes.
  - *Score anatomy*: how much of the head's logits each group of pair features explains by least
    squares, alone and in the best pair. Examples are `x_j` (the key's value alone),
    `|x_j - x_i|`, `x_i*x_j`, `j-i`, `pos_j`, `(x_i, x_j)` and `x^2(i)_j=x^2(i)_i`, and each
    relation as one indicator, written in brackets. The logits are the log attention, centered
    per query, with keys more than 6 below the query's best clipped there, since softmax gives
    them nothing however far below they sit. *Salience* is the share that depends on the key
    alone.
- **Each circuit unit** (OV and MLP): how often its gate is fully open or shut, and which
  per-position variables explain its activation (leave-one-out correlation ratio, alone and in
  pairs). The variables are the token, its position, its rank or count, the running count of
  ones, the answer, and for graph tasks x(i), x²(i) and x⁴(i).

From the anatomy each head gets a kind: *hard* if its median query puts over 0.9 on one key,
*uniform* if its entropy is at least 0.93 of the most, otherwise *soft*. Then comes the kind of
the simplest group that explains at least 0.8 of what the best one does: *positional*,
*address* (`j = x_i`, `x_j = i`, `j = answer`), *salience* (the key alone), *similarity*
(`|x_j - x_i|`), *comparison*, *match* (`x_j = x_i` or a derived variable equal at both ends),
*value table* (`(x_i, x_j)`), or *last/first*. A head that nothing explains to 0.3 is *mixed*.

These are tools for looking. The relation names and variables are a fixed vocabulary, so a head
that computes something outside it reads as mixed. The readings below come from looking at the
pages, listings and logits, with the numbers as backing.

## Batch 1

Every entry trained. At d 32 every accuracy is 0.996 or better. At d 8 most are 0.99 or better.
The exceptions are one argsort seed (0.983), one prefix_parity seed (0.967), and hop8, whose
three seeds all stop at 0.92. The table at the end has every entry's score, circuit sizes and
head kinds.

### Six readings to start with

Pointer doubling, hop8 at d 32, seed 0. One head per layer gathers at x(i), then x²(i), then
x⁴(i), each with all its attention on one key; the layer's other head is idle. All three d 32
seeds do the same.

```
L0.0 hard (max 1.00, entropy 0.01): `j = x^1(i)` 1.00 on 1.0
L1.0 hard (max 1.00, entropy 0.01): `j = x^2(i)` 1.00 on 1.0
L2.1 hard (max 1.00, entropy 0.01): `j = x^4(i)` 1.00 on 1.0
```

A gather at a computed index, rotate at d 32, seed 0. Layer 0 fetches the shift amount from
token 0, and layer 1 gathers at (i + x_0) mod n.

```
L0.1 hard (max 0.99): `j = 0` 0.93 on 1.0
L1.0 hard (max 1.00): `j = (i + x_0) mod n` 0.84 on 1.0
```

One head per value, count_distinct at d 32, seed 0. Each head looks for one value; the four
look for 0, 3, 4 and 5. Seed 1's look for 3, 0, 5 and 4, and seed 2's for 4, 0, 5 and 2.

```
L0.0 soft (entropy 0.39): `x_j = 0` 0.55 on 1.0
L0.1 soft (entropy 0.35): `x_j = 3` 0.50 on 1.0
L1.0 soft (entropy 0.52): `x_j = 4` 0.52 on 1.0
L1.1 soft (entropy 0.37): `x_j = 5` 0.50 on 1.0
```

Rank, then pick by rank, median at d 32, seed 0. A layer 0 head attends mostly to itself and
to keys of nearby value, its score a kernel in |x_j - x_i|. The last token's layer 1 head then
picks the key whose rank is the middle one: its score is a function of the key's rank alone
(R² 0.96).

```
L0.0 soft (max 0.67): 0.69 on itself; score: |x_j-x_i| 0.71
L1.1 hard (max 1.00): score: rank_j 0.96; hard salience
```

`last` as soft recency, flip_flop at d 32, seed 0. The answer at token i is the bit last
written at or before i (tokens 0 and 1 write, the rest are ignored). This is layer 1's head 0
at the last token: its mean logit for each key, relative to the best key, split by whether
the key writes. Logits climb toward the query, and a write key sits one to five logits above
an ignored one at the same place. About half the attention lands on the latest write. Both
layers do this, and the answer is right on every input, though no head is a hard `last`.

| key position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| a write | −5.8 | −5.5 | −4.8 | −4.2 | −2.3 | −1.2 | −0.7 | 0.0 |
| ignored | −7.3 | −6.8 | −6.1 | −4.5 | −6.9 | −4.9 | −4.1 | −3.1 |

The histogram, sort with nine values at d 32, seed 0. Layer 0 attends evenly to every token
(entropy 0.85 and 0.98), so its value-indexed OV writes the histogram at every token. Layer 1
then looks for where the answer's value sits.

```
L0.0 soft (max 0.20, entropy 0.85)
L0.1 uniform (max 0.20, entropy 0.98)
L1.1 soft (max 0.59): `x_j = answer` 0.66 on 1.6
```

### What each kind of question looks like

**Selection by a score of the key alone** (argmax). One hard head whose score is the key's value
(salience 0.97) picks the argmax and broadcasts it to every token. Two of the three d 32
seeds do this in layer 0, the third in layer 1. Its circuit is 6 to 23 units of 256.

**Selection by rank** (2nd_argmax, argmedian, argsort, median). Layer 0's heads are similarity
kernels: most of their attention is on the token itself and on keys of nearby value, their
scores explained by |x_j - x_i| (R² 0.3 to 0.85). Some lean toward larger keys
(2nd_argmax's off-self attention goes 0.63 to 0.66 to `x_j > x_i`). Layer 0's MLP units then
carry each token's rank (correlation ratio 0.6 to 0.92). Layer 1 picks by it: for the position
answers a hard head at `j = answer` (0.8 to 0.99 of its attention), whose score is the key's
rank; for median, a
hard head with a rank score as above. How the kernel averages become a rank is not read yet: no
head counts `x_j < x_i` directly. Only two heads in the whole batch read as comparisons.

**Aggregation** (hist, mode, majority, sort). Every layer 0 head in these tasks attends nearly
evenly, in every model at both widths (entropy 0.84 to 1.00 of the most), so the OV writes the
histogram, or for majority the mean bit, at every token. The answer is then a per-position
function of the histogram, the token and its position. Layer 1's attention matters less: in
mode it looks for where the most common value sits (`x_j = answer`, 0.64 to 0.86), and in sort with
nine values for where the answer's value sits. With four or six values, sort's answer comes from
the histogram and the position, and layer 1's heads are mostly uniform or mixed. Majority's
circuits are the smallest in the batch, 4 to 9 units in five of its six models.

**Existence by value** (count_distinct). One soft head per value, as above, each putting half
or more of its attention on its value. Four heads look for four of the six values; how the other
two are counted is not read.

**Aggregation under `j <= i`** (count_prev, prefix_count, prefix_parity). These models are
non-causal, so `j <= i` is learned: layer 0's heads have positional scores (`j-i` R² up to
0.95) that put 0.8 to 0.9 of their attention on `j <= i`. The count is then recovered from the
prefix mean and the position: count_prev's leading units are explained by (position, count) at
0.8 to 1.00, most above 0.95. count_prev also has heads matching `x_j = x_i` (up to 0.93 of the attention). Parity of the
prefix count needs much more (circuits of 27 to 75 units), and one narrow seed stops at 0.967.

**Gather by position** (reverse). One hard positional head at `j = n-1-i` (0.97 to 1.00) in
every model at both widths, with circuits of 7 to 49 units. With learned positions, any fixed
permutation is one head.

**Gather by a computed index** (rotate). Two hard heads, as above: fetch x_0, then gather at
(i + x_0) mod n (0.84 to 0.86 at d 32, 0.56 to 0.69 at d 8).

**Gather after a match** (induction). In every d 32 seed a layer 0 head attends to the
previous token (`j = i-1`, 0.68 to 0.78), and in two of them a layer 1 head catches
`x_(j-1) = x_i` (0.57 to 0.59): the previous-token and induction heads. The third seed puts
layer 1's attention on token 0 instead, and its route is not read.

**Pointer chasing** (hop2, hop4, hop8, longest_cycle). Every gather by pointer is one hard address
head, and iterating it doubles: hop4 in two layers is `j = x(i)` then `j = x²(i)`, and hop8 in
three layers adds `j = x⁴(i)`. Given three layers for hop4, the d 32 models still double: the last
layer gathers at x²(i) with both heads, one earlier layer gathers at x(i), and the remaining layer
idles. None takes one step per layer. The d 8 models for hop8 do not double: their layer 1 gathers
at x(i) again, their layer 2 at x²(i), and they stop at 0.92. hop2 needs one address head; layer 1's heads
then attend to tokens with the same answer. longest_cycle's layer 0 gathers at x(i) in every seed; its layer 1 is
not named.

**`last` under a condition** (flip_flop, since_zero, nearest_smaller). When the condition is on
the key alone (a write token, a 0), the models build `last` from a recency score plus a bonus for
keys that meet it, as in the flip_flop table: soft, about half the attention on the latest one,
repeated in both layers. When the condition compares the key with the query (nearest_smaller,
the nearest smaller value to the left), there is no single `last` head. At d 32, layer 1's heads
keep 0.99 of their attention on `j <= i` and put 0.4 to 0.5 on the answer, much of it shared
with `j = i-1`, and the circuits are among the largest (76 to 108 units of 256). The nearest
to a `last` head is one whose simplest score is `[j = last (j <= i & x_j < x_i)]`, at R² 0.41.

**Per-position functions of values** (modadd, argoutlier). modadd's layer 1 heads split the
last token's attention between a and b by a table of both values (R² 0.95 to 0.99). Nearly
every unit is in the circuit (59 to 61 of 64 at d 8), and the d 32 token embeddings put about
70% of their power on three Fourier frequencies. That is the familiar Fourier route to modular
addition, though not traced here. argoutlier averages uniformly in layer 0 (the mean), then
layer 1 at the last token attends with fixed positional weights (`pos_j`, R² mostly 0.83 to
0.99). Its
OV units there carry the answer (correlation ratio 0.55 to 0.70). Our reading, not checked: the
fixed weights carry each token's outlier score to the readout as a bus, and the argmax happens
in the last MLP.

**Causal state** (dyck, dyck2, since_zero). Mostly soft positional heads on `j <= i` and
`j = i-1`, and many mixed ones: the running depth and the distance to the latest reset are not
in the reader's vocabulary as derived variables. dyck2 with brackets drawn uniformly breaks
within a few tokens, so its batch 1 entry is not a stack test.

**Width.** The d 8 models mostly use the same idioms, less cleanly: more uniform and mixed
heads (79 and 94 of 384, against 55 and 76 at d 32). hop8 is the one place where the narrow model falls back to a different
algorithm.

### For shrdlu and the catalog

These are our synthesis from the readings above, for discussion.

- **Value-indexed vectors are basic.** The histogram, a uniform head over a one-hot value
  embedding, is the first step of every aggregation task, and the answer is a per-position
  function of it. shrdlu needs a histogram, or counts by value, as something it can name and
  pass to a function, and the catalog's cheapest pattern for `avg` over everything is one
  uniform head.
- **A key-only score makes a selection one head.** `(argmax j (x j))` is one hard salience head.
  Selection by anything that depends on the pair, such as rank, takes a per-position variable
  first (an MLP's rank), then a key-only or address head. shrdlu's sizes should reflect that:
  argmax short, argsort longer.
- **Gathers are one hard head each,** by position arithmetic (`n-1-i`), by pointer (`x_i`), or by
  an index computed earlier ((i + x_0) mod n). `iterate` of a gather compiles to doubling,
  ⌈log₂ k⌉ layers for k steps, given enough width.
- **`j <= i` costs something.** In non-causal TGA it is a learned positional score, and a
  prefix count is the prefix mean times (i + 1). The catalog needs that pattern and its cost.
- **`last` over a key-only condition is soft recency plus a bonus**, and over a pair condition it
  is not one head. shrdlu's `last` can stay; its cost depends on what the condition reads.
- **Equality matches are one head** (`x_j = x_i`, `x_(j-1) = x_i` after a previous-token head).
  Comparisons almost never are.
- **Existence by value is a head per value** (count_distinct), a pattern for
  `(count-distinct)` or `(any j (= (x j) v))`.
- **A function of two values is an MLP over Fourier features** (modadd), with nearly every unit
  in use. shrdlu says `(mod (+ a b) 17)`, and the catalog's pattern is the Fourier one.

### What the reader misses

About a fifth of the heads that circuits use read as mixed. They gather in sort, the causal
state tasks, prefix_parity, nearest_smaller and the layers after a pointer gather. Clipping the
logits and pairing groups with relations helped little. What is missing is derived variables
(the running depth, the latest write's position) and conditions that read them. The flip_flop
table shows the cost: its recency-plus-bonus structure is plain in the logits and weak in a
linear fit over every key, since the many keys after the query, which this non-causal model
also sees, have logits of their own.

### Next

Batch 2, each entry for a question batch 1 left open:

- hop3, hop5 and hop6: does `iterate k` follow k's binary expansion?
- nearest_smaller and other pair-conditioned `last`s with three layers: does depth make it one
  head?
- dyck2 drawn from balanced-ish sequences: a real stack test.
- A causal arm (TGA's `causal` flag) for the prefix tasks: which idioms are the learned mask's?
- Counting inversions, `(count (i j) (and (< i j) (> (x i) (x j))))`: do comparisons ever
  become a head when the task is nothing but comparisons?
- The k-th occurrence, and the max over a sliding window: `first`, `last` and `argmax` over a
  bounded range.

The reader should learn derived variables for the causal tasks, and fit attention, not just
logits, so that the score of a key that gets nothing stops counting.

## The batch 1 table

From `tga-algzoo census table --batches 1`. The score is accuracy, or RMSE for median, from the
worst seed to the best. Circuit units are per seed, of the model's total. The head columns tally
each layer's head kinds over the three seeds.

| entry | score s / l | circuit units s / l | heads, d 32 | heads, d 8 |
|---|---|---|---|---|
| argmax_n8_L2 | 0.999 / 0.999 | 20/11/10 of 64 / 13/6/23 of 256 | L0: soft salience 2, hard address 1, soft positional 1, hard salience 1, soft similarity 1<br>L1: uniform 3, soft positional 2, hard address 1 | L0: soft salience 2, hard address 1, hard salience 1, soft similarity 1, hard mixed 1<br>L1: soft positional 4, hard salience 2 |
| 2nd_argmax_n8_L2 | 0.996–0.998 / 0.999 | 23/22/28 of 64 / 32/33/36 of 256 | L0: soft salience 4, soft similarity 2<br>L1: hard address 4, soft mixed 1, soft salience 1 | L0: soft similarity 3, soft salience 2, soft comparison 1<br>L1: hard address 5, soft positional 1 |
| argmedian_n7_L2 | 0.995 / 0.998 | 26/28/24 of 64 / 55/49/39 of 256 | L0: soft match 3, uniform 2, soft similarity 1<br>L1: hard address 4, hard salience 1, uniform 1 | L0: soft similarity 4, uniform 2<br>L1: hard address 6 |
| argsort_n6_L2 | 0.983–0.997 / 1.000 | 25/24/55 of 64 / 62/53/50 of 256 | L0: soft match 3, soft similarity 3<br>L1: hard address 3, hard mixed 2, soft address 1 | L0: uniform 3, soft match 2, soft similarity 1<br>L1: hard address 3, soft address 2, soft mixed 1 |
| sort_n6_L2 | 1.000 / 1.000 | 20/24/30 of 64 / 61/75/45 of 256 | L0: uniform 4, soft mixed 2<br>L1: soft mixed 5, soft salience 1 | L0: uniform 5, soft mixed 1<br>L1: soft mixed 3, uniform 2, soft address 1 |
| sort_n6_v4_L2 | 1.000 / 1.000 | 14/15/16 of 64 / 37/31/37 of 256 | L0: soft mixed 4, uniform 2<br>L1: soft mixed 3, soft match 1, uniform 1, soft address 1 | L0: uniform 5, soft mixed 1<br>L1: uniform 6 |
| sort_n6_v9_L2 | 1.000 / 1.000 | 27/29/33 of 64 / 56/54/54 of 256 | L0: uniform 5, soft mixed 1<br>L1: soft positional 3, soft address 3 | L0: uniform 6<br>L1: soft address 5, soft mixed 1 |
| position_of_n6_L2 | 1.000 / 1.000 | 28/38/25 of 64 / 46/36/53 of 256 | L0: uniform 4, soft address 2<br>L1: soft mixed 2, soft salience 2, soft address 1, hard address 1 | L0: soft mixed 2, soft salience 1, uniform 1, hard mixed 1, soft address 1<br>L1: soft mixed 4, soft address 1, soft salience 1 |
| nearest_smaller_n6_L2 | 0.998 / 1.000 | 40/38/41 of 64 / 76/93/108 of 256 | L0: soft positional 3, soft match 2, soft mixed 1<br>L1: hard positional 3, soft comparison 1, hard mixed 1, hard last/first 1 | L0: soft positional 3, hard positional 2, hard mixed 1<br>L1: hard positional 2, soft mixed 2, hard mixed 1, soft positional 1 |
| hist_n6_L2 | 1.000 / 1.000 | 14/16/14 of 64 / 46/48/35 of 256 | L0: uniform 6<br>L1: soft salience 2, soft value table 1, soft salience + value table 1, uniform 1, soft match 1 | L0: uniform 6<br>L1: uniform 4, soft salience 1, soft mixed 1 |
| count_prev_n6_L2 | 1.000 / 1.000 | 13/11/26 of 64 / 38/41/58 of 256 | L0: soft positional 6<br>L1: soft mixed 3, soft salience 2, soft positional + salience 1 | L0: soft positional 4, uniform 1, soft match 1<br>L1: soft salience 2, uniform 2, soft value table 1, soft positional 1 |
| mode_n6_L2 | 1.000 / 1.000 | 24/17/12 of 64 / 23/43/26 of 256 | L0: uniform 6<br>L1: soft address 3, soft salience 1, soft mixed 1, soft value table 1 | L0: uniform 6<br>L1: uniform 6 |
| majority_n7_L2 | 1.000 / 1.000 | 9/5/4 of 64 / 8/6/43 of 256 | L0: uniform 6<br>L1: soft salience 2, soft mixed 2, hard mixed 1, soft positional 1 | L0: uniform 5, soft positional 1<br>L1: soft positional 3, soft mixed 1, uniform 1, soft salience 1 |
| count_distinct_n6_L2 | 1.000 / 1.000 | 20/30/28 of 64 / 31/69/20 of 256 | L0: soft salience 4, soft value table 1, soft mixed 1<br>L1: soft value table 3, soft salience 3 | L0: soft value table 5, soft mixed 1<br>L1: soft salience 3, soft value table 2, uniform 1 |
| prefix_count_n8_L2 | 1.000 / 1.000 | 17/18/22 of 64 / 39/19/32 of 256 | L0: soft positional 6<br>L1: soft match 5, soft positional 1 | L0: soft positional 4, soft salience 1, uniform 1<br>L1: soft positional 4, soft mixed 2 |
| median_n5_L2 | RMSE 0.004 / RMSE 0.001 | 56/48/44 of 64 / 99/107/97 of 256 | L0: soft similarity 4, uniform 2<br>L1: hard salience 4, soft salience 1, uniform 1 | L0: soft similarity 6<br>L1: hard salience 4, soft salience 1, uniform 1 |
| prefix_parity_n8_L2 | 0.967–1.000 / 1.000 | 45/27/44 of 64 / 75/58/72 of 256 | L0: soft positional 6<br>L1: soft mixed 3, soft positional 2, soft match 1 | L0: soft mixed 3, soft positional 3<br>L1: soft mixed 5, hard mixed 1 |
| modadd_n2_L2 | 1.000 / 1.000 | 61/60/59 of 64 / 62/83/120 of 256 | L0: hard positional 5, soft value table 1<br>L1: soft value table 6 | L0: soft value table 6<br>L1: soft value table 4, hard value table 2 |
| argoutlier_n6_L2 | 0.993–0.996 / 0.996 | 35/36/37 of 64 / 95/116/93 of 256 | L0: uniform 4, soft mixed 2<br>L1: soft positional 5, hard salience 1 | L0: uniform 5, soft salience 1<br>L1: soft positional 5, soft address 1 |
| reverse_n6_L2 | 1.000 / 1.000 | 9/7/11 of 64 / 17/49/17 of 256 | L0: hard positional 4, soft positional 2<br>L1: soft mixed 2, soft salience 2, soft match 2 | L0: hard positional 3, uniform 1, soft mixed 1, soft positional 1<br>L1: soft mixed 3, uniform 2, soft salience 1 |
| rotate_n6_L2 | 1.000 / 1.000 | 42/43/44 of 64 / 80/105/90 of 256 | L0: hard positional 4, soft positional 2<br>L1: hard address 5, soft mixed 1 | L0: soft mixed 3, hard positional 2, soft positional 1<br>L1: hard mixed 5, hard address 1 |
| induction_n6_L2 | 1.000 / 1.000 | 44/42/31 of 64 / 65/42/49 of 256 | L0: hard positional 2, soft positional 2, soft match 1, soft mixed 1<br>L1: soft positional 5, hard match 1 | L0: soft positional 4, soft match 2<br>L1: soft mixed 3, soft positional 2, soft value table 1 |
| hop2_n6_L2 | 1.000 / 1.000 | 14/22/17 of 64 / 39/32/58 of 256 | L0: hard address 5, soft mixed 1<br>L1: soft match 5, soft salience 1 | L0: hard address 3, soft mixed 2, soft positional 1<br>L1: soft match 4, hard mixed 1, hard address 1 |
| hop4_n6_L2 | 1.000 / 1.000 | 29/24/39 of 64 / 42/64/61 of 256 | L0: hard address 5, soft mixed 1<br>L1: hard address 5, soft mixed 1 | L0: hard address 5, hard mixed 1<br>L1: hard address 3, soft positional 2, hard positional 1 |
| hop4_n6_L3 | 1.000 / 1.000 | 24/23/33 of 96 / 62/58/64 of 384 | L0: hard address 2, uniform 1, soft positional 1, soft mixed 1, soft last/first 1<br>L1: soft mixed 3, soft positional 2, hard address 1<br>L2: hard address 6 | L0: uniform 3, soft mixed 2, hard address 1<br>L1: uniform 3, hard address 2, hard mixed 1<br>L2: hard address 3, hard mixed 2, soft mixed 1 |
| hop8_n8_L3 | 0.916–0.919 / 1.000 | 80/87/83 of 96 / 64/68/60 of 384 | L0: hard address 3, uniform 2, soft mixed 1<br>L1: hard address 3, uniform 3<br>L2: soft mixed 3, hard address 3 | L0: hard address 4, soft mixed 1, soft address 1<br>L1: hard address 4, soft positional 1, soft mixed 1<br>L2: soft mixed 3, hard address 3 |
| longest_cycle_n5_L2 | 1.000 / 1.000 | 43/42/40 of 64 / 86/70/81 of 256 | L0: hard address 4, soft mixed 1, soft address 1<br>L1: soft mixed 4, hard mixed 1, soft address 1 | L0: hard address 3, soft mixed 2, hard mixed 1<br>L1: soft positional 3, soft mixed 2, hard positional 1 |
| dyck_n8_L2 | 1.000 / 1.000 | 13/15/19 of 64 / 30/28/19 of 256 | L0: soft positional 4, soft mixed 1, uniform 1<br>L1: soft mixed 4, hard positional 1, soft salience 1 | L0: soft positional 3, soft mixed 2, uniform 1<br>L1: soft mixed 3, soft positional 2, hard positional 1 |
| dyck2_n8_L2 | 1.000 / 1.000 | 29/27/27 of 64 / 33/58/55 of 256 | L0: soft positional 5, soft mixed 1<br>L1: soft mixed 3, soft positional 2, soft positional + value table 1 | L0: soft positional 4, hard positional 1, soft mixed 1<br>L1: soft mixed 4, soft positional 2 |
| flip_flop_n8_L2 | 1.000 / 1.000 | 16/9/14 of 64 / 42/40/23 of 256 | L0: soft mixed 3, hard positional 2, soft positional 1<br>L1: soft positional 3, soft match 1, hard positional 1, soft mixed 1 | L0: soft mixed 4, soft positional 2<br>L1: soft mixed 3, hard positional 1, hard salience 1, hard mixed 1 |
| since_zero_n8_L2 | 1.000 / 1.000 | 24/34/36 of 64 / 57/90/86 of 256 | L0: soft mixed 2, soft positional 2, hard positional 2<br>L1: soft mixed 5, hard positional 1 | L0: soft mixed 3, soft positional 2, hard mixed 1<br>L1: soft mixed 4, soft positional 1, hard positional 1 |

| kind | heads |
|---|---|
| soft mixed | 147 |
| uniform | 134 |
| soft positional | 132 |
| hard address | 104 |
| soft salience | 46 |
| hard positional | 40 |
| soft match | 34 |
| soft value table | 32 |
| soft similarity | 26 |
| soft address | 25 |
| hard mixed | 23 |
| hard salience | 15 |
| soft comparison | 2 |
| hard value table | 2 |
| hard last/first | 1 |
| soft salience + value table | 1 |
| soft positional + salience | 1 |
| hard match | 1 |
| soft last/first | 1 |
| soft positional + value table | 1 |
