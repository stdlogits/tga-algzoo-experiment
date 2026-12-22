# The census: what trained TGA models compute

By a9lim. A field guide to the computations small TGA models learn, gathered to
design shrdlu ([shrdlu.md](shrdlu.md)) and the catalog that pairs each shrdlu form with the etaoin
patterns ([etaoin.md](etaoin.md)) that implement it.

## Why

The decompiler will look for the shortest shrdlu program that explains a listing, meaning one
whose patterns in the catalog could give the listing's units. That finds what a network does only
if the catalog holds the patterns networks use, and it reads well only if what is natural for TGA
is short in shrdlu. The census measures what is natural by training
small models on many tasks and reading how each one computes. A pattern that recurs across tasks
and seeds is a catalog entry, and a recurring pattern that shrdlu can't say briefly asks for a
new form.

The census is also where the catalog's patterns come from. The compiler will emit them, the
simplifier will snap units to them, and the decompiler will read them back, so their shapes are
taken from trained models rather than invented.

## How

`tga_algzoo/census.py` defines the batches. Each entry is a task at one length and vocabulary,
with the shrdlu question it bears on. Each entry is trained at two widths, `s` (d 8) and `l`
(d 32), both with 2 heads and an MLP twice the width, from 3 seeds, for 10,000 steps. Most
entries have 2 layers; some have 3. Batch 1 has 31 entries and 186 models. Batch 2 has 24 entries
and 144 models, among them a causal arm: tasks that read a prefix, trained under TGA's causal
mask, so that a query sees only the keys at or before it (`_c` in the run's name). Every other
model is non-causal.

```bash
tga-algzoo census train --batches 1 2    # MPS and CPU workers
tga-algzoo census read --batches 1 2     # data/summary/census/<run>.json
tga-algzoo census page --batches 2       # every read as markdown
tga-algzoo census table --batches 2      # one row per entry, and a tally of head kinds
```

A read has three parts.

- **The circuit**: `unit_graph`'s greedy mean ablation, keeping 0.97 agreement.
- **Each head**, read three ways:
  - *Relations*: which named relations between the query i and key j catch its attention
    beyond what uniform attention over the keys the query sees would. These are the conditions
    a shrdlu binder states: `j < i`, `x_j = x_i`, `j = x^2(i)`, `j = last (j <= i & x_j = 0)`,
    `j = inner(i)` (the innermost open bracket before i), `j = answer`, and so on. Each comes
    with the mass it catches, the mean number of keys it picks out, and how evenly the head
    spreads over those keys (1 is an average, near 0 is a pick).
  - *Off itself*: for a head that puts much of its attention on its own token, where the rest
    goes.
  - *Fit*: which pair features reproduce the head's attention. Examples are `x_j` (the key's
    value alone), `|x_j - x_i|`, `x_i*x_j`, `j-i`, `pos_j`, `(x_i, x_j)`, `x^2(i)_j=x^2(i)_i`,
    `depth_j-depth_i`, and each relation as one indicator, written in brackets. For each, the
    logit weights whose softmax over the keys a query sees comes closest to the head's attention
    in cross-entropy are fit on half the sequences. The fit, scored on the other half, is the
    share of the attention's divergence from uniform that they account for: 1 if the head is a
    softmax of that group, 0 if it does no better than uniform. Fitting attention rather than
    logits means a key the head ignores counts for nothing, however its logit falls. Each group
    is fit alone, and the best pair among the four best groups and four best relations.
    *Salience* is the share of the head's logits that depends on the key alone.
- **Each circuit unit** (OV and MLP): how often its gate is fully open or shut, and which
  per-position variables explain its activation (leave-one-out correlation ratio, alone and in
  pairs). The variables are the token and the one before it, its position, its rank or count,
  the running count of ones, the answer, the state a causal task keeps (the brackets' running
  depth, innermost open bracket and its kind; the latest write or reset), and for graph tasks
  x²(i) up to x⁷(i).

Under the causal mask, uniform means uniform over the keys at or before the query, and the
first query, which sees only itself, is left out.

Each head gets a kind: *hard* if its median query puts over 0.9 on one key, *uniform* if its
entropy is at least 0.93 of the most, otherwise *soft*. Then comes the kind of the simplest group
whose fit is at least 0.8 of the best one's: *positional*, *address* (`j = x_i`, `x_j = i`,
`j = answer`, `j = inner(i)`), *salience* (the key alone), *similarity* (`|x_j - x_i|`),
*comparison*, *match* (`x_j = x_i`, or a derived variable equal or offset at both ends), *value
table* (`(x_i, x_j)`), or *last/first*. A head whose best group fits under 0.3, and whose best
pair under 0.5, is *mixed*.

These are tools for looking. The relation names and variables are a fixed vocabulary, so a head
that computes something outside it reads as mixed. The readings below come from looking at the
pages, listings and attention, with the numbers as backing.

## Batch 1

Every entry trained. At d 32 every accuracy is 0.996 or better. At d 8 most are 0.99 or better.
The exceptions are one argsort seed (0.983), one prefix_parity seed (0.967), and hop8, whose
three seeds all stop at 0.92. dyck2's entry was trained again in batch 2 on mostly balanced
brackets (below), so it is read there. The table at the end has every entry's score, circuit
sizes and head kinds. The reads here are batch 2's reader on batch 1's models.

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
picks the key whose rank is the middle one: its attention is a softmax of the key's rank alone
(fit 0.95).

```
L0.0 soft (max 0.67): 0.69 on itself; fit: |x_j-x_i| 0.89
L1.1 hard (max 1.00): fit: rank_j 0.95; hard salience
```

`last` as soft recency, flip_flop at d 32, seed 0. The answer at token i is the bit last
written at or before i (tokens 0 and 1 write, the rest are ignored). This is layer 1's head 0
at the last token: its mean logit for each key, relative to the best key, split by whether
the key writes. Logits climb toward the query, and a write key sits one to five logits above
an ignored one at the same place. About half the attention lands on the latest write. Both
layers do this, and the answer is right on every input, though no head is a hard `last`. Read as
a fit, the head's simplest description is a match on the latest write: it attends to the keys
whose latest write is the query's, the segment since the last write. Under the causal mask
(batch 2) the same task gets one hard `last` head in layer 0.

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
attention a softmax of |x_j - x_i| (fit 0.55 to 0.90). 2nd_argmax's lean toward larger keys
(its off-self attention goes 0.63 to 0.66 to `x_j > x_i`), and fit |x_j - x_i| only to about 0.4. Layer 0's MLP units then
carry each token's rank (correlation ratio 0.6 to 0.92). Layer 1 picks by it: for the position
answers a hard head at `j = answer` (0.8 to 0.99 of its attention), whose score is the key's
rank; for median, a
hard head with a rank score as above. How the kernel averages become a rank is not read yet.
The only comparison heads in the batch are in 2nd_argmax's layer 0, which attend to the keys
smaller than the query (`[x_j < x_i]`, fit 0.31 to 0.54) in every d 8 seed and one d 32 seed.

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
non-causal, so `j <= i` is learned: layer 0's heads are positional (`j-i`, fit up to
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
to a `last` head fits `[j = last (j <= i & x_j < x_i)]` at 0.27, below its positional fit
(0.30).

**Per-position functions of values** (modadd, argoutlier). modadd's layer 1 heads split the
last token's attention between a and b by a table of both values (fit 0.91 to 0.95). Nearly
every unit is in the circuit (59 to 61 of 64 at d 8), and the d 32 token embeddings put about
70% of their power on three Fourier frequencies. That is the familiar Fourier route to modular
addition, though not traced here. argoutlier averages uniformly in layer 0 (the mean), then
layer 1 at the last token attends with fixed positional weights (`pos_j`, fit mostly 0.85 to
0.99). Its
OV units there carry the answer (correlation ratio 0.55 to 0.70). Our reading, not checked: the
fixed weights carry each token's outlier score to the readout as a bus, and the argmax happens
in the last MLP.

**Causal state** (dyck, since_zero). Mostly soft positional heads on `j <= i` and `j = i-1`.
Even with the running depth and the latest reset as variables, since_zero's layer 1 heads read
as mixed (five of six at d 32); one seed's layer 0 has a soft `last` on the latest 0. dyck2 drawn
uniformly broke within a few tokens and was no stack test. Its entry was trained again in batch
2 on mostly balanced brackets, and the table below has the new models.

**Width.** The d 8 models mostly use the same idioms, less cleanly: more uniform and mixed
heads (79 and 75 of 384, against 55 and 62 at d 32). hop8 is the one place where the narrow
model falls back to a different algorithm.

## Batch 2

Batch 2 follows batch 1's open questions: longer pointer chases, `last` and `first` under
conditions that compare the query with the key, tasks made of nothing but comparisons, a real
stack, and a causal arm that trains twelve prefix-reading entries again under TGA's causal mask.
Its 24 entries are 144 models. Batch 1's dyck2 entry was trained again with them, on brackets
that mostly balance: a walk that closes the innermost bracket half the time, with one token
replaced in half the sequences, so that breaks come at every position and the answer needs a
stack.

Every d 32 accuracy is 0.999 or better except inversions (0.978 to 0.988). At d 8 the long
pointer chases fail as hop8 did in batch 1 (hop5 to hop7 mostly 0.84 to 0.93, one hop5 seed
0.999; hop3 0.993 and up), and so does inversions (0.83 to 0.85). dyck2 on balanced brackets
reaches 1.000 at both widths, with two layers as with three.

### Five readings

**`repeat` is an addition chain.** In hop5, hop6 and hop7 at d 32, the first layer gathers at
x(i), so every token holds x and x² of itself. The second gathers at x(i) or x²(i), so every token
holds the powers up to x³ or x⁴. The last gathers at some x^a(i) and reads the x^b held there,
for a + b = k. The decomposition is the model's choice, and the two heads of one layer can make
different ones. hop6, seed 1, whose last layer does 2 + 4 and 4 + 2:

```
L0.0 hard (max 1.00): `j = x^1(i)` 1.00 on 1.0
L1.0 hard (max 1.00): `j = x^2(i)` 1.00 on 1.0
L2.0 hard (max 1.00): `j = x^2(i)` 1.00 on 1.0
L2.1 hard (max 0.99): `j = x^4(i)` 0.99 on 1.0
```

Every d 32 seed, as its hard heads' addresses layer by layer and the last layer's sum:

| task | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| hop3, 2 layers | x; x² (2 + 1) | x; x² (2 + 1) | x; x (1 + 2) |
| hop5 | x; x; x² (2 + 3) | x; x; x² (2 + 3) | x; x; x² (2 + 3) |
| hop6 | x; x²; x³ (3 + 3) | x; x²; x² and x⁴ (2 + 4, 4 + 2) | x; x² and x; x³ (3 + 3) |
| hop7 | x; x²; x⁴ and x³ (4 + 3, 3 + 4) | x; x²; x⁴ (4 + 3) | x; x²; x⁴ (4 + 3) |

Every hop5 seed takes the same chain, x³ by a second gather at x(i) and then x³ read at x²(i),
though a second gather at x²(i) would have held x⁴ as well. In two seeds its last layer's heads
are soft (largest weight 0.55 to 0.59), and the answer is still exact. hop8 (batch 1) has one
chain, doubling, and every seed takes it: x; x²; x⁴. A
chase of k steps costs ⌈log₂ k⌉ layers of one hard address head, for any k, as long as the width
holds the powers each token carries: at d 8 the chases past four steps fail.

**`last` is one hard head when the mask is free.** flip_flop under the causal mask, d 32, seed
0: layer 0 attends to the latest write at or before the query. The relation picks a key in 0.7
of the queries on average, and the head puts 0.64 there, 0.91 of its attention when there is a
write. All three seeds have this head (fit 0.78 to 0.91), where batch 1's non-causal models had
only soft recency.

```
L0.0 hard (max 0.99): `j = last (j <= i & x_j < 2)` 0.64 on 0.7; fit 0.89; hard last/first
```

induction under the mask is the textbook pair in every seed: a hard previous-token head in
layer 0 (fit 0.96 to 0.98), then in layer 1 a hard head on the latest key whose previous token
matches the query (`j = last (j <= i & x_(j-1) = x_i)`, fit 0.57 to 0.69).

**A stack is a depth match.** dyck2 under the causal mask with three layers, d 32, seed 0.
Layer 0's heads are uniform over the prefix, so their value-indexed output carries the count of
each bracket and with them the depth. Layer 1's head 0 then attends by depth: its attention is a
softmax of `depth_j - depth_i` (fit 0.56), the innermost open bracket being the latest key one
level up. At closing brackets whose partner is not the previous token, it puts 0.63 of its
attention on the partner, where uniform attention would put 0.12 to 0.25.

```
L0.0 uniform (entropy 0.98)
L0.1 uniform (entropy 1.00)
L1.0 soft (max 0.57): `j = inner(i)` 0.41 on 0.7 · `j = i-1` 0.44 on 0.9; fit: depth_j-depth_i 0.56
```

All three causal seeds have this head in layer 1 (fit 0.39 to 0.58; 0.47 to 0.65 on the partner
at those closes). Two of the three non-causal three-layer models find the partner too (0.67 and
0.71 at those closes) with heads the reader can't name. This is close to the two-layer
construction of Yao et al. (2021) for bounded-depth Dyck languages: depth by a uniform prefix
average, then a match on depth. Here it is learned.

**Comparisons stay kernels.** rank, the number of smaller tokens, at d 32, seed 0. The task is
nothing but comparisons, and no head compares: layer 0's heads are similarity kernels, as in
batch 1's rank selection, and layer 1's head 1 attends to the token itself.

```
L0.0 soft (max 0.77): 0.74 on itself; fit: |x_j-x_i| 0.90; soft similarity
L0.1 soft (max 0.28): fit: |x_j-x_i| 0.73; soft similarity
L1.1 hard (max 1.00): `j = i` 0.91 on 1.0
```

Every rank model does this, and so do most greater_before models (the number of larger tokens
before the query). Two greater_before seeds grow one soft comparison head each (fit 0.55 and
0.59), and so does causal nearest_smaller's layer 0 in two seeds (0.38 to 0.53). inversions, the
number of out-of-order pairs, is the hardest task in the census so far: 0.978 to 0.988 at d 32,
with 166 to 209 of 256 units in its circuits and mostly mixed heads.

**A bounded argmax is not one head.** window_argmax answers the argmax of the last three tokens
at every token, exactly, but no head attends by the key's value. Its hard heads gather by
position (`j-i`, fit 0.42 to 0.55), choosing between i-1 and i-2 by something the reader can't
name, and in two seeds a hard layer 1 head lands on the answer 0.60 and 0.66 of the time. The
global argmax is one salience head (batch 1); the windowed one is positional gathers and an MLP.

### What each question found

**`repeat`** (hop3, hop5, hop6, hop7). An addition chain, as above, in every d 32 seed. The
narrow models chase up to four steps and fail beyond: holding several powers takes width.

**`last` and `first` under a pair condition** (prev_same, nearest_smaller with three layers,
kth_one). No single head, causal or not. prev_same, the latest earlier token equal to the query,
uses soft match heads (`x_j = x_i`, fit 0.46 to 0.70 without the mask and 0.62 to 0.93 with it).
Adding recency (`j-i` or `pos_j`) raises the fit to 0.60 to 0.92: a match plus a recency score,
which leaves the latest match to be decoded from a weighted average of positions. A third layer gives nearest_smaller no `last` head either: its
layer 1 has similarity kernels and in one seed a comparison head (fit 0.65), its layer 2 is
positional, and its circuits are 130 to 141 of 384 units. kth_one, the position of the (i+1)-th
1, uses near-uniform prefix heads in layer 0 and positional heads after; one seed has a soft
address head at the answer (fit 0.46).

**Comparisons** (rank, greater_before, inversions). Kernels, as above. Across both batches,
comparison heads on continuous values appear in 2nd_argmax, greater_before and nearest_smaller
(with three layers or under the mask). On binary tokens `x_j < x_i` is a value table in
disguise, and the reader's comparison heads there (dyck and prefix_parity under the mask) are
that.

**The stack** (dyck2). A depth match one layer after the depth, as above.

**Bounded `argmax`** (window_argmax). Positional gathers, as above.

### The causal arm

Twelve entries, each a non-causal entry of batch 1 or 2 trained again under the mask. Their
heads, over both widths and every seed:

| kind | non-causal | causal |
|---|---|---|
| positional | 141 | 42 |
| mixed | 84 | 50 |
| uniform | 8 | 66 |
| match | 31 | 33 |
| salience | 10 | 40 |
| similarity | 11 | 18 |
| last/first | 4 | 21 |
| comparison | 3 | 13 |
| value table | 4 | 12 |
| address | 4 | 2 |

Among the heads the circuits use, mixed falls from 26% to 17%. The mask takes over the
positional work: where the non-causal models learn `j <= i` and recency as positional scores,
the causal ones attend uniformly over the prefix, a prefix mean for free, and spend their heads
on content. That content is `last` over a key-only condition (flip_flop; since_zero in two seeds,
soft), the induction pair, and attention by a variable an earlier layer computed. dyck's layer 1
attends by the key's depth (fit 0.54 to 0.77); our reading, not checked, is that the lowest
depth it finds tells whether the prefix ever closed more than it opened. prefix_count's attends by the key's running count of ones (fit 0.65
to 0.87). since_zero, prev_same and nearest_smaller read as less named under the mask, not more.

## Later checks

**What comparison heads score.** For the ten entries on continuous tokens that compare them (rank,
argsort, 2nd_argmax, argmedian, median, inversions, and nearest_smaller and greater_before with and
without the mask), we took each layer 0 head's logit as a function of the query's value and the
key's, averaged over positions, and kept the part that depends on the pair. 100 of the 120 heads have
a sizeable one, and in all 100 it peaks where the two values are equal. The share of it that one
score explains, at the median head:

| score | share |
|---|---|
| `x_j > x_i`, as a step or a smooth one | 0.01 or less |
| `x_j = x_i` exactly | 0.04 |
| −\|x_j − x_i\| | 0.81 |
| a bump, exp(−(x_j − x_i)²/2) | 0.81 |
| a bump with its width fit to the head | 0.87 |
| a bump on a saturating function of the value | 0.92 |

The last fits best because the ridge is narrow near 0 and wide in the tails: the residual's RMSNorm
squashes large values together. This is layer 0 only; the occasional comparison head (nearest_smaller,
fit 0.65) is in a later layer.

**No match, or several.** We gave trained models inputs where the token they look for doesn't exist
or isn't unique.

- 2nd_argmax, all six models. With two tokens tied for second, each gets half of the answer (0.49 to
  0.50) and half of the leading layer 1 head's attention. With two tied for first, no token is beaten by exactly one, and
  the answer again splits between those two, the closest to it, not the third largest.
- argsort, all six models. With ranks 2 and 3 tied, no token has the higher of the two ranks. Token 2
  and token 3 both split their answers evenly between the pair.
- position_of at d 32, all three seeds. The matching head puts 0.92 to 0.96 of its attention on a
  single match. With none, it spreads almost evenly over every key (entropy 0.97 to 0.99 of the
  most), and the model reads that as its trained answer for "none".

So a head averages over whichever keys match best. When values have an order, the best miss is the
closest; when they are one-hots, every miss is as good as any other.

**Nothing to reduce.** We trained models on six items, each with a value from 0 to 7, to reduce the
values that meet a condition (a mark on the item, or a group named by a query token), always with at
least one that does. Then we gave them inputs where none does. One and two layers, three seeds each:

| reduction | answer when nothing matches |
|---|---|
| `maximum`, picking from the 8 values | 0 on every input, in all 12 models |
| `minimum`, the same | 7 on every input, in all 12 models |
| `maximum` as a number | 0.00 to 0.47 on average, in 12 models |
| `minimum` as a number | 7.00 in 8 of 12 models, 5.66 to 6.90 in the rest |
| `sum` | within 0.04 of 0 on average, in 12 models |
| `count` | 0.04 to 1.00 on average, in 12 models that never saw a count below 1 |
| `average` | no agreement: 0.36 to 3.84 on average, by seed |

Neither 0 nor 7 needs to be among the items. With real numbers there is no lowest value to give. Asked
for the largest value below its own, the smallest token answers near its own value (rmse 0.29 to
0.54), differently in each of six models.

**Which operations come easily.** We trained one-layer models with d 8 and 0, 2 or 6 MLP units on 62
operations over six real-valued tokens, beside eight random smooth functions. The share of the
answer's variance left unexplained with no MLP units, two seeds:

| operation | left |
|---|---|
| `a − b`, clamp, a sigmoid | under 0.0001 |
| random smooth functions of two tokens | 0.0001 to 0.0004 |
| √\|a\|, `near`, a / rms | 0.0001 to 0.0002 |
| z-score, √(a² + b²), √\|ab\| | 0.0007 to 0.0013 |
| random smooth functions of a token and the average | 0.0002 to 0.0046 |
| `a < b`, rms, standard deviation | 0.0025 to 0.0050 |
| rank, median, the nearest other value | 0.02 to 0.04 |
| `a % 1`, inversions | 0.08 to 0.11 |
| the product of all six | 0.92 |

Smoothness decides most of this, and a random smooth function is as easy as a named one, so ease alone
doesn't pick out primitives. What it does show is a gap: the root mean square, standard deviation,
z-score, √(a² + b²) and √\|ab\| are all easy, and shrdlu had no short way to write any of them without a
square root.

The product fails for its signs and its long tail, not for being a product. Over six positive tokens
(0.2 to 2) it leaves 0.0009, and over the digits 1 to 4 it leaves 0.0002. The root mean square and the
geometric and harmonic means leave 0.0003 or less on both. The sign alone, the parity of six tokens of
±1, is out of reach with no MLP units (0.83) and easy with six (0.0003).

## For shrdlu and the catalog

These are our synthesis from both batches, for discussion.

- **Value-indexed vectors are basic.** The histogram, a uniform head over a one-hot value
  embedding, is the first step of every aggregation task, and the answer is a per-position
  function of it. shrdlu says it with a binder over values, `(count j (= (x j) v))` inside
  `(v values)`, and the catalog's cheapest pattern for `average` over everything is one uniform head.
- **A key-only score makes a selection one head.** `(argmax j (x j))` is one hard salience head.
  Selection by anything that depends on the pair, such as rank, takes a per-position variable
  first (an MLP's rank), then a key-only or address head. A bounded range does too: the
  windowed argmax is positional gathers and an MLP. The catalog's costs should say so: argmax
  cheap, argsort and a windowed argmax dearer.
- **`repeat` compiles to an addition chain.** Gathers are one hard head each, by position
  arithmetic, by pointer or by a computed index, and k steps of a gather take ⌈log₂ k⌉ layers
  for any k, with a chain the model chooses. shrdlu's `repeat` can say k and leave the chain to
  the compiler; the catalog's pattern is a chain with the width to hold its powers, not k's
  binary expansion.
- **The causal mask is a resource.** With it, `j <= i` is free, a prefix mean is one uniform
  head, `last` over a key-only condition is one hard head, and induction is the textbook pair.
  Without it the same tasks spend positional heads, and `last` is soft. The catalog keys its
  patterns on the listing's mask, and shrdlu's prefix forms and `last` cost little in a causal
  listing and more in a non-causal one.
- **`last` over a pair condition is not one head in trained models**, with a third layer or the
  mask: it is a soft match plus recency (prev_same), or kernels and positional heads
  (nearest_smaller). On discrete values TGA can do it in one head, though: [catalog.md](catalog.md)
  has hand-built listings for both tasks on four values, exact on every input, with no gain
  larger than a trained head's. Trained prev_same heads keep their gains at 3.3 or less, so it is
  not capacity that keeps them soft (continuous nearest_smaller also needs bins). The catalog
  prices this `last` at one head, and the decompiler should expect it soft.
- **Heads attend by variables earlier layers compute.** Depth (dyck's lowest point, dyck2's
  partner), the running count, x²(i) as an address. shrdlu's binders should take any defined
  variable, at the cost of the layer that computes it plus one head, and a bounded stack needs
  no primitive: `depth` as a prefix sum and a match on it suffice.
- **Comparisons are rarely heads.** Counting smaller tokens is a similarity kernel and an MLP,
  like rank; a comparison head is a sometime alternative. `(count j (< (x j) (x i)))` should cost
  about what a rank does. The catalog's reading: a smooth kernel's logit table has rank about 2,
  while an order's is a step, V channels on discrete values and bins on continuous ones.
- **Equality matches are one head** (`x_j = x_i`, `x_(j-1) = x_i` after a previous-token head).
- **Existence by value is a head per value** (count_distinct), a trained pattern for
  `(any j (= (x j) v))`. One uniform head and an MLP unit per value also do it
  ([catalog.md](catalog.md)).
- **A function of two values is an MLP over Fourier features** (modadd), with nearly every unit
  in use. shrdlu says `(% (+ a b) 17)`, and the catalog's pattern is the Fourier one.

## What the reader misses

With attention fits and derived variables, 16% of batch 1's circuit heads and 18% of batch 2's
read as mixed, against 20% for batch 1 under the logit reader. Most of the gain is positional
heads whose logit regressions were swamped by keys they ignore. The rest gather in since_zero's
layer 1 (causal or not), prefix_parity, longest_cycle, sort, the layers after a pointer gather,
and the non-causal dyck2's layers 1 and 2, which do find the partner bracket. Two things would
help: variables the model composes itself (what an earlier layer writes, read back as features)
rather than ours, and reads of what a head carries, since a soft head's attention can be mixed
while its write is simple.

## Next

The census pauses here while the catalog ([catalog.md](catalog.md)) is drafted from batches 1 and
2. A later batch will fill gaps the catalog finds, rather than survey further. Ideas held for it:

- Composition: tasks that chain two forms. The compiler composes patterns by construction, so
  this mostly tests what training picks, which the decompiler can test more sharply on the
  compositions already here (mode, sort, 2nd_argmax, dyck2, longest_cycle).
- The addition chain's limits: hop k with a spare fourth layer, and hop5 at widths between 8 and
  32, to find the width a register of powers needs.
- A windowed argmax under the mask and with wider windows.

The reader should read OV writes as well as attention, and the variables earlier layers write.

## The batch 1 table

From `tga-algzoo census table --batches 1`. The score is accuracy, or RMSE for median, from the
worst seed to the best. Circuit units are per seed, of the model's total. The head columns tally
each layer's head kinds over the three seeds. dyck2's row is its models on balanced brackets.

| entry | score s / l | circuit units s / l | heads, d 32 | heads, d 8 |
|---|---|---|---|---|
| argmax_n8_L2 | 0.999 / 0.999 | 20/11/10 of 64 / 13/6/23 of 256 | L0: hard salience 2, soft salience 2, soft positional 1, soft mixed 1<br>L1: uniform 3, soft positional 2, hard address 1 | L0: hard salience 3, soft positional 1, soft comparison 1, soft salience 1<br>L1: soft positional 3, hard address 2, soft salience 1 |
| 2nd_argmax_n8_L2 | 0.996–0.998 / 0.999 | 23/22/28 of 64 / 32/33/36 of 256 | L0: soft salience 3, soft similarity 2, soft comparison 1<br>L1: hard address 4, soft address 2 | L0: soft comparison 4, soft similarity 1, soft salience 1<br>L1: hard address 5, soft salience 1 |
| argmedian_n7_L2 | 0.995 / 0.998 | 26/28/24 of 64 / 55/49/39 of 256 | L0: soft similarity 4, uniform 2<br>L1: hard address 4, hard salience 1, uniform 1 | L0: soft similarity 4, uniform 2<br>L1: hard address 6 |
| argsort_n6_L2 | 0.983–0.997 / 1.000 | 25/24/55 of 64 / 62/53/50 of 256 | L0: soft similarity 6<br>L1: hard address 3, hard mixed 2, soft address 1 | L0: uniform 3, soft similarity 2, soft match 1<br>L1: hard address 3, soft address 2, soft positional 1 |
| sort_n6_L2 | 1.000 / 1.000 | 20/24/30 of 64 / 61/75/45 of 256 | L0: uniform 4, soft mixed 2<br>L1: soft mixed 5, soft salience 1 | L0: uniform 5, soft address 1<br>L1: soft mixed 3, uniform 2, soft address 1 |
| sort_n6_v4_L2 | 1.000 / 1.000 | 14/15/16 of 64 / 37/31/37 of 256 | L0: soft mixed 4, uniform 2<br>L1: soft match 2, soft mixed 2, uniform 1, soft address 1 | L0: uniform 5, soft address 1<br>L1: uniform 6 |
| sort_n6_v9_L2 | 1.000 / 1.000 | 27/29/33 of 64 / 56/54/54 of 256 | L0: uniform 5, soft mixed 1<br>L1: soft positional 3, soft address 3 | L0: uniform 6<br>L1: soft address 5, soft mixed 1 |
| position_of_n6_L2 | 1.000 / 1.000 | 28/38/25 of 64 / 46/36/53 of 256 | L0: uniform 4, soft address 2<br>L1: soft mixed 2, soft salience 2, soft address 1, hard address 1 | L0: soft address 2, soft salience 1, uniform 1, hard mixed 1, soft positional 1<br>L1: soft mixed 4, soft address 1, soft salience 1 |
| nearest_smaller_n6_L2 | 0.998 / 1.000 | 40/38/41 of 64 / 76/93/108 of 256 | L0: soft positional 4, soft similarity 2<br>L1: hard positional 4, soft positional 1, hard address 1 | L0: soft positional 3, hard positional 2, hard mixed 1<br>L1: hard positional 3, soft mixed 2, soft positional 1 |
| hist_n6_L2 | 1.000 / 1.000 | 14/16/14 of 64 / 46/48/35 of 256 | L0: uniform 6<br>L1: soft salience 2, soft value table 1, soft mixed 1, uniform 1, soft match 1 | L0: uniform 6<br>L1: uniform 4, soft salience 1, soft mixed 1 |
| count_prev_n6_L2 | 1.000 / 1.000 | 13/11/26 of 64 / 38/41/58 of 256 | L0: soft positional 6<br>L1: soft salience 3, soft mixed 2, soft positional 1 | L0: soft positional 4, uniform 1, soft match 1<br>L1: soft salience 2, uniform 2, soft value table 1, soft positional 1 |
| mode_n6_L2 | 1.000 / 1.000 | 24/17/12 of 64 / 23/43/26 of 256 | L0: uniform 6<br>L1: soft address 3, soft salience 2, soft mixed 1 | L0: uniform 6<br>L1: uniform 6 |
| majority_n7_L2 | 1.000 / 1.000 | 9/5/4 of 64 / 8/6/43 of 256 | L0: uniform 6<br>L1: soft positional 2, soft salience 2, hard positional 1, soft mixed 1 | L0: uniform 5, soft positional 1<br>L1: soft positional 4, uniform 1, soft salience 1 |
| count_distinct_n6_L2 | 1.000 / 1.000 | 20/30/28 of 64 / 31/69/20 of 256 | L0: soft salience 4, soft value table 1, soft mixed 1<br>L1: soft value table 3, soft salience 3 | L0: soft value table 5, soft mixed 1<br>L1: soft salience 3, soft value table 2, uniform 1 |
| prefix_count_n8_L2 | 1.000 / 1.000 | 17/18/22 of 64 / 39/19/32 of 256 | L0: soft positional 6<br>L1: soft match 3, soft salience 2, soft positional 1 | L0: soft positional 4, soft salience 1, uniform 1<br>L1: soft positional 5, soft match 1 |
| median_n5_L2 | RMSE 0.004 / RMSE 0.001 | 56/48/44 of 64 / 99/107/97 of 256 | L0: soft similarity 4, uniform 2<br>L1: hard salience 4, soft salience 1, uniform 1 | L0: soft similarity 6<br>L1: hard salience 4, soft salience 1, uniform 1 |
| prefix_parity_n8_L2 | 0.967–1.000 / 1.000 | 45/27/44 of 64 / 75/58/72 of 256 | L0: soft positional 6<br>L1: soft mixed 3, soft match 2, soft positional 1 | L0: soft mixed 4, soft positional 2<br>L1: soft mixed 5, hard mixed 1 |
| modadd_n2_L2 | 1.000 / 1.000 | 61/60/59 of 64 / 62/83/120 of 256 | L0: hard positional 3, hard match 2, soft match 1<br>L1: soft value table 5, soft positional 1 | L0: soft value table 6<br>L1: soft value table 4, hard value table 2 |
| argoutlier_n6_L2 | 0.993–0.996 / 0.996 | 35/36/37 of 64 / 95/116/93 of 256 | L0: uniform 4, soft mixed 2<br>L1: soft positional 5, hard mixed 1 | L0: uniform 5, soft salience 1<br>L1: soft positional 5, soft address 1 |
| reverse_n6_L2 | 1.000 / 1.000 | 9/7/11 of 64 / 17/49/17 of 256 | L0: hard positional 4, soft positional 2<br>L1: soft salience 3, soft match 2, soft mixed 1 | L0: hard positional 3, uniform 1, soft mixed 1, soft positional 1<br>L1: soft mixed 3, uniform 2, soft salience 1 |
| rotate_n6_L2 | 1.000 / 1.000 | 42/43/44 of 64 / 80/105/90 of 256 | L0: hard positional 4, soft positional 2<br>L1: hard address 5, soft mixed 1 | L0: soft positional 3, hard positional 2, soft mixed 1<br>L1: hard mixed 3, hard address 2, hard positional 1 |
| induction_n6_L2 | 1.000 / 1.000 | 44/42/31 of 64 / 65/42/49 of 256 | L0: hard positional 2, soft match 2, soft positional 2<br>L1: soft last/first 2, soft positional 2, soft match 1, hard match 1 | L0: soft positional 3, soft match 2, soft mixed 1<br>L1: soft mixed 3, soft positional 2, soft value table 1 |
| hop2_n6_L2 | 1.000 / 1.000 | 14/22/17 of 64 / 39/32/58 of 256 | L0: hard address 5, soft mixed 1<br>L1: soft match + salience 2, soft match 2, soft mixed 1, soft salience 1 | L0: hard address 3, soft mixed 2, soft positional 1<br>L1: soft match 4, hard mixed 1, hard address 1 |
| hop4_n6_L2 | 1.000 / 1.000 | 29/24/39 of 64 / 42/64/61 of 256 | L0: hard address 5, soft mixed 1<br>L1: hard address 5, soft address 1 | L0: hard address 4, hard mixed 1, hard positional 1<br>L1: hard address 3, soft positional 2, hard positional 1 |
| hop4_n6_L3 | 1.000 / 1.000 | 24/23/33 of 96 / 62/58/64 of 384 | L0: soft positional 3, hard address 2, uniform 1<br>L1: soft positional 3, soft mixed 2, hard address 1<br>L2: hard address 6 | L0: uniform 3, soft mixed 2, hard address 1<br>L1: uniform 3, hard address 2, hard positional 1<br>L2: hard address 2, hard positional 2, soft mixed 1, hard address + positional 1 |
| hop8_n8_L3 | 0.916–0.919 / 1.000 | 80/87/83 of 96 / 64/68/60 of 384 | L0: hard address 3, uniform 2, soft mixed 1<br>L1: hard address 3, uniform 3<br>L2: soft mixed 3, hard address 3 | L0: hard address 4, soft mixed 1, soft address 1<br>L1: hard address 4, soft positional 1, soft mixed 1<br>L2: hard address 3, soft address 2, soft mixed 1 |
| longest_cycle_n5_L2 | 1.000 / 1.000 | 43/42/40 of 64 / 86/70/81 of 256 | L0: hard address 4, soft mixed 1, soft address 1<br>L1: soft mixed 4, hard mixed 1, soft address 1 | L0: hard address 3, soft mixed 2, hard mixed 1<br>L1: soft positional 3, soft mixed 2, hard positional 1 |
| dyck_n8_L2 | 1.000 / 1.000 | 13/15/19 of 64 / 30/28/19 of 256 | L0: soft positional 5, uniform 1<br>L1: soft mixed 3, soft positional 2, hard positional 1 | L0: soft positional 3, soft mixed 2, uniform 1<br>L1: soft mixed 4, soft positional 1, hard salience 1 |
| dyck2_n8_L2 | 1.000 / 1.000 | 28/27/29 of 64 / 91/70/72 of 256 | L0: soft positional 4, soft address 2<br>L1: soft positional 4, soft mixed 2 | L0: soft positional 5, soft mixed 1<br>L1: soft mixed 4, soft positional 1, hard mixed 1 |
| flip_flop_n8_L2 | 1.000 / 1.000 | 16/9/14 of 64 / 42/40/23 of 256 | L0: soft mixed 2, hard positional 2, soft positional 2<br>L1: soft match 3, hard positional 1, soft positional 1, soft mixed 1 | L0: soft mixed 3, soft positional 2, soft last/first 1<br>L1: soft mixed 2, hard positional 1, hard salience 1, soft positional 1, hard mixed 1 |
| since_zero_n8_L2 | 1.000 / 1.000 | 24/34/36 of 64 / 57/90/86 of 256 | L0: soft positional 2, hard positional 2, soft mixed 1, soft last/first 1<br>L1: soft mixed 5, hard positional 1 | L0: soft positional 3, soft mixed 2, hard positional 1<br>L1: soft mixed 4, soft positional 1, hard positional 1 |

| kind | heads |
|---|---|
| soft positional | 143 |
| uniform | 134 |
| soft mixed | 122 |
| hard address | 104 |
| soft salience | 48 |
| hard positional | 45 |
| soft address | 35 |
| soft similarity | 31 |
| soft value table | 29 |
| soft match | 28 |
| hard salience | 16 |
| hard mixed | 15 |
| soft comparison | 6 |
| soft last/first | 4 |
| hard match | 3 |
| hard value table | 2 |
| soft match + salience | 2 |
| hard address + positional | 1 |

## The batch 2 table

From `tga-algzoo census table --batches 2`, as above. Entries ending in `_c` are the causal arm.

| entry | score s / l | circuit units s / l | heads, d 32 | heads, d 8 |
|---|---|---|---|---|
| hop3_n8_L2 | 0.993–1.000 / 1.000 | 48/57/64 of 64 / 55/62/48 of 256 | L0: hard address 3, uniform 2, soft address 1<br>L1: hard address 5, soft mixed 1 | L0: hard address 4, hard mixed 1, soft address + value table 1<br>L1: hard address 4, soft mixed 1, hard mixed 1 |
| hop5_n8_L3 | 0.843–0.999 / 1.000 | 96/88/96 of 96 / 74/103/77 of 384 | L0: hard address 4, uniform 2<br>L1: hard address 3, soft mixed 1, uniform 1, soft value table 1<br>L2: soft address 4, hard address 2 | L0: hard address 6<br>L1: hard address 5, soft mixed 1<br>L2: soft mixed 4, hard address 1, hard mixed 1 |
| hop6_n8_L3 | 0.864–0.926 / 1.000 | 93/94/93 of 96 / 83/89/110 of 384 | L0: hard address 3, uniform 3<br>L1: hard address 4, soft positional 1, uniform 1<br>L2: hard address 6 | L0: hard address 5, soft address 1<br>L1: hard address 5, soft mixed 1<br>L2: soft mixed 6 |
| hop7_n8_L3 | 0.853–0.868 / 1.000 | 93/93/93 of 96 / 67/62/69 of 384 | L0: hard address 3, uniform 3<br>L1: uniform 3, hard address 3<br>L2: hard address 6 | L0: hard address 4, soft address 2<br>L1: hard address 3, hard mixed 2, soft mixed 1<br>L2: soft mixed 6 |
| prev_same_n8_L2 | 1.000 / 1.000 | 28/25/27 of 64 / 52/45/44 of 256 | L0: soft match 4, soft mixed 1, uniform 1<br>L1: soft mixed 3, soft match 2, soft positional 1 | L0: soft match 4, soft mixed 1, soft positional 1<br>L1: soft value table 2, soft mixed 2, soft match 2 |
| nearest_smaller_n6_L3 | 0.999 / 1.000 | 45/48/46 of 96 / 141/130/133 of 384 | L0: soft similarity 3, soft positional 2, soft salience 1<br>L1: hard similarity 2, soft similarity 2, soft comparison 1, soft mixed 1<br>L2: hard positional 3, soft positional 2, soft match 1 | L0: soft positional 2, soft similarity 2, hard positional 1, soft comparison 1<br>L1: soft positional 2, soft similarity 2, soft mixed 1, soft comparison 1<br>L2: soft positional 3, soft mixed 2, soft match 1 |
| kth_one_n8_L2 | 1.000 / 1.000 | 38/34/30 of 64 / 45/41/68 of 256 | L0: uniform 3, soft positional 3<br>L1: soft positional 3, soft address 1, hard positional 1, soft mixed 1 | L0: uniform 4, soft mixed 2<br>L1: soft positional 3, soft mixed 2, soft salience 1 |
| window_argmax_n8_L2 | 0.999 / 1.000 | 43/39/36 of 64 / 41/63/57 of 256 | L0: hard positional 5, soft positional 1<br>L1: hard positional 3, soft positional 2, hard address 1 | L0: hard positional 6<br>L1: soft positional 3, soft mixed 2, hard positional 1 |
| rank_n6_L2 | 0.999 / 1.000 | 44/41/43 of 64 / 100/103/66 of 256 | L0: soft similarity 6<br>L1: soft positional 3, hard match 3 | L0: soft similarity 5, uniform 1<br>L1: hard match 2, soft similarity 2, uniform 1, soft match 1 |
| greater_before_n6_L2 | 0.999 / 1.000 | 49/43/45 of 64 / 89/106/101 of 256 | L0: soft similarity 4, soft comparison 2<br>L1: soft positional 5, hard positional 1 | L0: soft similarity 4, uniform 1, soft comparison 1<br>L1: hard match 3, soft positional 2, soft similarity 1 |
| inversions_n6_L2 | 0.826–0.851 / 0.978–0.988 | 62/63/63 of 64 / 166/209/179 of 256 | L0: soft mixed 2, soft similarity 2, soft positional 1, soft comparison 1<br>L1: uniform 3, soft salience 1, soft mixed 1, soft match 1 | L0: soft similarity 3, soft mixed 2, soft positional 1<br>L1: soft positional 3, uniform 2, soft similarity 1 |
| dyck2_n8_L3 | 1.000 / 1.000 | 39/30/32 of 96 / 91/93/84 of 384 | L0: soft positional 5, hard positional 1<br>L1: soft mixed 5, soft positional 1<br>L2: soft mixed 4, soft positional 2 | L0: soft positional 4, soft mixed 2<br>L1: soft mixed 3, soft positional 2, soft address 1<br>L2: soft mixed 3, soft positional 2, hard positional 1 |
| prefix_count_n8_L2_c | 1.000 / 1.000 | 23/13/20 of 64 / 35/51/25 of 256 | L0: uniform 5, soft mixed 1<br>L1: soft salience 4, soft positional 1, soft match 1 | L0: uniform 5, soft positional 1<br>L1: uniform 2, soft salience 2, soft last/first 1, soft positional 1 |
| prefix_parity_n8_L2_c | 1.000 / 1.000 | 31/28/40 of 64 / 74/41/39 of 256 | L0: soft mixed 2, uniform 2, soft comparison 2<br>L1: soft mixed 2, soft salience 2, hard mixed 1, hard last/first 1 | L0: uniform 4, soft mixed 1, soft match 1<br>L1: soft positional 4, soft mixed 2 |
| count_prev_n6_L2_c | 1.000 / 1.000 | 16/15/13 of 64 / 28/45/28 of 256 | L0: uniform 6<br>L1: soft positional 4, hard positional 2 | L0: uniform 5, soft value table 1<br>L1: uniform 6 |
| flip_flop_n8_L2_c | 1.000 / 1.000 | 18/6/9 of 64 / 64/39/41 of 256 | L0: hard last/first 3, soft positional 3<br>L1: soft match 5, soft salience 1 | L0: soft value table 2, uniform 2, soft salience 1, hard last/first 1<br>L1: soft match 2, soft salience 1, uniform 1, hard last/first 1, soft value table 1 |
| since_zero_n8_L2_c | 1.000 / 1.000 | 21/24/18 of 64 / 69/75/80 of 256 | L0: soft mixed 3, soft last/first 2, soft positional 1<br>L1: soft mixed 6 | L0: soft last/first 3, soft mixed 2, soft positional 1<br>L1: soft positional 2, soft mixed 2, soft last/first 1, hard last/first 1 |
| dyck_n8_L2_c | 1.000 / 1.000 | 8/14/9 of 64 / 17/11/39 of 256 | L0: uniform 2, soft comparison 2, soft salience 1, soft last/first 1<br>L1: soft salience 5, uniform 1 | L0: uniform 3, soft comparison 2, soft mixed 1<br>L1: soft salience 5, soft positional 1 |
| dyck2_n8_L2_c | 1.000 / 1.000 | 19/13/18 of 64 / 55/66/60 of 256 | L0: uniform 3, soft value table 1, soft positional 1, soft address 1<br>L1: soft salience 5, soft mixed 1 | L0: uniform 2, soft value table 2, soft match 1, soft positional 1<br>L1: soft salience 4, soft mixed 1, uniform 1 |
| dyck2_n8_L3_c | 1.000 / 1.000 | 20/21/26 of 96 / 56/66/56 of 384 | L0: uniform 5, soft mixed 1<br>L1: soft match 3, soft value table 2, soft positional + value table 1<br>L2: soft match 3, soft salience 3 | L0: uniform 2, soft positional 1, soft value table 1, soft match 1, soft mixed 1<br>L1: uniform 3, soft mixed 2, soft value table 1<br>L2: soft salience 5, uniform 1 |
| induction_n6_L2_c | 1.000 / 1.000 | 20/26/19 of 64 / 60/61/32 of 256 | L0: hard positional 3, uniform 2, soft positional 1<br>L1: hard last/first 4, soft positional + salience 1, soft positional 1 | L0: hard positional 3, uniform 2, soft positional 1<br>L1: soft last/first 2, soft match 1, hard match + salience 1, soft mixed 1, hard match 1 |
| nearest_smaller_n6_L2_c | 0.998 / 1.000 | 38/40/42 of 64 / 74/80/105 of 256 | L0: soft comparison 4, hard positional 1, soft mixed 1<br>L1: hard positional 2, hard comparison 1, soft mixed 1, hard address 1, hard mixed 1 | L0: soft mixed 4, hard mixed 2<br>L1: soft mixed 2, hard positional 2, soft salience 1, hard mixed 1 |
| prev_same_n8_L2_c | 1.000 / 1.000 | 32/30/31 of 64 / 46/32/57 of 256 | L0: soft match 3, soft positional 2, uniform 1<br>L1: soft mixed 4, soft match 1, soft value table 1 | L0: soft match 3, soft positional 2, hard match 1<br>L1: soft match 4, soft mixed 2 |
| greater_before_n6_L2_c | 0.995 / 0.999 | 47/49/48 of 64 / 94/88/96 of 256 | L0: soft similarity 3, hard similarity 2, soft comparison 1<br>L1: soft similarity 2, soft mixed 2, hard match 1, hard similarity 1 | L0: soft similarity 5, hard similarity 1<br>L1: soft similarity 2, hard similarity 2, hard comparison 1, soft match 1 |

| kind | heads |
|---|---|
| soft mixed | 107 |
| uniform | 97 |
| soft positional | 89 |
| hard address | 81 |
| soft similarity | 49 |
| soft match | 46 |
| soft salience | 43 |
| hard positional | 36 |
| soft comparison | 18 |
| soft value table | 15 |
| soft address | 11 |
| hard match | 11 |
| hard last/first | 11 |
| hard mixed | 10 |
| soft last/first | 10 |
| hard similarity | 8 |
| hard comparison | 2 |
| soft address + value table | 1 |
| soft positional + value table | 1 |
| hard match + salience | 1 |
| soft positional + salience | 1 |
