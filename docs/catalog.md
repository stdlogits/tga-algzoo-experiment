# The catalog: shrdlu forms and the etaoin patterns that compute them (draft)

A first draft, from census batches 1 and 2 ([census.md](census.md)). A second read by Gemini corrected its
account of channel counts, kernels and scale. Four hand-built listings check the entries for `last` and for
reductions over values ([catalog/](catalog/), run by `tests/test_catalog.py`). The compiler and
decompiler built from it are in [compiler.md](compiler.md), and entries marked *compiled* are
where the compiler found something cheaper.

[Part 1](#part-1-what-one-unit-can-say) says what a single unit can say, and [part
2](#part-2-how-units-add-up-to-a-form) how units add up. For each shrdlu form ([shrdlu.md](shrdlu.md)),
part 2 gives the etaoin patterns ([etaoin.md](etaoin.md)) that compute it. The compiler takes the pattern with the fewest units,
while the decompiler has to recognize every pattern training uses, dearer ones included
([shrdlu.md](shrdlu.md)). An entry gives:

- the pattern's units and what they read and write;
- its free parameters;
- its cost in layers, QK channels, OV units, MLP units and slots;
- what trained models do, especially where they do something other than the pattern.

Each entry is marked *checked* (a hand-built listing computes the form exactly), *trained* (the
census shows trained models doing it), *compiled* (the compiler emits it, exact on every input
tried), or *proposed* (none of these yet).

## Part 1: what one unit can say

The compiler starts from a form and looks for units. The decompiler starts from units and looks for a
form, so this part goes the other way round. Every unit is a product, and each side of it depends on what
one token holds.

| unit | says | nearest shrdlu |
|---|---|---|
| QK channel | something about the query × something about the key, added to the head's score | a piece of `=`, `<` or a score |
| OV unit | if something is true of the query, bring the average of one thing | `(* (below a b) (average j e))` |
| MLP unit | how far something is past a threshold, times a value | `(* (max 0 (- a b)) c)` |

A side is a list of numbers, one for each state a token can be in. We call it a code. Two things to know
about sides, from the census models:

- **They often mix two variables.** Before its nonlinearity a side is a sum of one-variable parts about
  half the time (R² over .9 for 51 to 58% of layer 1's sides, median .91). One variable alone settles 13 to
  33% of them, and two settle 56 to 77%.
- **The code is the listing's business.** Which channel stands for which value is arbitrary, and it
  drops out of the program: `(= j (x i))` is true whichever way the values are shared out.

### Codes

A shrdlu stream sits in the residual in some encoding, and a pattern reads and writes
particular encodings.

| encoding | slots | made by | good for |
|---|---|---|---|
| scalar (a count, a position, a rank, a depth) | 1 | a linear read; a uniform head's mean | sums, kernels, the readout's `2c·s − c²` |
| one-hot (token values; learned positions act alike) | V | the embedding | equality, pointers, any table; fixed key norms |
| value-indexed (a scalar per value, as a histogram) | V | a uniform head over a one-hot, with V OV units | counts and existence by value |
| thermometer, [x < c] for each c | V − 1 | a linear read of a one-hot, free | orders, on the key side |
| Fourier, cos and sin of the value at a few frequencies | 2 per frequency | the embedding (modadd) | modular arithmetic |

Conversions:

- One-hot to scalar or thermometer is free: a read.
- Scalar to a ramp is one MLP unit: silu(A(s − t + 1)) is about 0 for whole numbers s < t, then A,
  2A, 3A, … from s = t. That is enough to rule something out. (The listings shift by ½ instead of
  1, which leaves room for rounding.)
- Scalar to an indicator `[s ≥ t]` is two units, the ramp from t less the ramp from t + 1. It is one
  unit when s never goes past t (or, for `[s < t]`, never below t − 1), since the ramp is then a
  flag. `last`'s default and `any` are both this case.
- Scalar to one-hot is about one unit per value, since neighbouring values share their ramps.
- A product of two streams is one SwiGLU unit, silu(a)·b, with a held in silu's linear range.

RMSNorm divides every read by the residual's RMS. A large constant slot keeps that RMS nearly
fixed, so a read can recover a slot's value. The hand-built listings set (d 0) to about 100·√d
(400 in 16 slots), so `(* 100 (d s))` reads slot s and (d 0) itself reads as √d. This holds while the other slots
stay small: a position of 50 would drift the reads enough to break the listings' MLP unit.

The norm can also do work. With no constant slot, a token is divided by its own size, so the size of its
place vector sets how much it counts in an even average. If the sizes fall by 3 from place to place, each
token outweighs all the earlier ones, and the average is a hard `last` with no QK channel.
[`flip_flop`](catalog/flip_flop.etaoin) is one unit this way, where the compiler spends an MLP unit on the
growing value. *Checked* on 8 tokens, and small trained models find it with sizes that halve
([compiler.md](compiler.md#training-below-the-compilers-size)). It costs range, 3ⁿ⁻¹ for n tokens, so it
suits short inputs.

## Part 2: how units add up to a form

A head's score is the sum of its channels, so a condition is recognized by how the codes on the two
sides go together:

| the two sides | the head looks where |
|---|---|
| the same code, of a on the query's side and b on the key's | `(= a b)`, or the nearest b if the code is smooth |
| the same code, but one side is moved or turned round | `(= (- a 1) b)`, `(= (- n 1 a) b)` |
| a one-hot of a, and a "less than" code of b | `(< b a)` |
| nothing on the query's side | b alone decides: `(maximum j b)`, or `(= b c)` |
| two of these, added | both hold, `(& p q)`; a small one on j breaks ties, as `last` does |
| nothing on either side | every key, evenly: `average`, `sum`, `count` |

In the strongest layer 0 head of the hop models, the two sides' codes correlate at .93 at d 32 and .90 at
d 8 (medians), and at .94 to .98 in reverse. An `|` has no such reading, because scores add and don't
take the larger.

### What a head costs

This section is our synthesis. It accounts for much of what the census found.

#### The rank of its logit table

A head's logit between query i and key j is Σ_c γ_c q̂_c(i) k̂_c(j) / √D. That is a sum of D
products, each a feature of the query times a feature of the key. A condition or score a binder
states is a table over (query, key), and its rank r sets how many QK channels it needs, plus a
little:

- **The norm.** q̂ and k̂ are each normalized over the head's channels, so a lone active channel
  normalizes to ±√D and carries nothing. A table of rank r needs about r + 1 channels, and the
  extra one also has to keep every key's norm the same, or the norm distorts the table. One-hot
  features keep a key's norm fixed by themselves. A thermometer needs a channel that tops it up.
- **Signs.** Each feature comes out of silu, so before the norm it is at least −0.28, and only γ
  carries a sign. A term that depends on the query alone is free, since the softmax ignores it,
  so shifting features to be positive leaves only key-only terms to cancel.
- **Exact or peaked.** A table must be exact where several keys have to tie: an average over the
  keys that meet a condition, or the matches `last` chooses among by recency. A selection that
  only needs its one key on top can use a peaked kernel instead. Equality, a pointer or a fixed
  position map then costs a few channels, not V or n, but its margin shrinks as the codes crowd
  together. The exact table's margin doesn't depend on V.
- **Kernels come from the norm.** Normalized features lie on a sphere, where q̂·k̂ = D − ½|q̂ −
  k̂|². So any curve of two or three normalized features of a value is a similarity kernel in that
  value, smooth at its peak. That is the cheapest thing a head can say about two continuous values.

On discrete inputs held one-hot, a feature before the norm can be any function of the value from
−0.28 up, since a linear read of a one-hot takes any value per token. On continuous inputs the
features are silu ramps of the value, so a table is approximate unless it is smooth.

| condition or score | exact table | rank | in trained models |
|---|---|---|---|
| none: `(average j e)` | constant | 0 | uniform heads: every histogram, mean and prefix mean |
| the key alone: `(maximum j (s j))` | rank 1 | 1 | argmax's salience head; median's pick by rank |
| a fixed position map, j = π(i) | a permutation | n | reverse; the previous-token head |
| a pointer, j = x_i | [j = x_i] | n | every hop head, hard |
| recency plus a key-only flag | rank 2 | 2 | flip_flop's hard `last` under the mask |
| equal values, x_j = x_i | identity | V | induction; prev_same's match heads |
| an order, x_j < x_i, discrete | triangular | V − 1 | on two values only, where it is a value table |
| an order, x_j < x_i, continuous | a step in x_j − x_i | not finite; one per bin | soft heads only (fit 0.3 to 0.65 in 2nd_argmax, greater_before, nearest_smaller) |
| a similarity kernel in x_j − x_i | smooth | 2 or 3 features on the sphere | the usual head in comparison tasks |
| j ≤ i, no mask | a triangular step | n − 1 | prefix tasks spend positional heads |
| j ≤ i, under the mask | free | 0 | the causal arm's uniform prefix heads |

This accounts for several census findings. Comparisons stay similarity kernels because a kernel
is a few channels where an order is a step. The causal mask matters because it makes j ≤ i free,
where the unmasked step is rank n − 1. And argmax is one head where median is two layers: a
key-only score is rank 1, but a rank has to be computed first.

#### Scale

A head is hard when its top logit beats the rest by enough. TGA normalizes q and k, so `|logit| ≤
max_c |γ_c| · √D`, and a head's logit range is bought with its gains.

The 708 heads of the census's d 32 models span a median of 3.7 logits per query (90th
percentile 11), and their largest gains are 2.5 at the median and 18 at most. The widest spans,
up to 46, are selections by a continuous score (argmax, 2nd_argmax, greater_before).

That range is enough for `last` over a condition that reads the query, at n = 8. The checked
listings below do it in one head with no gain above 18, and span a median of 24 to 27 logits.
Trained prev_same heads, which do the same task softly, have gains of at most 3.3 and spans of at
most 8. So TGA's cap is not what keeps them soft. Our reading, not checked: training has no
reason to grow the gains, since a soft head decoded downstream already gets every answer right.
The span `last` needs still grows with n, about 2nδ for δ logits per recency step, so the cap
would bind on longer sequences. Either way a soft head is worth hardening (raising its γ) before
deciding it computes something else.

### Entries

#### Per-position arithmetic

`+ - * / % abs = != < > & | ! max min avg if cond sq sqrt exp log near below above` at one position: the MLP of the layer whose attention
produced the inputs.

- Any function of a one-hot stream, `%` and `abs` included, is free: a read.
- A sum, an `avg`, and a product or division by a constant are free: reads. A product of two streams
  is one unit, and a comparison one or two, as above.
- A square root is cheap to approximate, like any smooth function of one or two streams: a one-layer
  model with no MLP units leaves 0.01% of the variance of √|x| unexplained. *Trained*, as a probe; no
  exact listing.
- `(sq s)` is a product, one unit.
- `(below a b)` is what an OV unit's gate computes, the sigmoid of a read, so masking a head's output
  by one is free. It is exact while the residual's norm holds still. *Trained*, as a probe: with no
  MLP units a one-layer model leaves under 0.01% unexplained.
- Dividing by a stream has no cheap exact pattern: the MLP has to make 1/b, about a unit per value of b,
  then multiply. A total over a count is better said as `average`, which is what a head computes.
  *Proposed.*
- `(abs s)` is one unit and a read, 2·silu(As)/A − s, which is |s| for whole numbers. *Proposed.*
- `(% s p)` for a scalar s in 0 to 2p − 1 is s − p·[s ≥ p], an indicator, so two units.
  *Proposed.* modadd does it another way, on a Fourier embedding with nearly every unit (59 to 61
  of 64 at d 8). *Trained.*

#### Gathers, `(s e)`

- **A fixed offset or permutation**, `(s (- i 1))` or `(s (- n 1 i))`: one hard positional head.
  Its OV units carry s, one unit per slot of s's encoding. reverse does it in every model (0.97 to
  1.00), and induction's first layer has the previous-token head. *Trained.*
- **A pointer**, `(s (x i))`: one hard address head, query x_i against key position. Every hop and
  longest_cycle model has these, with all their attention on one key. *Trained.* Any equality of
  two discrete values takes 2 channels when only the matching key has to win: put the values on a
  quarter circle, and q̂·k̂ is largest where they agree. *Compiled*, up to 10 values.
- **A computed index**, `(s (% (+ i (x 0)) n))`: fetch what the index needs (a head on j = 0),
  form the index (an MLP, or a QK channel per combination), then gather by address. rotate does
  this in two hard heads. *Trained.*

#### `repeat` over gathers

`(repeat k (p (each i i)) (each i (p (x i))))` is a chase of k steps. Each layer holds a register
of powers x, x², … at every token. The next layer gathers at one held power x^a(i) and reads x^b
there, giving x^(a+b). So k steps take ⌈log₂ k⌉ layers, with one address head per power the chain
needs. Any addition chain for k works. Trained models choose one per seed, and sometimes two in
one layer. Width bounds it: a token must hold its powers, and at d 8 chases past four steps fail.
*Trained* (hop2 to hop8). This covers pure pointer powers. A `repeat` whose step also combines
values, as longest_cycle's `(min (m i) (m (x i)))`, is not read yet.

#### Reductions with no condition, `(average j e)`, `(count j p)`, `(sum j e)`

One uniform head, with no QK channels. Its OV writes the mean of e. Over a one-hot, V OV units
write the whole histogram at every token. A count is n times a mean, and n is fixed, so the
factor folds into the reader. `(each i (count j (= (x j) (x i))))` reads its own value's entry
from the histogram. Every layer 0 head in hist, mode, majority and sort is near-uniform.
*Trained.* (etaoin.md's hist listing is this pattern.) The reading costs MLP units, and a gate can
do it instead: one OV unit per value, open only where the query holds that value, all writing the
same slot. So hist is V OV units and nothing else. *Compiled.*

Other means, and `(prod j e)` for positive e, are the same head with a function on each side: average
log e, then take exp. On a one-hot stream the first function is free, a read. A product of mixed signs
also needs the parity of the negatives, and one that can be 0 needs an `any`. *Proposed:* one-layer
models learn all of these closely (census.md), but we haven't read how.

#### Reductions over a prefix, `(sum (j (<= j i)) e)`

- **Under the mask:** one uniform head gives the prefix mean, and the sum is (i + 1) times it,
  one MLP product with the position. prefix_count and count_prev under the mask have uniform layer
  0 heads; prefix_count's layer 1 then attends by the running count. *Trained.*
- **Without the mask:** j ≤ i is a step of rank n − 1 if hard. Trained models use soft positional
  heads instead (`j-i`, fit up to 0.95) and recover the count from the position. *Trained.*

#### Counts with a condition that reads the query, `(count j (< (x j) (x i)))`

- **Discrete:** a histogram, then an MLP. The count is Σ_v hist[v]·[v < x_i], a sum of products
  of the histogram with the thermometer of the token's own value: one uniform head, V OV units,
  up to V MLP units. sort with four or six values reads its answer from the histogram and the
  position. *Trained*, as a pattern; the sum of products is not traced.
- **Continuous:** similarity heads, then an MLP. rank, 2nd_argmax, argmedian and median all
  start with kernel heads, and layer 0's MLP units carry the rank (correlation ratio 0.6 to 0.92).
  *Trained.* The rank is built in three steps, each sharper than the last. The shares are of the
  rank's variance, by a linear read, in the rank models:
  - **The token's own value** gives 0.71: a high value usually ranks high.
  - **Averages of S-shaped curves.** Each OV unit's value is a smooth step in x_j, at its own
    threshold, and its gate opens on one side of a threshold in x_i. Averaged evenly over the
    tokens, that is a soft count of how many lie above a few fixed points, and it brings the share
    to 0.91 or 0.92.
  - **Attention near the query's own value** moves that count to where it matters, for 0.97. Five of
    the six rank models split this between a narrow head (mean distance to the keys it weighs 0.19 to
    0.28, where even attention gives 1.13) and a broad one (0.78 to 0.88). Most argsort and
    argmedian models do too.

  Moving a token's nearest neighbour to its other side should move its rank by 1. How far the rank held
  after layer 0 moves through each head, averaged over the six rank models:

  | gap to the neighbour | under .03 | .03 to .1 | .1 to .3 | .3 to .7 | over .7 |
  |---|---|---|---|---|---|
  | narrow head | .10 | .41 | .65 | .41 | .34 |
  | broad head | .04 | .15 | .38 | .64 | .79 |

  So layer 0 can't separate values closer than about 0.03. Layer 1 compares again: for those
  neighbours, 61% of the push toward the new answer comes from layer 1 seeing the neighbour's own
  value.

#### Reductions over values, `(minimum (v values p) v)`, `(count (v values) p)`

A value binder adds no head. Its variable v becomes one slot per value.

- **The inner count.** A count over positions that mentions v but not i is one uniform head with an
  OV unit per value: `(count j (= (x j) v))` is the histogram, and `(count j (<= (x j) v))` the
  cumulative histogram, since a thermometer is a free read of a one-hot.
- **The reduction over v** runs in the same layer's MLP and the readout. `minimum` needs only a ramp
  per value, to rule out the values that fail p, and the readout takes the smallest one left.
  `count` needs an indicator per value, and the readout reads their sum.

*Checked* on 6 values and 6 positions, exact on all 46,656 inputs, in float64 and as assembled
float32 models. Each is one layer with one uniform head:

- [`sort`](catalog/sort.etaoin): `(each i (minimum (v values (< i (count j (<= (x j) v)))) v))`, in
  5 OV units and 5 MLP units (the largest value always qualifies, so it needs neither);
- [`count_distinct`](catalog/count_distinct.etaoin): `(count (v values) (any j (= (x j) v)))`, in 6
  OV units and 6 MLP units.

sort's head and MLP:

```scheme
(L 0 attn
  (h 0                                ; no QK channels: every token gets 1/6
    ; c_v, how many tokens are at or below v: the mean of [x_j <= v], times n
    (ov 0 (* 5 (d 0)) (* 100 (d 1)) (* 6 (d 8)))
    (ov 1 (* 5 (d 0)) (+ (* 100 (d 1)) (* 100 (d 2))) (* 6 (d 9)))
    ...))

(L 0 mlp
  ; late_v: 0 if c_v > i, else at least 1. A ramp is enough, since it only has to rule v out
  (mlp 0 (+ (* 2000 (d 7)) (* -2000 (d 8)) (* 2.358 (d 0))) (* 0.0236 (d 0)) (d 13))
  (mlp 1 (+ (* 2000 (d 7)) (* -2000 (d 9)) (* 2.358 (d 0))) (* 0.0236 (d 0)) (d 14))
  ...)
```

When the reduction is the answer itself, the readout can do the MLP's part: sort is V − 1 OV units
and nothing else, up to 9 values. *Compiled.*

Trained models take the first step the same way: in sort, mode and majority every layer 0 head is
near-uniform, and sort with four or six values reads its answer from the histogram and the
position. The rest differs more. mode's layer 1 looks for a token holding the most common value,
and count_distinct spends a soft head per value. *Trained*, for the histogram.

Only when v decides which position is attended, as in `(last (j (= (x j) v)) e d)`, does it cost a
head per value.

#### Selection by a key-only score, `(maximum j e)`, `(find (j (= (x j) (maximum k (x k)))))`

One hard head whose key feature is the score, with a second channel for the norm. OV carries e
or the position. argmax does this (salience 0.97). Selections that read out at the last token
(2nd_argmax, argmedian, median) end the same way: the query is fixed, so a pick by the key's rank
is key-only. Hardness needs the score's gaps times γ to be several logits, so continuous near-ties
are where it fails. *Trained.*

#### Selection by a condition that reads the query, `(the (j p) e)`, `(find (j p))`

One head whose table is p's. argsort's gather by rank, `(find (j (= (rank j) i)))` at every token,
compares a scalar with a position: a peaked kernel on rank_j − i, or n channels once the rank is
one-hot. argsort ends in a hard head at `j = answer` (0.8 to 0.99). sort with nine values has a
soft one at `x_j = answer` (0.66). *Trained.*

With several matches the head splits evenly between them. With none it goes to the closest, or, if
the condition is an equality of one-hots, spreads over every key. shrdlu's `the` and `find` mean
the same ([shrdlu.md](shrdlu.md)).

#### `last` and `first`

`(last (j p) e d)`: one head scoring keys by a bonus B for p plus a recency ramp, with B larger
than the ramp's whole range. Every key that meets p has to get the same bonus, so p's table must
be exact. `first` is the same with the ramp falling.

- **The default.** Under the mask the query always sees itself. Give it a logit below every match
  and above every non-match. Then it is chosen exactly when nothing matches, and one MLP unit maps
  "found = own position" to d. This needs p(i, i) to be false, as for `x_j < x_i`. Where p(i, i)
  can hold (a key-only flag; induction's `x_(j-1) = x_i`), "found = own position" is ambiguous, and
  the default is `found = i and not p(i, i)`, a unit or two more.
- **p on the key alone, under the mask:** the flag, the ramp, and a channel for the norm.
  flip_flop under the mask has one hard head of this kind in every seed (fit 0.78 to 0.91).
  *Trained.*
- **Soft.** Average over every match with a small tilt toward the later ones, and tell the answers apart
  by where the average lands. A tilt of 1 to 2 logits a step separates every latest match at n = 8,
  for 7 to 14 logits in total. An 8-unit prev_same model does this and is right on every input
  ([compiler.md](compiler.md#models-grown-small)). *Trained*; the compiler doesn't emit it.
- **p on the key alone, no mask:** j ≤ i adds a step. Trained models build it softly, a recency
  score plus a bonus for the flag, about half the attention on the latest. *Trained.*
- **p reads the query, discrete values, under the mask:** p's channels, two for recency (a pair on
  a quarter circle, which keeps the key's norm fixed), and one to top up the norm if p's features
  don't. A strict j < i adds n channels for `[j = i]`, since the mask lets the query see itself.
  *Checked* on 4 values and 8 positions:
  - `nearest_smaller` in 6 channels and `prev_same` in 14, each one layer with one head, one OV
    unit and one MLP unit;
  - exact on all 65,536 inputs, in float64 and as an assembled float32 model;
  - no gain above 18 (a trained head's largest), and median top attention 0.994 and 0.999 (at
    least 0.92 and 0.88).

  The census's prev_same is the like-for-like case: trained at d 32 with two layers, with or
  without the mask, it uses a soft match plus recency instead. The census's nearest_smaller is
  continuous, so it is not.
- **p reads the query, continuous values:** an order is a step in x_j − x_i, so it needs bins.
  Proposed: bin in an earlier layer's MLP, then the discrete pattern.
- **Induction**, `(last (j (& (<= j i) (= (prev j) (x i)))) (x j) none)`: a previous-token head,
  then the pattern above on prev. Under the mask at d 32 it is the textbook pair in every seed.
  *Trained.*

The checked head for `nearest_smaller`, from [catalog/nearest_smaller.etaoin](catalog/nearest_smaller.etaoin).
Slots 1 to 4 hold the value one-hot and 8 to 15 the position one-hot. `(* 1000 (d s))` reads 10.

```scheme
(L 0 attn
  (h 0
    ; x_j < x_i: the query's value one-hot against the key's thermometer
    (qk 0 (* 1000 (d 2)) (* 1000 (d 1)) 18)
    (qk 1 (* 1000 (d 3)) (+ (* 1000 (d 1)) (* 1000 (d 2))) 18)
    (qk 2 (* 1000 (d 4)) (+ (* 1000 (d 1)) (* 1000 (d 2)) (* 1000 (d 3))) 18)
    ; no query: tops up the key's norm, so it is the same for every value
    (qk 3 0 (+ (* 1000 (d 2)) (* 1414 (d 3)) (* 1732 (d 4))) 0)
    ; recency: the key's position on a quarter circle, scored sin θ − cos θ
    (qk 4 (* 1.26 (d 0)) (+ (* 1000 (d 8)) (* 975 (d 9)) (* 901 (d 10)) (* 782 (d 11)) (* 625 (d 12)) (* 439 (d 13)) (* 242 (d 14))) -12.5)
    (qk 5 (* 1.26 (d 0)) (+ (* 242 (d 9)) (* 439 (d 10)) (* 625 (d 11)) (* 782 (d 12)) (* 901 (d 13)) (* 975 (d 14)) (* 1000 (d 15))) 12.5)
    ; carry the chosen key's position
    (ov 0 (* 5 (d 0)) (* 100 (d 5)) (d 6))))
```

#### A bounded stack

shrdlu needs no stack form. Brackets match by depth, a prefix sum: the partner of a closing
bracket is the latest earlier key one level up. That is `last` with p on `depth_j − depth_i`.
dyck2 under the mask does this in layer 1 of every seed, after uniform layer 0 heads (fit on
depth_j − depth_i 0.39 to 0.58; 0.47 to 0.65 of the attention on the partner at closes). This is
the construction of Yao et al. (2021) for bounded-depth Dyck languages. *Trained.*

#### Existence, `(any j p)`, `(all j p)`

`any` is a count above 0. For p on a value, the census shows one soft salience head per value
(count_distinct: each head puts half or more of its attention on its value). *Trained.* A
histogram and one MLP unit per value do the same with one head. *Checked*, as above.

#### Soft attention, `(average-by j s e)`

This is what a head computes, with s its logit table. A similarity kernel is a score of
`(near (x j) (x i))` times a number, 2 or 3 features on the sphere. Most trained heads are soft, and the census
fits their attention as a softmax of named features. A soft head puts weight on keys its hard
limit would ignore, so it reads as `average-by` unless hardening it keeps agreement. *Trained.*

#### The readout

A scalar s becomes classes by logits 2c·s − c² + const, which peaks at c = s: one read per class,
no units. A one-hot needs only the identity, and a flag or a ramp subtracts a large term.
*Checked* in the listings.

#### Layers and width

- An attention step whose inputs are ready runs in the next attention sublayer. Arithmetic on
  its output runs in the same layer's MLP.
- Independent subterms run side by side as heads in one layer.
- So a program's depth is the longest chain of attention steps, and its width is the slots its
  streams hold at once.
- Trained models sometimes leave a spare layer idle (hop4 given three layers) and duplicate heads
  (hop5's last layer).

## What training does that a compiler wouldn't

The decompiler and the simplifier have to read these as well as the patterns above.

- **Low gains:** soft `last`, `the` and existence heads, where the same head at a higher gain
  would be the pattern.
- **Similarity kernels for comparisons**, then an MLP, where the pattern would be an order head.
- **One head per value** for existence, where the pattern would be one histogram.
- **Positional heads for j ≤ i** without the mask.
- **A selection shared between heads.** In one hop2 model, one head follows the pointer for some
  token values and its neighbour for the rest, so neither head computes `(x (x i))` and the layer does.
- **A value shared between heads.** A head attends to the right key but is too narrow to carry all
  of its value, and the layer's other heads carry the rest.
- **Another decomposition:**
  - sort with few values reads the histogram and the position instead of gathering by rank;
  - window_argmax gathers by position and decides in an MLP;
  - narrow hop8 models step once per layer instead of doubling.
- **Duplicates and idle layers.**

## Open

- What count_distinct does with the values its heads don't cover.
- The stack, and a count with an order (`rank` on discrete values, which the compiler doesn't
  finish). The repeat chain compiles: hop8 on 8 values is 9 units in 3 layers.
- Whether a soft trained head hardens to its catalog pattern without losing agreement.
- Continuous orders: bins against kernels, and what the compiler should emit.
- What the forms still leave undecided is in [shrdlu.md](shrdlu.md)'s open list.
