# The catalog: shrdlu forms and the etaoin patterns that compute them (draft)

By a9lim and Claude, with a second read by Gemini that corrected the first draft's account of
channel counts, kernels and scale. A first draft, from census batches 1 and 2
([census.md](census.md)). Two entries are checked with hand-built listings
([catalog/](catalog/), run by `tests/test_catalog.py`). Nothing here is code yet.

For each shrdlu form ([shrdlu.md](shrdlu.md)), the catalog gives the etaoin patterns
([etaoin.md](etaoin.md)) that compute it. The compiler will emit one pattern per form, the
simplifier will snap a trained listing's units onto patterns, and the decompiler will read
patterns back as forms. An entry gives:

- the pattern's units and what they read and write;
- its free parameters;
- its cost in layers, QK channels, OV units, MLP units and slots;
- what trained models do, especially where they do something other than the pattern.

Each entry is marked *checked* (a hand-built listing computes the form exactly), *trained* (the
census shows trained models doing it), or *proposed* (neither yet).

## What a head costs

This section is our synthesis. It accounts for much of what the census found.

### The rank of its logit table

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
| none: `(avg j e)` | constant | 0 | uniform heads: every histogram, mean and prefix mean |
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

### Scale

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
would bind on longer sequences. Either way the simplifier should try hardening a soft head
(raising its γ) before deciding it computes something else.

## Encodings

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
- Scalar to an indicator `[s > t]` on integer values is one MLP unit: silu(A(s − t + ½)) is about
  A/2 or about 0.
- Scalar to one-hot is two or three MLP units per value.
- A product of two streams is one SwiGLU unit, silu(a)·b, with a held in silu's linear range.

RMSNorm divides every read by the residual's RMS. A large constant slot keeps that RMS nearly
fixed, so a read can recover a slot's value. The hand-built listings use (d 0) = 400 in 16 slots,
so `(* 100 (d s))` reads slot s and (d 0) itself reads as 4. This holds while the other slots
stay small: a position of 50 would drift the reads enough to break the listings' MLP unit.

## Entries

### Per-position arithmetic

`+ - * = < > max min if cond` at one position: the MLP of the layer whose attention produced the
inputs. Indicators and products are one unit each, as above. modadd uses nearly every unit (59 to
61 of 64 at d 8) on a Fourier embedding. *Trained.*

### Gathers, `(s e)`

- **A fixed offset or permutation**, `(s (- i 1))` or `(s (- n 1 i))`: one hard positional head.
  Its OV units carry s, one unit per slot of s's encoding. reverse does it in every model (0.97 to
  1.00), and induction's first layer has the previous-token head. *Trained.*
- **A pointer**, `(s (x i))`: one hard address head, query x_i against key position. Every hop and
  longest_cycle model has these, with all their attention on one key. *Trained.*
- **A computed index**, `(s (mod (+ i (x 0)) n))`: fetch what the index needs (a head on j = 0),
  form the index (an MLP, or a QK channel per combination), then gather by address. rotate does
  this in two hard heads. *Trained.*

### `iterate` over gathers

`(iterate k (p (each i i)) (each i (p (x i))))` is a chase of k steps. Each layer holds a register
of powers x, x², … at every token. The next layer gathers at one held power x^a(i) and reads x^b
there, giving x^(a+b). So k steps take ⌈log₂ k⌉ layers, with one address head per power the chain
needs. Any addition chain for k works. Trained models choose one per seed, and sometimes two in
one layer. Width bounds it: a token must hold its powers, and at d 8 chases past four steps fail.
*Trained* (hop2 to hop8). This covers pure pointer powers. An `iterate` whose step also combines
values, as longest_cycle's `(min (m i) (m (x i)))`, is not read yet.

### Reductions with no condition, `(avg j e)`, `(count j p)`, `(sum j e)`

One uniform head, with no QK channels. Its OV writes the mean of e. Over a one-hot, V OV units
write the whole histogram at every token. A count is n times a mean, and n is fixed, so the
factor folds into the reader. `(each i (count j (= (x j) (x i))))` reads its own value's entry
from the histogram. Every layer 0 head in hist, mode, majority and sort is near-uniform.
*Trained.* (etaoin.md's hist listing is this pattern.)

### Reductions over a prefix, `(sum (j (<= j i)) e)`

- **Under the mask:** one uniform head gives the prefix mean, and the sum is (i + 1) times it,
  one MLP product with the position. prefix_count and count_prev under the mask have uniform layer
  0 heads; prefix_count's layer 1 then attends by the running count. *Trained.*
- **Without the mask:** j ≤ i is a step of rank n − 1 if hard. Trained models use soft positional
  heads instead (`j-i`, fit up to 0.95) and recover the count from the position. *Trained.*

### Counts with a condition that reads the query, `(count j (< (x j) (x i)))`

- **Discrete:** a histogram, then an MLP. The count is Σ_v hist[v]·[v < x_i], a sum of products
  of the histogram with the thermometer of the token's own value: one uniform head, V OV units,
  up to V MLP units. sort with four or six values reads its answer from the histogram and the
  position. *Trained*, as a pattern; the sum of products is not traced.
- **Continuous:** similarity heads, then an MLP. rank, 2nd_argmax, argmedian and median all
  start with kernel heads, and layer 0's MLP units carry the rank (correlation ratio 0.6 to 0.92).
  How the kernel averages become a rank is not read. *Trained.*

### Selection by a key-only score, `(maximum j e)`, `(find (j (= (x j) (maximum k (x k)))))`

One hard head whose key feature is the score, with a second channel for the norm. OV carries e
or the position. argmax does this (salience 0.97). Selections that read out at the last token
(2nd_argmax, argmedian, median) end the same way: the query is fixed, so a pick by the key's rank
is key-only. Hardness needs the score's gaps times γ to be several logits, so continuous near-ties
are where it fails. *Trained.*

### Selection by a condition that reads the query, `(the (j p) e)`, `(find (j p))`

One head whose table is p's. argsort's gather by rank, `(find (j (= (rank j) i)))` at every token,
compares a scalar with a position: a peaked kernel on rank_j − i, or n channels once the rank is
one-hot. argsort ends in a hard head at `j = answer` (0.8 to 0.99). sort with nine values has a
soft one at `x_j = answer` (0.66). *Trained.*

### `last` and `first`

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
- **Induction**, `(last (j (and (<= j i) (= (prev j) (x i)))) (x j) none)`: a previous-token head,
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

### A bounded stack

shrdlu needs no stack form. Brackets match by depth, a prefix sum: the partner of a closing
bracket is the latest earlier key one level up. That is `last` with p on `depth_j − depth_i`.
dyck2 under the mask does this in layer 1 of every seed, after uniform layer 0 heads (fit on
depth_j − depth_i 0.39 to 0.58; 0.47 to 0.65 of the attention on the partner at closes). This is
the construction of Yao et al. (2021) for bounded-depth Dyck languages. *Trained.*

### Existence, `(any j p)`, `(all j p)`

`any` is a count above 0. For p on a value, the census shows one soft salience head per value
(count_distinct: each head puts half or more of its attention on its value). A histogram and an
MLP threshold would do the same with one head. *Trained.*

### Soft attention, `(avg-by j s e)`

This is what a head computes, with s its logit table. Most trained heads are soft, and the census
fits their attention as a softmax of named features. A soft head puts weight on keys its hard
limit would ignore, so it reads as `avg-by` unless hardening it keeps agreement. *Trained.*

### The readout

A scalar s becomes classes by logits 2c·s − c² + const, which peaks at c = s: one read per class,
no units. A one-hot needs only the identity, and a flag adds or subtracts a large term. *Checked*
in both listings.

### Layers and width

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
- **Another decomposition:**
  - sort with few values reads the histogram and the position instead of gathering by rank;
  - window_argmax gathers by position and decides in an MLP;
  - narrow hop8 models step once per layer instead of doubling.
- **Duplicates and idle layers.**

## For shrdlu

Proposals, for discussion.

- **Reductions over values.** The histogram is the first step of every aggregation, and a count
  with a value condition is a histogram plus an MLP. shrdlu can say neither briefly, because its
  binders range over positions. A binder over the input's values would let sort with few values be
  what the trained models compute: the smallest value whose count of values at or below it
  exceeds i.

  ```scheme
  (define (sort x)
    (each i (minimum (v values (< i (count j (<= (x j) v)))) v)))
  ```

  That is 13 nodes, against 31 for the rank sort, and it matches the task on every input tried.
  The inner count doesn't mention i, so it is computed once for every v, by one uniform head
  writing the cumulative histogram; the `minimum` over values is MLP work, with no gather. That
  makes it one layer, though it reads like two nested reductions. The binder `(v values p)` here
  is one choice of syntax. Another is an explicit histogram form, which makes the one head
  visible. Either way it needs a discrete, ordered alphabet.
- **`mod` and `abs`.** modadd's answer is `(mod (+ a b) p)`, and argoutlier's distance from the
  mean is an `abs`. Both are cheap per-position functions. `abs` does not describe a similarity
  kernel, though: a head's kernel is smooth at its peak, where `abs` has a kink. How shrdlu should
  write a kernel is open.
- **The mask is inferred.** A program whose binders all keep j ≤ i compiles to a causal listing,
  where prefix reductions and key-only `last` are cheap. A program that mixes prefix and global
  binders can't be causal.
- **Size against cost.** Node count prices `(< (x j) (x i))` and `(= (x j) (x i))` the same,
  while on continuous values the order costs bins and a kernel a few channels. The decompiler's
  search could rank programs by catalog cost, with node count breaking ties. That needs a cost
  that adds up layers, channels, units and slots, and it depends on how intermediate streams are
  encoded (a rank as a scalar or one-hot), which shrdlu's types don't say.
- **Still open from shrdlu.md:** what `the`, `find` and `maximum` give when nothing matches, and
  `iterate` over several streams.

## Open

- Trace how kernel averages become a rank (continuous counts), and what count_distinct does with
  the values its heads don't cover.
- Check the stack, the histogram count and the iterate chain with hand-built listings, as for `last`.
- Whether a soft trained head hardens to its catalog pattern without losing agreement: the
  simplifier's second phase, tried on prev_same and flip_flop.
- Continuous orders: bins against kernels, and what the compiler should emit.
