# Compiling any program, and lifting any model

[decompile.md](decompile.md) reads the AlgZoo twins with a decompiler built for them: it searches
a space of programs shaped by those tasks (counting, the top value, pointer walks), so it is
level 3, automatic for one family. This page covers two tools that assume only the architecture:

- `compile.py` writes any program of the language (`program.py`) into TGA weights with no
  training. That is level 4 for the language: any program, any task.
- `lift.py` reads any TGA model back into a program, sublayer by sublayer, with no hypothesis
  about its task. That is level 4 under conditions, set out below: the lift is exact when the
  model's heads are hard and its inputs discrete (or continuous with only their order mattering),
  and legible when the search finds short expressions for what each sublayer computes.

Both run on tasks beyond AlgZoo: `tasks.py` adds `hist`, `count_prev`, `sort`, `reverse`, `mode`,
`dyck`, `induction` and `argsort` (answers at every token for most of them), and `fuzz.py` draws
random programs over all of them.

```bash
tga-algzoo lift runs/<run>/checkpoint.pt --json lifted.json
```

## What a lift looks like

### A compiled program comes back in other words

The test suite's Dyck program:

```python
op = [count(x[k] == 0 and k <= i) for i in range(n)]
depth = [2 * op[i] - i - 1 for i in range(n)]
neg = [count(depth[k] < 0 and k <= i) for i in range(n)]
out = [0 if neg[i] > 0 else (2 if depth[i] == 0 else 1) for i in range(n)]
```

compiles into a two-layer model with d = 10 and 1,780 parameters. The rest of the program reads
`depth` only through its sign, so the compiler holds it as three classes. What the lifter reads off
the weights, exact on all 64 inputs (shortened: each count is a loop in the printed program):

```python
c00_x0 = [count(x[k] == 0 and k <= i) for i in range(n)]
m0 = [{...}[(c00_x0[i], i)] for i in range(n)]           # a 27-row table
c10_m00 = [count(m0[k] == 0 and k <= i) for i in range(n)]
m1 = [2 if c10_m00[i] == m0[i] - 2 else (c10_m00[i] > 0) for i in range(n)]
out = [2 if m1[i] == 0 else m1[i] - 1 for i in range(n)]
```

The first count is `op`. The table `m0` is the sign of the depth: class 0 holds every (openers,
position) pair whose depth `2 * c00_x0 - i - 1` is below zero, class 1 those at zero and class 2
those above. The second count is `neg`, read as a count of class 0. The last two lines are the
decision written as arithmetic: `m1` is 2 when the depth is positive and no token so far went
negative, otherwise whether one did, and `out` maps 2 to 1 (open), 1 to 0 (broken) and 0 to 2
(balanced).

### A random program, shorter than it was written

`fuzz.py`'s program 45 has six statements, three of which feed nothing:

```python
n1 = [count(x[k] == x[i]) for i in range(n)]
n2 = [count(x[k] == n1[i]) for i in range(n)]
...                                  # r3, g4, r5: unused
out6 = [n2[i] % 3 for i in range(n)]
```

The lifter reads it as:

```python
c00_x_eq_x = [count(x[k] == x[i]) for i in range(n)]
m1 = [0 if x[i] + c00_x_eq_x[i] == 1 else (4 if c00_x_eq_x[i] >= 4 else c00_x_eq_x[i]) for i in range(n)]
out = [2 if m1[i] == 0 else (m1[i] == 1) for i in range(n)]
```

The tokens are brackets (0 or 1) and `n1` is at least 1, so `n2` counts ones, and only when the
token is the only one of its kind; with six tokens, a lone 0 leaves five ones (5 % 3 = 2) and a
lone 1 leaves one. The lift finds the same two cases: `x[i] + c == 1` is a lone 0 (answer 2), and
otherwise `c == 1` is a lone 1 (answer 1).

### Trained models

`reverse` (one layer) and `hist` (two layers) lift exactly to the programs one would write:

```python
p00 = [max(k for k in range(n) if k == n - 1 - i) for i in range(n)]   # reverse: a pointer
out = [x[p00[i]] for i in range(n)]

c00_x_eq_x = [count(x[k] == x[i]) for i in range(n)]                # hist: a matched count
out = [c00_x_eq_x[i] for i in range(n)]
```

The AlgZoo twins lift with no AlgZoo hypothesis. The strong `2nd_argmax` twins at n = 5 and
n = 10 come back as one count and one pointer:

```python
rank = [count(x[k] < x[i]) for i in range(n)]
p10 = [max(k for k in range(n) if rank[k] == n - 2) for i in range(n)]
return p10[n - 1]
```

agreeing with the network on 99.64% and 99.66% of inputs, as close as `decompile.py`'s
`above == 1` programs (99.61%, 99.65%). The general lifter has only `rank`, the token's position
among the values, and found the rest.

Trained `mode` lifts exactly, but through tables, and the tables have a meaning that the search
does not yet find. Layer 0's head is uniform and writes the count of 0s, the count of 3s and the
mean of `x`; with four values and six tokens those three fix all four counts. The layer-1 MLP's
classes are keyed by those three and the readout token's own value, and the readout's table
gives the mode of the histogram on every one of its 224 rows (all 84 histograms of six tokens).
So the network carries the histogram, compressed into three numbers, and reads the mode off it.

Where trained models lift only behaviorally, the heads are soft. Trained `count_prev`'s layer 0
has a nearly uniform head (0.11 to 0.23 of the attention on every key, like the compiler's
histogram head) beside a soft causal one: at query 3 it puts 0.27, 0.30 and 0.31 on the earlier
keys, 0.10 on itself and at most 0.01 beyond. Cutting heads like these into levels gives irregular
tables, and the counts read through them drift (99.95% agreement, nine tables).

## How well it lifts

Every model below was lifted with the same settings, in a guarded worker (four at a time, each
capped at 6 GB; the largest used 2.7 GB):

| models | lifted | exact | behavioral | approximate | no tables left | median time |
|---|---|---|---|---|---|---|
| the test suite's programs, compiled | 8 | 7 | 1 | 0 | 5 | 0.4 s |
| random programs (`fuzz.py`, seeds 0–199), compiled | 200 | 187 | 8 | 5 | 165 | 0.3 s |
| trained sequence models (8 tasks × 2 seeds) | 16 | 7 | 8 | 1 | 6 | 3.5 s |
| AlgZoo twins | 14 | 1 | 8 | 5 | 7 | 1.2 s |

The behavioral compiled program is `argsort`, whose compiled model itself matches its program on
99.96% (near-ties of continuous values); the lift is the program. Among random programs, three of
the five approximate ones hold continuous values as numbers: 15 multiplies them by positions, 85
returns `x > x ** 2`, which no ordering of the values decides, and 138 keeps the minimum of the
earlier values and takes an argmin over it (an order-only answer, but read off an MLP whose output
is a continuous value, which the lifter's classes, merged within 2%, blur). Of the two discrete
ones, 181 (98.98%) counts through a uniform head over a class variable with more than eight
values, and the lifter writes per-value counts only up to eight; in 33 (94.98%) the greedy choice
of a head's variables misses: the head needs the query's position and the token before it, and
the search picks other variables first.

Trained models, by task (agreement of the lifted program with the network, and tables left):

| task | seed 0 | seed 1 |
|---|---|---|
| hist | 100% exact, 0 | 100% exact, 0 |
| reverse | 100% exact, 0 | 100% exact, 0 |
| mode | 100% exact, 4 | 100% exact, 2 |
| dyck | 100% exact, 7 | 99.48%, 5 |
| sort | 99.98%, 8 | 99.98%, 6 |
| count_prev | 99.95%, 9 | 99.95%, 13 |
| argsort | 99.96%, 0 | 99.96%, 0 |
| induction | 98.56%, 15 | 99.97%, 15 |

Both trained `argsort` networks lift to the textbook program, a count and a pointer
(`rank[k] == i`); they are 99.96% accurate, so their lifts sit at the networks' own near-tie floor.

The AlgZoo twins, beside `decompile.py`'s programs for the same seeds (agreement with the network):

| twin | network accuracy | `decompile.py` | `lift.py` | tables |
|---|---|---|---|---|
| 2nd_argmax n3, d 4 | 99.96% | 99.94% | 99.94% | 1 |
| 2nd_argmax n5, d 5 | 99.63% | 99.61% | 99.64% | 0 |
| 2nd_argmax n5, d 8 | 99.89% | 99.87% | 99.88% | 0 |
| 2nd_argmax n10, d 10 | 99.67% | 99.65% | 99.66% | 0 |
| 2nd_argmax n5, d 2 (weak) | 48.77% | 68.38% | 80.07% | 2 |
| argmedian n5, d 8 | 99.69% | 99.69% | 99.72% | 0 |
| argmedian n7, d 5 | 97.90% | 97.98% | 97.81% | 0 |
| argmedian n11, d 10 | 97.62% | 97.57% | 97.71% | 0 |
| longest_cycle n4, d 5 | 100% | 100% | 100% | 11 |
| longest_cycle n5, d 3 | 91.36% | 96.67% | 99.90% | 13 |
| longest_cycle n5, d 5 | 100% | 98.18% | 99.84% | 10 |
| longest_cycle n6, d 5 | 95.18% | 88.99% | 99.33% | 17 |
| median n3, d 10 | RMSE 0.0014 | 0.998 | 0.000 | 0 |
| median n5, d 10 | RMSE 0.0053 | 0.991 | 0.000 | 1 |

(For `median`, agreement is 1 − RMSE / sd.) On the order-only tasks the general lifter matches the
AlgZoo decompiler. Five of the seven strong `2nd_argmax` and `argmedian` twins come back as the
decompiler's program, a count and a pointer to `rank[k] == n - 2` or `rank[k] == (n - 1) / 2`
(for the `2nd_argmax` n5, d 8 twin, whose MLP re-encodes the rank before the pointer, the
predicate is read through the MLP's classes to the rank they encode). The other two answer from
the readout token's own state when it is the answer, as [decompile.md](decompile.md) describes,
and come back as that case split: argmedian n5 is `4 if rank[i] == i - 2 else` the pointer's
position. On `longest_cycle` the lift agrees with the network more
closely than the decompiler's decision trees, but through tables that are not yet read. On
`median`, a scalar answer from the values' magnitudes, it fails as the conditions below say it
must. The structure is there (the n = 5 twin's head points at `rank[k] == 2`, the middle token),
but the answer is that token's value, and the lifter has only its rank.

## How the lifter works

The lifter reads the model once, in chunks, on every input when a discrete task has at most
65,536 and on 32,768 samples otherwise. It keeps each head's attention logits on every input, and
its queries, keys, values and outputs, and each MLP's output, on fit subsets. It then keeps a pool
of per-token variables, starting with the token (`x`, or `rank` for continuous inputs) and its
position, and walks the sublayers in order:

- **A head** is fit as a table of its logits over a few query-side and key-side variables, plus a
  per-query offset that softmax ignores. The variables are chosen greedily by how much logit
  variance their joint value explains, trying pairs when no single variable helps (`x[k] == x[i]`
  needs both sides at once). The final table is fit on every input. Within each query value,
  logits less than 2 apart share a level, and the keys at the top level are the ones attended.
  - When the top level is a function of the (query, key) values, the lifter searches for a
    predicate: atoms such as `a == b`, `a < b`, `a == b + c`, `a == n - 1 - b` and comparisons with
    constants, joined by `and` and `or` up to depth two. The atoms read the head's variables and
    any pool variable that is a function of one side's (a derived leaf). Otherwise the head takes
    the keys that maximize a score: a single variable, a lexicographic pair such as `a * M + b`,
    or a table.
  - The values are fit as functions of key-side variables. A head whose top level holds one key is
    a pointer: an argmax `Reduce`, then `Gather`s of what the values carry. A wider one gives its
    width, counts of keys whose value equals or is below a query-side variable, the mean of what
    the values carry, and counts of each value.
  - What the head writes (its output units) is then explained by at most four variables. When it
    is, only those (and matched counts computable from them) stay in the pool; when it is not,
    every candidate stays.
- **An MLP**'s output is explained by a few variables; the distinct outputs are merged within 2%
  of their spread and ordered along their main direction, and the order becomes a class variable.
  An MLP that only re-encodes its inputs (one class per input combination) adds nothing. An MLP
  that writes a proper subspace of the residual may overwrite what was there (compiled models
  reuse slots), so what it leaves in that subspace is read too, and used when it is explained in
  full where the write is not, or by fewer variables.
- **The readout**'s logits are explained by a few variables, and each value combination gives its
  answer.
- **Liveness.** In the last layer of a model read out at its last token, only that token reaches
  the answer, so heads and MLPs there are fit at that token alone.

Every table is offered to a small search before it is printed: unary forms (`a + c`, `a % m`,
`a // m`, `n - 1 - a`, comparisons), binary forms (`a + b`, `a - b`, `min`, `max`, comparisons),
affine forms `c1 * a + c2 * b + c0`, and decision lists of up to three tests ending in one of those.
A readout over a class variable that is defined by a table is also tried over that table's own
inputs, so the classes drop out when the answer is simpler than they are. Unused statements are
pruned, and the program is run against the model on the same inputs: `exact` at 99.99% agreement,
`behavioral` at 99%, `approximate` below.

## When it is level 4

The lifter makes no assumption about the task, but it does assume things about the model:

- **Hard heads.** A head is read as the set of keys at its top logit level. Compiled models and
  many trained ones have such heads; a soft head (trained `count_prev`) is cut into levels, and
  the program drifts from the model by however much the lower levels carry.
- **Discrete values, or order alone.** Continuous inputs enter as `rank`, so programs that depend
  only on the order of the values lift (`2nd_argmax`, `argmedian`, and compiled `argsort`), and
  programs that do arithmetic on the values do not: random program 15 multiplies values, and its
  lift agrees on 81%.
- **Small joint values.** Each table reads at most four variables, and expression searches skip
  tables over 20,000 rows. A computation that needs more comes back as a large table, still exact
  but not legible, which is why the report lists the tables left in each program.

So the claim is conditional: for models with hard heads over discrete or ordered inputs, the lift
is exact, and how legible it is depends on whether each sublayer's function is in the search's
vocabulary. Exact and legible are separate questions, and every lift reports both.

## The general compiler

The compiler first runs the program on sample inputs to learn each sequence's values: a sequence
with at most 64 integer values is *categorical* and can be held one-hot, any other is *numerical*
and is held as one number. Each statement is then placed at the first sublayer whose residual holds
its inputs. `compile.py`'s docstring lists the blocks; the main ideas are a dominant constant that
makes every RMSNorm a fixed scale, SiLU's linear and zero regimes for indicators, steps and ramps,
SwiGLU's product for tables over categorical inputs, keys with a fixed norm so query gains set
exact scores, and per-channel output gates that let a query keep only the channel at its own
position.

A size pass (by Gemini) then shrinks the result without changing what it computes. Values that
behave alike downstream share a class, so `depth` in the Dyck program is held as its sign. One-hots
are built from cumulative steps (`K - 1` slots), and a two-valued sequence is one linear slot.
Counts over a single key read a shared histogram through the attention's output gates, and counts
over a positional window scale by the window's known width. A reduction detects an empty selection
in the same head, by a key on the query itself that sits between the matching and the other keys.
Identical MLP units and heads are merged, and a slot whose value is no longer read is reused,
erased by one unit before its new value is written.

What it covers, checked three ways:

- **The test suite's programs**, one per new task, written RASP-style. Each compiles and matches
  its program on every input (`argsort`, on continuous values, on 99.96%):

  | program | compiled size | parameters |
  |---|---|---|
  | hist: `count(x[k] == x[i])` | d 6, 1 layer, 1 head, MLP 15 | 576 |
  | count_prev: `count(x[k] == x[i] and k < i)` | d 12, 2 layers, 1 head, MLP 15 | 2,796 |
  | reverse: gather `x[n - 1 - i]` | d 18, 1 layer, 1 head, no MLP | 1,998 |
  | sort: rank with ties broken by position, then the value of rank `i` | d 22, 3 layers, 1 head, MLP 13 | 10,450 |
  | mode: histogram, score `8 h − x`, the largest | d 6, 2 layers, 1 head, MLP 41 | 1,962 |
  | dyck: openers, depth, earlier negatives, a decision | d 10, 2 layers, 1 head, MLP 10 | 1,780 |
  | induction: previous token, last earlier match, its successor | d 21, 3 layers, 1 head, MLP 13 | 9,597 |
  | argsort: rank, then the position of rank `i` | d 40, 3 layers, 5 heads, MLP 10 | 28,440 |

  Before the size pass these took 2,280 (reverse) to 217,396 (dyck) parameters; dyck needed five
  layers.
- **Random programs.** `fuzz.py` draws two to five statements over every task: counts with
  compound predicates, reductions (max, min, mean, argmax, argmin) with tie-breaking keys,
  gathers at computed positions, per-token maps with tables, comparisons, `min`/`max`, products
  and conditionals, and a return the task's readout can hold. `fuzz` reads every sequence back off
  the compiled model's residual stream at the time it is ready, so a failure names its statement.
  Of the first 1,200, 1,193 compile and match their programs; six fail by near-ties of
  continuous values or of a predicate's levels under a continuous tie-break (one, 1030, since the
  size pass). Over the first 300, compiled sizes have median d 15, 2 layers, MLP 6.5 and 3,164
  parameters (31,365 before the size pass); the largest has d 90 and 303,548 parameters (7.6M
  before). Compiling takes 0.04 s at the median and under a second for any of them.
- **The AlgZoo round trip.** Every one of the 395 programs that `decompile.py` wrote for the twin
  grid compiles, including fitted scoring rules and `longest_cycle`'s data-dependent pointer and
  decision tree; [decompile.md](decompile.md) has the table.

## Open threads

- Soft heads. A weighted reading (the attention-weighted mean of what the values carry, rather
  than the top level's) would lift trained `count_prev` and `induction` closer to exact.
- Tables with a meaning. Trained `mode`'s tables are the mode of a histogram held as two counts
  and a mean; finding that automatically needs derived variables (the other two counts) that the
  search does not yet build.
- Trained `sort` carries, at each position `i`, the count of the value `i` (a histogram spread
  across positions). What layer 1 does with it comes back as tables over 50,000 rows.
- Magnitudes. Continuous programs that do arithmetic on values (the `median` twins, random
  program 15) need variables that are values, not ranks.
- The size pass's predicate levels. Random program 1030 takes an argmax by a continuous value over
  keys passing an `or`; a key passing both halves scores about 940 logits (of 254,000) above one
  passing one half, which outweighs the value's 300-logit tilt between close keys.
- Greedy variable choice. A head that needs a particular set of four variables can be fit with a
  worse set chosen first (random program 33); a small beam over the first two picks would catch it.
