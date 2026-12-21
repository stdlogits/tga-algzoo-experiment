# Decompiling TGA models into programs, and compiling programs into TGA

Two tools that assume only the architecture:

- `decompile.py` reads any TGA model back into a program in plain Python, sublayer by sublayer,
  with no hypothesis about its task. It is level 4 under conditions, set out below: the program
  is exact when the model's heads are hard and its inputs discrete (or continuous and used through
  their order, or passed along as values), and legible when a search finds short expressions for
  what each sublayer computes.
- `compile.py` writes any program of that language (`program.py`) into TGA weights with no
  training. That is level 4 for the language: any program, any task.

Every seed of the twin grid (395 two-layer models) is decompiled in
[`data/summary/zoo_programs/`](../data/summary/zoo_programs/), each program followed by the
decompiler's report as comments, and
[`zoo_round_trip.json`](../data/summary/zoo_round_trip.json) compiles each program back and compares
it with the network it came from. Nobody looked at a model to write any of these programs. Both
tools also run on tasks beyond AlgZoo: `tasks.py` adds `hist`, `count_prev`, `sort`, `reverse`,
`mode`, `dyck`, `induction` and `argsort` (answers at every token for most of them), and `fuzz.py`
draws random programs over all of them.

```bash
tga-algzoo decompile runs/<run>/checkpoint.pt --json program.json
tga-algzoo compile program.json --out compiled.pt
```

## What the twins compute

The programs below are printed as the decompiler writes them, with the counting loops shortened
to one line. Continuous inputs enter as `rank`, the number of values below the token's, and as
the values themselves.

### Count, then point

`2nd_argmax`, n = 5, d = 5, seed 4 (99.6% accurate), program agreement 99.64%:

```python
rank = [count(x[k] < x[i]) for i in range(n)]
p00_rank3 = [max(k for k in range(n) if rank[k] == 3) for i in range(n)]
return p00_rank3[n - 1]
```

The answer is the token whose rank is n − 2. Layer 0's head spreads its attention over several
keys in every input and writes their ranks and positions together, so its output already holds
where each rank sits; `p00_rank3` is a *lookup* in it, the position of the key ranked 3. A head
whose values carry two things together lets what reads it find one by the other. Layer 1's head is
a pointer (0.98 of its attention on one key in every input), and what it writes is explained by
those lookups and the rank (R² 0.83). A variable's name says where it first becomes available
(`p00`: layer 0, head 0), not where the network uses it; the report says how much of each
sublayer's output its variables explain.

Of the 86 strong `2nd_argmax` twins, 46 come back as exactly this program, `rank[k] == n - 2`, and
28 of the 47 strong `argmedian` twins as `rank[k] == (n - 1) / 2`. Most of the others are short
programs at n = 2 and 3, or twins with MLPs whose classes come back as tables.

### The pointer hides in a bag

`2nd_argmax`, n = 8, d = 10, seed 4 (99.3%) prints the same program, `rank[k] == 6`, but its
readout head is uniform: the top level holds every key in every input. Nothing in its attention
points; what it writes is the average of every key's (rank, position), and the readout finds the
position of rank 6 in that bag (the head's output is explained 0.85 by the rank and three
lookups). Selection happens in OV, not in QK. The report's line for each head says which kind it
is: `one key in 1.00 of rows` for a pointer, `0.00` for a bag.

### Same program, a different algorithm

`2nd_argmax`, n = 8, d = 10, seed 0 (99.2%) also prints `rank[k] == 6`, at 99.35%. Read by hand
(and by the decompiler this one replaced), this seed computes something else first: in layer 0, every token puts about half its attention on
the largest value whatever its own rank, and its OV units carry where the maximum is; the readout
then votes against the maximum's position. The decompiler's report shows the difference only in
layer 0's line (attention on one key in 38% of inputs, where the counting seeds' layer 0 spreads
over several in every input), not in the program: it has the rank for free, and a lookup by rank
answers as well as the network does. For a near-perfect network, behavior cannot separate two algorithms that compute
the same thing; what layer 0 carries can, and that test is not yet in the decompiler.

### The median, as a value

`median`, n = 5, d = 10, seed 1 (RMSE 0.0053), agreement 0.991 (1 − RMSE / sd):

```python
rank = [count(x[k] < x[i]) for i in range(n)]
p10 = [max(k for k in range(n) if rank[k] == 2) for i in range(n)]
g10_x = [x[p10[i]] for i in range(n)]
return g10_x[n - 1]
```

Layer 1's head points at the middle token and gathers its value. At n = 10 (seed 2, RMSE 0.013) the
readout head is a uniform bag again, and a linear fit over what it can look up comes back as the
textbook median, agreement 0.964:

```python
return 0.5 * g00_x_rank5[n - 1] + 0.5 * g00_x_rank4[n - 1]   # the values ranked 4 and 5
```

The coefficients are rounded to the coarsest grid (halves, quarters, ...) that costs no fit, so the
0.5s are what the network does, not a choice.

### longest_cycle: exact, not yet legible

`longest_cycle`, n = 4, d = 5, seed 0 (100%), decompiled over all 256 inputs, agrees on every one,
but through tables. Layer 0's head puts the successor `x[i]` and the token's predecessors on one
level (0.61 and 0.34 of its attention), so it is read as a selection rather than as the pointer
`x[x[i]]`, and what the readout combines (how many nodes there are of each kind) is spread over
counts and means the search cannot name. Over the grid, `longest_cycle` programs agree with the
networks closely (median 0.998 on strong seeds) and none is free of tables.

### A weak twin's heuristic

`2nd_argmax`, n = 4, d = 2, seed 1 (49% accurate), program agreement 91%:

```python
rank = [count(x[k] < x[i]) for i in range(n)]
return 3 if rank[n - 1] == 2 else 1
```

Two dimensions are enough to count but not to point: the network answers position 1 unless the
readout token is itself the second largest. The program captures that heuristic, and agrees with
the network far more often than the network is right.

## How far it decompiles

Every program is run against its model on the inputs it was read from: **exact** at 99.99%
agreement (for `median`, 1 − RMSE / sd), **behavioral** at 99%, **approximate** below. Strong seeds
are those at least 90% accurate (RMSE 0.05 or less for `median`).

| task | seeds | exact / behavioral / approximate | median agreement, strong seeds | weak seeds | no tables |
|---|---|---|---|---|---|
| 2nd_argmax | 140 | 10 / 60 / 70 | 0.9987 (86) | 0.817 (54) | 86 |
| argmedian | 80 | 0 / 28 / 52 | 0.9906 (47) | 0.764 (33) | 45 |
| median | 75 | 0 / 23 / 52 | 0.9892 (51) | 0.781 (24) | 67 |
| longest_cycle | 100 | 27 / 29 / 44 | 0.9984 (55) | 0.980 (45) | 0 |

Readings of the table:

- A strong twin of a continuous task is labeled approximate when its program is the task itself
  and the network is, say, 98% accurate: the program then agrees with it on 98%, and the
  disagreements are the network's errors. `argmedian` and `median` have no exact programs for this
  reason.
- Weak seeds get programs that agree with them far more often than they are right: the programs
  capture their heuristics.
- This decompiler replaced one built for the AlgZoo tasks (a search over counts, extremes and
  pointer walks, scored by how much of layer 0's write a variable could stand in for). On the same
  seeds it agrees with the networks more often on `2nd_argmax` (median 0.990 against 0.971),
  `argmedian` (0.964 against 0.942) and `longest_cycle` (0.993 against 0.939), and as often on
  `median` (0.975 against 0.974). It reads a few small strong seeds worse: four `2nd_argmax`
  n = 3, d = 2 seeds (0.76 to 0.82 against 0.91 to 0.97; at n = 3 they are also the `argmedian`
  seeds), where the old one found the minimum and took the smallest of the rest (in one, the
  maximum and the largest of the rest), and two `median` n = 3 seeds whose layer 0 is a soft kernel
  over values (0.49 and 0.53 against 0.97). It also loses that decompiler's two legible readings:
  the suppress-max algorithm above, and `longest_cycle` as `x[x[i]]` with a decision tree over
  counts of node kinds.

## Beyond AlgZoo

### A compiled program comes back in other words

The test suite's Dyck program:

```python
op = [count(x[k] == 0 and k <= i) for i in range(n)]
depth = [2 * op[i] - i - 1 for i in range(n)]
neg = [count(depth[k] < 0 and k <= i) for i in range(n)]
out = [0 if neg[i] > 0 else (2 if depth[i] == 0 else 1) for i in range(n)]
```

compiles into a two-layer model with d = 10 and 1,780 parameters. The rest of the program reads
`depth` only through its sign, so the compiler holds it as three classes. What the decompiler reads
off the weights, exact on all 64 inputs:

```python
c00_x0 = [count(x[k] == 0 and k <= i) for i in range(n)]
m0 = [{...}.get((c00_x0[i], i), 0) for i in range(n)]       # a 27-row table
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

The decompiler reads it as:

```python
c00_x_eq_x = [count(x[k] == x[i]) for i in range(n)]
m1 = [0 if x[i] + c00_x_eq_x[i] == 1 else (4 if c00_x_eq_x[i] >= 4 else c00_x_eq_x[i]) for i in range(n)]
out = [2 if m1[i] == 0 else (m1[i] == 1) for i in range(n)]
```

The tokens are brackets (0 or 1) and `n1` is at least 1, so `n2` counts ones, and only when the
token is the only one of its kind; with six tokens, a lone 0 leaves five ones (5 % 3 = 2) and a
lone 1 leaves one. The decompile finds the same two cases: `x[i] + c == 1` is a lone 0 (answer 2),
and otherwise `c == 1` is a lone 1 (answer 1).

### Trained models

`reverse` (one layer), `hist` (two layers) and `argsort` come back as the programs one would write:

```python
p00 = [max(k for k in range(n) if k == n - 1 - i) for i in range(n)]   # reverse: a pointer, a gather
g00_x = [x[p00[i]] for i in range(n)]

c00_x_eq_x = [count(x[k] == x[i]) for i in range(n)]                # hist: a matched count
out = [c00_x_eq_x[i] for i in range(n)]

p11 = [max(k for k in range(n) if rank[k] == i) for i in range(n)]  # argsort: rank, then a pointer
out = [p11[i] for i in range(n)]
```

Trained `mode` decompiles exactly, but through tables, and the tables have a meaning that the
search does not yet find. Layer 0's head is uniform and writes the mean of `x` and the counts of
1s, 2s and 3s, so after one head every token holds the whole histogram (the count of 0s is what
is left of six). Layer 1 then reads the mode off it, and that comes back as tables of a few
thousand rows: exact, but the mode of a histogram is not a function the search has a word for.

Where trained models decompile only behaviorally, the heads are soft. Trained `count_prev`'s layer
0 has a nearly uniform head (0.11 to 0.23 of the attention on every key) beside a soft causal one:
at query 3 it puts 0.27, 0.30 and 0.31 on the earlier keys, 0.10 on itself and at most 0.01
beyond. Cutting heads like these into levels gives irregular tables, and the counts read through
them drift (99.95% agreement, nine tables).

### How well it decompiles

Every model below was decompiled with the same settings, eight at a time in guarded workers (the
largest used 5.1 GB):

| models | decompiled | exact | behavioral | approximate | no tables left | median time |
|---|---|---|---|---|---|---|
| the test suite's programs, compiled | 8 | 7 | 1 | 0 | 5 | 0.4 s |
| random programs (`fuzz.py`, seeds 0–199), compiled | 200 | 187 | 8 | 5 | 166 | 0.3 s |
| trained sequence models (8 tasks × 2 seeds) | 16 | 7 | 8 | 1 | 6 | 6 s |

The behavioral compiled program is `argsort`, whose compiled model itself matches its program on
99.96% (near-ties of continuous values); the decompile is the program. Among random programs, three
of the five approximate ones do arithmetic on continuous values that no linear combination of
gathered values expresses: 15 multiplies them by positions, 85 returns `x > x ** 2`, and 138 keeps
the minimum of the earlier values and takes an argmin over it, read off an MLP whose continuous
output the decompiler's classes, merged within 2%, blur. Of the two discrete ones, 181 (98.98%)
counts through a uniform head over a class variable with more than eight values, and the decompiler
writes per-value counts only up to eight; in 33 (94.98%) the greedy choice of a head's variables
misses: the head needs the query's position and the token before it, and the search picks other
variables first.

Trained models, by task (agreement of the program with the network, and tables left):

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

## How the decompiler works

`tga_algzoo/decompile.py`, `decompile(model, task, n)`. The decompiler reads the model once, in
chunks, on every input when a discrete task has at most 65,536 and on 32,768 samples otherwise. It
keeps each head's attention logits on every input, and its queries, keys, values and outputs, and
each MLP's output, on fit subsets. It then keeps a pool of per-token variables, starting with the
token (`x`, or `rank` for continuous inputs) and its position, and walks the sublayers in order:

- **A head** is fit as a table of its logits over a few query-side and key-side variables, plus a
  per-query offset that softmax ignores. The variables are chosen greedily by how much logit
  variance their joint value explains, trying pairs when no single variable helps (`x[k] == x[i]`
  needs both sides at once). The final table is fit on every input. Within each query value,
  logits less than 2 apart share a level, and the keys at the top level are the ones attended.
  - When the top level is a function of the (query, key) values, the decompiler searches for a
    predicate: atoms such as `a == b`, `a < b`, `a == b + c`, `a == n - 1 - b` and comparisons
    with constants, joined by `and` and `or` up to depth two. The atoms read the head's variables
    and any pool variable that is a function of one side's (a derived leaf). Otherwise the head
    takes the keys that maximize a score: a single variable, a lexicographic pair such as
    `a * M + b`, or a table.
  - The values are fit as functions of key-side variables. A head whose top level holds one key is
    a pointer: an argmax `Reduce`, then `Gather`s of what the values carry. A wider one gives its
    width, counts of keys whose value equals or is below a query-side variable, the mean of what
    the values carry, counts of each value, and lookups: for a value r of one carried variable held
    by a single selected key, a pointer to that key and gathers of what else it carries. Lookups
    stay only where they explain what the head writes, by 0.1 or more of its variance.
  - What the head writes (its output units) is then explained by at most four variables. When it
    is, only those (and matched counts computable from them) stay in the pool; when it is not,
    every candidate stays.
- **An MLP**'s output is explained by a few variables; the distinct outputs are merged within 2%
  of their spread and ordered along their main direction, and the order becomes a class variable.
  An MLP that only re-encodes its inputs (one class per input combination) adds nothing. An MLP
  that writes a proper subspace of the residual may overwrite what was there (compiled models
  reuse slots), so what it leaves in that subspace is read too, and used when it is explained in
  full where the write is not, or by fewer variables.
- **Values.** Continuous inputs are also kept as values, in a separate pool that is never grouped
  into classes (a variable with a distinct value per token would explain anything). A head whose
  values carry one gathers it through its pointer, averages it over its selection, or looks it up.
- **The readout**'s logits are explained by a few variables, and each value combination gives its
  answer. For a position or class answer over every input of a discrete task, the variables are
  then chosen again by how often they give the network's answer (every pair and triple of the
  pool), since a fit to the logits can miss a small margin that decides the answer. When one variable answers as faithfully (within 0.001, or half the
  remaining disagreement if less), the one with the fewest values is used alone. A continuous
  answer can instead be a linear combination of up to four values and a constant.
- **Liveness.** In the last layer of a model read out at its last token, only that token reaches
  the answer, so heads and MLPs there are fit at that token alone.

Every table is offered to a small search before it is printed: unary forms (`a + c`, `a % m`,
`a // m`, `n - 1 - a`, comparisons), binary forms (`a + b`, `a - b`, `min`, `max`, comparisons),
affine forms `c1 * a + c2 * b + c0`, and decision lists of up to three tests ending in one of those.
A variable that takes values other than integers is read rounded to six places, as the search saw
it, so a float mean of 2/3 tests equal to `0.666667`.
A readout over a class variable that is defined by a table is also tried over that table's own
inputs, so the classes drop out when the answer is simpler than they are. A table that remains is
printed as `{...}.get(key, 0)`: a key it does not hold is a combination never seen where it
matters, and reads 0, as in the batched runner. Unused statements are pruned, and the program is
run against the model on the same inputs.

### When it is level 4

The decompiler makes no assumption about the task, but it does assume things about the model:

- **Hard heads.** A head is read as the set of keys at its top logit level. Compiled models and
  many trained ones have such heads; a soft head (trained `count_prev`, `longest_cycle`'s layer 0)
  is cut into levels, and the program drifts from the model by however much the lower levels
  carry, or comes back exact only through tables.
- **Discrete values, order, or values passed along.** Continuous inputs enter as `rank` and as
  values that heads can gather, average or look up, and a continuous answer can be a linear
  combination of them. Programs that do other arithmetic on the values do not decompile: random
  program 15 multiplies values by positions, and its program agrees on 81%.
- **Small joint values.** Each table reads at most four variables, and expression searches skip
  tables over 20,000 rows. A computation that needs more comes back as a large table, still exact
  but not legible, which is why the report lists the tables left in each program.

So the claim is conditional: for models with hard heads over discrete or ordered inputs, the
program is exact, and how legible it is depends on whether each sublayer's function is in the
search's vocabulary. Exact and legible are separate questions, and every program reports both.

## Compiling programs into TGA

TGA's nonlinearities can be tamed so that weights can be written by construction:

- **A dominant constant.** Every position embedding carries C = 1e5 in one residual slot and
  every other slot stays small, so every RMSNorm is a fixed scale √d / C and every read is
  linear in the slots.
- **SiLU in its two regimes.** A pre-activation of 20 or more is linear and one of exactly 0 is 0,
  so q and k channels can be indicators. In the MLP, `SiLU(z + h) − SiLU(z − h)` is a step and
  `SiLU(G z) / G` a ramp, so comparisons and integer tests are sums of steps and ramps.
- **Gains for hardness.** The query gain is free, so any head can be made as hard as needed.

`hand_argmax(n)` is level 1: a one-layer argmax written matrix by matrix (147 nonzero weights at
n = 10), exact on 65k inputs.

The compiler first runs the program on sample inputs to learn each sequence's values: a sequence
with at most 64 integer values is *categorical* and can be held one-hot, any other is *numerical*
and is held as one number. Each statement is then placed at the first sublayer whose residual holds
its inputs. `compile.py`'s docstring lists the blocks; beyond the three ideas above they are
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
erased by one unit before its new value is written. A comparison of values on a grid (counts,
classes) uses the gentlest step that still puts every grid value 20 off its ramp, and a wide
gate: a steep one's two SiLU terms cancel at magnitudes near 30,000, where float32 resolves only
1/512, and a flag that reads 1.002 instead of 1, weighted into a selection head, outweighs a
continuous tie-break between close keys.

What it covers, checked four ways:

- **The AlgZoo tasks as one would write them** (65,536 inputs each):

  | program | compiled size | matches the program |
  |---|---|---|
  | 2nd_argmax n10: count larger, return `above == 1` | d 100, 2 layers, 10 heads, MLP 20 | 99.93% |
  | argmedian n7: `above == 3` | d 49, 2 layers, 7 heads, MLP 14 | 99.90% |
  | median n10: mean where `above in (4, 5)` | d 100, 2 layers, 10 heads, MLP 20 | RMSE 0.0072 |
  | 2nd_argmax n8: where the maximum is, then the largest of the rest | d 17, 2 layers, 1 head, MLP 16 | 100% |

  Counting compiles to two layers, like the twins. The misses are near-ties: inputs whose values
  lie within about 1e-4, below the steps' resolution. Decompiling compiled textbook models gives
  the same selections back in rank terms (`rank[k] == n - 2`, and for the median at n = 4 the mean
  of `x` over ranks 1 and 2).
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
  Of the first 1,200, 1,194 compile and match their programs; five fail by near-ties of
  continuous values. Over the first 300, compiled sizes have median d 15, 2 layers, MLP 6.5 and
  3,164 parameters (31,365 before the size pass); the widest has d 90, and the largest 303,548
  parameters (7.6M before). Compiling takes 0.04 s at the median and under a second for any of them.
- **The round trip.** `zoo round-trip` compiles every decompiled twin program and compares the
  compiled model with the network the program came from (65,536 fresh inputs each):

  | task | compiled | matches its program (median, lowest) | matches the network (median) | parameters (median) |
  |---|---|---|---|---|
  | 2nd_argmax | 116 of 140 | 99.95%, 99.73% | 99.34% | 14,980 |
  | argmedian | 63 of 80 | 99.91%, 99.79% | 95.14% | 29,204 |
  | median | 69 of 75 | 0.980, 0.943 | 0.960 | 10,296 |
  | longest_cycle | 39 of 100 | 100%, 100% | 98.51% | 629,000 |

  (For `median`, 1 − RMSE / sd.) What compiles matches its program up to near-ties. The `median`
  programs lose more to them than the others: a pointer to the token ranked 4 finds none when two
  values lie within the steps' resolution (0.16% of inputs at n = 10), and gathers the wrong value,
  where a mean over a selection would have been off by the small gap. Of the 108 programs not
  compiled, 91 hold tables of more than 2,048 rows in all (the round trip's limit: each row costs
  the compiled model units, and these come from weak seeds and `longest_cycle`, whose decompile is
  itself a lookup), and 17 key a table by sequences the compiler holds only as numbers, such as an
  MLP class with more than 64 values read on both the query and the key side. Every program
  compiles in under five minutes, most in seconds.

  Making the decompiled programs compile found three things in the compiler, each fixed in general:
  a reduction whose value reads the query (`max` of a head's score table) is now built from one
  count per value; values within 1e-5 of each other (float noise on one mean) count as one; and a
  table over one number that takes a few hundred values reads it through steps at those values,
  where a capped piecewise-linear fit had dropped some.

## Open threads

- What layer 0 carries. Two algorithms that answer alike print alike (the suppress-max seed and
  the counting seeds); a test of what a sublayer's write can be replaced by, given a variable,
  would separate them where behavior cannot.
- Soft heads. A weighted reading (the attention-weighted mean of what the values carry, rather
  than the top level's) would bring trained `count_prev` and `induction` closer to exact, and
  `longest_cycle`'s layer 0, whose successor and predecessors share a level, to the pointer
  `x[x[i]]`.
- Tables with a meaning. Trained `mode`'s tables are the mode of a histogram held as counts, and
  `longest_cycle`'s readouts count kinds of node; naming them needs derived variables (the
  histogram's largest count, a node's kind) that the search does not yet build.
- Trained `sort` carries, at each position `i`, the count of the value `i` (a histogram spread
  across positions). What layer 1 does with it comes back as tables over 50,000 rows.
- Arithmetic on values beyond linear combinations (random program 15).
- Greedy variable choice. A head that needs a particular set of four variables can be fit with a
  worse set chosen first (random program 33); a small beam over the first two picks would catch it.
- Tables over many-valued classes. An MLP class with more than 64 values is held as a number, so a
  table keyed by two of them does not compile; holding it in a few one-hots of its digits would.
- The compiler's resolution. Steps and argmax heads separate values about 1e-4 apart. Compiled
  models need d ≥ n² for gathers of every value to every token, and query gains up to about 1e6,
  which would overflow in fp16.
