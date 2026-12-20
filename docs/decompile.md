# Decompiling the twins into programs, and compiling programs into TGA

Every seed of the twin grid (395 two-layer TGA models) is decompiled automatically into a short
program in plain Python, with each line annotated by the units that carry it. The programs, with
their reports, are in [`data/summary/zoo_programs/`](../data/summary/zoo_programs/). The reverse
direction compiles a program into TGA weights with no training. It covers programs built from
counts, extremes and selections, which is most of the strong seeds' programs;
[`zoo_round_trip.json`](../data/summary/zoo_round_trip.json) compares each compiled model with the
network its program came from.

Nobody looked at a model to write any of these programs. The decompiler reads the network's units
and its answers, and the comments are its own reads.

## What the twins compute

### Count the larger values, point at the one with the right count

`2nd_argmax`, n = 5, d = 5, seed 4 (99.6% accurate):

```python
def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.83 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.990 (position and value alone 0.357)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.64→0.83): OV 0 0.46→0.69, OV 2 0.70→0.93, OV 3 0.61→0.79, OV 1 0.80→0.95
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.98 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 11.5: +12.9 from layer 1's attention, -1.5 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
```

Layer 0 attends from each token to tokens of nearby value, and what it writes is, as far as layer 1
can tell, the token's rank: replacing layer 0's whole write by its average over inputs with the same
position, value and rank keeps 99.0% of the network's answers (35.7% survive with position and
value alone). Layer 1 needs only three cases of it: the largest, the second, or the rest
(`min(above, 2)`). The readout then puts 98% of its attention on the token with `above == 1`, and
that token's value carries its own position to the logits. This is the most common shape in the
grid.

### Same program, but the values decide

`2nd_argmax`, n = 8, d = 10, seed 4 (99.3%). The program is the same, and so is what layer 0
passes on, but the readout works differently:

```python
    # layer 1 · readout attention: 0.14 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 0% of attention's margin)
    # the answer's logit margin, 19.3: +17.8 from layer 1's attention, +1.5 from the readout token's own residual
```

Attention here is close to uniform. Every token whose rank is not 1 writes a vote *against its own
position*, so the answer is the one position nobody voted against. Selection happens in OV, not in
QK. Readouts across the grid span the range between the two: over the strong seeds, the weight on
the chosen token has median 0.60 and quartiles 0.34 and 0.86.

### A second algorithm: find the largest, take the largest of the rest

`2nd_argmax`, n = 8, d = 10, seed 0 (99.2%):

```python
def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (every token puts 0.46 of its weight on the largest value, 3.7× uniform, whatever its own rank, entropy 0.51 of max)
    # layer 0 passes on top_at: sufficiency 0.215 (position and value alone 0.188; with x_plus2 too, 0.296)
    # at the other tokens alone 0.980 (floor 0.086); at the readout token alone 0.218 (floor 0.227): the readout token's own state carries more than top_at
    # units that carry it (R² from position and value → with top_at; all of layer 0's units 0.12→0.81): OV 0 0.08→0.94, OV 5 0.05→0.83, OV 8 0.04→0.81, OV 1 0.11→0.84, OV 3 0.11→0.82
    top_at = [0] * n
    for i in range(n):
        top_at[i] = max(range(n), key=lambda k: x[k])

    # layer 1 · readout attention: 0.14 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 14% of attention's margin)
    # the answer's logit margin, 25.5: +21.7 from layer 1's attention, +3.8 from the readout token's own residual
    return max(range(n), key=lambda j: (top_at[j] != j, x[j]))
```

Here layer 0 does not count. Every token, whatever its own rank, puts about half its attention on
the largest value. What the other tokens pass on is exactly where the maximum sits: replacing
their layer-0 writes by the average over inputs with the same position, value and `top_at` keeps
98.0% of the answers (8.6% with position and value alone), and their OV units are almost entirely
that position (R² from 0.08 to 0.94 once `top_at` is known). The readout token is different: its
own layer-0 state carries more. Conditioned on `top_at` alone, 21.8% of answers survive; told also
where the second largest sits, 95.5%. That second variable is the answer itself, so this says only
that the readout token already holds the answer softly, from layer 0. In layer 1 the other tokens
vote against the maximum's position (attention adds 21.7 to the answer's logit margin), and the
readout token's own residual adds 3.8. A second read by Gemini found the split between the readout
token and the rest.

Five seeds in the grid broadcast the maximum by one measure (weight on it from the lower half of
ranks at 2.6× uniform or more; every other seed is at 2.1× or less). The two strong ones, n8 d10 s0
and n10 d10 s1, decompile to this program. In the three weaker ones (n8 d5 s0, n10 d4 s3, and an
n10 d2 seed below 30% accurate) a counting program matches the answers better. In n8 d5 s0 the
value tokens still carry `top_at` (0.80, against 0.31 for the count), so there the label
"approximate" covers the variable as well as the answers.

For a near-perfect network, behavior alone cannot tell these two algorithms apart: the counting
program and this one both compute 2nd_argmax and agree with this network equally often. What
decides is what layer 0 carries. Ranked by what the other tokens pass on, `top_at` (0.980) is far
ahead of the count (0.13), and it explains the layer-0 units (0.12 → 0.81 of their activity) where
the count doesn't (0.12 → 0.14).

At n = 3, 9 of the 25 seeds decompile to the mirror image: layer 0 finds the *minimum*, and the
readout takes the smallest of the rest, which at n = 3 is the second largest. In three of them,
all near-perfect, the value tokens carry exactly where the minimum is. In `2nd_argmax` n = 3,
d = 4, seed 0 (99.9%), layer 0 attends almost hard (entropy 0.02 of max), and its value tokens carry
exactly where the minimum is (sufficiency 1.000; the count of larger values, 0.964):

```python
    bottom_at = [0] * n
    for i in range(n):
        bottom_at[i] = min(range(n), key=lambda k: x[k])

    return max(range(n), key=lambda j: (bottom_at[j] != j, -x[j]))
```

### The median: the two middle tokens, read softly

`median`, n = 10, d = 10, seed 2 (RMSE 0.013):

```python
    # layer 0 passes on only min(above, 6): sufficiency 0.802 (position and value alone 0.632; with avg too, 0.846)
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.29 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 4 or above[j] == 5]
    return sum(picked) / len(picked) if picked else 0.0
```

The program is the textbook median, and it differs from the network by an RMSE of 0.013, but the
readout puts only 0.29 of its attention on the two middle tokens: the network averages over a
spread of ranks whose errors cancel. Layer 0's sufficiency for the rank is 0.80 here, because the
soft spread needs more than the rank.

### longest_cycle: follow one pointer, then count kinds of node

`longest_cycle`, n = 4, d = 5, seed 0 (100%), decompiled over all 256 inputs:

```python
def longest_cycle_n4(x):
    n = len(x)

    # layer 0 · attention: 0.61 of each node's weight on its successor x[i], 0.34 on its predecessors
    # layer 0 passes on x2: sufficiency 0.980 (position and node alone 0.656)
    x2 = [x[x[i]] for i in range(n)]

    indeg = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] == i:
                indeg[i] += 1

    cycle2 = [x2[i] == i and x[i] != i for i in range(n)]

    far = [x2[i] != i and x2[i] != x[i] for i in range(n)]

    leaf = [indeg[i] == 0 for i in range(n)]

    # layer 1 · readout: a bag over the nodes (attention entropy 0.42 of 1.39); the answer, the longest cycle's length minus 1, read from how many nodes of each kind there are
    # a lookup on these counts matches the network on 1.000 of inputs, this tree on 1.000
    n_cycle2 = sum(cycle2)
    n_far = sum(far)
    n_leaf = sum(leaf)
    if n_cycle2 >= 2:
        return 1
    else:
        if n_far >= 3:
            if n_leaf >= 1:
                return 2
            else:
                if n_far >= 4:
                    return 3
                else:
                    return 2
        else:
            return 0
```

Layer 0 follows one pointer: each node attends to its successor and reads where *it* points, so it
knows `x[x[i]]` (sufficiency 0.980 here, 0.997 at n = 5; at n = 6 the in-degree adds to it, 0.867
→ 0.940). The readout takes a bag over nodes, and how many nodes there are of each kind (on a
2-cycle, two steps from anywhere new, with nothing pointing in) decides the answer exactly. The
in-degree is computed for `leaf`, though layer 0 doesn't need to pass it on. At n = 5 the same
reading reaches 98% of a perfect network's answers with 16 splits, using kinds relative to the
readout node (a node whose two-step walk meets the readout node's); at n = 6, 91% with two kinds.
Past n = 4 the network uses more than counts of local kinds; which nodes they are, plausibly.

### A weak twin's heuristic

`2nd_argmax`, n = 4, d = 2, seed 1 (49% accurate), program agreement 0.91:

```python
    # layer 0 passes on only min(above, 2): sufficiency 0.904 (position and value alone 0.544; with top_other too, 0.916)
    ...
    # layer 1 · readout attention: 0.29 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 20% of attention's margin)
    return max(range(n), key=lambda j: {0: -4.5, 1: 3.8, 2: 1.6, 3: -0.95}[j] + {(0, 0): 0.75, (0, 1): -2.4, (0, 2): -0.011, (1, 0): -0.25, (1, 1): 7.5, (1, 2): 0.051, (2, 0): -0.27, (2, 1): -2.7, (2, 2): -0.024}[(min(above[j], 2), min(above[n - 1], 2))])
```

Two dimensions are enough to count, but not to point: the readout scores each token by its
position and by its own coarse rank against the readout token's, and the scores (fit to the
network's answers) show a strong preference for positions 1 and 2. Weak twins' programs are of
this kind: right variables, fitted preferences.

## How far the grid decompiles

Each program gets a label. **Exact**: it matches the network on at least 97% of held-out inputs
(for median, 1 − RMSE/sd ≥ 0.97) and its layer-0 variable is sufficient at 0.97 or more.
**Behavioral**: it matches, but the sufficiency test can't confirm the variable. **Approximate**:
it matches less.

| task | seeds | exact | behavioral | approximate | strong seeds (≥ 90% accurate) |
|---|---|---|---|---|---|
| 2nd_argmax | 140 | 59 | 13 | 68 | 86: 59 / 13 / 14 |
| argmedian | 80 | 22 | 6 | 52 | 47: 22 / 6 / 19 |
| median | 75 | 5 | 34 | 36 | (RMSE-scored) |
| longest_cycle | 100 | 10 | 31 | 59 | 55: 10 / 31 / 14 |

Readings of the table:

- In every strong continuous seed labeled approximate, the program *is* the task (it agrees with
  the task on 100% of inputs) and it agrees with the network exactly as often as the network is
  right. The disagreements are the network's errors, and most land one rank off
  (`near_miss` in each report: 53–100% of them, median 98%, over those 33 seeds). Replacing `>` with a sigmoid of
  any temperature does not reproduce them (0.949 → 0.951 at best), so they are not plain
  comparison noise.
- Median's metric is harsh: the answer's own spread is about 0.37 at n = 10, so a program within
  RMSE 0.013 of the network scores 0.96.
- Weak seeds (below 90%) get programs that agree with them on a median of 67% (2nd_argmax), 60%
  (argmedian) and 88% (longest_cycle) of inputs, well above their accuracy: the programs capture
  their heuristics, partly.
- Six `longest_cycle` seeds were exact only because of a leak in the sufficiency test (below,
  step 1); with it fixed they are behavioral.
- At n = 3, 2nd_argmax and argmedian are the same task and their runs are identical, so those rows
  appear in both.

## How the decompiler works

`tga_algzoo/decompile.py`, `decompile(model, cfg)`:

1. **What layer 0 passes on.** A library of per-token variables one select-and-aggregate away from
   the input (counts of larger values, with or without a position condition; max, min, mean,
   argmax and argmin; values at fixed offsets; pointers read off layer 0's attention when it is
   positional), each with coarser views (`above == 3`, `min(above, 2)`). Each is scored by
   **sufficiency**: at every token but the last, layer 0's whole write (attention and MLP) is
   replaced by its mean over the *other* tokens with the same position, 64-bin value and variable,
   and the share of the network's answers that survive is the score. These are the tokens the
   readout attends to; the readout token's own state is checked separately, since it can carry
   more (the suppress-max seed above). The chosen variable is then also tested at every token,
   which is what the labels use, and at the readout token alone. Leaving each token out of its own
   mean matters: with in-sample means, a token alone in its cell gets its own write back, and at
   `longest_cycle` n = 3 a random label with 12 values scored 0.926, above `x2` and the in-degree
   together at 0.889. Left out, the label scores 0.481 against a floor of 0.407. Mean replacement,
   not resampling: within a rank, the remaining variation carries soft gap information that misleads
   when transplanted between inputs.
2. **The return.** For each discrete variable, the cheap returns (the token of the winning type;
   that type broken by value; the mean value over one to three types) are judged against the
   network's answers on held-out inputs. For the six most sufficient variables, scoring rules are
   also fit as a conditional logit over the network's answers (families: value, value², position,
   the variable's type table, pairs with the readout token's type) and pruned family by family
   while agreement stays within 0.005.
3. **The choice.** Among programs within 0.005 of the best agreement: those whose variable is
   within 0.01 of the most sufficient one (layer 1 needs no more than it); of those, the ones
   whose variable best explains layer 0's units, within 0.02 (layer 0 computes it); then the
   cheapest; then the coarsest view of the variable, which makes the sharpest claim about what
   layer 1 needs (`min(above, 2)`: the largest, the second, or the rest). The **unit fit** is the share of all of layer 0's OV and MLP unit activity, weighted
   by variance, that position, value and the variable explain, with leave-one-out cell means. It
   relies on TGA's privileged basis: each unit is a coordinate worth explaining on its own.
   Sufficiency alone can't separate variables that all give layer 1 what it needs. A model
   compiled from the suppress-max program writes where the maximum is on its OV units, but its
   lexicographic readout works just as well when told only which token is second, and the cheaper
   counting program won until the unit fit was added (`top_at` explains its layer-0 units at 1.00,
   `above == 1` far less).
4. **The notes.** For each layer-0 OV and MLP unit, the R² of its activation from position and
   value, and then with the variable (the units that carry it); layer 0's attention (entropy, and
   whether it broadcasts an extreme); the readout's weight on the chosen token, and each key token's
   vote through W_o, the final norm and the unembedding, which splits attention's margin between
   the chosen token's own vote and everyone else's; and the answer's whole logit margin, split
   into layer 1's attention, layer 1's MLP and the readout token's own residual (at the final
   norm's actual scale, the three parts add up exactly).

For `longest_cycle`, every one of the n^n inputs is used. Layer 0's candidates are `x[x[i]]` and
the in-degree; the return is a decision tree (Gini splits, pruned while agreement stays within
0.005 of the full lookup table) over counts of node kinds, chosen greedily.

What the tests can't see. Sufficiency tests the interface between the layers; layer 1 is checked
only by behavior, so a return that matches the network's answers is not shown to be how layer 1
computes them. A variable that is merely correlated with what layer 0 computes can pass too, if
the correlation is tight enough for layer 1's purposes. And for a near-perfect network every
correct program matches, so the choice between algorithms has to come from what layer 0 carries,
not from agreement.

### The levels

1. **By hand.** The suppress-max seed was first read by hand in this work: layer-0 attention by
   query rank and key rank, then each key token's vote at the readout.
2. **Patterns.** The grid shows a handful: counting layer 0 with a pointer readout; counting with
   an elimination readout; broadcast of the maximum with an elimination readout, and its mirror at
   n = 3 (find the minimum, take the smallest of the rest); the readout token
   answering from its own state when it is the answer (it attends to itself little, 0.12 in
   argmedian n7); one pointer step plus a bag for `longest_cycle`; positional preferences in d = 2.
3. **Automatic.** Every program in `data/summary/zoo_programs/` came out of `zoo decompile` with no
   one looking at the model. That is the level this work reaches for the whole grid; the labels say
   how much of each program to trust.

## Compiling programs into TGA

`tga_algzoo/compile.py`. TGA's nonlinearities can be tamed so that weights can be written by
construction:

- **A dominant constant.** Every position embedding carries C = 1000 in one residual slot, and
  every other slot stays small (values, counts, flags). The residual's norm then varies by about
  1e-4 across inputs, so every RMSNorm is a fixed scale √d / C, and every read of a token shares
  the same small error factor, which leaves signs and comparisons exact.
- **SiLU in its two regimes.** A pre-activation of 20 or more is linear and one of exactly 0 is 0,
  so q and k can be one-hot (positions) or near-constant (a large constant channel tilted by a
  value). In the MLP, `SiLU(z + ½) − SiLU(z − ½)` is a step and `SiLU(G z) / G` a ramp, so counts,
  comparisons and integer tests are sums of steps and ramps. Integer tests are flat for ±0.25
  around each integer, so a count read back slightly shrunk by the norm stays on its value.
- **Gains for hardness.** The query gain is free, so any head can be made as hard as needed.

Blocks (`Builder`): a positional head; an argmax head (key `(B + a·score, B − a·score)`, query
gains `(g, −g)`); a select head whose key is a constant channel plus one ramp per knot of an integer
function, with the knot weights as query gains, so the readout itself tests `above[j] == t`;
MLP steps, ramps and piecewise-linear integer functions; a one-hot product for `v[j] == j`.
`compile_program` schedules each statement at the first layer whose residual holds its inputs.
`hand_argmax(n)` is level 1: a one-layer argmax written matrix by matrix (147 nonzero weights at
n = 10), exact on 65k inputs.

Compiled textbook programs:

| program | compiled size | matches the program |
|---|---|---|
| 2nd_argmax n10: count larger, return `above == 1` | d 100, 2 layers, 10 heads, MLP 20 | 99.89% |
| argmedian n7: `above == 3` | d 49, 2 layers, 7 heads, MLP 14 | 99.85% |
| median n10: mean where `above in (4, 5)` | d 100, 2 layers, 10 heads, MLP 20 | RMSE 0.0072 |
| 2nd_argmax n8: `top_at`, then the largest of the rest | d 27, 2 layers, 1 head, MLP 8 | 99.84% |

Counting compiles to two layers, like the twins: one positional head per position gathers every
value to every token, two step units per position count, and the readout's key tests the count.
The misses are near-ties: inputs whose values lie within about 1e-4, below the steps' resolution
(the median error of the compiled median is 4e-6). Decompiling a compiled model recovers its
program: the counting model comes back as counting (sufficiency 0.998), the suppress-max model as
`top_at` (its layer-0 units explained at 1.00).

### The round trip

`zoo round-trip` compiles every decompiled program and compares the compiled model with the
network the program came from (65,536 fresh inputs each):

| task | compiled | compiled model vs its program | compiled model vs the original network |
|---|---|---|---|
| 2nd_argmax | 77 of 140 (77 of 86 strong) | median 99.92%, worst 99.80% | as close as the program, within ±0.003 |
| argmedian | 49 of 80 (46 of 47 strong) | median 99.89%, worst 99.75% | as close as the program, within ±0.003 |
| median | 37 of 75 | 1 − RMSE/sd median 0.985, worst 0.980 | within 0.01 of the program's |
| longest_cycle | 0 of 100 | | |

For example, the suppress-max seed above (a trained model with d = 10, 2 layers) compiles back into
a model with d = 27, one head and 8 MLP units that agrees with the trained network on 99.3% of
inputs. Not compiled yet: fitted scoring rules (the weak twins, 97 programs), reductions over
other tokens or means (35: `top_other` and `avg`, mostly median n = 2, and a few nearest-neighbour
values) and `longest_cycle`'s data-dependent pointer `x[x[i]]` with its decision tree (100).

## Open threads

- The near-miss errors of strong-but-imperfect twins: not isotropic comparison noise. Position- or
  value-dependent?
- `longest_cycle` past n = 4: which node identities the readout combines.
- What the readout token computes in the broadcast seeds: its own layer-0 state holds both of the
  top positions, softly.
- Layer 1 is checked only by behavior. An interchange test (patch the readout's inputs from
  another input with the same program state) would check the return the way sufficiency checks
  the variable.
- Compiling fitted scoring rules, `top_other`, and `longest_cycle`'s pointer and decision tree.
  The blocks can build these: a gather of `x` at `x[i]` is a data-dependent pointer head, and the
  bag readout needs counts of node kinds.
- The compiler's resolution. Steps and argmax heads separate values about 1e-4 apart, and the
  argmax head's two large opposite terms cancel in float32. Compiled models need d ≥ n² for the
  gathers, and query gains up to about 1e6, which would overflow in fp16.
