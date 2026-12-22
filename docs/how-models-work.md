# How the hard models work

The decompiler finds a right program for these models, but the [swap test](compiler.md#the-swap-test)
says the heads don't look where the program does. Here is what they do instead. Each reading is tested
on the model: we build it in, and count the answers that stay.

| | what the model does | answers kept with that built in |
|---|---|---|
| [rotate](#rotate-two-heads-share-the-cases) | two heads share the cases, and the idle one says something fixed | 1.00, .98, 1.00 at d 8, all at d 32 |
| [hop2, one 3-unit model](#hop2-with-half-a-pointer) | looks at two places at once and cancels one of them | needs it: .62 without |
| [argoutlier](#argoutlier-the-readout-picks) | collects every distance, and the readout picks the largest | .92 to .94 |
| [inversions](#inversions-each-pair-is-counted-at-one-end-or-the-other) | counts each pair once, at whichever end | .94 at d 32, .87 to .88 at d 8 |
| [small kth_one](#small-kth_one-leans-and-never-picks) | leans toward some of the ones and reads the answer off the blend | in part: .74 to .89 |

The list-length and induction models are in [linked-lists.md](linked-lists.md).

## rotate: two heads share the cases

The answer for token i is the token at place (i + x_0) % 6. For most pairs of shift and place, one of
the two layer 1 heads is on that place and the other is somewhere else. Which head is on the answer,
in d 8 seed 2:

```
shift x_0    place 0     1     2     3     4     5
    0            H0    own   own   own   own   own
    1            H1    H0    H0    H1    H1    tok0
    2            both  H1    H1    H1    H1    H1
    3            H1    H1    H0    H1    H1    H1
    4            H1    H1    H0    H1    H1    H1
    5            H1    H1    H0    H0    H1    H1
```

In a few cases neither head goes. With shift 0 the answer is the token's *own*, and sometimes when it is
*token 0*, that is the shift, which layer 0 has already fetched.

An idle head isn't noise. Replace its output by one constant per place, and the answer is lost for most
tokens at shift 0 (.34 to .47 kept at d 8), and almost nowhere else. Let the constant also depend on the
shift, and all of them come back. So one thing an idle head says is "the shift is 0, use your own
token".

Layer 0 shares x_0 by its *value*. A head looks at token 0 only for some shifts, and at a token that
says nothing for the others:

```
weight on token 0, seed 0, from place 3
x_0        0     1     2     3     4     5
head 0   .98   1.0   1.0   .03   .06   .06
head 1   .91   .39   1.0   1.0   1.0   1.0
```

Built in: in every case, a head either looks at the program's place or says one constant for that case,
in both layers at once. That keeps 1.00, .98 and 1.00 of the answers at d 8, and all of them at d 32. If
every head only says its constant, 20 to 30% stay. The d 32 models hardly need it: with every head always
on duty they keep .98 to 1.00.

## hop2 with half a pointer

One model with 3 units is right on all inputs, yet for four of the six values it puts only half its
attention on place x_i:

```
query's token    place 0    1     2     3     4     5
      0            .50     0    .49    0    .01    0
      2            .49     0    .49    0     0    .01
      1             0     .50    0     0     0    .50
      5             0     .52    0     0     0    .48
```

Tokens 0 and 2 look at the same two places, but 0 has to answer x_0 and 2 has to answer x_2. The two
places carry values of opposite sign, near +8 and −8, and the *scores* depend a little on what each
place holds. For query 0, a change in x_2 moves the value one way and the weight the other, and the two
cancel. The head's output for query 0 then depends on x_0 (99% of its variance) and not on x_2 (0%), and
for query 2 the other way round.

Fix the weights so that they can't depend on what the places hold, and 62% of the answers stay. The
other four 3-unit models (two of hop2, two of reverse) keep 98 to 100%, and every larger one keeps them
all. It looks like a trick for a model with no channel to spare: four directions to tell apart instead
of six, at 8 logits.

## argoutlier: the readout picks

The program finds the mean, each token's distance from it, and the token with the largest distance. The
models follow it up to the last step:

- **The centre is the mean.** The answer is the largest or the smallest value. All six models choose
  between them by the same sum over the sorted values, with weights 1, −.5, −.5, −.5, −.5, 1. That is
  the rule for the mean, to within .01.
- **No head goes to the winner.** The last token gathers all six distances, and each place's logit grows
  with its own. With x_j − mean on top and the logit below, d 8, seed 0:

```
 -2.5   -1.75   -1.25   -.75   -.3    0    .3    .75   1.25   1.75   2.5
 15.8    11.8     6.6    2.2   .35    0   .31    2.1    6.7   11.9  15.9
```

So "the largest" is done by reading the largest logit. Work each logit out from the place's own value
and the mean, and 92 to 94% of the answers stay. The swap test wants a head that looks at the winner,
and there is none. A program that ends in `find` the best can always be computed this way when the
answer is a place.

## inversions: each pair is counted at one end or the other

The expected answer is a sum over the 15 pairs (R² .993 in the five models we fitted), and every pair
adds the same step when it goes out of order: .97 to 1.00 at d 32, .81 to .98 at d 8. Nearly all the
mistakes are near-ties. That is the program. Such a sum, rounded, gives 94% of the d 32 models' answers
and 87 to 88% of the d 8 models'.

The program counts a pair at its later token. The models don't care which end does it. The share of each
pair's step that the later token holds, d 32, seed 0:

```
pair    0,1  0,2  1,2  0,3  1,3  2,3  0,4  1,4  2,4  3,4  0,5  1,5  2,5  3,5  4,5
later   .93  .91  .94  .32  .98  .01  .06  .96  .05  .99  .04  .02  .04  .99  .03
```

14 of its 15 pairs are held almost entirely at one end, 7 of them at the later token. Seed 2 is the same
(13 of 15) with other pairs. Seed 1 and the d 8 models split many pairs between both ends. The total is
the same either way, so training has no reason to prefer one.

## Small kth_one leans, and never picks

The program counts the ones up to each token, and finds the first count that reaches the number wanted.
We read twelve models at d 8 or the compiler's size, and none does this:

- **Keys and values are only "a one at this place".** Hold them to that and 89 to 99% of the answers
  stay, with no count at all.
- **Queries know which one they want and how many ones there are.** With the keys and values held as
  well, and among tokens that have an answer, holding the query to its place keeps 44 to 72%. Adding the
  number of ones makes it 52 to 78%, and the sum of the ones' places 65 to 92%. The rest is finer detail
  about where the ones are.
- **The head leans, by 2 to 5 logits.** Some models lean toward where the k-th one should be, and some
  lean away from it. Our reading is that any lean will do if the later
  units can read the answer off the blend.

Logits by place in one of the clearest models, on inputs with four ones, relative to its best place:

```
wanted   usually at    place 0     1      2      3      4      5      6      7
first        0.8         -0.2   -1.1   -2.4   -1.5   -1.8   -2.6   -3.8   -3.1
second       2.6          0.0   -0.3   -2.4   -0.6   -0.4   -0.8   -2.1   -2.6
third        4.4         -1.5   -2.6   -2.6   -0.9   -0.2    0.0   -0.5   -2.3
fourth       6.2         -3.4   -2.9   -2.1   -2.5   -1.9   -1.0    0.0   -0.3
```

So "answers only" is the right verdict on these. The d 32 models come closer to picking: their best head
has 45 to 77% of its weight on the answer.

## What a token holds between layers

Much of the above came from one check. Take what every read after layer 0 sees, replace it by its
average over all tokens that agree on a few named variables, and count the answers kept. If a program is
what the model does, the variables it gives a token partway should be enough. Three seeds each, d 32
then d 8, with the token and its place always included:

| | the program's variable | kept | with a wrong variable |
|---|---|---|---|
| hop4, two layers | links 2 and 3 long | 1.00 1.00 1.00, 1.00 1.00 1.00 | .49 to .54 |
| hop8 | links 2, 3 and 4 long | 1.00 1.00 1.00, 1.00 1.00 1.00 | .48 to .58 |
| rotate | x_0 | 1.00 1.00 1.00, 1.00 1.00 1.00 | .38 to .49 |
| induction, mask | the token before | 1.00 1.00 1.00, 1.00 1.00 1.00 | .54 to .58 |
| majority | the number of ones | 1.00 1.00 1.00, 1.00 1.00 1.00 | .75 to .89 |
| dyck, mask | the depth | 1.00 1.00 1.00, 1.00 1.00 1.00 | .93 to .95 |
| prefix_parity, mask | ones so far | .82 1.00 1.00, .96 1.00 .94 | .66 to .93 |
| induction, no mask | the token before | .97 .98 .97, .87 .89 .88 | .62 to .88 |
| kth_one | ones so far | .92 .81 .82, .87 .92 .81 | .84 to .90 |
| mode | copies of its token | .86 .91 .85, .85 .83 .86 | .73 to .84 |
| sort, six values | tokens up to its own | .83 .96 .98, .80 .87 .93 | .73 to .97 |

The first six rows hold exactly what the program says, and this works for heads that add, such as
majority's, which the swap test can't judge. The last three don't: they work some other way.

sort, mode and count_distinct hold more than their programs ask for: how many of *each* value there are,
the whole histogram. Given a token, its place and the histogram, what layer 1 reads is settled to .998
or better in sort (R², four to nine values), .99 in mode, and .92 to .999 in count_distinct. Layer 0
collects a weighted average of everything, and layer 1 works the answer out from it.

**The answer can't be one of the variables.** Averaging over tokens with the same answer keeps the
answer, whatever the model holds. With the answer allowed, kth_one passes at .97 to 1.00. So a program
with one step, like hist, has nothing to test this way.

## When is a mistake a tie?

On continuous inputs a right program still disagrees with the model on near-ties. A fixed tolerance has
to know what a near-tie is in each task, and models differ in how blurry they are. Asking the model is
simpler: forgive a disagreement if the model thought the program's answer at least 1/20 as likely as its
own.

| | right | mistakes forgiven within .001 | mistakes forgiven by the model | a wrong program's, by the model |
|---|---|---|---|---|
| argmax, 2nd_argmax, argmedian, argsort, d 32 | .998 to 1.00 | .45 to .95 | .89 to 1.00 | .00 to .01 |
| the same, d 8 | .983 to 1.00 | .08 to .63 | .79 to .98 | .00 to .03 |
| argoutlier | .993 to .996 | .13 to .25 | .96 to .99 | .07 to .13 |
| inversions, d 32 | .977 to .988 | | .92 to .94 | .03 to .04 |
| inversions, d 8 | .83 to .85 | | .92 to .93 | .33 to .41 |

The wrong programs are close ones, such as farthest from the *median*, or one inversion too many.
(argsort has none.) Only the d 8 inversions models are too unsure for the rule to mean much.
