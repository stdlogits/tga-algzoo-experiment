# To do

What we've decided to build next. Questions we haven't settled yet are in [to-check.md](to-check.md). An
item leaves this list when it lands, and what it does is then written up in [compiler.md](compiler.md),
[catalog.md](catalog.md) or [shrdlu.md](shrdlu.md).

v0.1 was the first compiler and decompiler. With everything on this list they become v0.2. Some of it
has landed: `repeat` over several streams ([shrdlu.md](shrdlu.md#forms)), and a decompiler that searches
from the answers first and has to pass the swap test ([compiler.md](compiler.md#the-decompiler)).

## First: the catalog and shrdlu

- **The catalog in two parts.** [catalog.md](catalog.md) goes from a shrdlu form to the whole head that
  computes it, which is the compiler's direction. The reader starts from a unit. So part 1 says what one
  unit can say: a QK channel is something about the query times something about the key, an OV unit is
  "if something is true of me, bring the average of one thing", and an MLP unit is how far something is
  past a threshold, times a value. Part 2 says how units add up to a form. `=` is several channels with
  the same code on both sides, whatever the code is, `<` is a one-hot code against a "less than" code,
  and `&` is two scores added. Then a new code, such as values on a circle, works for every form that
  matches things.
- **`each` over values.** `(each (v values) e)` is a list with one entry per value, as in
  `(let* ((counts (each (v values) (count j (= (x j) v))))) ...)`. sort, mode and count_distinct hold
  this between layers, and shrdlu can't name it. It doesn't make programs shorter, so the last
  shortening step may fold it back in.
- **`(? L1 H0)`**, a hole that names the head that couldn't be read. A program with a hole can't run.

shrdlu gets no words for channels, gates or codes. Those are how, and it says what.

## Decompiler: read the model one layer at a time

Today's decompiler guesses whole programs and uses the weights only to check them. The number of
programs grows exponentially with their length, so the search has to throw most of them away, and it
once threw away the right one ([rotate](compiler.md#how-far-the-answers-go)). v0.2 should get the
program out of the weights instead. The search stays, as a fallback and a second opinion.

What a reading should look like, for rotate:

```
             a head looks where            and brings    so a token now holds
start                                                    i, (x i)
layer 0      j = 0                         (x j)         i, (x i), (x 0)
layer 1      j = (% (+ i (x 0)) n)         (x j)         the token at that place
readout      says that token

(define (rotate x)
  (each i (x (% (+ i (x 0)) n))))
```

### The loop

1. **Start with what a token holds.** Before layer 0 that is its place and its value.
2. **Write down each unit.** Every unit is a product with one simple thing on each side. A QK channel is
   something about the query times something about the key, and a head's score is the sum of its
   channels. An OV unit is a gate worked out from the query times the average of a value read at the
   keys. An MLP unit is a gate times a value, both at one token. SiLU and the norms act on units one by
   one, so a unit is a meaningful thing to read. Each side depends only on what one token holds, so it
   is a short list with one entry per state, and no table over pairs of states is needed. Added up, the
   units of a head are exactly an `(average-by j score value)`, so we start from something true and only
   simplify it.
3. **Name where the head looks.** Name the two sides of each channel from what the tokens hold, then put
   the channels together: `(key thing) = (query thing)`, an order, or a short weight. If the scores are
   far enough apart the head picks a token, and if they are level it adds up.
4. **Name what it brings.** Each OV unit brings one number. The place the head looks and the value the
   unit reads there make a new variable, such as `(x (x i))`. MLP units add no variables. They only work
   something out from the ones a token has, and we name that when a later layer reads it, as with a
   count folded into a parity.
5. **Keep only what is read.** If no later unit can tell two states apart, they are one state.
6. **Check.** Hold the model to the names so far and count the answers kept. The bar is 99%, as in the
   swap test. Then read the next layer the same way.
7. **Read the answer** off the last variables, and shorten the program with local rewrites.

There is still a search in steps 3 and 4, but it is for one short name at a time. The work should grow
with the number of heads, not with the length of the whole program.

**Where inputs come in.** Layer 0's tables need none, since a token's state there is only its place and
value. For later layers, sample inputs say which states occur and what the model holds in each, with the
layers below held to their names. They are also used for the checks. They are never used to guess a
program from its answers.

**Why we think it works.** We tried parts of it on 216 census models with two or three layers. Given a
list of about 60 simple variables, at most three of them settle what layer 1 reads in 177 of the models
(R² .99 on new inputs). Most of the others are sort, mode and count_distinct, which hold the [whole
histogram](how-models-work.md#what-a-token-holds-between-layers). At d 32 the layer 1 heads of rotate,
masked induction and most of the hops then read as the looks we expect.

Single units read well too. These are four QK channels of one hop4 head at d 32, straight from the
weights. Each asks about one place, and the head as a whole looks where `j = (x i)`:

```
query side, by the value x_i                 key side, by the place j
   0     1     2     3     4     5              0     1     2     3     4     5
 -.4   -.4   -.4   -.3   -.3   3.2             .2   -.2   -.4    .3   -.3   3.6
 -.1   2.5   -.2   -.1   -.2   -.3            -.4   3.5    0    -.1   -.3   -.2
  .1   -.2   2.2   -.2   -.2   -.3            -.3   -.3   3.7   -.3   -.3   -.1
 -.2   -.1   -.2   -.1   1.9    .2            -.4    .2   -.4   -.4   3.7   -.3
```

In layer 0 a head needs about 6 of its 16 channels at d 32, and 3 of its 4 at d 8. Four things were
weaker:

- We wrote the list of variables knowing the tasks. Steps 3 and 4 have to make them from the heads.
- A unit is often about two things at once. In layer 0 the place alone or the value alone gives 50 to 60% of the
  channel sides (R² over .9). In layer 1 one variable gives 13 to 33% of the sides of its units, and two
  give 56 to 77%.
- Many d 8 heads put only .5 to .7 of their attention where the name says.
- In rotate the variable `(x 0)` was found, but not the layer 0 heads that fetch it. The places a head
  could look didn't include a fixed one.

### Keeping tables out

A lookup table isn't an explanation, and a table can hide in a program or in a check.

Size already works against them. A number costs 1 plus its binary digits, and every branch is paid for
([shrdlu.md](shrdlu.md#two-golfers)). A `cond` that lists an arbitrary function of six values costs
about 50, and packed into one big constant some of them cost 37, where all of hop2, `(x (x i))`, costs
5. But that only makes a table lose to a shorter program. A reader that goes one name at a time has
nothing to compare a name with, so it needs rules of its own:

- **A name has to be much shorter than its table.** It may cost at most half of what the `cond` listing
  its values would. On two or three values nothing is much shorter than the table, so there the name is
  kept and the report says it could be a coincidence.
- **At most one fitted number in a name**, such as a scale or a threshold. Other numbers have to come
  from the task: `n`, the number of values, a value or an answer.
- **It has to hold on states it wasn't fitted to.** We leave out part of the states, find the name on
  the rest, and check it on the ones left out. A disguised table gets those wrong.
- **What fails is a hole**, never a longer expression.

The checks have room for tables too. The state test keeps an average for each state, and with enough
variables a state gives away the whole input. "On duty or silent" keeps a constant for each case, which
is 36 in rotate. So each check also runs with wrong names that have as much freedom, and counts only if
those fail. For rotate they do: the right look keeps 98 to 100% of the answers, and three wrong ones
with the same 36 constants keep 18 to 54%. The report prints how many states there are for how many
inputs.

### What to build, in order

1. **Units, up to weighted averages.** Steps 2 and 3 for one head: the two sides of each channel, and a
   short expression for the weights they add up to, under the rules above. This comes first because
   every other kind of head is a special case, and because it is most of what's left. About half the d 8
   models with a right program but no explanation attend by something fixed about the query and the key
   ([compiler.md](compiler.md#what-isnt-explained)), and sort, mode and count_distinct hold weighted
   averages between layers.
2. **The state test.** Step 6 for what a token holds: replace what every read after a layer sees by its
   average over the tokens that agree on the named variables, and count the answers that stay
   ([how-models-work.md](how-models-work.md#what-a-token-holds-between-layers)). It is printed beside a
   wrong variable's score. The answer can't be one of the variables, or any program would pass. So this
   test can't judge the last layer. There the swap test checks heads that pick, and for heads that add
   up the evidence is the table itself.
3. **The loop.** Steps 4, 5 and 7, from layer to layer, with the program printed as one `let*` line for
   each variable.
4. **Ways heads share or blur a look.** Each is something we've seen a model do:
   - *On duty or silent.* Heads share the cases of one look. In each case a head either looks where the
     name says, or says one constant. A case is a place and where the program looks from it. With this,
     rotate at d 8 keeps 98 to 100% of its answers, not 72 to 90%. When the case gives the answer away,
     as in position_of, the test has to say so, like `bare` does.
   - *A set of matches.* A head averages over every key that matches, and `first` or `last` is worked
     out from that set. This is how grown prev_same and position_of models do it.
5. **Answers the readout works out.**
   - *The largest.* A program that ends in `find` the best needs no head on the winner if each place's
     logit grows with its score, as in argoutlier. We accept that when the logits are in the order of
     the scores.
   - *Sums over pairs.* `(sum i (count j ...))` may count a pair at either end, as inversions does.
6. **Holes.** When a head or a variable can't be named, the program is still printed, with a marked hole
   where the name would go. Beside it goes the share of answers that stay when everything in the hole is
   replaced by its average, so the number is what the named part explains alone. We never print a table.
7. **The search as a second opinion.** Run today's search too, and say whether the two programs give the
   same answers and which tests each one passes. If the reading has a hole, the search's program is
   printed below it, marked as found from the answers.
8. **A tolerance for ties**, on continuous inputs. A disagreement is forgiven when the model thought the
   program's answer at least 1/20 as likely as its own
   ([how-models-work.md](how-models-work.md#when-is-a-mistake-a-tie)). The share forgiven is printed
   next to the program.
9. **Continuous inputs.** Their states can't be listed, so the tables become curves on a grid of values.
   Until this lands, the twins and the other continuous models are read by the search.
10. **Fourier codes**, for modadd. The program stays `(% (+ a b) 17)`, and the reader has to recognize
    the pattern.

### How we'll know it works

- **Compiled listings first.** We know the program each one came from, so a wrong name shows at once.
  Then the d 32 models, which are the clearest, and then d 8.
- **Tasks it wasn't built on.** Held out from the start: since_zero, longest_cycle, and the ring and
  list-length models of [linked-lists.md](linked-lists.md). We don't look at how the reader does on them until
  the end. Otherwise the names a head can have would quietly be fitted to our tasks.
- **Against today's numbers.** The search explains 31 of 72 models at d 8, 12 of 24 at d 32, 32 of 35
  compiled listings and 34 of 39 small ones. For each we'll print how many the reader names with no
  holes, and how often it agrees with the search.
- **Scaling.** The time to read hop2, hop4 and hop8, and models from one to three layers, beside the
  search's.

**What we expect to be hard.** Small kth_one really does something else, and should come out with a
hole. Units that mix two variables are common, and d 8 has the fewest units to spread things over. A
token that holds several variables also has a lot of states. Reading by unit keeps the lists as long as
the number of states, not its square, but for models much larger than these we would have to sample
them.

## Compiler

None of this waits for the decompiler. The price comes first, because the two items after it are only
chosen once precision costs something.

1. **A price on precision.** The compiler counts units and nothing else, so it buys fewer of them with
   huge logits and finely graded values. Add those to the cost, and it uses them only when nothing
   cheaper works. The cost of a listing is its units, plus `log2(1 + L / 30)` for each head, where L is
   the most logits it can produce (`max |γ| · √D`), plus the same for each value carried, where L is the
   number of levels its readers have to tell apart. So each doubling past 30 costs about one more unit.
   30 is about where grown models stop: d 32 models on discrete inputs stay under 27, and 90% of the
   heads at d 8 under 28. Gains need no price of their own, since the logits are made of them.

   The price is a log for the same reason a number in shrdlu costs its binary digits. Charged in full,
   logits swamp the units: prev_same's 236,275 would add 7,876 to its 8 units, where the log adds 13.
   Among listings we already have, this picks:

   | task | fewest units | with the price |
   |---|---|---|
   | hop4 | 6 units, 982 logits | 8 units, 30 logits, values on a circle |
   | position_of | 6, 3,200 | 7, 343 |
   | argmax | 7, 9,604 | 9, 472 |
   | prev_same | 8, 236,275 | 16, 72 |
   | kth_one | 20, 27,809 | 20, 12,647; nothing better is known |

   At half the rate prev_same goes back to its 8 units, and at a quarter hop4 and position_of go back to
   their 6. A rate of 0 gives the fewest units, as now, so the rate is an option.

   It should also favour listings that keep working as inputs grow. In flip_flop's 2 units a value
   doubles at every token, from 122 levels at 4 tokens to 2,932 at 8 and 65,938 at 12, so the price rises
   by about a unit per token. By our estimate, the 3-unit version with a head that selects is then
   cheaper at 6 tokens already. But the price is worked out at one length, so the logits and levels are
   printed beside the units.

   The search can't stop at the first size that works any more. It goes on until the units alone cost
   more than the best listing found.
2. **Values carried on a circle.** A chained lookup writes the value it fetched as a point on a circle,
   in two OV units, where the compiler now writes one number in one unit. The next head can then tell
   neighbouring values apart with far fewer logits, which the price above makes worth a unit. The
   compiler tries one number, a circle and three numbers, and keeps the cheapest. Built by hand, hop4 on
   6 values takes 8 units (4 + 4 + 0) and is right on every input with heads of 15 logits, where the
   compiler's 6 units need 938 in one head. hop8 on 8 values takes 12 units at 15 logits, where the
   compiler's 9 need 2,339.
3. **Soft `last` and `first`.** Average over the matches with a small tilt, and read the answer from
   where the average lands. It should bring prev_same within a trained model's range of logits, at the
   same 8 units.
4. **`rank` on discrete values.** Its linear programs are too large, and the catalog already has a direct
   pattern for it.
5. **Longer inputs.** The compiler finds no listing for dyck past 10 tokens, and kth_one at 12 stops with
   a `TypeError`. When it finds nothing, it should say so plainly.
