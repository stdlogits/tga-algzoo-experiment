# To do

What we've decided to build next. Questions we haven't settled yet are in [to-check.md](to-check.md). An
item leaves this list when it lands, and what it does is then written up in [compiler.md](compiler.md),
[catalog.md](catalog.md) or [shrdlu.md](shrdlu.md).

v0.1 was the first compiler and decompiler. With everything on this list they become v0.2. Some of it
has landed: `repeat` over several streams, lists over values and holes ([shrdlu.md](shrdlu.md#forms)),
the catalog in two parts ([catalog.md](catalog.md)), and a decompiler that reads a model's program out of its
weights, one layer at a time ([compiler.md](compiler.md#the-reader)). The search from the answers is now its
second opinion.

## Decompiler: what the reader can't read yet

In order.

1. **More of the weights.** [Short weights](compiler.md#short-weights) explain 17 of the 79 models that were
   right and failed the swap test. Of the other 62:
   - *Heads that take turns* (rotate, hop3 at d 8) need a score that depends on the case, as in "on duty or
     silent".
   - *Heads that ask whether a value is there* (count_distinct) put nearly all their weight on one value,
     for the tokens that have it. That is `(any j (= (x j) 3))`, and the reader should say so. Which
     values a head has is arbitrary, and the report can list them.
   - *Sums weighted by place* (prefix_parity) aren't read by any of this.
2. **Names that hold on states left out.** Only the finished program is checked on new inputs so far. A
   look should also be found on part of the states and checked on the rest. On two or three values nothing
   is much shorter than a table, and the report should say that such a name could be a coincidence. Short
   weights already have such a check: wrong names of equal freedom have to fail. Looks should get it too.
3. **Sets of matches.** Grown prev_same models average over every match, and `last` is worked out from the
   set. The reader finds the right program in all 12 of them, and short weights explain five, besides the
   two that pass the swap test. The other five keep 93 to 98% of their answers.
4. **Looks that are the answer.** In position_of and prev_same the place to look at is the answer. So when heads
   share the look, "on duty or silent" can't judge it, and says so.
5. **Answers the readout works out.**
   - *The largest.* A program that ends in `find` the best needs no head on the winner if each place's
     logit grows with its score, as in argoutlier. We accept that when the logits are in the order of
     the scores.
   - *Sums over pairs.* `(sum i (count j ...))` may count a pair at either end, as inversions does.
6. **Longer last expressions.** The compiled dyck is named layer by layer, and then no expression is found
   that puts the depth and the break together. The two halves are each short.
7. **Shortening.** Local rewrites, such as `(last (j (<= j e)) (x j))` to `(x e)`.
8. **A tolerance for ties**, on continuous inputs. A disagreement is forgiven when the model thought the
   program's answer at least 1/20 as likely as its own
   ([how-models-work.md](how-models-work.md#when-is-a-mistake-a-tie)). The share forgiven is printed
   next to the program.
9. **Continuous inputs.** Their states can't be listed, so what a side reads becomes a curve on a grid of
   values. Until this lands, neither the reader nor the search takes the twins or the other continuous
   models.
10. **Fourier codes**, for modadd. The program is already `(% (sum j (x j)) 17)`, and the reader has to
    recognize how it's computed.

**Held out until the end:** since_zero, longest_cycle, and the ring and list-length models of
[linked-lists.md](linked-lists.md). We haven't looked at how the reader does on them. Otherwise the names
a head can have would quietly be fitted to our tasks.

**Larger models.** A token that holds several variables has a lot of states: sort on nine values already
has more than half as many as there are tokens in the sample. For models much larger than these we would
have to split a state into parts that are read apart.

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
