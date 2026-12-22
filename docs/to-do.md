# To do

What we've decided to build next. Questions we haven't settled yet are in [to-check.md](to-check.md). An
item leaves this list when it lands, and what it does is then written up in [compiler.md](compiler.md),
[catalog.md](catalog.md) or [shrdlu.md](shrdlu.md).

v0.1 was the first compiler and decompiler. With everything on this list they become v0.2. The goal is a
decompiler that carries over to a model of about 300M parameters, so each item says what it costs as models
grow. [AGENTS.md](../AGENTS.md) has the three ways this can go wrong.

## Decompiler: from heads to units

The [decompiler](compiler.md#the-decompiler) names where whole heads look and what a token holds between layers. It
should name what single units do instead, and only for the units that matter.

1. **The core.** Find the fewest QK channels, OV units and MLP units that keep the answers when every other
   unit is held at one number, its mean. One number, not one per place, or a table over places could hide there.
   The search ranks units by a gradient estimate, drops them in groups, and splits a group only when it
   matters. That takes about (core size) × log(units) runs, where today's one-by-one pass takes one run per
   unit and more. The report says how many units are left and what they keep. Controls: as many units picked
   at random, and as many picked by the estimate alone.
2. **Who a unit listens to.** Each side of a unit (query or key, gate or value, gate or up) is a linear read of
   the residual, and the residual is a sum of writes. So the read splits exactly into one part for the
   token, one for the place and one for each earlier unit. Keep the fewest parts that keep the answers, and
   hold the rest at their means.
3. **What a unit says.** With one or two parts left, a side is a function of one or two things that already have
   names. It should be a short one: a step, a ramp, a bump, one value, a period. If none fits, the unit is a
   hole. Naming it by listing its values is a table.
4. **What units say together.** Rules about codes, not about tasks:
   - *The same code on both sides.* If a head's channels turn the query's variable and the key's variable into
     the same code, the head compares them, and it looks where they are equal. In hop models' strongest
     layer 0 head the two sides correlate at .90 to .93.
   - *Steps or ramps on both sides* compare by order: `<`, `<=`.
   - *Periodic codes* add on a circle, as in modadd's Fourier code.
   - *One value per unit, across units*, is a list over values, as in hist, sort and mode.
   - *An even head over a gated value* counts or sums where the gate and value say.
   - *A soft head that leans* gives an average, and what reads it cuts that into answers (soft `last`).
5. **The described model.** Run the listing with every core unit replaced by its description, each computed from
   the descriptions before it, and everything else at its mean. The answers have to stay. Nothing here needs a
   state to come up twice, so it replaces the state test. The controls are descriptions with wrong names, and
   the same number of units.
6. **The program.** Descriptions put together, one expression for each thing the readout uses, shortened by
   local rules such as `(last (j (<= j e)) (x j))` to `(x e)`. Holes name units, not heads.

**Models built to break it.** Where a rule is right for the wrong reason, a model can be made that shows it:
a head that looks where the answer is but whose values nobody reads, one unit doing two jobs, a comparison
split over two heads, random answers that only a table can give (which should come out as holes), and the same
task computed in two ways.

**Models large enough to matter.** Wider and deeper models on these tasks, then one model trained on many of them,
then a small language model. Tokens there have no order, so "a step" and "a ramp" mean nothing for them, and
what a unit says of a token has to be a set or a direction. We have no rule for that yet.

**Still true from the first round:**

- *Ties*, on continuous inputs. A disagreement is forgiven when the model thought the program's answer at
  least 1/20 as likely as its own ([how-models-work.md](how-models-work.md#when-is-a-mistake-a-tie)), and
  the share forgiven is printed next to the program.
- *Continuous inputs.* What a side reads becomes a curve on a grid of values. Until this lands, the
  decompiler takes neither the twins nor the other continuous models.

**Held out until the end:** grown since_zero and longest_cycle models, and the ring and list-length models of
[linked-lists.md](linked-lists.md). We haven't looked at how the decompiler does on them. Otherwise its
rules would quietly be fitted to our tasks.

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
