# To do

By a9lim. What we've decided to build next. Questions we haven't settled yet are in
[to-check.md](to-check.md). An item leaves this list when it lands, and what it does is then written
up in [compiler.md](compiler.md), [catalog.md](catalog.md) or [shrdlu.md](shrdlu.md).

v0.1 was the first compiler and decompiler. With everything on this list they become v0.2. Its core has
landed: `repeat` over several streams ([shrdlu.md](shrdlu.md#forms)), and a decompiler that searches from
the answers first and has to pass the swap test ([compiler.md](compiler.md#the-decompiler)).

## Decompiler

- **A second swap test, for heads that add.** The first one only asks where heads look, so it can't check a
  program whose heads add evenly, which is 12 of the 31 d 8 models it explains
  ([compiler.md](compiler.md#the-swap-test)). This one swaps what they add: give a head the output it has on
  another input where the program's reductions are the same, and count the answers that stay.
- **Weighted averages.** Heads whose score is a weight per token or per place, read as `average-by`. This
  is most of what's left: about half the d 8 models with a right program but no explanation attend by
  something fixed about the query and the key ([compiler.md](compiler.md#what-isnt-explained)). The
  program should say what, as a short expression and not as a table of weights.
- **A set of matches.** A head can average over every key that matches, and leave `first` or `last` to
  be worked out from that set. This is how grown prev_same and position_of models do it.
- **Heads that share a selection by anything**, not only by the query's token. rotate's two heads split
  the pairs of (x_0, place) between them. Its program is right for all four models, and 72 to 98% of the
  answers survive the swap.
- **Fourier codes**, for modadd. The program stays `(% (+ a b) 17)`; the decompiler has to recognize the
  pattern.
- **A tolerance for ties**, on continuous inputs. A disagreement is forgiven when the program and the
  listing pick tokens whose values are within 1e-3 of each other, and the tolerance is printed next to
  the program. The number is a first guess. It covers most mistakes at d 32 and under half at d 8
  ([compiler.md](compiler.md#continuous-inputs)).

## Compiler

- **`rank` on discrete values.** Its linear programs are too large, and the catalog already has a direct
  pattern for it.
- **Soft `last` and `first`.** Average over the matches with a small tilt, and read the answer from where
  the average lands. It should bring prev_same within a trained model's range of logits, at the same
  8 units.
- **A price on precision.** The compiler counts units and nothing else, so it buys fewer of them with huge
  logits and finely graded values. Add those to the cost, and it uses them only when nothing cheaper
  works. The cost of a listing is its units, plus `log2(1 + L / 30)` for each head, where L is the most
  logits it can produce (`max |γ| · √D`), plus the same for each value carried, where L is the number of
  levels its readers have to tell apart. So each doubling past 30 costs about one more unit. 30 is about
  where grown models stop: d 32 models on discrete inputs stay under 27, and 90% of the heads at d 8 under
  28. Gains need no price of their own, since the logits are made of them.

  The price is a log for the same reason a number in shrdlu costs its binary digits. Charged in full,
  logits swamp the units: prev_same's 236,275 would add 7,876 to its 8 units, where the log adds 13. Among
  listings we already have, this picks:

  | task | fewest units | with the price |
  |---|---|---|
  | hop4 | 6 units, 982 logits | 8 units, 30 logits, values on a circle |
  | position_of | 6, 3,200 | 7, 343 |
  | argmax | 7, 9,604 | 9, 472 |
  | prev_same | 8, 236,275 | 16, 72 |
  | kth_one | 20, 27,809 | 20, 12,647; nothing better is known |

  At half the rate prev_same goes back to its 8 units, and at a quarter hop4 and position_of go back to
  their 6. A rate of 0 gives the fewest units, as now, so the rate is an option.

  It should also favour listings that keep working as inputs grow. In flip_flop's 2 units a value doubles
  at every token, from 122 levels at 4 tokens to 2,932 at 8 and 65,938 at 12, so the price rises by about a
  unit per token. By our estimate, the 3-unit version with a head that selects is then cheaper at 6 tokens
  already. But the price is worked out at one length, so the logits and levels are printed beside the
  units.

  The search can't stop at the first size that works any more. It goes on until the units alone cost more
  than the best listing found.
- **Values carried on a circle.** A chained lookup writes the value it fetched as a point on a circle, in
  two OV units, where the compiler now writes one number in one unit. The next head can then tell
  neighbouring values apart with far fewer logits, which the price above makes worth a unit. The compiler
  tries one number, a circle and three numbers, and keeps the cheapest. Built by hand, hop4 on 6 values
  takes 8 units (4 + 4 + 0) and is right on every input with heads of 15 logits, where the compiler's 6
  units need 938 in one head. hop8 on 8 values takes 12 units at 15 logits, where the compiler's 9 need
  2,339.
- **Longer inputs.** The compiler finds no listing for dyck past 10 tokens, and kth_one at 12 stops with a
  `TypeError`. When it finds nothing, it should say so plainly.
