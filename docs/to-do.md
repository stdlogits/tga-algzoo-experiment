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

- **Listings that keep working as inputs grow.** Some patterns need gains or values that grow
  exponentially with length, as flip_flop's doubling does. The compiler should pass those over when
  another pattern fits, and look for the fewest units among the rest. flip_flop then takes 3 units, with
  a head that selects, where it now takes 2. The range a listing needs is printed beside its units.
- **`rank` on discrete values.** Its linear programs are too large, and the catalog already has a direct
  pattern for it.
- **Soft `last` and `first`.** Average over the matches with a small tilt, and read the answer from where
  the average lands. It should bring prev_same within a trained model's range of logits, at the same
  8 units.
- **An optional cap of 30 on a head's logits**, off by default, for sizes that are fair to set beside
  grown models. A head's logits are `max |γ| · √D` at most. Trained d 32 models on discrete inputs stay
  under 27, and 90% of the heads at d 8 under 28.
- **Values carried on a circle**, with the cap. A chained lookup writes the value it fetched as a point on
  a circle, in two OV units, where the compiler now writes one number in one unit. The next head can
  then tell neighbouring values apart with far fewer logits. Under a cap the compiler tries one number,
  then a circle, then three numbers; without one, a single number stays the smallest. Built by hand,
  hop4 on 6 values takes 8 units (4 + 4 + 0) and is right on every input with heads of 15 logits, where
  the compiler's 6 units need 938. hop8 on 8 values takes 12 units at 15 logits, where the compiler's 9
  need 2,339.
- **Saying when a program doesn't fit.** Under a cap some programs have no listing we can find (argmax
  and position_of had none at 40), and the compiler should say so plainly. So can length: dyck has
  none past 10 tokens, and kth_one at 12 stops with a `TypeError`.
