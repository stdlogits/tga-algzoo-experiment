# To do

By a9lim. What we've decided to build next. Questions we haven't settled yet are in
[to-check.md](to-check.md). An item leaves this list when it lands, and what it does is then written
up in [compiler.md](compiler.md), [catalog.md](catalog.md) or [shrdlu.md](shrdlu.md).

The compiler and decompiler as they stand are v0.1. With everything on this list they become v0.2.

## Language

- **`repeat` over several streams at once.** Each stream is `(name start step)`, all of them update
  together, and the last expression is the result. The one-stream form stays. List length by doubling
  is then size 27, where today it takes two numbers packed into one, at size 59:

  ```scheme
  (define (length x)
    (repeat 3 ((p x                      (each i (p (p i))))
               (d (each i (!= (x i) i))  (each i (+ (d i) (d (p i))))))
      d))
  ```

## Decompiler

- **Answers first.** Search for short programs that give the listing's answers, and let the swap test
  decide whether one explains it. Turn to the heads only when none does. The search finds 19 of 22 tasks
  this way, and still needs the heads for dyck and induction
  ([compiler.md](compiler.md#the-decompiler)).
- **Explaining means passing the swap test.** Replace the listing's attention with the attention the
  program implies, for every head at once, and count the answers that stay the same. A program
  explains a listing when its answers survive the swap. Fixed weights per key token and per place are
  allowed, and printed as a note, because a trained head that counts often leans a little toward some
  of them. This replaces the share of units explained as the bar. That share can't tell `mode` from
  `mode-by-token`, and the swap can: with the program for `mode` swapped in, the listing compiled from
  `mode-by-token` keeps 29% of its answers.
- **Weighted averages.** Heads whose score is a weight per token or per place, read as `average-by`.
- **A set of matches.** A head can average over every key that matches, and leave `first` or `last` to
  be worked out from that set. This is how grown prev_same and position_of models do it.
- **Heads that share a selection by anything**, not only by the query's token. rotate's two heads split
  the pairs of (x_0, place) between them.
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
