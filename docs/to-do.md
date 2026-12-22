# To do

By a9lim. What we've decided to build next. Questions we haven't settled yet are in
[to-check.md](to-check.md). An item leaves this list when it lands, and what it does is then written
up in [compiler.md](compiler.md), [catalog.md](catalog.md) or [shrdlu.md](shrdlu.md).

## Decompiler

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

- **`rank` on discrete values.** Its linear programs are too large, and the catalog already has a direct
  pattern for it.

## Candidates

From the last round of checks, not decided yet.

- **Soft `last` and `first`** in the compiler: average over the matches with a small tilt, and read the
  answer from where the average lands. It should bring prev_same within a trained model's range of
  logits, at the same 8 units.
- **A cap on a head's logits** as a compiler option, off by default. Capped sizes are the fair ones to
  set beside grown models.
- **Values carried on a circle.** A chained lookup such as hop4 can pass its value on as a point on a
  circle, in two OV units, instead of as one number. That is what lets it compile under a cap.
