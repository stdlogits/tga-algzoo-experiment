# To check

By a9lim. Questions to test before deciding what to build. What we've decided to build is in
[to-do.md](to-do.md). When a question is answered it leaves this list, and the answer goes in
[compiler.md](compiler.md), [catalog.md](catalog.md) or [how-models-work.md](how-models-work.md).

- **What sort, mode and count_distinct hold between layers.** It isn't the variable their programs give
  ([how-models-work.md](how-models-work.md#what-a-token-holds-between-layers)). The same goes for
  unmasked prefix_parity in some seeds. These are the weighted averages on the to-do list, seen from the
  other side.
- **Hardening.** Does a soft trained head keep its answers when its gains go up, and does the program
  read more easily then?
- **Does training pick the short program?** Train on inputs where two programs agree, then see which one
  the model follows where they differ. Does it go by the program's size, by the compiler's units, or by
  neither? The answers-first search can list the programs that fit the training inputs.
