# To check

By a9lim. Questions to test before deciding what to build. What we've decided to build is in
[to-do.md](to-do.md). When a question is answered it leaves this list, and the answer goes in
[compiler.md](compiler.md) or [catalog.md](catalog.md).

- **Small kth_one.** Its programs give every answer, but only 60 to 76% survive the swap test, where
  34 of the other 36 small models keep 99%. The 6-unit model we read looks near where the k-th one
  should be, given how many there are ([compiler.md](compiler.md#training-below-the-compilers-size)). Do
  these do the same?
- **hop2 with half a pointer.** Two 3-unit models are right on every input with about half the attention
  on place x_i for some values. What is the other half for?
- **rotate.** Its best head follows the answer except when the answer is on the token itself or at
  token 0. What happens there? The program is right, and 72 to 90% of the answers survive the swap at d 8.
- **What the adding heads carry.** The swap test only asks where heads look, so it can't check a program
  whose heads add evenly. A second test could swap what they add: give a head the output it has on
  another input where the program's reductions are the same, and see whether the answer stays.
- **inversions and argoutlier.** Swapping in heads that compare values, as the other continuous tasks
  have, keeps only 33 to 41% and 73 to 80% of their answers.
- **Linked lists** ([linked-lists.md](linked-lists.md)). How do the list-length models keep their count?
  And why do induction models store a place only at d 8 and only without the mask?
- **Hardening.** Does a soft trained head keep its answers when its gains go up, and does the program
  read more easily then?
- **The tie tolerance.** 0.001 covers 63 to 82% of the d 32 models' mistakes, and 20 to 44% of the d 8
  models' and the twins'. Is a fixed number right, or should it follow the model's own blur?
- **Does training pick the short program?** Train on inputs where two programs agree, then see which one
  the model follows where they differ. Does it go by the program's size, by the compiler's units, or by
  neither? The answers-first search can list the programs that fit the training inputs.
