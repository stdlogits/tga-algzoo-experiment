# To check

By a9lim. Questions to test before deciding what to build. What we've decided to build is in
[to-do.md](to-do.md). When a question is answered it leaves this list, and the answer goes in
[compiler.md](compiler.md) or [catalog.md](catalog.md).

- **Can training beat the compiler?** 11 of 23 tasks train to every answer in the compiler's own shape,
  so the compiler may not have the smallest one. Train below it, one unit at a time.
- **Small kth_one.** Its programs give every answer, but only 52 to 74% survive the swap test, where
  nearly every other small model keeps 99%. What do its heads do instead?
- **hop2 with half a pointer.** Two 3-unit models are right on every input with about half the attention
  on place x_i for some values. What is the other half for?
- **rotate.** Its best head follows the answer except when the answer is on the token itself or at
  token 0. What happens there?
- **inversions and argoutlier.** Swapping in heads that compare values, as the other continuous tasks
  have, keeps only 33 to 41% and 73 to 80% of their answers.
- **Linked lists** ([linked-lists.md](linked-lists.md)). Do models link tokens up when the task doesn't
  ask for it, as in dyck2 or prev_same? And how do the list-length models keep their count?
- **How much the search finds by itself.** Give the decompiler a listing's answers without its heads.
  The programs it still finds say nothing about the model.
- **Hardening.** Does a soft trained head keep its answers when its gains go up, and does the program
  read more easily then?
- **The tie tolerance.** 0.001 covers 63 to 82% of the d 32 models' mistakes, and 20 to 44% of the d 8
  models' and the twins'. Is a fixed number right, or should it follow the model's own blur?
