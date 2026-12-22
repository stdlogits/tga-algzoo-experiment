# Linked lists

By a9lim. Do small TGA models learn linked lists? On tasks that suit them, yes: singly linked, doubly
linked and circular, and lists the model has to link up itself. This is a first look, on small models
with 6 or 8 tokens.

A token is a cell. Its place is its address, its state holds the value and the links, and following a
link is one hard head whose query is the link and whose keys are places. So `(x (x i))` is two `cdr`s,
and a chain of heads walks the list.

To test that a model really walks a list, we **splice** a cell: replace one token's state, between two
layers, with the state that token has on another input. If the states are a list, the model should now
answer as if that one cell had been relinked.

## Lists given in the input

In hop4 and hop8 the token is the link. The census's d 32 models double it: after layer 0 each cell
holds links 1 and 2 steps long, after layer 1 also one of 4. That is a skip list.

Splicing a cell between any two layers, in all three hop4 models and all three hop8 models, gives the
relinked list's answer at every token of 6,000 inputs.

## Doubly linked rings

Here x is one ring through all 8 tokens, in shuffled places: x_i is the next node. The task is the node
5, 6 or 7 steps ahead, which is also 3, 2 or 1 steps back. The input only has forward links. A back link
has to be found, by looking for the token that points here: `(the (j (= (x j) i)) j)`. We trained three
models per task at d 32, and all are right on all 5,040 rings. Training saw every one of those, so the
evidence for a method is in the heads and the splices, not in the accuracy.

- **7 ahead:** all three models with two layers step back once. So do all three with three layers, which
  is enough to walk forward the whole way.
- **6 ahead:** two models write the back link into every cell, then follow it and read the next one.
  Changing only the back link in one cell moves the next node's answer to the new link every time, and
  leaves the tokens beyond those two alone. The third stores the link 2 ahead, and finds the token whose
  link points at it.
- **5 ahead:** in two of three models, layer 0 has one head on the next node and one on the previous, so
  every cell holds both. That is a doubly linked ring. One input, as read from the cells after layer 0:

```
x           5 7 3 6 0 1 4 2
place       0          1          2          3          4          5          6          7
prev, next  4, 5       5, 7       7, 3       2, 6       6, 0       0, 1       3, 4       1, 2
```

The third model stores only the forward link, and its last layer looks 2 back and 2 ahead.

One of the two with both links finds the far side of the ring, it seems by elimination. After layer 0 a
cell knows four nodes: the one behind, itself and the two ahead. Only the cell 4 steps away shares none
of them with the query, and a layer 1 head marks keys down by about 3 logits for each one shared:

```
steps ahead        0      1      2      3      4      5      6      7
nodes shared       4      3      2      1      0      1      2      3
score          -12.8   -8.9   -6.3   -3.8      0   -3.9   -6.4   -9.0
```

## Lists the model links up itself

Nothing in this input is a link. The nearest smaller value to the left gives each token a parent, and
the task is the parent's parent:

```scheme
(define (grandparent x)
  (let* ((up (each i (last (j (& (< j i) (< (x j) (x i)))) j none))))
    (each i (if (= (up i) none) none (up (up i))))))
```

A model could store the links and follow them, or search for the grandparent directly. We trained three
causal models with three layers, and all are right on every input we tried. After layer 1 all three hold
the parent's place in every cell (a linear read gets 0.98 to 1.00).

We spliced in a cell with the same value and a different link, and looked at the tokens whose parent it
is. The share that answer with the new link:

| | spliced after layer 0 | after layer 1 |
|---|---|---|
| seed 0 | 0.49 | 0.56 |
| seed 1 | 0.83 | 1.00 |
| seed 2 | 0.98 | 0.89 |

So seeds 1 and 2 mostly follow links they built, and seed 0 does about half of each. One of its layer 1
heads already looks at the grandparent.

## Lists with an end

The input is several lists in shuffled places, each ending in a node that points to itself, and the task
is the number of steps to the end. Three models with three layers are right on every input we tried.
After layer 0 a cell holds links 1 and 2 long and the steps to the end, counted up to 2. After layer 1
it counts them up to 4. Doubling would now jump 4, but these models mostly go **2** ahead.

Seed 1 is the clearest. One layer 2 head goes 2 ahead, reads the count there and adds 2, which tells 4,
5 and "6 or more" apart. The other head tells 7 from 6: silence it and every 7 is wrong, and nothing
else. Hold what layer 2 sees to the place, links 1 and 2, and the count up to 4, and every answer stays.

We spliced a new count into one cell after layer 1, and looked at tokens 4 or 5 steps from the end. The
share that answer with the new count, by how far ahead the cell is:

| | 1 ahead | 2 ahead | 3 ahead | 4 ahead |
|---|---|---|---|---|
| seed 0 | .13 | .68 | .03 | .00 |
| seed 1 | .00 | 1.00 | .00 | .00 |
| seed 2 | .20 | .29 | .19 | .21 |

Seed 2 reads its count from all four, so no one cell decides it.

## Links nobody asked for

Do models link tokens up when the task doesn't ask for it? We looked at the 240 census models with
discrete inputs, at least 4 tokens and more than one layer, and at 21 links a token could store: the
previous and next same token, the nearest smaller or greater one, the next in sorted order, a bracket's
partner, and so on.

The test swaps only the query. Give token i the state it has on another input with the same token, and
leave the keys alone. A head that **searches** still finds the key that matches. A head that **follows**
a stored link goes where the other input's link points.

Outside the pointer tasks (the hops and longest_cycle), heads search. We counted each case of a head
with over 0.4 of its attention on one of these links. In the pointer tasks 70 of 76 follow it, and in
all the others 7 of 111. prev_same writes the place of the previous same token into every cell, since
that is its answer, but its heads hardly use it as a link: in one of the 12 models a weak head, with a
third of its attention there, mostly follows it.

Two tasks do link up in part. We repeated the swap on fresh inputs, matching more of the context as well
(the previous token, and for brackets the depth and the answer) and skipping links to the neighbour:

| | the head looks for | share of its attention that moves to the other link |
|---|---|---|
| induction, d 8, no mask | the token after the previous same one | .2 to .9 (11 models) |
| dyck2, three layers, no mask | the closing bracket's partner | .5, .5, .3, .3, .2, .0 (six models) |

- **induction.** The nine other models search in the usual way: layer 0 copies the previous token into
  each key, and layer 1 looks for a key whose copy matches. Changing what else the query's state holds
  makes little difference to them. The three d 8 models without the mask store a place in the query
  instead and go to it, at least in part. With 32 more models, trained at d 8 and d 16, the share that
  follows the stored place depends on the mask and on the width:

  | | d 8 | d 16 | d 32 |
  |---|---|---|---|
  | no mask | .19 to .93 (11 models) | .09 to .42 (8) | .12 to .18 (3) |
  | mask | .00 to .27, 9 of 11 at .02 or less | .00 (8) | .00 (3) |

  The place is for picking the *latest* of several matches. Take it out of the query, and at d 8 without
  the mask the weight on the latest match drops from .44 to .25. With the mask it stays at .52. Our
  reading, not tested: under the mask every match is earlier, so a fixed lean toward later places finds
  the latest. Without it, that lean would pull toward tokens still to come, so the query has to say
  where to stop.
- **dyck2.** The head on the partner is mostly the depth match the [catalog](catalog.md#a-bounded-stack)
  describes. Without the mask, up to half of its attention goes to a place the bracket already holds.
  Under the mask less than a fifth does, and with two layers no head puts over a third of its attention
  on far partners.

So a list is what these models build when one search can't find the target. When a key can be found by
what it holds, they look for it.

## What this doesn't show

- The search for unasked links covers discrete inputs and the links we thought to list. A link of
  another kind, or one read by an MLP, would be missed.
- With 8 tokens, no walk needs more than three layers.
- The ring, grandparent and list-length models are from a scratch run. The tasks aren't in `tasks.py`
  yet.
