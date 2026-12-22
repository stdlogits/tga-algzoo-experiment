# etaoin: an assembly language for TGA

By a9lim. etaoin, its assembler, disassembler and interpreter are built
(`tga_algzoo/asm.py`, with the disassembler's frame in `tga_algzoo/frame.py`), and so are first
versions of the compiler and decompiler ([compiler.md](compiler.md)); the simplifier is not.
[shrdlu.md](shrdlu.md) describes shrdlu, the high-level language.

The two names are *etaoin shrdlu*, the first two columns of a Linotype keyboard, whose keys were
laid out by how often English uses each letter. Terry Winograd named SHRDLU, his blocks-world
program in Lisp that could say why it had done what it did, after the phrase. etaoin is the half
next to the weights: it writes a TGA model one unit per line, in s-expressions, as a Linotype
cast one line of type at a time. shrdlu is the half a person reads. Listings are `.etaoin` files
and programs `.shrdlu` files. Five programs connect the two languages and the weights:

```
shrdlu  --compiler-->   etaoin  --assembler-->        weights
shrdlu  <--decompiler-- etaoin  <--simplifier-- etaoin  <--disassembler-- weights
```

- The **assembler** and **disassembler** only change notation, so they are exact inverses.
- The **simplifier** is the one place where agreement is traded for size: it prunes, rounds and
  merges, and reports what that cost.
- The **compiler** and **decompiler** hold the idealizations, such as reading
  `sigmoid(80 (x - 0.5))` as `x > 0.5`. etaoin has none: every form is the unit's real
  computation. The compiler looks for the fewest units and the decompiler for the shortest program,
  so the two need not round-trip ([shrdlu.md](shrdlu.md)).

etaoin covers the `tga` architecture only. Why the simplifier waits is in
[compiler.md](compiler.md#is-the-simplifier-worth-building).

## A listing

`hist` (n = 6, vocab 4), compiled by hand. The attention numbers are worked out; the MLP's are
left as letters, so this shows the format rather than a working program. (`tests/test_asm.py`
fills the letters in, runs the listing, and checks that `(d 5)` to `(d 8)` hold the counts.)

```scheme
(tga (n 6) (readout all)
     (h 1 10) (mlp 4) (tok 4) (out 7)
     (d 10))                   ; (d 0) one, (d 1)–(d 4) is v, (d 5)–(d 8) freq v, (d 9) cnt

(embed
  (tok 0 (+ (* 30 (d 0)) (d 1)))
  (tok 1 (+ (* 30 (d 0)) (d 2)))
  (tok 2 (+ (* 30 (d 0)) (d 3)))
  (tok 3 (+ (* 30 (d 0)) (d 4))))

(L 0 attn
  (h 0                                       ; no qk forms: every key weighs the same
    (ov 0 (* 3 (d 0)) (d 1) (* 57 (d 5)))    ; (d 5) ≈ count of 0s
    (ov 1 (* 3 (d 0)) (d 2) (* 57 (d 6)))
    (ov 2 (* 3 (d 0)) (d 3) (* 57 (d 7)))
    (ov 3 (* 3 (d 0)) (d 4) (* 57 (d 8)))))

(L 0 mlp
  (mlp 0 (- (* a (d 1)) (* b (d 0))) (* c (d 5)) (d 9))
  (mlp 1 (- (* a (d 2)) (* b (d 0))) (* c (d 6)) (d 9))
  (mlp 2 (- (* a (d 3)) (* b (d 0))) (* c (d 7)) (d 9))
  (mlp 3 (- (* a (d 4)) (* b (d 0))) (* c (d 8)) (d 9)))

(readout
  (out 3 (- (* 6 (d 9)) (* 0.3 (d 0))))      ; 2c·(d 9) − c², largest at c = (d 9)
  ...)
```

## What a form computes

Every read is taken of r/ρ, the residual divided by ρ = sqrt(mean(r²) + 1e-6); the RMSNorm gains
are folded into the reads. The attention units of a layer all read the same residual, and so do
its MLP units; their writes add.

| form | computes |
|---|---|
| `(tok v vec)`, `(pos t vec)` | `vec` is written at tokens with value v, or at position t |
| `(val vec)` | `vec` is written times the token's value (continuous input) |
| `(qk c q k γ)` | silu(q) and silu(k), each divided by its RMS over the head's D channels, q then times γ; the logit is Σ_c q·k / √D |
| `(ov c gate v write)` | sigmoid(gate) × Σ_s attention · (v at s), along `write` |
| `(mlp c gate up write)` | silu(gate) × up, along `write` |
| `(out c read)` | the logit of class c |

Every unit form reads its gate first, and all three unit kinds are indexed by `c`: a unit and a
channel are the same thing here.

A vector is a slot (`(d 1)`), a scaled one (`(* 57 (d 5))`), or a sum of those
(`(+ (* 30 (d 0)) (d 1))`); `+`, `-` and `*` mean what they do in Scheme, and a zero vector is
`0`. The disassembler prints every vector as one `+` of signed terms, so it has one shape, with
zero terms left out and a coefficient of 1 left off. A form that holds only defaults is left out
too: one that isn't there has zero vectors and γ = 1. Numbers print as the shortest decimal that
reads back as the same float32, so a listing is exact; rounding for reading is the simplifier's
job. A unit form takes one line when it fits in 100 columns, and one line per operand when it
doesn't.

The `tga` form gives `n`, `(readout last)` or `(readout all)`, and `causal` when set; with
`(readout last)` the last layer runs at the last position only. Then it declares the shapes the
body indexes: `(h 1 10)` one head of ten channels (each head has that many QK channels and OV
units), `(mlp 4)` units per layer, `(tok 4)` token values (`val` instead, for a continuous
input), `(out 7)` classes, and `(d 10)` the residual's width. In the body slot i is `(d i)`.

Slots have no names. Choosing the frame is structure; saying what a direction holds is
interpretation, and that belongs to the decompiler (shrdlu names its streams with `let*`), not to the
assembler or disassembler. A listing can carry names in comments, as the one above does, and the
disassembler comments each slot with the units that write and read it (below). The reader drops
comments, so they never change what assembles.

Unit names match `unit_graph.py`: `(qk 3 …)` in `(h 0 …)` of `(L 0 attn …)` is `L0 QK 0.3`, the
`(ov 3 …)` beside it is `L0 OV 0.3`, and `(mlp 5 …)` in `(L 0 mlp …)` is `L0 MLP 5`.

etaoin is all s-expressions, like shrdlu, so one reader handles both: its whole grammar is numbers, symbols,
parenthesized lists and `;` comments. A listing is a sequence of top-level forms.

## Gauges and the frame

These changes to the weights change no output, so a listing is written up to them:

- **Rotation of the residual** (every write and every read by the same R), since ρ is unchanged
  by rotation. Exact once the norm gains are folded.
- **Global scale of the residual**, up to the 1e-6.
- **Unit scale**: an OV unit's v read ×α with its write ×1/α; an MLP unit's up read ×α with its
  write ×1/α.
- **Permutations** of QK channels (with γ) or OV units within a head, of heads, of MLP units.

QK reads can't be rescaled, since SiLU isn't homogeneous.

So the disassembler can write the residual in any orthonormal frame, and choosing one is most of
its job. It chooses by structure, never by what a direction holds (`tga_algzoo/frame.py`):

- Every **writer** (the constant, which is the embedding's mean; the token or value; position;
  each layer's attention and MLP) has a d × d write energy matrix, its second moment over
  inputs.
- Every **reader** (each layer's q, k, OV gate, v, MLP gate and up reads, and the readout) has a
  read matrix: its unit-length read vectors, each weighted by its unit's importance (the RMS of a
  QK channel's score term, or of an OV or MLP unit's output).
- The **canonical frame** is the rotation that makes all of these, each normalized to trace 1,
  as diagonal as possible at once (Jacobi joint diagonalization, after Cardoso and Souloumiac,
  its sweeps compiled with numba).
  Each slot is then, as far as one rotation allows, a line between a few writers and readers.
- Slots are ordered by their first writer (the earliest writer holding a tenth of the slot's
  writer shares), then by the residual's energy. Each is signed so the residual's mean, or if
  that is about 0 its skew, along it is positive.
- A **comment line per slot** names the writers (`w:`) and readers (`r:`) with the most of their
  write energy or read there, as a share of their whole, down to min(0.1, 4/d).

The matrices come from running the model on fixed inputs of its task, which makes them invariant
to unit scale. A pair of slots is rotated only when that makes the matrices more diagonal by more
than 1e-7, well above float32 rounding, so slots that are already jointly diagonal, or
interchangeable with each other, stay put. That makes the frame canonical: a canonical listing,
assembled and disassembled again, comes back identical.

The d = 10 2nd_argmax twin opens:

```scheme
; (d 0)  w: x 1.00 L0 attn 0.97 one 0.67  r: L0 v 0.81 L0 k 0.71 L1 k 0.70 L0 q 0.58
; (d 1)  w: one 0.28  r: L0 gate 0.81 L0 q 0.40 L0 k 0.27 L1 v 0.17
; (d 2)  w: -  r: -
; (d 3)  w: L1 attn 0.34 pos 0.21  r: L1 q 0.77 L1 k 0.13
```

`(d 0)` is the value, into which layer 0's attention writes 97% of its energy. Layer 0's v, k
and q read it, and so does layer 1's k: the readout attends by value. The value embedding is one
term. `(d 1)` is the constant, read by layer 0's gate. `(d 3)` holds 77% of what layer 1's query
reads. Position spreads thinly over `(d 3)` to `(d 8)`, read by the readout, and `(d 2)` is quiet:
no writer or reader holds a tenth of itself there.

In a 4-layer d = 64 2nd_argmax model the comments read as a wiring diagram:

- One slot is a value bus, written by the value and then by layers 1 and 2's attention, and read
  by layers 1 and 2's MLP gates.
- One slot carries layer 0's attention to layer 1's q, and another layer 0's MLP to layer 1's k.
- One slot is read only by layer 3's k, which puts 0.84 of its read there.
- 45 of the 64 slots hold none of any writer's energy above 4/d: most of the residual carries
  little of anyone.

Other frames read worse:

- **Blocks by first writer** gave the small twins tidy blocks (constant, value, position). Past
  layer 0, though, a writer puts most of its energy into blocks earlier writers opened (2 to 61%
  stays in its own), so a block says where a direction was first written, not who uses it.
- **Global quartimax**, every read and write vector in as few slots as possible, puts the most
  of each vector in its largest slots. Its slot map shows bands of neighbouring slots with shared
  writers and readers, but it says less about who talks to whom.
- **Orthogonal ICA** on the residual the reads see makes dense listings. It finds directions
  where the activations are far from Gaussian, which mix position codes. The structure that makes
  a listing legible is in the weights.

The listing has no blocks: the canonical frame is one rotation, and the slot comments carry the
grouping, with shares rather than a hard split.

At d = 16 and up every frame leaves about half the slots in each vector, so making a wide listing
short is the simplifier's job, not the frame's. A trained grid twin (2 layers, 1 head, d from 2
to 10, at most 10 MLP units) lists in at most about 60 unit forms of at most 10 terms per read.

## Using it

```bash
tga-algzoo disasm runs/<run>/checkpoint.pt --out model.etaoin
tga-algzoo asm model.etaoin --task hist --out runs/<run>/assembled.pt
```

In Python, `asm.parse` and `asm.format_listing` read and print listings, `asm.assemble(listing,
task)` builds the model (the task supplies what a listing doesn't say, and its input type and
class count are checked against the header), and `asm.disassemble(model)` reads one in the
canonical frame, measured on `frame.inputs(cfg)` unless given `x`. `asm.disassemble(model, Q)`
writes it in another frame (Q orthonormal, its columns the slots in model coordinates), and
`Q = I` gives the model's own coordinates. `asm.reframe(listing, Q)` moves a listing between
frames, and `frame.slot_comments(listing, x)` writes its slot comments. The assembler puts slot j
at model coordinate j with every norm gain 1.

`asm.interpret(listing, x)` runs a listing unit by unit in float64 and returns the logits, every
unit's activation (a QK channel's score term q_c k_c / √D for each query and key, an OV or MLP
unit's value at each position) and every writer's residual write, under the names
`unit_graph.py` uses (`L0 QK 0.3`, `L0 OV 0.3`, `L0 MLP 5`, `token` or `x`, `pos`). Activations
and writes are computed when first read. With `(readout last)` the last layer runs at the last
position only, as in the model. The interpreter can replace a unit's activation (`ablate`, with
`asm.unit_means` for mean ablation), let one read see chosen writers' writes replaced (`patch`),
or block chosen attention pairs (`block`). Given `base`, an earlier run on the same inputs, it
takes every site before the first one whose ablations, patches or blocks differ from base's,
which is how the circuit search avoids rerunning what it already ran.

Circuits are traced on listings: `unit_graph.py` runs its search through the interpreter, and
`tga-algzoo circuit` takes a checkpoint or a listing with `--task`. A circuit doesn't depend on
the frame, so a checkpoint is traced in its own coordinates.

## Checks

`tests/test_asm.py` covers random models (2 and 3 heads, 3 layers, continuous input, causal), and
a sweep ran every twin seed (116 cells, 5 seeds each) and the 16 new-task models, 596 models, on
2,048 inputs each:

- The text round trip is exact: a printed listing parses back to the same float32 numbers, and
  disassemble(assemble(P)) in the model's own coordinates prints P again.
- The canonical frame is canonical: a canonical listing, assembled and disassembled again,
  comes back identical, on all 596 and on four 4-layer models at d = 64 and 128. Disassembling
  takes at most 1.1 s on any of them (0.2 s at d = 64, 0.7 s at d = 128).
- assemble(disassemble(W)) and the interpreter both reproduce W's logits to float32 rounding, at
  most 2e-4 of the logit scale. Answers agree except at ties: one input in 2,048, in a few
  d = 2 2nd_argmax twins whose top two logits differ there by about 1e-7.
- The same holds in the model's own coordinates and in a random orthonormal frame.
- The interpreter's mean ablation and read patching matched the model-based unit forward that
  `unit_graph.py` used before it ran on listings, to about 1e-6. The tracked twin circuits
  (`data/summary/zoo_circuits`, and the published ones) are traced on listings; against the
  earlier forward's, 375 of 395 kept the same nodes and edges, and in the other 20 (15
  longest_cycle, 5 2nd_argmax at d = 8) the greedy search took another path at a near-tie, such
  as a longest_cycle twin with 27 possible inputs and units whose solo ablation costs nothing. A
  twin's circuit takes 1 to 9 s on one thread.

## Open

- Writer and reader groups are per layer; per head, or per unit, would be finer.
- Grouped-query heads (`n_kv_heads < n_heads`); no grid model uses them.
