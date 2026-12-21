# L: an assembly language for TGA

By a9lim and Claude. L, its assembler, disassembler and interpreter are built
(`tga_algzoo/asm.py`); the simplifier, compiler and decompiler are not yet. [H.md](H.md) sketches
the high-level language.

L writes a TGA model one unit per line, in s-expressions. Five programs connect it to H and to
the weights:

```
H  --compiler-->   L  --assembler-->     weights
H  <--decompiler-- L  <--simplifier-- L  <--disassembler-- weights
```

- The **assembler** and **disassembler** only change notation, so they are exact inverses.
- The **simplifier** is the one place where agreement is traded for size: it prunes, rounds and
  merges, and reports what that cost.
- The **compiler** and **decompiler** hold the idealizations, such as reading
  `sigmoid(80 (x - 0.5))` as `x > 0.5`. L has none: every form is the unit's real computation.

Work goes L, assembler and disassembler first, then the simplifier, then H. L covers the `tga`
architecture only.

## A listing

`hist` (n = 6, vocab 4), compiled by hand. The attention numbers are worked out; the MLP's are
left as letters, so this shows the format rather than a working program. (`tests/test_asm.py`
fills the letters in, runs the listing, and checks that `(d 2 c)` holds the count of c.)

```scheme
(tga (n 6) (readout all)
     (h 1 10) (mlp 4) (tok 4) (out 7)
     (d 1 4 4 1))                                ; one, is, freq, cnt

(embed
  (tok 0 (+ (* 30 (d 0 0)) (d 1 0)))
  (tok 1 (+ (* 30 (d 0 0)) (d 1 1)))
  (tok 2 (+ (* 30 (d 0 0)) (d 1 2)))
  (tok 3 (+ (* 30 (d 0 0)) (d 1 3))))

(L 0 attn
  (h 0                                           ; no qk forms: every key weighs the same
    (ov 0 (* 3 (d 0 0)) (d 1 0) (* 57 (d 2 0)))  ; (d 2 0) ≈ count of 0s
    (ov 1 (* 3 (d 0 0)) (d 1 1) (* 57 (d 2 1)))
    (ov 2 (* 3 (d 0 0)) (d 1 2) (* 57 (d 2 2)))
    (ov 3 (* 3 (d 0 0)) (d 1 3) (* 57 (d 2 3)))))

(L 0 mlp
  (mlp 0 (- (* a (d 1 0)) (* b (d 0 0))) (* c (d 2 0)) (d 3 0))
  (mlp 1 (- (* a (d 1 1)) (* b (d 0 0))) (* c (d 2 1)) (d 3 0))
  (mlp 2 (- (* a (d 1 2)) (* b (d 0 0))) (* c (d 2 2)) (d 3 0))
  (mlp 3 (- (* a (d 1 3)) (* b (d 0 0))) (* c (d 2 3)) (d 3 0)))

(readout
  (out 3 (- (* 6 (d 3 0)) (* 0.3 (d 0 0))))      ; 2c·(d 3 0) − c², largest at c = (d 3 0)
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

A vector is a slot (`(d 1 0)`), a scaled one (`(* 57 (d 2 0))`), or a sum of those
(`(+ (* 30 (d 0 0)) (d 1 0))`); `+`, `-` and `*` mean what they do in Scheme, and a zero vector is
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
input), and `(out 7)` classes. Last, `(d 1 4 4 1)` splits the residual into blocks of those
sizes, in order, so its width is their sum. In the body a slot is always written in full, as
`(d b i)` for slot i of block b: a one-slot block's slot is `(d 0 0)`, and a model with no split,
`(d 10)`, has slots `(d 0 0)` to `(d 0 9)`. So a reference has one shape, and it means the same
thing in every listing.

Slots and blocks have no names. Choosing the frame is structure; saying what a direction holds is
interpretation, and that belongs to the decompiler (H names its streams with `let*`), not to the
assembler or disassembler. A listing can carry names in comments, as the one above does. The
reader drops them, so they never change what assembles.

Unit names match `unit_graph.py`: `(qk 3 …)` in `(h 0 …)` of `(L 0 attn …)` is `L0 QK 0.3`, the
`(ov 3 …)` beside it is `L0 OV 0.3`, and `(mlp 5 …)` in `(L 0 mlp …)` is `L0 MLP 5`.

L is all s-expressions, like H, so one reader handles both: its whole grammar is numbers, symbols,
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

So the disassembler can write the residual in any orthonormal frame, and choosing it is most of
its job. For compiled programs, a block is one of the program's variables. For trained models,
the structure is a split into subspaces, which is why the residual is declared in blocks: the
axes inside a block are still free. `tga_algzoo/resid.py` finds such a split: in the 2nd_argmax,
argmedian and argsort models with d ≥ 4, layer 0 leaves a block of directions alone that holds
position (η² 0.99) and reads it 2 to 4 times less than the rest. In induction the block holds token
identity; sort, mode and count_prev keep none. Untrained models have about as many held
directions, so training decides what they carry. Raw coordinates follow the split only partly.

By default the disassembler writes the model's own coordinates as one block, `(d 10)`. It also
writes any frame it is handed (an orthonormal matrix and block sizes), and `asm.reframe` moves a
listing from one frame to another. The **writer frame** (`asm.writer_frame`, `tga-algzoo disasm
--frame writers`) finds one by structure, never by what a direction holds:

- **Blocks by first writer**, in the order the residual meets them: the constant (the
  embedding's mean), the token or value, position, then each layer's attention and MLP. A
  writer's block is the part of its write that no earlier block holds: the directions carrying
  more than 1e-3 of its write energy. What no writer claims is a last block.
- **Axes inside a block by quartimax**: the rotation that concentrates every read and write
  vector in the fewest slots, each vector weighted by its share in the block. Axes are ordered
  by the writer's energy and signed so the residual's mean (or skew) along each is positive.
- Energies are measured by running the listing on inputs, so they don't change with unit scale.
  The listing doesn't name its blocks; a comment line above the header says which writer opened
  each, `; blocks by first writer: (d 0) the constant, (d 1) value, (d 2) position`.

In the d = 10 2nd_argmax twin it gives `(d 1 1 8)`. Every position row then has about 2.5 on
`(d 0 0)`, the value has its own slot, and the 8-slot position block is the held block above. One
QK channel reads the value slot on both sides; another reads mostly the constant. Over the grid
its blocks follow the task. In the position-answer twins, position takes whatever the constant
and the value leave (8 slots at d = 10). In median, whose answer ignores order, position gets 1 to
3 slots even at d = 10. In longest_cycle the token block claims first, and position keeps 0 to 2
slots.

Other frames read worse by eye:

- Orthogonal ICA on the residual each read sees (r/ρ, pooled over sites) makes dense listings.
  It finds directions where the activations are far from Gaussian, which mix position codes. The
  structure that makes a listing short is in the weights.
- Global quartimax over all read and write vectors gives the fewest terms (10 to 25% fewer than
  the model's coordinates at d ≥ 8), but its slots have no order and no blocks.
- On terms per vector, the writer frame ties the model's own coordinates over the grid (fewer at
  d = 5 and 10, more at d = 2 and 8). At d = 16 and 32 every frame leaves about half the slots in
  each vector, so making a wide listing short is the simplifier's job, not the frame's.

A trained grid twin (2 layers, 1 head, d from 2 to 10, at most 10 MLP units) lists in at most
about 60 unit forms of at most 10 terms per read.

## Using it

```bash
tga-algzoo disasm runs/<run>/checkpoint.pt --out model.l
tga-algzoo asm model.l --task hist --out runs/<run>/assembled.pt
```

In Python, `asm.parse` and `asm.format_listing` read and print listings, `asm.assemble(listing,
task)` builds the model (the task supplies what a listing doesn't say, and its input type and
class count are checked against the header), and `asm.disassemble(model, frame)` reads one. The
assembler puts slot j at model coordinate j with every norm gain 1, so a listing's frame is the
assembled model's own coordinates.

`asm.interpret(listing, x)` runs a listing unit by unit in float64 and returns the logits, every
unit's activation (a QK channel's score term q_c k_c / √D for each query and key, an OV or MLP
unit's value at each position) and every writer's residual write, under the names
`unit_graph.py` uses (`L0 QK 0.3`, `L0 OV 0.3`, `L0 MLP 5`, `token` or `x`, `pos`). It can
replace a unit's activation (`ablate`, with `asm.unit_means` for mean ablation), let one read
see chosen writers' writes replaced (`patch`), or block chosen attention pairs (`block`).

Circuits are traced on listings: `unit_graph.py` runs its search through the interpreter, and
`tga-algzoo circuit` takes a checkpoint (which it disassembles) or a listing with `--task`.

## Checks

`tests/test_asm.py` covers random models (2 and 3 heads, 3 layers, continuous input, causal), and
a sweep ran every twin seed (116 cells, 5 seeds each) and the 16 new-task models, 596 models, on
2,048 inputs each:

- The text round trip is exact: a printed listing parses back to the same float32 numbers, and
  disassemble(assemble(P)) prints P again, on all 596.
- assemble(disassemble(W)) and the interpreter both reproduce W's logits to float32 rounding, at
  most 3e-4 of the logit scale. Answers agree except at ties: one input in 2,048, in a few
  d = 2 2nd_argmax twins whose top two logits differ there by about 1e-7.
- The same holds in a random orthonormal frame split into two blocks, and in the writer frame:
  on all 596 the text round trip is exact, logits stay within 1.1e-4 of their scale, and every
  answer is the same.
- The interpreter's mean ablation and read patching matched the model-based unit forward that
  `unit_graph.py` used before it ran on listings, to about 1e-6. Traced on listings, 15 of 16
  sampled twins gave the tracked circuit exactly (nodes, agreement, edges); the 16th, a
  longest_cycle twin with 27 possible inputs and 13 units whose solo ablation costs nothing, kept
  a different but equally exact circuit, since the search now breaks such ties in unit order.

## Open

- Whether the writer frame should be the disassembler's default. It runs the listing on inputs
  to measure energies, though it names nothing.
- Order dependence: the first writer claims the directions it shares with later ones, as token
  does over position in longest_cycle.
- Units within a writer: the frame splits by writer group (a layer's attention, its MLP), not
  by unit.
- Grouped-query heads (`n_kv_heads < n_heads`); no grid model uses them.
