# L: an assembly language for TGA (sketch)

A design sketch by a9lim and Claude; nothing here is built yet. [H.md](H.md) sketches the
high-level language.

L writes a TGA model one unit per line. Five programs connect it to H and to the weights:

```
H  --compiler-->   L  --assembler-->     weights
H  <--decompiler-- L  <--simplifier-- L  <--disassembler-- weights
```

- The **assembler** and **disassembler** only change notation, so they are exact inverses.
- The **simplifier** is the one place where agreement is traded for size: it prunes, rounds and
  merges, and reports what that cost.
- The **compiler** and **decompiler** hold the idealizations, such as reading
  `sigmoid(80 (x - 0.5))` as `x > 0.5`. L has none: every line is the unit's real computation.

Work goes L, assembler and disassembler first, then the simplifier, then H. L covers the `tga`
architecture only.

## A listing

`hist` (n = 6, vocab 4), compiled by hand. The attention numbers are worked out; the MLP's are
left as letters, so this shows the format rather than a working program.

```
tga    n 6 d 10 heads 1 10 mlp 4 vocab 4 out 7 readout all
slots  one is[4] h[4] cnt

embed
  tok 0   30 * one + is0
  tok 1   30 * one + is1
  tok 2   30 * one + is2
  tok 3   30 * one + is3

L0 attn
  h0                                  # no qk lines: every key weighs the same
    ov0   is0, 3 * one, 57 * h0       # h0 ≈ count of 0s
    ov1   is1, 3 * one, 57 * h1
    ov2   is2, 3 * one, 57 * h2
    ov3   is3, 3 * one, 57 * h3

L0 mlp
  mlp0   a * is0 - b * one, c * h0, cnt
  mlp1   a * is1 - b * one, c * h1, cnt
  mlp2   a * is2 - b * one, c * h2, cnt
  mlp3   a * is3 - b * one, c * h3, cnt

readout
  out3   6 * cnt - 0.3 * one          # 2c·cnt − c², largest at c = cnt
  ...
```

## What a line computes

Every read is taken of r/ρ, the residual divided by ρ = sqrt(mean(r²) + 1e-6); the RMSNorm gains
are folded into the reads. The attention lines of a layer all read the same residual, and so do
its MLP lines; their writes add.

| line | operands | computes |
|---|---|---|
| `tok v`, `pos t` | a vector | written at tokens with value v, or at position t |
| `val` | a vector | written times the token's value (continuous input) |
| `qkC` | q read, k read, γ | q = silu(q read), k = silu(k read); each side divided by its RMS over the head's D channels, q then times γ; logit = Σ_C q·k / √D |
| `ovC` | v read, gate read, write | sigmoid(gate read) × Σ_s attention · (v read at s), along write |
| `mlpU` | gate read, up read, write | silu(gate read) × up read, along write |
| `outC` | a read | the logit of class C |

A vector is a sum of `coefficient * slot` terms (a bare slot has coefficient 1). Zero terms,
lines and rows are left out. Numbers print as the shortest decimal that reads back as the same
float32, so a listing is exact; rounding for reading is the simplifier's job.

The header gives `n`, `d`, `heads H D` (H heads of D channels), `mlp`, `vocab V` or `in float`,
`out`, `readout last` or `readout all`, and `causal` when set. With `readout last` the last layer
runs at the last position only. `slots` lists the frame in order; `is[4]` is the block `is0` to
`is3`. `#` starts a comment. Unit names match `unit_graph.py`: `L0 h0 qk3` is `L0 QK 0.3`,
`L0 h0 ov3` is `L0 OV 0.3`, `L0 mlp5` is `L0 MLP 5`.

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
its job. For compiled programs, the slots are the program's variables. For trained models, the
structure is a split into subspaces, so slots come in blocks (`pos[4]`, `work[6]`) whose axes
inside are still free. `tga_algzoo/resid.py` finds such a split: in the 2nd_argmax, argmedian and
argsort models with d ≥ 4, layer 0 leaves a block of directions alone that holds position
(η² 0.99) and reads it 2 to 4 times less than the rest. In induction the block holds token
identity; sort, mode and count_prev keep none. Untrained models have about as many held
directions, so training decides what they carry. Raw coordinates follow the split only partly,
so the disassembler rotates into it, then picks axes within each block.

A trained grid twin (2 layers, 1 head, d from 2 to 10, at most 10 MLP units) lists in at most
about 60 unit lines of at most 10 terms per read.

## Checks

- assemble(disassemble(W)) reproduces W's logits on every grid seed and new-task model.
- disassemble(assemble(P)), given P's frame, returns P.
- An L interpreter runs a listing unit by unit, matches the model, and can ablate or patch units
  as `unit_graph.py` does.

## Open

- How the disassembler finds blocks (per-layer read and write strength) and axes within them.
- Whether to name blocks by what they measurably hold, or leave names to the decompiler.
- Grouped-query heads (`n_kv_heads < n_heads`); no grid model uses them.
