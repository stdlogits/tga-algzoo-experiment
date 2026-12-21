# L: an assembly language for TGA (sketch)

A design sketch by a9lim and Claude; nothing here is built yet. [H.md](H.md) sketches the
high-level language.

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
left as letters, so this shows the format rather than a working program.

```scheme
(tga (n 6) (readout all)
     (h 1 10) (mlp 4) (tok 4) (out 7)
     (d 10 one (is 4) (freq 4) cnt))

(embed
  (tok 0 (+ (* 30 one) (is 0)))
  (tok 1 (+ (* 30 one) (is 1)))
  (tok 2 (+ (* 30 one) (is 2)))
  (tok 3 (+ (* 30 one) (is 3))))

(L 0 attn
  (h 0                                       ; no qk forms: every key weighs the same
    (ov 0 (* 3 one) (is 0) (* 57 (freq 0)))  ; (freq 0) ≈ count of 0s
    (ov 1 (* 3 one) (is 1) (* 57 (freq 1)))
    (ov 2 (* 3 one) (is 2) (* 57 (freq 2)))
    (ov 3 (* 3 one) (is 3) (* 57 (freq 3)))))

(L 0 mlp
  (mlp 0 (- (* a (is 0)) (* b one)) (* c (freq 0)) cnt)
  (mlp 1 (- (* a (is 1)) (* b one)) (* c (freq 1)) cnt)
  (mlp 2 (- (* a (is 2)) (* b one)) (* c (freq 2)) cnt)
  (mlp 3 (- (* a (is 3)) (* b one)) (* c (freq 3)) cnt))

(readout
  (out 3 (- (* 6 cnt) (* 0.3 one)))          ; 2c·cnt − c², largest at c = cnt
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

A vector is a slot (`cnt`, `(is 0)`), a scaled one (`(* 57 (freq 0))`), or a sum of those
(`(+ (* 30 one) (is 0))`); `+`, `-` and `*` mean what they do in Scheme. The disassembler prints
every vector as one `+` of signed terms, so it has one shape. Zero terms and all-zero forms are
left out. Numbers print as the shortest decimal that reads back as the same float32, so a listing
is exact; rounding for reading is the simplifier's job.

The `tga` form gives `n`, `(readout last)` or `(readout all)`, and `causal` when set; with
`(readout last)` the last layer runs at the last position only. Then it declares the shapes the
body indexes: `(h 1 10)` one head of ten channels (each head has that many QK channels and OV
units), `(mlp 4)` units per layer, `(tok 4)` token values (`val` instead, for a continuous
input), and `(out 7)` classes. Last, `(d 10 …)` gives the residual's width and names its slots,
the frame, in order. There `(is 4)` declares a block of four slots, and in the body `(is 0)` to
`(is 3)` name them; the assembler checks that they number 10.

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
its job. For compiled programs, the slots are the program's variables. For trained models, the
structure is a split into subspaces, so slots come in blocks (`(where 4)`, `(work 6)`) whose axes
inside are still free. `tga_algzoo/resid.py` finds such a split: in the 2nd_argmax, argmedian and
argsort models with d ≥ 4, layer 0 leaves a block of directions alone that holds position
(η² 0.99) and reads it 2 to 4 times less than the rest. In induction the block holds token
identity; sort, mode and count_prev keep none. Untrained models have about as many held
directions, so training decides what they carry. Raw coordinates follow the split only partly,
so the disassembler rotates into it, then picks axes within each block.

A trained grid twin (2 layers, 1 head, d from 2 to 10, at most 10 MLP units) lists in at most
about 60 unit forms of at most 10 terms per read.

## Checks

- assemble(disassemble(W)) reproduces W's logits on every grid seed and new-task model.
- disassemble(assemble(P)), given P's frame, returns P.
- An L interpreter runs a listing unit by unit, matches the model, and can ablate or patch units
  as `unit_graph.py` does.

## Open

- How the disassembler finds blocks (per-layer read and write strength) and axes within them.
- Whether to name blocks by what they measurably hold, or leave names to the decompiler.
- Grouped-query heads (`n_kv_heads < n_heads`); no grid model uses them.
