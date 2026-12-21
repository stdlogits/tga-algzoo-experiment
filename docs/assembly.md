# L: an assembly language for TGA (sketch)

A design sketch by a9lim and Claude. Nothing here is built yet.

L describes a TGA model unit by unit, as close to its computation as text can be. It sits
between a readable high-level language, H, and the weights. Five programs connect them:

```
H  --compiler-->   L  --assembler-->     weights
H  <--decompiler-- L  <--simplifier-- L  <--disassembler-- weights
```

- The **assembler** and **disassembler** are exact inverses: they change notation, never
  behavior. assemble(disassemble(W)) gives W's logits to float tolerance, and
  disassemble(assemble(P)) gives back P, given the frame P was assembled with.
- The **simplifier** (L to L) is the one place where agreement is traded for size: it prunes,
  rounds and merges, and reports what that cost.
- The **compiler** and **decompiler** are where idealizations live, such as reading
  `sigmoid(80 (x − 0.5))` as `x > 0.5`. L itself has none.

The order of work is L with the assembler and disassembler, then the simplifier, then H with
the compiler and decompiler. L covers the `tga` architecture only, not `hybrid`, `gdn` or `rnn`.

## The machine

TGA reads as a machine with d registers, each layer issuing two bundles of instructions:

- **Registers** are the residual stream's coordinates. Every read sees r/ρ, where
  ρ = sqrt(mean(r²) + ε), ε = 1e-6, so the machine renormalizes on every read.
- **Bundles**: each layer runs its attention bundle, then its MLP bundle. Every instruction in a
  bundle reads the same state, and their writes add to the residual.
- **Instructions**: one per unit, of three kinds.

With every RMSNorm gain folded into the reads after it, the instructions compute exactly what
`models.py` computes. Write â = r/ρ(r) for the normalized residual at a position.

`qk` (a QK channel c of a head with D channels):
- q_c(t) = silu(a_c · â_t), k_c(s) = silu(b_c · â_s)
- each side is divided by its RMS over the head's D channels (with ε), and the query side is then
  multiplied by its gain γ_c: q̂_c(t) = γ_c q_c(t) / rms(q(t)), k̂_c(s) = k_c(s) / rms(k(s))
- logit(t, s) = Σ_c q̂_c(t) k̂_c(s) / √D; attention A(t, ·) = softmax over s (s ≤ t if causal)

`ov` (an OV unit u of a head):
- v_u(s) = w_u · â_s, gate_u(t) = sigmoid(z_u · â_t)
- writes gate_u(t) Σ_s A(t, s) v_u(s) along o_u

`mlp` (an MLP unit m, reading b̂, the normalized residual after the attention bundle):
- writes silu(g_m · b̂_t) · (u_m · b̂_t) along d_m

`embed` writes E[x_t] + P[t] (discrete tokens) or x_t e + P[t] (continuous values). `readout`
gives logit_c = y_c · â, at the last position (`readout=last`) or at every position
(`readout=all`). For `readout=last`, the last layer is computed at the last position only.

## Gauges, and the frame

A gauge is a change to the weights that changes no output. The assembler and disassembler are
exact because L is written up to these:

- **Rotation of the residual.** Rotating every write by R and every read by R leaves every output
  unchanged, since ρ is unchanged by rotation. This is exact once the norm gains are folded.
- **Global scale of the residual.** Scaling every write by c leaves every read unchanged, up to ε.
- **Unit scale.** An OV unit's value read ×α with its write ×1/α; an MLP unit's up read ×α with
  its write ×1/α (α may be negative).
- **Permutations.** QK channels (with their γ) within a head, OV units within a head, heads within
  a layer, MLP units within a layer.
- **Not gauges.** A QK read can't be rescaled, since SiLU isn't homogeneous, and γ is a real
  parameter.

So the disassembler can write the residual in any orthonormal frame without losing anything, and
choosing that frame is its main job. L names the frame's directions as **slots**, grouped into
**blocks**:

- For compiled programs, slots are the program's variables: `one`, `x`, `count`.
- For trained models, the meaningful structure is a split into subspaces, so a block is a named
  subspace (`pos[4]`, `work[6]`) whose internal axes are still free. An early look found a
  held block in the 2nd_argmax, argmedian and argsort models with d ≥ 4: directions that
  layer 0 leaves alone and reads 2 to 4 times less than the rest. They hold position
  (η² 0.99). In induction they hold token identity, and sort, mode and count_prev keep no held
  block. Raw coordinates only partly follow such splits, so the disassembler rotates into the
  split first, then picks a basis within each block.

## Syntax

A listing of a compiled `hist` model (n = 6, vocab 4). The attention numbers are worked out
(ρ ≈ 9.49 at every token in layer 0); the MLP's coefficients are elided, so this shows the
format, not an assembled program:

```
tga n=6 d=10 heads=1x10 mlp=4 vocab=4 out=7 readout=all
slots one is[4] h[4] cnt

embed
  tok 0   30 one + is0
  tok 1   30 one + is1
  tok 2   30 one + is2
  tok 3   30 one + is3

L0 attn
  h0                                     # no qk channels: every key weighs the same
    ov0   v = is0   gate = sigmoid(3 one)   → 57 h0      # h0 ≈ count of 0s
    ov1   v = is1   gate = sigmoid(3 one)   → 57 h1
    ov2   v = is2   gate = sigmoid(3 one)   → 57 h2
    ov3   v = is3   gate = sigmoid(3 one)   → 57 h3
L0 mlp
  m0   silu(a is0 − b one) · (c h0)   → cnt               # on only where x = 0
  m1   silu(a is1 − b one) · (c h1)   → cnt
  m2   silu(a is2 − b one) · (c h2)   → cnt
  m3   silu(a is3 − b one) · (c h3)   → cnt

readout
  out3   6 cnt − 0.3 one                                   # 2c·cnt − c², argmax = cnt
  ...
```

- **Header**: the shape, the input (`vocab=V`, or `in=float`), the output size, the readout, and
  `causal` if set. `heads=HxD` gives H heads of D channels each.
- **Slots**: the frame, in order. `is[4]` is a block of four slots, `is0` to `is3`.
- **Vectors** (reads and writes) are sums of `coefficient slot` terms. A read is applied to r/ρ.
  A zero term, a zero unit or a zero row is left out.
- **Embed**: one row per token value (`tok v`) or a `val` row (multiplied by the value), plus one
  row per position (`pos t`).
- **Layers** nest: `L0 attn`, then each head (`h0`), then its `qk` and `ov` units; `L0 mlp`, then
  its units. In the last layer of a `readout=last` model the attention header reads
  `L1 attn @ last`.
- **qk**: `q = silu(read)   k = silu(read)   γ = value`. **ov**: `v = read   gate = sigmoid(read)
  → write`. **mlp**: `silu(read) · (read) → write`. **readout**: one row per output class.
- **Names** match `unit_graph.py`: `L0 h0 qk3` is `L0 QK 0.3`, `L0 h0 ov3` is `L0 OV 0.3`, and
  `L0 m5` is `L0 MLP 5`.
- **Numbers** are exact: each prints as the shortest decimal that reads back as the same float32.
  Rounding for reading is the simplifier's job, since it changes behavior.

An exact listing of a trained grid twin (2 layers, 1 head, d from 2 to 10, at most 10 MLP units)
has at most about 60 unit lines, each read with at most 10 terms: about a page.

## Checks

- assemble(disassemble(W)) reproduces the logits on every grid seed and new-task run.
- disassemble(assemble(P)) returns P, given P's frame, for hand-written programs.
- An L interpreter runs a listing unit by unit, matches the model, and can ablate or patch any
  unit the way `unit_graph.py` does.

## Open

- How the disassembler finds blocks in a trained model (per-layer read and write strength per
  direction) and a basis within each (sparsest reads and writes, or none).
- Whether to name blocks by what they measurably hold (position, token), or leave naming to the
  decompiler.
- Grouped-query heads (`n_kv_heads < n_heads`); no grid model uses them.
