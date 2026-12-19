# Findings

Measured results from trained TGA/SwiGLU model organisms on AlgZoo tasks.
*(Synthesis)* marks interpretation beyond a measurement, *(speculation)*
untested interpretation.

## 1. TGA + SwiGLU vs. AlgZoo ReLU RNNs (`2nd_argmax`, `argmedian`, `median`)

All runs below use `NorMuonH + NAdam` (`WSD` with `2%` warmup, `25%` `1 − √u`
cooldown), `batch_size = 2048`, `steps = 10,000`, `lr = 1e-3`, `seed = 0`,
`data_seed = 0` (except `2nd10_rnn_h16_30k`: `30,000` steps, `lr = 2e-3`).
Evaluation uses `n = 8,192` deterministic MC samples (`noise_trials = 16` for
isotropic weight perturbations). Rows are single-seed; the reruns in
[Seed robustness](#seed-robustness) use the same settings with
`seed = data_seed = s`.

### Accuracy / RMSE and weight-noise robustness

| Task (`L`) | Run | Arch | Params | Clean metric | $\sigma = 0.01$ | $\sigma = 0.03$ | $\sigma = 0.05$ |
|---|---|---|---:|---:|---:|---:|---:|
| `2nd_argmax` (`10`) | `2nd10_rnn_h16` | RNN (`h=16`) | 432 | 79.57% | — | — | — |
| `2nd_argmax` (`10`) | `2nd10_rnn_h16_30k` | RNN (`h=16`, 30k) | 432 | 90.78% | 74.79% | 45.17% | 29.32% |
| `2nd_argmax` (`10`) | `2nd10_tga_d4_m8` | TGA (`d=4, L=2, H=1, m=8`) | 464 | **98.45%** | **96.05%** | **67.49%** | **37.89%** |
| `2nd_argmax` (`10`) | `2nd10_tga_d6_m0` | TGA (`d=6, L=2, H=2, m=0`) | 516 | 94.65% | 87.60% | 50.97% | 29.33% |
| `2nd_argmax` (`10`) | `2nd10_rnn_h32` | RNN (`h=32`) | 1,376 | 97.46% | 81.96% | 36.64% | 21.94% |
| `2nd_argmax` (`10`) | `2nd10_tga_d8_m8` | TGA (`d=8, L=2, H=2, m=8`) | 1,248 | **99.83%** | 98.38% | **90.26%** | **72.69%** |
| `2nd_argmax` (`10`) | `2nd10_tga_d8_m8_eot` | TGA (`d=8, L=2, H=2, m=8, eot`) | 1,264 | 99.80% | **98.61%** | 70.44% | 50.59% |
| `argmedian` (`7`) | `argmed7_rnn_h32` | RNN (`h=32`) | 1,280 | 88.85% | 70.62% | 37.01% | 27.29% |
| `argmedian` (`7`) | `argmed7_tga_d8_m8` | TGA (`d=8, L=2, H=2, m=8`) | 1,200 | **99.26%** | **97.83%** | **83.89%** | **62.11%** |
| `argmedian` (`7`) | `argmed7_tga_d8_m8_eot` | TGA (`d=8, L=2, H=2, m=8, eot`) | 1,216 | 98.75% | 95.47% | 71.23% | 54.02% |
| `median` (`5`) | `med5_rnn_h32` | RNN (`h=32`) | 1,088 | **0.0010** RMSE | 0.0707 | 0.2162 | 0.3416 |
| `median` (`5`) | `med5_tga_d8_m8` | TGA (`d=8, L=2, H=2, m=8`) | 1,136 | 0.0048 RMSE | **0.0552** | **0.1540** | **0.2974** |
| `median` (`5`) | `med5_tga_d8_m8_eot` | TGA (`d=8, L=2, H=2, m=8, eot`) | 1,152 | 0.0031 RMSE | 0.0676 | 0.1801 | 0.4054 |

On `median` (`L=5`), the clean RMSE gap (`0.0031` vs. `0.0010`) tracks the final
`RMSNorm` + `unembed` ceiling ($\approx 2.41$ on `med5_tga_d8_m8_eot`): RMSE is
`0.0021` for $|y| < 0.5$, `0.0061` for $|y| \in [1, 2)$, and `0.0422` for
$|y| \ge 2$, whereas the norm-free ReLU RNN is piecewise-linear without a
readout norm cap.

Seed spread (end-of-training eval, `n = 16,384`): seeds 1–3 of
`2nd10_tga_d4_m8` reach `98.21%`, `98.50%`, and `87.89%`; seeds 1–2 reach
`99.88%` / `99.83%` on `2nd10_tga_d8_m8_eot` and `99.56%` / `99.03%` on
`argmed7_tga_d8_m8_eot`. The RNN rows have no seed reruns.

### Mechanistic reads and causal ablations

The seed-0 organisms on all three tasks show the same explicit **rank-filter +
direct-pointer** circuit. How much of it recurs across seeds is in
[Seed robustness](#seed-robustness).

1. **Layer 0 attention (value-proximity comparison):**
   Sorting positions by input value (`r0 = max` … `r_{L-1} = min`), L0 attention
   forms a banded diagonal / upper-tail kernel over value rank (e.g., on
   `argmed7_tga_d8_m8`, `L0 H0` self-and-neighbor weights peak cleanly along the
   rank diagonal `r0..r6`), giving each token a local rank-balance signal.
   With `--eot-token` on `2nd_argmax`, `L0` shuts the readout token's output
   gate off (`gate = 0.027`) during rank computation and opens it in `L1`
   (`gate = 0.996`) for readout.
2. **Layer 0 SwiGLU MLP (coordinate-aligned rank-filter neurons):**
   - `2nd10_tga_d4_m8` (`464` params, `98.45%` acc): a single neuron (`u1`)
     fires selectively on the `#1 argmax` (`mean = -5.22` at `r0` vs. `+0.09` at
     `r1` and `~0.00` on `r2..r9`). Zeroing only `L0 MLP u1` drops `2nd_argmax`
     accuracy from `98.27%` to `5.69%` while `1st_argmax` accuracy jumps from
     `0.42%` to `57.45%`.
   - `2nd10_tga_d8_m8_eot` (`1,264` params, `99.80%` acc): 5 of 8 `L0 MLP`
     neurons (`u2..u6`) prune to `0.000` (zeroing all 5 leaves accuracy
     unchanged at `99.80%`). Zeroing only `[u0, u1]` drops `2nd_argmax` accuracy
     from `99.80%` to `23.73%` and turns the model into a `1st_argmax` finder
     (`acc_1st`: `0.07% -> 75.24%`).
   - `argmed7_tga_d8_m8_eot` (`1,216` params, `98.75%` acc): `L0 MLP` splits
     into an above-median suppressor pair (`[u3, u7]`, firing on `r0..r2`, `~0`
     at `r3`) and a below-median suppressor pair (`[u4, u5]`, firing on `r4..r6`,
     `~0` at `r3`). Zeroing `[u3, u7]` leaks predictions upward into `r2`
     (`0.01 -> 0.35`, `r4 = 0.02`); zeroing `[u4, u5]` leaks symmetrically
     downward into `r4` (`0.01 -> 0.37`, `r2 = 0.03`).
   - `med5_tga_d8_m8` (`1,136` params): all active `L0 MLP` units form a
     symmetric V-shape minimized at `0.00` on the median `r2`.
3. **Layer 1 attention (direct target pointer):**
   Readout attention points directly to the target rank and copies its
   positional embedding (or value) to `unembed`:
   - `2nd10_tga_d4_m8` `L1 H0`: `95.8%` mass on `r1` (`top1 == r1`: `98.0%`;
     Pearson `r = 0.9898` with output probabilities).
   - `2nd10_tga_d8_m8_eot` `L1 H0 / H1`: `98.4% / 97.9%` mass on `r1`
     (`top1 == r1`: `99.5% / 99.3%`; Pearson `r = 0.9962` with output
     probabilities; `L1 top1_dot = 80.6%` vs. `63.1%` rotated; `L1 H1 q_norm`
     prunes two of four channels to `-0.07` and `0.01`).
   - `argmed7_tga_d8_m8` `L1 H1`: `96.3%` mass on `r3` (`top1 == r3`: `98.9%`;
     `L1 top1_dot = 76.5%` vs. `54.5%` rotated).
   - `med5_tga_d8_m8` `L1 H1`: `96.5%` mass on `r2` (`top1 == r2`: `98.4%`).
4. **Contrast with RNN baselines and basis-kurtosis nuance:**
   - The matched RNN baselines (`2nd10_rnn_h16_30k`, `2nd10_rnn_h32`,
     `argmed7_rnn_h32`) use `0` dead units, dense activations (`64.8%–74.9%`
     active), weak rotation-kurtosis separation (`1.5×–1.8×`), and low
     single-neuron class correlation (`median max |r| = 0.12–0.22`).
   - *(Synthesis)* The interpretability gain has two separable pieces: (a) a
     structural transformer-vs-RNN advantage (parallel pairwise value comparison
     + direct pointer readout instead of $L$ steps of recurrent state
     compression), and (b) TGA/SwiGLU-specific cleanliness (`q_norm` channel
     pruning, `68%–81%` single-channel L1 QK dot concentration, EOT output-gate
     phase switching, and 1–2 sparse/pruned SwiGLU rank-filter neurons). Note
     that pooled all-position Q/K excess kurtosis stays modest on continuous
     Gaussian inputs because `L0` computes smooth functions of a 1D continuous
     scalar and `L1` queries only matter at the readout slot. Nothing here
     separates (a) from (b): no plain-softmax transformer was trained at matched
     size, so (b)'s share is untested.

### Seed robustness

The reads above are seed 0. Retraining with `seed = data_seed` in `{1, 2, 3}`
(`d=4`) or `{1, 2}` (`d=8`, `eot`), then reading each `L0` MLP unit's mean
activation by descending value rank and zeroing units' `down_proj` columns
(`n = 32,768`):

- **`2nd_argmax`, `d=8`: the suppress-the-max step recurs in 3 of 3 seeds.**
  Each seed has 1–3 `L0` MLP units that fire on `r0` alone, and zeroing them
  turns the model into an argmax finder:

  | Seed | `r0` units (activation at `r0` vs. `r1`) | Zeroed | Predictions on `r0` / `r1` |
  |---|---|---|---|
  | 0 | `u0` (`+0.96` vs. `+0.04`) | `u0`; `[u0, u1]` | `62%` / `34%`; `75%` / `23%` |
  | 1 | `u2` (`+3.23` vs. `+0.06`); `u5`, `u7` (`-0.8` vs. `+0.05`) | `u2`; `[u2, u5, u7]` | `35%` / `64%`; `98%` / `2%` |
  | 2 | mirrored pair `u3` / `u7` (`+1.31` / `-1.27` vs. `±0.14`) | `[u3, u7]` | `79%` / `21%` |

  Every seed also carries monotone ramp units that grow toward the minimum
  (`|activation|` of `4–7` at `r9`) and change nothing when zeroed alone. Dead
  units: 5, 0, and 3 of 8.
- **`2nd_argmax`, `d=4`: the single-neuron localization belongs to seed 0.**
  Seed 0 reproduces (zeroing `u1` leaves `5.8%` on target and puts `56.8%` of
  predictions on `r0`). Seeds 1 and 2 spread the work: 7 and 5 of 8 units each
  cost more than 10 points when zeroed, and no single-unit ablation puts more
  than `11%` of predictions on `r0`. Seed 1's most `r0`-selective unit (`u2`,
  `-2.24` at `r0` vs. `+0.45` at `r1`) costs 10 points. Seed 3 converged to a
  worse solution (`87.4%`) in which every unit matters.
- **`argmedian`, `d=8`: units silent at the median recur, but carry different
  weight.**
  - Seed 0 reproduces the symmetric pairs above (zeroing `[u3, u7]` puts `35%`
    of predictions on `r2`; zeroing `[u4, u5]` puts `36%` on `r4`).
  - Seed 1 (`99.6%`) has one above-median unit (`u1`: `-6.48` at `r0` …
    `-0.09` at `r3`) whose ablation barely moves predictions (`1%` to `r2`),
    and one antisymmetric ramp (`u4`: `+1.11` at `r0`, `-0.01` at `r3`, `-1.79`
    at `r6`) whose ablation drops accuracy to `84.7%`, leaking both ways (`10%`
    to `r2`, `5%` to `r4`).
  - Seed 2 (`99.1%`) has one below-median unit (`u4`: `-8.06` at `r6`, `-1.10`
    at `r4`, `+0.14` at `r3`) whose ablation drops accuracy to `88.0%`, leaking
    downward (`5% / 2% / 4%` on `r4 / r5 / r6`). The above side is split over
    `u1`, `u5`, and `u7`; zeroing all three leaves `98%` on target.

*(Synthesis)* At `d=8`, computing 2nd-argmax as argmax after suppressing the max
recurs across seeds; which units carry it, and how sharply, varies. At `d=4`
capacity is tight enough that seeds find different, more distributed solutions.
*(Speculation)* In `argmedian` seeds 1–2, the rank balance that seed 0's MLP
pairs compute is carried mostly by `L0` attention/OV; that was not checked.

## 2. Neuron-lens circuit traces (QK, OV, MLP) and deductive mechanistic estimation

Because TGA applies elementwise `SiLU` + `RMSNorm` to both queries and keys
(breaking $q^\top k$ rotational symmetry) and an elementwise sigmoid gate before
`o_proj` (breaking $W_V / W_O$ rotational symmetry), every TGA block decomposes
into the three privileged `neuron-lens` unit types: **QK neurons** (additive
per-channel attention-score terms $q_{t,h,c} k_{s,h,c} / \sqrt{d_h}$), **OV
neurons** ($z_{h,c}^{\text{OV}}(t) = \sigma(w_{g,h,c}\cdot \tilde h_t)\sum_s
p_{t,s}^{(h)} w_{V,h,c}\cdot \tilde h_s$), and **SwiGLU MLP neurons**.

### Subspace factorization (`val_embed + p_mean` vs. orthogonal `dP`)

Decomposing `pos_embed[:L]` into its mean $\bar p$ and zero-mean position-ID
vectors $\Delta p_i = p_i - \bar p$ reveals an almost exact subspace split:

- **`2nd10_tga_d8_m8_eot` (`d=8`, `99.80%`):** all 10 `pos_embed` vectors have
  constant norm (`4.50–4.54`) and constant cosine with `val_embed`
  (`-0.369 ± 0.008`), leaving two dimensions of $\mathbb{R}^8$ strictly
  orthogonal to `pos_embed` (`SV = 0.00, 0.00`). Every value-rank projection in
  `L0` and `L1 k_proj` is $>98\%$ position-invariant
  (`std_i(W dP_i) / ||W v||`: `L0 q = 0.0043`, `L0 k = 0.0068`,
  `L0 mlp.gate = 0.0028`, `L1 k = 0.0082`), while `L1 v_proj` (`1.48`),
  `L1 o_proj` (`1.59`), and `unembed` (`1.79`) read/write almost purely in
  $\Delta p_i$.
- **`2nd10_tga_d4_m8` (`d=4`, `464` params, `98.45%`):** $\Delta p_i$ sits on a
  rank-2 circle (`SV = 1.51, 1.34, 0.01, 0.00`), with `L0` attention $>98\%$
  position-invariant (`L0 q = 0.0018`, `L0 k = 0.0044`, `L0 gate = 0.0043`).
  One `L0` OV neuron (`OV h0:c2`, `cos_v: V=+0.99, O=-0.98`, `gate=0.88`) writes
  the negated upper-attended average $-\bar x_i$ back onto `val_embed`
  (computing $x_i - \bar x_i$), one `L0` MLP neuron (`u1`, `gate>0=11.7%`)
  detects `r0` (`-5.22` vs `+0.09`), and one `L1` QK neuron (`QK h0:c3`,
  `q_norm = +12.04`) produces `ro_score(r0, r1, r2, r9) = [-2.7, +14.7, +0.9, -4.8]`.
- **`argmed7_tga_d8_m8` (`argmedian L=7`, `99.26%`):** `L0_q` leak is `0.0024`
  (`0.0008` with `eot`), and a single `L1` QK neuron (`h1:c3`, `q_norm = +6.17`)
  scores `[r0, r2, r3, r4, r6] = [-5.5, -0.9, +10.5, -2.3, -6.7]`.
- **`med5_tga_d8_m8_eot` (`median L=5`, `0.0031` RMSE):** collapses `dP` to rank
  1 end-to-end (`L1_v = 0.005`, `unembed = 0.034`); two `L1` QK neurons
  (`h0:c0`, `h0:c1`) peak symmetrically on `r2` (`+5.6` and `+8.8`).

### Deductive mechanistic accuracy estimation (zero random sampling)

Exploiting the `val+p_mean` vs. $\Delta p_i$ factorization, we built a deductive
estimator for `2nd_argmax` TGA models with zero random input sampling:
1. Run the position-averaged (`p_i -> p_mean`) value-rank circuit on a
   deterministic 3D Gauss–Legendre quadrature grid over the top-3 uniform order
   statistics $(U_{(1)}, U_{(2)}, U_{(3)})$ (with exact analytical conditional
   quantiles for $U_{(4..10)}$ and exact orthogonal-subspace variance
   $\overline{\|\Delta p\|^2}/d$ carried inside `RMSNorm`).
2. Run $L = 10$ deterministic cyclic shifts of the single expected order-statistic
   vector $\bar x$ to extract per-position key biases $\beta_{r,h,p}$ and
   position-ID readout values $v_{1,p}$, then combine analytically across all
   $L(L-1) = 90$ ordered $(p_0, p_1)$ position pairs.

The compute budget is measured, not counted in passes: `estimator_cost` runs
the estimator under `FlopCounterMode` and divides its matmul FLOPs by those of
one single-sample forward pass. Beyond the $Q$ quadrature passes and $L$ shifts,
the estimator evaluates the last layer's readout $Q \times L(L-1)$ times, which
dominates its cost. An earlier version of this section budgeted only $Q + L$
passes, understating cost by `2.5×–3.0×` here and up to `5.3×` at `L = 20`.

Results on `2nd10_tga_d8_m8_eot` (`1,264` params, `32,768`-sample ground truth,
`32` trials per noise $\sigma$). *Null* predicts the clean checkpoint's accuracy
for every perturbed one; *MC* is $\sqrt{\mathbb{E}[p(1-p)]/N}$ at the
FLOP-matched sample count $N$ (`data/summary/estimate_2nd10_tga_d8_m8_eot_q*.json`):

| Noise $\sigma$ | True acc (mean ± sd) | Mech RMSE, $Q$ = `18` / `32` / `75` | Null RMSE | MC SE, $N$ = `70` / `116` / `258` |
|---:|---:|---:|---:|---:|
| `0.000` | `0.9985` | `0.0067` / `0.0073` / `0.0062` | — | `0.0046` / `0.0036` / `0.0024` |
| `0.005` | `0.9927 ± 0.0015` | **`0.0038`** / **`0.0028`** / **`0.0020`** | `0.0060` | `0.0102` / `0.0079` / `0.0053` |
| `0.010` | `0.9864 ± 0.0023` | **`0.0033`** / **`0.0041`** / **`0.0041`** | `0.0124` | `0.0139` / `0.0108` / `0.0072` |
| `0.020` | `0.9247 ± 0.1574` | `0.0474` / `0.0505` / `0.0422` | `0.1738` | `0.0254` / `0.0197` / `0.0132` |
| `0.030` | `0.6497 ± 0.3459` | `0.1480` / `0.1202` / `0.0996` | `0.4912` | `0.0394` / `0.0305` / `0.0205` |
| `0.050` | `0.3684 ± 0.2984` | `0.0820` / `0.0701` / `0.0848` | `0.6972` | `0.0455` / `0.0352` / `0.0236` |

- **Low noise ($\sigma = 0.005\text{--}0.010$): a real win, smaller than first
  reported.** The estimator beats FLOP-matched MC by `1.8×–4.3×` in RMSE
  (`3×–18×` in sample budget) and the null by `1.6×–3.8×`, so it tracks how
  noise degrades the model rather than echoing the clean accuracy. The earlier
  `4.5×–8.2×` compared against MC at the undercounted budget. At
  $\sigma = 0.01$ the error stops shrinking with $Q$ (`0.0033 → 0.0041`): an
  approximation floor, not quadrature error.
- **Clean checkpoint: it loses.** It predicts `0.9912–0.9924` against a true
  `0.9985`, a failure rate `5×–6×` too high (`0.76%–0.88%` vs. `0.15%`), and
  the bias does not shrink with $Q$. Even predicting `100%` (error `0.0015`)
  does better. *(Speculation)* The invented failures are near-ties, where the
  real model uses the lower order statistics that the quadrature pins to their
  conditional means.
- **Accuracy cliff ($\sigma = 0.02\text{--}0.05$): it loses** to FLOP-matched
  MC by `2×–5×`. The spread across trials is large there (sd `0.16–0.35`,
  because a few draws collapse), so 8-trial means swing widely: the earlier
  8-trial table put $\sigma = 0.03$ at `0.726` and showed a narrow
  $\sigma = 0.05$ win that 32 trials do not reproduce.
- **Tracking across checkpoints holds up, modestly.** Over 30 perturbed
  checkpoints ($\sigma$ evenly spaced in $[0, 0.12]$, accuracy `0.10–1.00`,
  $Q = 18$), estimates correlate with ground truth at Pearson `r = 0.998`
  (RMSE `0.027`), against `r = 0.996` for FLOP-matched MC ($N = 70$, mean over
  200 binomial draws) and `0.989` at the old $N = 28$ (ad hoc script, not a CLI
  command).

*(Synthesis)* The error peak at $\sigma = 0.02\text{--}0.03$ sits where
isotropic noise breaks `L0`'s position-invariance and leaks into the small-norm
`EOT` token (`||eot|| = 0.44` vs. `||pos_i|| = 4.52`), creating value-dependent
position cross-terms on the accuracy cliff. Read this way, the estimator's error
against $\sigma$ is a fidelity curve for the explanation: better than sampling
while perturbations are small, and failing where accuracy actually moves.

### Scaling probes (depth/width, sequence length, and interior rank)

Evaluated `tga-algzoo estimate --n-mid 3 --n-hi 4 --n-lo 4` ($Q = 48$),
`16` trials per $\sigma$, `16,384`-sample ground truth
(`data/summary/estimate_scale_*_q344.json`). Each ratio is FLOP-matched MC SE
over mechanistic RMSE, so above `1×` the estimator wins:

| Probe | Params | Budget $N$ | Clean acc (estimate) | Clean | $\sigma=0.01$ (mech / null RMSE) | $\sigma=0.03$ | $\sigma=0.05$ / `0.08` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scale_2nd10_d32_l4` (`2nd_argmax L=10`, 4L) | 46,208 | 116 | 99.93% (99.98%) | 4.9× | 1.9× (`0.0025` / `0.0022`) | 0.43× | 0.55× / 0.39× |
| `scale_2nd20_d16_l2` (`2nd_argmax L=20`, 2L) | 6,432 | 359 | 99.60% (98.69%) | 0.37× | 1.8× (`0.0040` / `0.0149`) | 0.21× | 0.18× / 0.44× |
| `scale_argmed15_d16_l3` (`argmedian L=15`, 3L) | 9,136 | 199 | 99.87% (99.98%) | 2.3× | 1.0× (`0.0053` / `0.0046`) | 0.44× | 0.19× / 0.24× |

At matched cost the probes win only at $\sigma \le 0.01$, and at
$\sigma = 0.01$ two of the three lose to the null. Their clean wins are single
comparisons of a `0.0005–0.0011` error, where predicting `100%` does about as
well. Estimate means track true means at high noise (`scale_2nd10_d32_l4`,
$\sigma = 0.05$: `0.934` vs. `0.924`; $\sigma = 0.08$: `0.609` vs. `0.590`),
but across the three probes, per-checkpoint errors at $\sigma \ge 0.05$ are
`2×–6×` the MC SE.

`scale_argmed15_d16_l3` keeps sharp subspace separation across 3 layers and 15
positions (`L0_q` leak `0.0017`, `L0_k` leak `0.0060`, `L2_v` `1.077`).
`scale_2nd10_d32_l4` shows higher `L0_k` leak (`0.427`); *(speculation)* its
spare capacity lets `L0` keys carry position.
