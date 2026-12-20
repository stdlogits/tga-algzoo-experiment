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

## 3. `longest_cycle`: pointer lookups and a window set by depth

The input $x$ is a function $f(i) = x_i$ on $n$ nodes. The target is the length
of its longest cycle minus one. Long cycles are rare under the uniform input
distribution: at $n = 7$ the classes `1…7` have probabilities
`.318 .355 .201 .088 .030 .007 .001`, and at $n = 10$ a 10-cycle has
probability $9!/10^{10} \approx 4 \times 10^{-5}$. So overall accuracy hides
the long classes, and every table here reports them separately. All runs use the
section 1 optimizer and schedule (`10,000` steps, `batch_size = 2048`,
`lr = 1e-3`, `seed = data_seed = 0`) with an EOT readout token. Reads come from
`tga-algzoo cycles` (`tga_algzoo/cycles.py`), with summaries in
`data/summary/cycles_*.json`. Accuracy is exact over all $n^n$ inputs for
$n \le 7$ and over `400,000` random inputs otherwise. Error-structure reads
use another `400,000` random inputs and up to `400,000` permutations. The last
column gives the lowest per-class accuracy among classes with at least `100`
inputs:

| Run | $n$ | Layers | `d` / heads / `mlp` | Params | Accuracy | Lowest class |
|---|---:|---:|---|---:|---:|---|
| `lc6_d16_l1_h2_m32` | 6 | 1 | 16 / 2 / 32 | 3,200 | 89.35% | `0.544` (5) |
| `lc6_d8_l2_h2_m16` | 6 | 2 | 8 / 2 / 16 | 1,624 | 99.94% | `0.983` (6) |
| `lc6_d16_l2_h2_m32` | 6 | 2 | 16 / 2 / 32 | 6,064 | 100% | — |
| `lc6_d16_l3_h2_m0` | 6 | 3 | 16 / 2 / 0 | 4,272 | 100% | — |
| `lc7_d16_l2_h2_m32` | 7 | 2 | 16 / 2 / 32 | 6,112 | 100% | — |
| `lc7_d16_l3_h2_m32` | 7 | 3 | 16 / 2 / 32 | 8,976 | 100% | — |
| `lc8_d16_l2_h2_m32` | 8 | 2 | 16 / 2 / 32 | 6,160 | 99.96% | `0.916` (8) |
| `lc8_d32_l3_h4_m64` | 8 | 3 | 32 / 4 / 64 | 34,944 | 100.00% | — |
| `lc10_d16_l2_h2_m32` | 10 | 2 | 16 / 2 / 32 | 6,256 | 98.29% | `0.557` (9) |
| `lc10_d32_l2_h4_m64` | 10 | 2 | 32 / 4 / 64 | 23,776 | 99.66% | `0.970` (9) |
| `lc10_d32_l3_h4_m64` | 10 | 3 | 32 / 4 / 64 | 35,136 | 100.00% | — |
| `lc12_d32_l2_h4_m64` | 12 | 2 | 32 / 4 / 64 | 23,968 | 97.47% | `0.385` (10) |
| `lc12_d32_l3_h4_m64` | 12 | 3 | 32 / 4 / 64 | 35,328 | 99.98% | `0.986` (8) |
| `lc16_d32_l3_h4_m64` | 16 | 3 | 32 / 4 / 64 | 35,712 | 99.08% | `0.898` (7) |
| `lc16_d64_l3_h4_m128` | 16 | 3 | 64 / 4 / 128 | 139,008 | 99.94% | `0.952` (10) |
| `lc16_d32_l3_h2_m64` | 16 | 3 | 32 / 2 / 64 | 35,712 | 99.95% | `0.967` (11) |
| `lc16_d64_l3_h8_m128` | 16 | 3 | 64 / 8 / 128 | 139,008 | 99.95% | `0.967` (11) |

Five more runs are exact on every input (`lc5_d16_l2`, `lc6_d16_l3`,
`lc6_d32_l2`, `lc7_d32_l3`, `lc7_d32_l4`). One 6,112-parameter model being
exact on all 823,543 inputs at $n = 7$ rules out a lookup table.

### Layer 0 builds a pointer lookup with one channel per position

In every model with two or more layers, except the narrow $n = 16$ runs
[below](#how-many-channels-the-lookup-needs), one layer-0 head becomes a
**forward lookup**: a query of value $v$ attends to position $v$, so token
$i$ reads the token at $f(i)$ and learns $f(f(i))$. Its mass on $f(i)$ is
`0.970` at $n = 6$ and `1.000` at $n = 7$ (`d=16`, 2 layers), against a
uniform `0.125–0.143`. The QK read shows how. Each key position gets its own
channel. After gain-free `RMSNorm` a one-hot vector has entry
$\sqrt{d_h} = 2.83$, and the matched key entries are `2.30–2.79`
(`lc6_d16_l2`, head 1). The query for value $v$ puts a large weight on that
position's channel (`13.5–25.0` across `lc6_d16_l2` and `lc7_d16_l2`, with
`q_norm` gains `4.8–9.1`) and small or negative weights elsewhere. The result
is near-hard attention built from a lookup table in channel space, not from a
rotational code.

A one-hot code needs a channel per position, so $n = 10$ with $d_h = 8$
forces sharing. In `lc10_d16_l2` the lookup survives (mass `0.964`, win rate
`0.90–1.00` per value): the top channels each carry two or three positions at
`1.4–1.6` (position 4 keeps a one-hot `2.73`), and queries mark the shared
channels they should not match with negative weights. Those weights come from
the `SiLU` floor amplified by `RMSNorm` and the gain.

Two-layer models, and most of the wider three-layer ones, also build an
**inverse lookup**: a query at position $i$
attends to tokens whose value is $i$, i.e. to $i$'s predecessors (mass
`0.557 / 0.661 / 0.479` at $n = 6 / 7 / 10$). It covers most positions with win
rate `0.9–1.0` and leaves one or two at `0`.

### Depth sets the window, and the window predicts the errors

A layer-0 token holds only its own value and position, so after layer 0 a node
can know at most its predecessors, itself, $f(i)$ and $f(f(i))$. That window
detects a cycle of length up to 3 at the node: $f(i) = i$, $f(f(i)) = i$, or
$f(f(i))$ among $i$'s predecessors. A two-layer model reads out at layer 1 with
no further hop, so for a longer cycle it must infer the length from how many
cycle nodes remain once the short cycles are accounted for. That works while
the remainder can only be one cycle. It breaks at 8 remaining nodes, which
could be one 8-cycle or two 4-cycles.

- **One layer fails:** `lc6_d16_l1` reaches `89.4%`, with per-class accuracy
  falling from `0.95` to `0.54–0.74` on the long classes. No lookup head forms
  (mass on $f(i)$ `0.21`).
- **Two layers are exact through $n = 7$** at `d = 16`: `lc7_d16_l2` (6,112
  params) is correct on all 823,543 inputs. At `d = 8` (`lc6_d8_l2`, 1,624
  params) a few long-cycle inputs fail (`99.94%`).
- **At $n = 8$ the two-layer errors land where the window predicts.**
  `lc8_d16_l2` errs on `0.04%` of random inputs. Split by the long-cycle
  nodes $r$ (on cycles of length $\ge 4$), the error rate is `0.000–0.003`
  for $r \le 7$ and `0.078` (one long cycle) / `0.194` (two) at $r = 8$. Over
  all 40,320 permutations, 763 of the 770 errors fall on the two cycle types
  the window cannot tell apart: two 4-cycles (`26.7%` wrong) and one 8-cycle
  (`8.5%`). The model confuses them only with each other: on two 4-cycles it
  answers 4 (`74%`) or 8 (`26%`), and on an 8-cycle 8 (`92%`) or 4 (`8%`).
  Their combined error (`12%`) is below the `20%` of always answering 8, so
  something beyond the window helps on some labelings.
- **Deep tails also break the count.** Telling a tail node from a long-cycle
  node is a window computation too. With one long cycle, the error grows with
  the deepest tail: `0.0001 / 0.0005 / 0.0075 / 0.088` at depth `1–4`
  ($n = 8$), and `0.013 / 0.036 / 0.089 / 0.26 / 0.37` at depth `1–5`
  ($n = 10$).
- **The ablations agree.** Mean-ablating the inverse head in `lc7_d16_l2` zeroes
  classes `4–7` (`0.00`) and keeps fixed points (`0.98`). Ablating readout
  head `L1H1` leaves classes `1–3` exact and zeroes `4–7`: one readout head
  reports the remainder-inferred long cycle.
- **Three layers compose pointers.** Layer-1 heads attend to $f(f(i))$
  (`0.50–0.62`), reading a token that already holds $f^3(i)$ and $f^4(i)$.
  The three-layer `lc7_d16_l3` leaves its second layer-0 head unused
  (ablation-free) and has no inverse head. `lc8_d32_l3` keeps one and needs
  it (ablation drops it to `64%`). Both are exact on every permutation of their
  $n$, including the 4+4 vs. 8 cases.
- **Attention alone suffices at $n = 6$.** `lc6_d16_l3_m0` has no MLP and is
  exact; its readout head `L2H0` puts `0.913` of its mass on cycle nodes and
  `0.848` on longest-cycle nodes (uniform `0.395 / 0.336`).

### Three layers and the frontier at $n = 10$–$16$

- **Three layers are exact through $n = 10$.** `lc10_d32_l3` makes one error
  in 400,000 random inputs and errs on `0.02%` of 400,000 random permutations,
  never on 5+5 or a 10-cycle. Its window reaches $f^4(i)$ through a layer-1 head on
  $f(f(i))$ (`0.63`), plus predecessors from layer 0 (`0.65`), so it can
  detect a 5-cycle at the node ($f^4(i)$ among the predecessors).
- **Two layers degrade along the same lines at $n = 10$–$12$.** `lc10_d32_l2`
  has error `0.005–0.023` with one long cycle and `0.24 / 0.84` with two
  (8 / 9 long-cycle nodes). Its 6+4 permutations get 10 (`52%`), the
  remainder read as one cycle, and 5+4+1 gets 9 in `23%` of cases. With one
  long cycle, its error rises with tail depth (`0.014 / 0.086 / 0.15 / 0.41` at
  depth `3–6`).
- **At $n \ge 12$ the three-layer errors sit on long cycles and on
  permutations.** Random-input error is `0.02%` (`lc12_d32_l3`) and `0.06%`
  (`lc16_d64_l3`). It is `≤ 0.0002` with no long cycle or few long-cycle
  nodes, and `0.005–0.030` once 7–11 nodes sit on one long cycle (8–11 at $n = 16$).
  Permutations are about 1 in 19,000 inputs at $n = 12$, so they lie almost outside
  training. There `lc12_d32_l3` errs on `17%` of them and `lc16_d64_l3` on
  `52%`. At $n = 12$ every 9+3 permutation is answered 8 and every 12-cycle
  11, both one short, while 6+6 is always answered 6, correctly, so this
  model's window reaches 6-cycles (it has two predecessor heads). The window
  resolves 9+3 (the 3-cycle is local and the remainder is one 9-cycle), so
  this failure is not ambiguity. At $n = 16$ the answers fall short by 1–3
  (13+3 is answered 10 in `89–99%` of cases). The 12- and 16-cycle classes are
  nearly absent from training (about 90 of 20 million inputs at $n = 12$).
  *(Synthesis)* The count of long-cycle nodes is calibrated on inputs with
  tails, and it slips when there are none.

### How the count is made

The window story leaves one step open: before the remainder can be counted,
long-cycle nodes must be told apart from tail nodes. The counting block of
`tga-algzoo cycles` reads that step. The two-layer numbers below span
`lc7_d16_l2`, `lc8_d16_l2` and `lc10_d32_l2`.

- **After layer 0 one per-node fact is exact: whether a node has a
  predecessor.** The inverse lookup makes it linearly readable at every node
  (balanced probe `0.95–1.00`). A longer chain of predecessors above a node is
  only partly visible (height $\ge 2$–$5$: `0.79–0.84`). Among nodes with at
  least 3 predecessors in a chain above them, cycle nodes separate from tail
  nodes at `0.80–0.83`.
- **The readout does not pick out cycle nodes.** Last-layer EOT attention is
  close to uniform over nodes, except that leaves get about half weight
  (`lc7_d16_l2`: leaves `0.075 / 0.083`, every other node group `0.11–0.19`,
  uniform `0.125`).
- **In two-layer models the MLP after the readout does the counting.** Right
  after the readout attention, the EOT stream carries $|\mathrm{im}\, f|$,
  the number of nodes with a predecessor (held-out $R^2$ `0.72–0.81`), and
  the count of short-cycle nodes (`0.76–0.80`). The count of long-cycle nodes
  is weak there (`0.27–0.40`) and linear only after the MLP (`0.88–0.96`).
- **A causal patch shows the predecessor bit feeds the count.** At one
  long-cycle node, replace the output of every layer-0 inverse head with the
  leaf template: those heads' mean output at the same position over inputs
  where the position has no predecessor. In `lc7_d16_l2` this changes `61%` of
  the answers. For long cycles of 5–7 the model mostly answers $L - 1$
  (`59–79%`), so it counts the patched node as a tail node. For a 4-cycle,
  $L - 1 = 3$ would be a cycle the window sees directly. The model answers 3
  in only `3%` of those cases; instead it drops the long cycle and answers the
  longest short cycle (`49%`; `74%` in `lc8_d16_l2`). The reverse patch,
  giving a leaf a predecessor, leaves `86%` of answers unchanged, so one
  apparent predecessor does not make a node count. Same-type controls leave
  `95–100%` unchanged.
- **Deep tails push the count up.** With one long cycle, the deeper the tail,
  the more often a tall tail node is counted as a cycle node. In
  `lc10_d32_l2` at tail depth `4 / 5 / 6`, the error is `0.086 / 0.150 /
  0.41`, of which `0.040 / 0.129 / 0.41` are answers that are too long.
- **The count depends on labels.** At $n = 8$, every input with a 4-cycle fed
  by a 4-node chain has the same shape. Yet `lc8_d16_l2`'s error ranges from
  `0.7%` to `19%` depending on which positions hold which chain roles: `0.7%`
  with the depth-2 node at position 2 or 5, `15–19%` at position 1, 6 or 7.
  That comes from a one-off read over the 4,855 such inputs among 2,000,000
  random ones. *(Synthesis)* The count is a learned decode of a superposed
  summary, not a rule applied node by node, which is why its failures depend
  on labels.
- **Three layers count in attention.** Composition at layer 1 lets nodes see
  further back: height $\ge 3$–$5$ is readable at `0.93–0.97` after layer 1,
  up from `0.75–0.79` after layer 0 (`lc10_d32_l3`, `lc12_d32_l3`). Cycle
  nodes still separate from tall tail nodes only at `0.86–0.88`. Three of
  `lc10_d32_l3`'s four readout heads weight a height-3 tail node `2.2–2.9×` as
  much as a leaf, about as much as a long-cycle node. The long-cycle count is
  already linear after the readout attention (`0.91` / `0.85`), before any
  MLP. The predecessor patch disturbs these models less: on long cycles of 5–8
  it leaves `15–65%` of `lc10_d32_l3`'s answers unchanged and `52–91%` of
  `lc12_d32_l3`'s, against `5–9%` of `lc10_d32_l2`'s. Its effect grows with
  cycle length. *(Synthesis)* With a second hop, a node's predecessors reach
  the readout by more than one route.

### How many channels the lookup needs

The one-channel-per-position code suggests a head needs $d_h \ge n$. It does
not, but at small width the head size decides whether the lookup forms:

- **$d_h = 8$ suffices at $n = 10$–$12$.** The layer-0 lookup forms in every
  such model (mean per-value win rate `0.87–1.00`), with positions sharing
  channels as described above.
- **At $n = 16$ and `d = 32`, no layer-0 lookup forms with $d_h = 8$**, in
  3 of 3 seeds (best head's mean win rate `0.07–0.23`, mass on $f(i)$
  `≤ 0.10`). These models take predecessors at layer 0 instead (two heads at
  `0.57–0.60` in seed 0). Seed 0 forms a softer forward lookup at layer 1
  (`0.60`). Accuracy is `97.85–99.58%`, with the long classes down to
  `0.85–0.90`.
- **The same width with $d_h = 16$ forms it in 2 of 3 seeds** (mass `1.00`),
  for `99.93–99.95%`. The seed without it reaches `99.81%`, still above all
  three $d_h = 8$ runs.
- **At `d = 64`, $d_h = 8$ forms it** (mass `1.00`, one seed, `99.95%`).

*(Speculation)* Eight nonnegative channels can hold 16 positions, as `d = 64`
shows. At `d = 32` the residual holds 16 values and 16 positions in 32
dimensions, and an 8-channel projection may not find a sparse enough code in
it, where a 16-channel one can.

Linear probes agree that the readout computes the target directly. At
`lc6_d16_l2`'s readout the longest cycle is linear-exact (`1.000`), while the
number of cycle nodes (`0.522`, majority `0.284`) and of fixed points
(`0.676`, majority `0.397`) are only partly readable. After layer 0, input
positions carry local graph features (fixed point `0.969`, $f(f(i)) = i$
`0.902`, own cycle length `0.853` against a majority of `0.540`).

*(Synthesis)* For two layers the limit is graph distance. A window of radius
about 2 solves `longest_cycle` exactly when every long cycle can be recovered
from a count, and fails on the inputs where that count is ambiguous; width
changes how cleanly the count is learned (`lc10_d16_l2` vs. `lc10_d32_l2`), not
where it breaks. Pointer composition widens the window with each added layer.
The three-layer runs never reach their own ambiguity in the tested range
(5+5 and 6+6 are answered correctly). Their errors come first from how the
count was learned, on long cycles and tail-free inputs that training rarely
shows. In both depths only one ingredient of the count is exact per node:
whether a node has a predecessor. Telling a tall tail node from a cycle node
is left to a learned decode, so deep tails and unseen labelings are where the
count slips.

*(Speculation)* The one-channel-per-position code fits TGA's key path. After
`SiLU` and gain-free `RMSNorm`, keys are nearly nonnegative with a fixed norm,
so a sharp match is easiest as one-hot keys with a large query gain. A rotational
code would need signed keys. The repository has no standard-attention baseline,
so whether ordinary attention would also choose one-hot codes here is untested.

## 4. Decompiling selection organisms into short programs

The question: are TGA's QK, OV and MLP units all clean, and can a model be
decompiled into a symbolic program? `tga-algzoo decompile <checkpoint>`
(`tga_algzoo/decompile.py`) replaces the network piece by piece with simpler
stand-ins and checks each against the network's own answers on 200,000 random
inputs. Summaries are in `data/summary/decompile_*.json`. No step uses task
labels, and accuracy is listed next to agreement only to show what each
stand-in costs.

![The decompile ladder for 2nd10_tga_d4_m8: network, position-free layer 0, one
context number per token, a constant-query pointer, a ridge, and a nine-number
closed form, with each step's agreement with the network](figures/decompile_ladder.png)

### Which units are clean

Median held-out binned $R^2$ of live units in `2nd10_tga_d4_m8`, by the
variables a unit is read against. Token units are read at every input position
and readout units at the readout slot. The state $(x, \text{pos}, c)$ is the
token's value, its position and the context number $c$ defined below.

| Units | Value $x$ | $x$, position | $x$, rank | State $(x, \text{pos}, c)$ |
|---|---:|---:|---:|---:|
| L0 q / k / v / gate | `0.995` / `0.998` / `0.998` / `0.994` | `0.995`–`0.999` | `0.994`–`0.998` | `0.989`–`0.997` |
| L0 OV (4 units) | `0.660` | `0.659` | `0.915` | `0.979` |
| L0 MLP (7 live of 8) | `0.486` | `0.640` | `0.773` | `0.935` |
| L1 k / v | `0.005` / `0.024` | `0.861` / `0.937` | `0.017` / `0.034` | `0.973` / `0.991` |

At the readout, the L1 query is constant (spread `1.2%` of its norm). The L1
OV units are functions of the position the pointer selects ($R^2$ `0.963`), as
are the L1 MLP units (`0.805`) and the live gate units (`0.590`).

- **Clean:** layer-0 q, k, v and gate channels. Each is a curve of the token's
  own value, and position drops out: averaging them over positions leaves
  `99.61%` of answers unchanged. *(Synthesis)* This is cheap cleanliness. The
  input is one scalar plus a position, so any layer-0 unit is a function of
  little.
- **Not clean as single neurons:** layer-0 OV and MLP units. OV units mix the
  token's value with information about the other values. Each MLP unit is a
  mixture, a function of the state but not of any one named variable.
- **Clean in the right variable:** within any narrow bin of the token's value,
  the head's whole OV write moves along one direction (top direction `≥ 99.4%`
  of the write's variance in every bin). So each token's layer-0 output is one
  number, $c$, and its whole state is $(x, \text{pos}, c)$. Everything
  downstream (MLP units, L1 keys and values) is a function of that state.

So "every neuron is clean" is false. "Every stage is a function of a few
named variables" is true for this model, and that is what decompiles.

### The program for `2nd10_tga_d4_m8`

```
for each token i:
    z_i = sum_j w_ij psi_ij / sum_j w_ij               # j runs over all tokens, i included
    d_ij = x_j - x_i
    log w_ij = 2.21 exp(-(d_ij - 0.67)^2 / (2 * 0.83^2))     psi_ij = 1.17 tanh(d_ij / 0.33) + 0.70 d_ij + 0.59
    log w_ii = -0.52                                        psi_ii = 10.6
answer = argmin_i |z_i|
```

Each token takes a weighted vote of the others. The vote $\psi$ rises with how
far above it the other value is. The weight is largest for values about `0.7`
above it (width about `0.8`), and the token's own term carries a large fixed
vote at a small weight. $z$ is a soft count of
larger values: by rank, mean $z$ is `−0.95` at `r0`, `+0.23` at `r1` and `+0.81`
at `r2`, rising to `+2.64` at `r9`. The answer is the token whose $z$ is
nearest zero, the one with about one value above it. In this model it is not
"suppress the max, then take the argmax": `r0` and `r2` sit on opposite sides
of a ridge and are rejected the same way.

Each step, checked against the network (`200,000` inputs):

| Step | Stand-in | Accuracy | Agreement with network |
|---|---|---:|---:|
| — | network | `98.13%` | — |
| 1 | layer 0 averaged over positions | `98.13%` | `99.61%` |
| 2 | state $(x, \text{pos}, c)$ with a constant readout query; answer = argmax of the pointer score | `98.24%` | `97.75%` |
| 3 | ridge: $z = c - (1.939x - 1.629)$, answer = $\arg\min_i \lvert z_i \rvert$ | `99.28%` | `98.19%` |
| 4 | closed form above (nine numbers fit to the network's $z$, $R^2$ `0.948`) | `98.63%` | `97.55%` |

![The d4 program on one page: (a) the readout score over a token's value and
context with tokens coloured by rank and the ridge dashed; (b) the closed form's
weight and vote curves for seeds 0 to 2; (c) z by rank, with r1 on the ridge;
(d) error rate against closeness to a tie for the network, the position-averaged
program and the closed form](figures/decompile_d4.png)

Most of step 2's `2.25%` disagreement comes from the network's own pointer.
The network's readout attention argmax matches its answer on `97.84%` of
inputs, and the state program matches that pointer on `99.49%`. Step 3's line
is the ridge of the position-averaged pointer score over $(x, c)$.

### Seeds

| Seed | Network | Step 1 | Step 2 (vs. network's pointer) | Ridge $\alpha$, $\beta$ | Step 3 | Step 4 |
|---|---:|---:|---:|---|---:|---:|
| 0 | `98.13%` | `99.61%` | `97.75%` (`99.49%`) | `1.939`, `−1.629` | `98.19%` | `97.55%` |
| 1 | `98.04%` | `99.59%` | `97.90%` (`99.60%`) | `1.434`, `−1.290` | `98.23%` | `97.64%` |
| 2 | `98.22%` | `99.44%` | `98.32%` (`99.58%`) | `1.363`, `−1.279` | `98.27%` | `97.24%` |
| 3 | `87.61%` | `40.14%` | `53.27%` (`68.40%`) | — | — | — |

Agreement columns; the program's accuracy at step 3 is `99.28%` / `99.42%` /
`99.27%` and at step 4 `98.63%` / `98.90%` / `98.24%` for seeds 0–2. The
closed forms have the same shape across seeds: kernel centre $\mu$ =
`0.67` / `0.53` / `0.80`, width $\sigma$ = `0.83` / `0.85` / `1.21`, vote scale
$\tau$ = `0.33` / `0.30` / `0.30`, self vote $\psi_{ii}$ = `10.6` / `11.4` /
`12.5`. Seed 3, the seed that converged to `87.6%`, fails at step 1. Averaging
its layer 0 over positions keeps only `40%` of its answers, so it computes with
positions in layer 0.

*(Synthesis)* [Seed robustness](#seed-robustness) found seed 0's work in one MLP
unit, while seeds 1 and 2 spread it over 5–7 units. In decompiled variables the
three are one program with similar parameters. The unit-level difference is in
how the MLP represents a function of $(x, c)$, not in the algorithm.

### Two-head models

| Run | Network | Step 1 | Context numbers per L0 head | Query spread per L1 head | Pointer head (= answer) | Step 2 (vs. network's pointer) |
|---|---:|---:|---|---|---|---:|
| `2nd10_tga_d8_m8` | `99.81%` | `99.90%` | 1, 1 | `0.075`, `0.039` | h1 (`99.87%`) | `99.81%` (`99.90%`) |
| `2nd10_tga_d8_m8_eot` | `99.83%` | `99.93%` | 1, 1 | `0.0001`, `0.0008` | h0 (`99.52%`) | `99.47%` (`99.89%`) |
| `2nd10_tga_d8_m8_eot_s1` | `99.86%` | `99.95%` | 2, 2 | `0.020`, `0.008` | h1 (`99.85%`) | `99.85%` (`99.95%`) |
| `2nd10_tga_d8_m8_eot_s2` | `99.78%` | `99.90%` | 2, 2 | `0.035`, `0.054` | h1 (`99.85%`) | `99.78%` (`99.87%`) |
| `argmed7_tga_d8_m8` | `99.44%` | `99.77%` | 2, 2 | `0.450`, `0.118` | h1 (`99.31%`) | `99.35%` (`99.33%`) |
| `argmed7_tga_d8_m8_eot` | `98.77%` | `99.90%` | 2, 2 | `0.239`, `0.253` | h1 (`99.38%`) | `98.77%` (`98.94%`) |
| `argmed7_tga_d8_m8_eot_s1` | `99.57%` | `99.91%` | 2, 2 | `0.088`, `0.087` | h0 (`99.83%`) | `99.50%` (`99.59%`) |
| `argmed7_tga_d8_m8_eot_s2` | `99.06%` | `99.83%` | 2, 2 | `0.135`, `0.177` | h1 (`99.57%`) | `98.53%` (`98.66%`) |

A head keeps two context numbers when its top direction falls below `99%` of
the write's variance in some value bin. With one number per head,
`2nd10_tga_d8_m8_eot_s2` reached only `94.1%` agreement. Its head 1 holds a
second direction (median top-1 share `0.87`); with two numbers it reaches
`99.8%`. Every model reduces to a per-token state of value, position and two
to four context numbers at `98.5`–`99.9%` agreement. The shortfall is largest
in `argmedian` EOT models, where the readout query moves (spread `0.09`–`0.25`).
Two-head scores are not a ridge along one line in their context plane.
[Section 7](#7-closing-the-decompilers-gaps) fits them as a ridge of a few units
instead. That takes every `2nd_argmax` model and two of four `argmedian`
models one step further, to depth 4.

### What the program says about the errors

`2nd_argmax` is position-symmetric, so any dependence of the readout on
position can only cost accuracy. Errors per 100,000 inputs, by the smaller of the two gaps around `r1`:

| Seed 0 | gap < `0.01` (`4.0%` of inputs) | `0.01`–`0.03` (`7.6%`) | `0.03`–`0.1` (`22.6%`) | `0.1`–`0.3` (`39.6%`) | ≥ `0.3` (`26.1%`) | Total |
|---|---:|---:|---:|---:|---:|---:|
| network | `1,107` | `487` | `197` | `17` | `16` | `1,823` |
| state program, score with position | `1,036` | `492` | `189` | `18` | `12` | `1,747` |
| state program, position averaged out of the score | `235` | `231` | `109` | `13` | `7` | `596` |

Seeds 1 and 2 give `1,942` → `617` and `1,720` → `549`. About two thirds of
each network's errors come from position terms in the readout score, and they
sit at near-ties. When `r1` is within `0.01` of a neighbour, the two tokens'
states are nearly identical, so a per-position bias decides between them: the
network errs on `28%` of those inputs, the position-averaged program on `6%`.
Away from ties the program and the network err alike and rarely.

### What TGA contributes

- *(Synthesis)* The decompile rests on three facts: layer 0 is
  position-free, each head writes one or two numbers per token, and the readout
  query is constant. Only the last ties to a TGA mechanism with a measurement
  behind it. In EOT models the layer-0 output gate shuts the EOT token's write
  ([Mechanistic reads](#mechanistic-reads-and-causal-ablations)), which leaves
  the readout query input-independent (spread `≤ 0.0008` in
  `2nd10_tga_d8_m8_eot`).
- The output gate does not make the writes one-dimensional. With the layer-0
  gate removed, the top direction still carries `≥ 99.4%` of each head's write
  in every value bin of `2nd10_tga_d8_m8_eot`, and `≥ 99.7%` in
  `2nd10_tga_d4_m8_s1`. In `2nd10_tga_d4_m8` it falls to `0.71` in one bin
  (median `0.995`). *(Speculation)* A write is one number because the value
  curve $V(x')$ is close to straight over the values a token's kernel weighs.
- The repository has no standard-attention baseline, so whether ordinary
  attention would decompile as readily is untested.

## 5. Decompiling `median` and `longest_cycle`, toward AlgZoo twins

The plan is a TGA twin for each of ARC's 116 AlgZoo models: same task and $n$,
about the same parameter count, trained with the section 1 recipe (`10,000`
steps of `2,048`, about $2 \times 10^7$ sequences against ARC's $2^{30}$).
The `zoo_*` runs below are the first twins. `zoo_med5_d4_m4` (`312` params)
and `zoo_med10_d4_m4` (`332`) twin ARC's hidden-16 median RNNs (`288`).
`zoo_lc4_d4_m0` and `zoo_lc5_d4_m0` (`228`, `240`) twin the hidden-4 longest
cycle transformers (`176`, `188`). `zoo_lc6_d6_m0` (`498`) sits between the
hidden-6 and hidden-8 ones (`396`, `656`). Reads come from
`tga-algzoo decompile`, with summaries in `data/summary/decompile_*.json`.

### `median`: a soft pointer, when the readout has its own token

For `median` the answer is a value, so each step is scored by its RMSE against
the network's output over `200,000` random inputs. The state readout runs layer
1 and the readout on the reduced token states. An EOT token's state is computed
exactly from position-free layer 0: a constant query that attends over the
values. The soft pointer outputs the mean value under the pointer head's
softmax, with the query taken from the readout token's state.

| Run | Params | Network RMSE | Layer 0 averaged over positions | State readout | Soft pointer |
|---|---:|---:|---:|---:|---:|
| `zoo_med5_d4_m4` | 312 | `0.0189` | `0.4182` | `0.4183` | `0.4271` |
| `zoo_med5_d4_m4_eot` | 320 | `0.0075` | `0.0003` | `0.0005` | `0.0043` |
| `med5_tga_d8_m8` | 1,136 | `0.0041` | `0.0189` | `0.0189` | `0.0134` |
| `med5_tga_d8_m8_eot` | 1,152 | `0.0033` | `0.0007` | `0.0015` | `0.0159` |
| `zoo_med10_d4_m4` | 332 | `0.0232` | `0.0603` | `0.0603` | `0.2022` |
| `zoo_med10_d4_m4_eot` | 340 | `0.0166` | `0.0268` | `0.0268` | `0.1778` |
| `zoo_med10_d8_m8` | 1,176 | `0.0091` | `0.1967` | `0.1976` | `0.1116` |
| `zoo_med10_d8_m8_eot` | 1,192 | `0.0082` | `0.0141` | `0.0141` | `0.1898` |

The last three columns are RMSE against the network, to set beside the
network's own error.

![Median twins: (a) readout attention by rank, peaked on the median at n = 5 and
nearly flat at n = 10; (b) the soft pointer's output against the network's, on
the diagonal at n = 5 and scattered at n = 10; (c) each stand-in's RMSE against
the network beside the network's own error](figures/median_soft_pointer.png)

- **Odd $n$ with an EOT token:** a soft pointer. In `zoo_med5_d4_m4_eot`,
  averaging layer 0 over positions and rebuilding the readout from the states
  cost nothing measurable (`0.0003`, `0.0005`). The soft pointer stays within
  `0.0043` of the network, whose own error is `0.0075`. Readout attention is
  soft but centred: the non-EOT twin puts `0.82` on the median and about `0.08`
  on each neighbour, and its output is the attention-weighted mean value to
  within `0.018`.
- **Without an EOT token**, the readout is itself a value token, and layer 0
  uses position: averaging it out costs `0.42` at $n = 5$, `d = 4` and `0.20` at
  $n = 10$, `d = 8`. *(Synthesis)* A dedicated readout token leaves the value
  tokens free to be position-free.
- **Even $n$:** not a soft pointer (`0.18`–`0.20` against the network). At
  $n = 10$ readout attention is nearly uniform over ranks (`0.09`–`0.12` in
  `zoo_med10_d4_m4`), so the mean of the two middle values is assembled in the
  value path. These models decompile to the state level only, and with EOT
  position-free layer 0 costs `1.6`–`1.7×` the network's own error.
- EOT twins also train better: `0.0075` vs. `0.0189` ($n = 5$, `d = 4`),
  `0.0166` vs. `0.0232` ($n = 10$, `d = 4`), `0.0082` vs. `0.0091`
  ($n = 10$, `d = 8`). The AlgZoo median twins will use an EOT token.

### `longest_cycle`: layer 0 computes $f(f(i))$ and the predecessor set

With $n \le 6$ every input is enumerated, so each agreement is exact. A node's
token type is $(i, f(i))$. Context numbers are the leading directions of each
layer-0 head's write within a token type. A symbolic state replaces each node's
layer-0 residual with its mean over all inputs that share the listed one-hop
features. Global features such as cycle length are kept out of those states:
layer 0 cannot compute them, and a class mean keyed by one would carry the
answer into the patch.

![longest_cycle layer 0: (a) a functional graph with node i, its successor and
second successor, and its predecessors; (b) agreement with the network on every
input when each node's layer-0 state keeps only the listed one-hop features, for
the AlgZoo-sized twins and for models exact on every input](figures/cycles_layer0_state.png)

| Run | $n$ | Params | Accuracy | Lengths 4 / 5 / 6 | Context numbers 0 / 1 / 2 / 3 | $(i, f, f^2, \text{in-degree})$ | $(i, f, f^2, \text{predecessors})$ |
|---|---:|---:|---:|---|---|---:|---:|
| `zoo_lc4_d4_m0` | 4 | 228 | `1.0000` | `1.00` | `0.586` / `0.770` / `0.969` / `1.000` | `0.9062` | `0.9570` |
| `zoo_lc5_d4_m0` | 5 | 240 | `0.9142` | `0.01` / `0.00` | `0.599` / `0.900` / `0.972` / `0.998` | `0.9238` | `0.9206` |
| `zoo_lc6_d6_m0` | 6 | 498 | `0.8786` | `0.16` / `0.02` / `0.00` | `0.325` / `0.845` / `0.941` / `1.000` | `0.8979` | `0.9340` |
| `zoo_lc6_d6_m0_eot` | 6 | 510 | `0.8672` | `0.26` / `0.08` / `0.00` | `0.562` / `0.901` / `0.990` / `1.000` | `0.9468` | `0.9614` |
| `lc5_d16_l2_h2_m32` | 5 | 6,016 | `1.0000` | `1.00` / `1.00` | `0.452` / `0.751` / `0.938` / `1.000` | `0.9734` | `0.9987` |
| `lc6_d8_l2_h2_m16` | 6 | 1,624 | `0.9994` | `1.00` / `1.00` / `0.98` | `0.416` / `0.620` / `0.846` / `0.987` | `0.8853` | `0.9935` |
| `lc6_d16_l2_h2_m32` | 6 | 6,064 | `1.0000` | `1.00` / `1.00` / `1.00` | `0.360` / `0.622` / `0.840` / `0.910` | `0.8375` | `1.0000` |
| `lc6_d32_l2_h4_m64` | 6 | 23,392 | `1.0000` | `1.00` / `1.00` / `1.00` | `0.360` / `0.572` / `0.822` / `0.982` | `0.8343` | `1.0000` |

The last four columns are agreement with the network.

- **In the models that are exact on every input, layer 0's per-node state is
  $(i, f(i), f(f(i)), \text{predecessor set})$.** Replacing each node's
  layer-0 residual with its class mean over those features leaves every answer
  unchanged on all `46,656` inputs at $n = 6$ (`lc6_d16_l2`, `lc6_d32_l2`), and
  nearly so in `lc5_d16_l2` (`0.9987`) and `lc6_d8_l2` (`0.9935`).
- **The heads split the work.** In `lc6_d16_l2`, head 1's two context numbers
  are functions of $f(f(i))$ within the token type ($R^2$ `1.00`, `1.00`), and
  head 0's are functions of the predecessor set (`1.00`, `1.00`).
  `lc6_d32_l2` splits the same way: heads 0 and 1 carry $f(f(i))$
  (`0.97`–`1.00`), head 3 the predecessors (`1.00`). These are
  [section 3](#layer-0-builds-a-pointer-lookup-with-one-channel-per-position)'s
  forward and inverse lookups, now shown to be the whole layer-0 state.
- **The count is not enough:** keeping the in-degree instead of the predecessor
  set gives `0.83`–`0.97`. Layer 1 uses which nodes point at $i$, not only how
  many.
- **The tiny twins carry the same features, softly.** $(i, f, f^2,
  \text{predecessors})$ gives `0.92`–`0.96`. Their layer-0 attention is spread
  out: a fit of the logits to named relations explains `8`–`58%` of their
  variance. Two context numbers per head give `0.94`–`0.99` and three are exact,
  though at `d = 4`–`6` three is most of the write. They solve short cycles and
  miss long ones: `zoo_lc6_d6_m0` gets lengths 4 / 5 / 6 right `16%` / `2%` /
  `0%` of the time.

*(Synthesis)* After layer 0 a node knows the graph two steps forward and one
step back.

### `longest_cycle`: layer 1 reads a bag of node states

One node's state already settles whether it sits on a short cycle. If $f(i) = i$,
it is a fixed point. If $f(f(i)) = i$, it is on a 2-cycle. If $f(f(i))$ is one of
$i$'s predecessors, then $f^3(i) = i$ and it is on a 3-cycle. Call this the
node's local cycle class (none, 1, 2 or 3). Cycles of length 4 or more cannot
be seen from one node. Every input has a cycle, so a function with no short
cycle has a long one, and the **local rule** is: answer the largest local
class, or 4 if there is none. It is exact for $n \le 4$, `98.3%` accurate at
$n = 5$ and `95.6%` at $n = 6$, where `9.1%` of inputs have a longest cycle of 4
or more.

Layer 1 runs at the readout token only. The tests rebuild it by hand (agreement
`1.0000` in every model below) and then swap parts for stand-ins. They give
every head uniform attention, replace the readout token's own layer-0 state by
its mean over inputs, and replace each node's layer-1 key and value by their
means within its local cycle class: a readout that sees only how many nodes of
each class there are.

![longest_cycle layer 1: (a) the exact models' program, with short cycles
counted by local class and long cycles built by the readout MLP; (b) for each
model, network accuracy, local-rule accuracy, and agreement of the class-bag
readout on inputs whose longest cycle is at most 3 or at least 4](figures/cycles_layer1_readout.png)

| Run | $n$ | Accuracy | Local rule accuracy | Network agrees with local rule | Attention entropy / $\log T$ by head | Uniform attention | Readout token's state → mean | Class bag, longest ≤ 3 | Class bag, longest ≥ 4 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `zoo_lc4_d4_m0` | 4 | `1.0000` | `1.0000` | `1.0000` | `0.20` | `0.5820` | – | `0.5960` | `0.000` |
| `zoo_lc5_d4_m0` | 5 | `0.9142` | `0.9827` | `0.9146` | `0.52` | `0.5712` | – | `0.6964` | `0.557` |
| `zoo_lc6_d6_m0` | 6 | `0.8786` | `0.9558` | `0.8872` | `0.41` / `0.15` | `0.4401` | – | `0.5191` | `0.023` |
| `zoo_lc6_d6_m0_eot` | 6 | `0.8672` | `0.9558` | `0.8763` | `0.39` / `0.65` | `0.3758` | `0.6517` | `0.4286` | `0.059` |
| `lc5_d16_l2_h2_m32` | 5 | `1.0000` | `0.9827` | `0.9827` | `0.18` / `0.80` | `0.6010` | `0.9555` | `0.4992` | `0.121` |
| `lc6_d8_l2_h2_m16` | 6 | `0.9994` | `0.9558` | `0.9556` | `0.76` / `0.72` | `0.4394` | `0.9316` | `0.4541` | `0.158` |
| `lc6_d16_l2_h2_m32` | 6 | `1.0000` | `0.9558` | `0.9558` | `0.82` / `0.94` | `0.8616` | `0.9997` | `1.0000` | `0.000` |
| `lc6_d32_l2_h4_m64` | 6 | `1.0000` | `0.9558` | `0.9558` | `0.98` / `0.96` / `0.96` / `0.82` | `0.7075` | `1.0000` | `1.0000` | `0.000` |

The last five columns are agreement with the network.

- **In the widest exact models, layer 1 is a constant query over a bag of
  node states.** The readout token's own state does not matter (`0.9997`,
  `1.0000` when replaced by its mean), so its query is effectively fixed.
  Attention is broad (entropy `0.82`–`0.98` of the maximum), and in
  `lc6_d32_l2` three of four heads can be made uniform one at a time with
  agreement `0.995`–`1.000`.
- **Short cycles are counted by class.** In `lc6_d16_l2` and `lc6_d32_l2`,
  keys and values that depend only on each node's local cycle class
  reproduce the network on every input whose longest cycle is 3 or less
  (`1.0000`, 90.9% of inputs) and on none of the rest. The short half of the
  readout is the local rule, read as a histogram.
- **Long cycles use node identity, and the readout MLP builds them.** No
  class key short of the full state $(i, f, f^2, \text{predecessors})$
  recovers the long-cycle inputs. The best three-feature key without $i$
  (class, $f$, $f^2$, predecessors) gets `86.5%` of them in `lc6_d16_l2`, and
  values that add per-feature embeddings get `0`–`46%`. A linear probe
  decodes the long cycle's length on those inputs `11`–`31%` of the time from
  the mean node state, `58`–`60%` after layer-1 attention, and `98.7`–`98.8%`
  after the readout MLP (least-squares probes, scored on a held-out half of
  the inputs). The number of nodes on cycles, which with the class counts
  would give the answer, is never linearly readable (at most `67%` of those
  inputs), so the network does not take that route. Section 7 names what it does
  instead: three tests on pairs of node states.
- **Smaller models read identity even for short cycles.** In `lc5_d16_l2` and
  `lc6_d8_l2` the class bag reproduces under half of the short-cycle inputs:
  their layer-1 keys and values vary within a class in ways the answer
  depends on.
- **The AlgZoo-sized twins sit below the local rule.** At $n = 5$ and $n = 6$
  they agree with the local rule `0.88`–`0.91` and are less accurate than it
  (`0.867`–`0.914` against `0.956`–`0.983`). ARC's own `h = 8` models also
  sit below it at $n = 6$ (`85.4%`, from AlgZoo's chart) and above it at $n = 5$
  (`99.7%`). For small `longest_cycle` models, the local rule is a reachable
  mark with a known program, and it separates learning short cycles from
  learning long ones.

*(Synthesis)* The exact models' algorithm splits in two. Short cycles are
local: each node classifies itself, and a near-uniform readout counts the
classes. Long cycles are global: the readout MLP gets them from which nodes
point where, which is the one part of the `longest_cycle` program still read
only by probes.

## 6. Circuit diagrams: QK, OV and MLP units and the edges between them

Sections 2–5 read units one at a time. `tga-algzoo circuit <checkpoint>` traces
how they connect, using two standard causal tools, mean ablation and path
patching, applied to TGA's units:

- **Units.** Each QK channel's term $q_c k_c / \sqrt{d_h}$ in the attention
  score, each OV channel (value times output gate, written through its column
  of $W_o$), and each SwiGLU hidden unit.
- **Circuit.** A unit outside the circuit is replaced by its mean over inputs,
  per position. Units are dropped greedily, smallest solo effect first, while
  agreement with the full network stays at or above `0.97` (for `median`,
  $1 - \text{RMSE}/\text{sd} \ge 0.97$). Passes repeat until no unit can go.
  The number on a node is the share of answers that change when that unit
  alone is ablated inside the circuit.
- **Edges.** An edge from writer $W$ into unit $U$ on one side (query or key
  of a QK channel, value or gate of an OV channel, gate or up of an MLP unit)
  replaces $W$'s write by its mean in $U$'s input on that side only, with
  everything else left as it is. The edge's width is the share of answers
  that change. The position embedding is patched to its mean over the value
  positions, so a position edge measures position-dependence.
- **Node plots.** Blue: the unit's mean at the value tokens, by rank (largest
  first) or, for `longest_cycle`, by local cycle class. Layer-0 QK channels
  show their key side, and the last layer's QK channels show the readout's
  score term towards keys of each rank or class. Green: units at the readout,
  by the network's answer (by output decile for `median`).
- The diagrams draw the 50 strongest edges of at least `0.05`. The full graph
  is in `data/summary/circuit_<run>.json`.

| Run | Task | Units in circuit | Circuit agreement | Edges ≥ `0.05` |
|---|---|---:|---:|---:|
| `2nd10_tga_d4_m8` | `2nd_argmax` | 22 / 32 | `0.975` | 93 |
| `2nd10_tga_d8_m8_eot` | `2nd_argmax` | 23 / 48 | `0.978` | 49 |
| `argmed7_tga_d8_m8_eot` | `argmedian` | 27 / 48 | `0.971` | 62 |
| `zoo_med5_d4_m4_eot` | `median` | 18 / 24 | `0.972` ($1 - \text{RMSE}/\text{sd}$) | 40 |
| `zoo_lc6_d6_m0_eot` | `longest_cycle` | 24 / 24 | `1.000` | 93 |
| `lc6_d16_l2_h2_m32` | `longest_cycle` | 52 / 128 | `0.970` | 36 |

![Unit circuit of 2nd10_tga_d4_m8: QK channels, OV units and MLP units in
columns by layer, with causal edges; the spine runs x → L0 OV 0.2 → L0 MLP 1
→ L1 QK 0.3](figures/circuit_2nd10_tga_d4_m8.png)

- **`2nd10_tga_d4_m8`: the hand trace comes out unaided.** The strongest
  chain is `x → L0 OV 0.2` (value, `0.89`) `→ L0 MLP 1` (gate, `0.76`) `→ L1
  QK 0.3` (key, `0.76`). These are the three units §2 traced by hand (`OV
  h0:c2`, `u1`, `QK h0:c3`). `OV 0.2` falls with rank from `+0.64` to `−1.95`
  (with a dip to `+0.36` at the largest). `MLP 1` is `−5.27` on the largest
  value and within `0.09` of zero on the rest. `L1 QK 0.3` scores the second
  largest at `+14.47`, the largest at `−2.52`, and the rest at `+0.94` or less.
  `L0 OV 0.0` also feeds `MLP 1`'s gate (`0.51`). Around this spine the
  circuit is dense: 22 of 32 units and 93 edges of at least `0.05`.
- **`2nd10_tga_d8_m8_eot`: one max detector feeds two pointers.** `L0 MLP 0`
  is `+0.97` on the largest value and at most `+0.30` elsewhere, and ablating
  it changes `83%` of answers. It writes into the keys of one readout channel
  in each head (`L1 QK 0.1`, `0.53`; `L1 QK 1.3`, `0.50`). Both score the
  second largest highest (`+46.96`, `+7.68`) and push the largest down
  (`−17.08`, `−11.04`). Six layer-1 OV units write the answer, with edges of
  `0.18`–`0.28` each.

![Unit circuit of 2nd10_tga_d8_m8_eot](figures/circuit_2nd10_tga_d8_m8_eot.png)

- **`argmed7_tga_d8_m8_eot`: the median is where neither flag fires.** `L0
  MLP 7` marks the top (`−15.70`, `−5.81`, `−1.57` on the three largest, then
  `−0.14` at the median), and `L0 MLP 5` marks the bottom (`+11.16`, `+4.31` on
  the two smallest, `+0.03` at the median). These are the suppressor pairs of
  §2, and the circuit keeps one unit of each. Both write into the keys of
  readout channel `L1 QK 1.1`, which scores the median at `+4.07` and every
  other rank at `−1.80` or less. Their gates read `L0 OV 1.3` (`0.52`) and
  `L0 OV 0.1` (`0.44`). The edges into layer 1 are weaker (`0.05`–`0.13`): the
  readout has more than one path to each flag.

![Unit circuit of argmed7_tga_d8_m8_eot](figures/circuit_argmed7_tga_d8_m8_eot.png)

- **`zoo_med5_d4_m4_eot`: three channels aimed at neighbouring ranks make
  the soft pointer.** `L1 QK 0.0` favours ranks 2–3 (`+3.74`, `+3.47`), `QK
  0.1` ranks 1–2 (`+4.39`, `+2.74`), and `QK 0.2` rank 2 (`+1.96`). Their sum
  is `+8.44` at the median and at most `+1.09` elsewhere. Their keys come from
  two layer-0 OV units (`OV 0.2` → `QK 0.0` `0.57` and `QK 0.1` `0.52`; `OV
  0.3` → `QK 0.1` `0.43`). `L1 OV 0.2` carries the value out (`0.59`); its
  mean falls steadily from `+1.51` to `−1.30` across output deciles. The MLP
  units barely matter (`5%` or less each), as in §5's soft pointer.

![Unit circuit of zoo_med5_d4_m4_eot](figures/circuit_zoo_med5_d4_m4_eot.png)

- **The attention-only `longest_cycle` twin has no circuit smaller than
  itself.** In `zoo_lc6_d6_m0_eot` every one of the 24 units changes `4`–`41%`
  of answers when ablated alone, so none can go, and 93 edges reach `0.05`.
  This twin sits below the local rule (§5), and the diagram shows no sparse
  structure to read.

![Unit circuit of zoo_lc6_d6_m0_eot](figures/circuit_zoo_lc6_d6_m0_eot.png)

- **In the exact `longest_cycle` model, layer-0 MLP units are cycle-class
  detectors.** In `lc6_d16_l2_h2_m32`, `MLP 28` is `−57.4` on nodes with no
  short cycle and within `3.3` of zero otherwise (`48%` of answers). `MLP 16`
  is `+43.0` on fixed points (`36%`). `MLP 3` (`−9.8`) also fires on fixed
  points, `MLP 8` (`+4.7`) and `MLP 31` (`−5.5`) on 2-cycles, and `MLP 7`
  (`−2.5`) on 3-cycles. These are §5's class histogram, written one unit per
  class. Edges into layer 1 are thin (at most `0.12`), as a near-uniform read
  over a bag of nodes would make them.

![Unit circuit of lc6_d16_l2_h2_m32](figures/circuit_lc6_d16_l2_h2_m32.png)

- **A circuit cut at `0.97` overall agreement can drop a rare subtask.** The
  `lc6_d16_l2` circuit agrees `0.990` on inputs whose longest cycle is 3 or
  less, but only `0.773` on the `9.1%` whose longest cycle is 4 or more. It
  keeps 5 of 32 layer-1 MLP units, and §5 places the long-cycle computation
  in that MLP. Restoring all of them brings long cycles back to `0.989`
  (overall `0.998`). So read this diagram as the short-cycle circuit.

Caveats:

- The greedy circuit is one small sufficient set, not a unique one. Units
  near the threshold can swap between runs.
- Edge weights come from patching one edge at a time, so redundant paths
  each look weak.
- The pruned graph, with only the drawn edges, is not itself tested.

*(Synthesis)* The diagrams find the same units the hand reads found, without
being told where to look, and show what connects them. In the selection
tasks, an MLP unit is a flag on one value (the largest, the top or the
bottom), and the readout's QK channels read that flag at the key. In
`median`, the pointer is a sum of QK channels that each favour a slightly
different rank. Where a model has a sparse program, its circuit has a short
spine: OV unit → MLP flag → readout QK channel. Where it does not (the
attention-only `longest_cycle` twin), the diagram shows that too.

## 7. Closing the decompiler's gaps

Sections 4 and 5 left four places where the ladder stopped short of a
program:

- readouts over more than one context number;
- the `argmedian` readout query, which moves with the input;
- even-$n$ `median`;
- the `longest_cycle` readout MLP.

This section tries each. The first closes to depth 4 for `2nd_argmax`, but
not to a closed form. The moving query does not close. The last two reduce
to the same shape, a quadratic read of a bag. For `longest_cycle` that read
is named, as three tests on pairs of node states. For even-$n$ median it
comes close but is not named.

### More than one context number: a ridge of a few units

First, a test of shape with no formula. Fit a small network $t(x, c)$ (two
hidden layers of 32) to the network's answers, with answer
$\arg\min_i \lvert t_i \rvert$. If it reproduces the network, the readout
reduces each token to one number, as in `2nd10_tga_d4_m8`. It does: `0.997`
agreement in `2nd10_tga_d8_m8_eot` and `0.983` in `argmed7_tga_d8_m8_eot`, on
a held-out fifth of `80,000` inputs. An additive
$t = \sum_s p_s(c_s) + p_x(x)$ with cubic $p$ reaches `0.956` and `0.873`, so
the context numbers interact.

The decompiler now fits that number as a **unit ridge**,

$$z = l \cdot u + \beta + \sum_{k=1}^{K} a_k\, \mathrm{silu}(W_k \cdot u + b_k), \qquad u = (c, x),$$

with the fewest units $K \le 3$ that come within `0.003` of the best $K$'s
held-out agreement ($K = 0$ is a flat hyperplane). It is fit to the network's
answers on separate inputs and checked against them on `200,000` more.

| Run | Context numbers | Units | Unit ridge | Hyperplane ($K = 0$) | Pointer program | Depth before → now |
|---|---:|---:|---:|---:|---:|---|
| `2nd10_tga_d8_m8` | 2 | 2 | `0.989` | `0.984` | `0.998` | 3 → 4 |
| `2nd10_tga_d8_m8_eot` | 2 | 2 | `0.980` | `0.904` | `0.995` | 3 → 4 |
| `2nd10_tga_d8_m8_eot_s1` | 4 | 1 | `0.987` | `0.978` | `0.999` | 3 → 4 |
| `2nd10_tga_d8_m8_eot_s2` | 4 | 0 | `0.978` | `0.978` | `0.998` | 3 → 4 |
| `argmed7_tga_d8_m8` | 4 | 0 | `0.991` | `0.991` | `0.994` | 3 → 4 |
| `argmed7_tga_d8_m8_eot` | 4 | 3 | `0.963` | `0.790` | `0.988` | 3 |
| `argmed7_tga_d8_m8_eot_s1` | 4 | 2 | `0.970` | `0.934` | `0.995` | 3 |
| `argmed7_tga_d8_m8_eot_s2` | 4 | 3 | `0.991` | `0.947` | `0.985` | 3 → 4 |

The unit ridge and pointer columns are agreement with the network on
`200,000` inputs; the hyperplane column is held-out agreement during the fit.

- **Every `2nd_argmax` model now reaches depth 4.** Each token reduces to one
  number $z$, at `0.978`–`0.989` agreement against `0.995`–`0.999` for the
  pointer program it stands in for.
- **The curve matters where there is a readout token.** Without one a flat
  hyperplane in $(c, x)$ already reaches `0.984` and `0.991`. With one, units
  add up to `0.17` (`argmed7_tga_d8_m8_eot`: `0.790` flat, `0.963` with three).
  In `2nd10_tga_d8_m8_eot_s2` the fits with units land below the flat one
  (`0.969`), an optimization miss rather than a better flat answer.
- **`argmedian` with a readout token stays at depth 3 in two of three seeds.**
  These are the models whose readout query moves most (section 4). A ridge is
  one fixed function of each token, and a moving query makes it depend on the
  rest of the input, which shows up as the `0.963` and `0.970`.
- **Median models with several context numbers do not move.** The unit ridge
  picks the median token at `0.986`–`0.988` held-out, but its soft version
  misses the network's value by RMSE `0.037` and `0.045`, against `0.013`
  and `0.016` for the soft pointer. In `zoo_med5_d4_m4_eot` it is `0.054`
  against `0.004`.
- **The readout token's state does not rescue `argmedian`.** Adding the top
  two directions of its layer-0 state to $u$ gives `0.955` against `0.959`
  without (three units, `argmed7_tga_d8_m8_eot`).
- **No closed form yet.** Fitting each context number with section 4's gap
  form plus a term linear in $x$ gives $R^2$ `0.86` and `0.38` for the two
  heads of `2nd10_tga_d8_m8_eot`, and `0.44` and `0.85` in `2nd10_tga_d8_m8`.
  The unit ridge run on those fitted numbers agrees only `0.48` and `0.41`. In
  each model one head's kernel is not a single bump in the gap, so these
  models stop at depth 4.

### Bag readouts: a quadratic read of the readout MLP's input

Even-$n$ `median` and long cycles share a shape. Layer 1 attends broadly, so
the readout MLP reads an average over token states, a bag. A first stand-in
for even $n$, $y = \frac1n \sum_i \varphi(x_i, c_i) + \beta$ with $\varphi$ a
few SiLU units, misses by far. Its RMSE against the network is `0.094` in
`zoo_med10_d4_m4_eot` and `0.075` in `zoo_med10_d8_m8_eot`, against the
networks' own errors of `0.017` and `0.008`. The MLP after the average does
work that per-token votes cannot.

A SwiGLU unit multiplies two linear reads of its input, so the next test is a
least-squares quadratic function of the MLP's normed input. It is fit on one
half of the inputs and scored against the network on the other half.

| Run | Linear read | Quadratic read | Linear + pair tests |
|---|---:|---:|---:|
| `zoo_med10_d4_m4_eot` (RMSE vs network; own error `0.0167`) | `0.0485` | `0.0200` | — |
| `zoo_med10_d8_m8_eot` (own error `0.0082`) | `0.0429` | `0.0149` | — |
| `zoo_med5_d4_m4_eot` (own error `0.0070`) | `0.0120` | `0.0058` | — |
| `lc5_d16_l2_h2_m32` (agreement, longest cycle ≤ 3 / ≥ 4) | `0.988` / `0.130` | `0.999` / `0.978` | `1.000` / `1.000` |
| `lc6_d8_l2_h2_m16` | `0.853` / `0.204` | `0.971` / `0.584` | `0.998` / `0.960` |
| `lc6_d16_l2_h2_m32` | `1.000` / `0.672` | `1.000` / `0.989` | `1.000` / `0.985` |
| `lc6_d32_l2_h4_m64` | `1.000` / `0.732` | `1.000` / `0.998` | `1.000` / `0.980` |

The last column is explained below. The `longest_cycle` rows are stored in
each model's decompile summary (`readout_mlp_stand_in`). In `lc6_d16_l2`:

- **The readout MLP is distributed.** Mean-ablating any one of its 32 units
  changes at most `3%` of long-cycle answers.
- **It builds the long cycle's length.** The number of nodes on 4-, 5- and
  6-cycles is linearly readable from its input at $R^2$ `0.40`, `0.16` and
  `0.05`, and from its units at `0.83`, `0.89` and `0.94`.
- **Counts alone are not enough.** The local class counts and the in-degree
  histogram together fix the long cycle's length on only `83%` of long-cycle
  inputs, so the readout uses which nodes are related, not only how many of
  each kind there are.

A quadratic form of an average is a sum over pairs: with the bag
$b = \frac1n \sum_i \phi(s_i)$, $b^\top Q b = \frac1{n^2} \sum_{i,j}
\phi(s_i)^\top Q\, \phi(s_j)$. So the readout can test pairs of nodes, and
pairs are enough. Each node's state holds $f^2(i)$ and its predecessors, so
node $i$ can read $f^2(j)$ from node $j = f^2(i)$:

- $f^4(i) = i$ with $f^2(i) \ne i$ puts $i$ on a 4-cycle;
- $f^4(i)$ a predecessor of $i$, with $f^2(i) \ne i$, puts $i$ on a 5-cycle;
- every in-degree 1 with no short cycle makes $f$ one $n$-cycle.

With the largest local cycle class, these three tests give the longest cycle
exactly on every input for $n \le 6$ (`pair_program` in the code). The
counts behind the first two are the numbers of nodes on 4- and 5-cycles, and
at $n = 6$ the third is the number on 6-cycles divided by 6. Those are the
three quantities the readout MLP's units carry in `lc6_d16_l2`, at $R^2$
`0.83`–`0.94`.

The last column of the table tests this directly. It replaces the readout
MLP's output with a least-squares function of its input (linear), the local
class counts and the three tests, and runs the network's readout on that.
That stand-in keeps every short answer (`0.998`–`1.000`) and `0.960`–`1.000`
of long ones. Without the pair tests, the same fit keeps only `0.44`–`0.86`
of long answers. So the readout MLP is close to a linear map plus three
named pair tests. One caveat: the tests are computed from the graph, not read
from the units. The stand-in says the MLP's output varies along them; how
its 32 units build them stays distributed. In `lc6_d16_l2` and `lc6_d32_l2`,
`1.5`–`2%` of long answers fall outside the stand-in.

For `median` the quadratic read narrows the gap but does not close it. It
stands in for the readout MLP alone, at RMSE `0.020` and `0.015` against the
network at $n = 10$. That is above the depth rule's tolerance (`0.017` and
`0.010`) before adding the state level's own cost (`0.027` and `0.014`,
section 5), so even-$n$ median stays where section 5 left it, with no step
inside the depth rule's tolerance.

*(Synthesis)* What remains has two shapes. Pointer readouts reduce to one
number per token: a ridge, straight for one context number and curved for
more. Bag readouts reduce to tests on pairs of tokens, named for `longest_cycle`
and not yet for even-$n$ median. A readout query that moves with the input,
as in `argmedian`, fits neither: there each token's number depends on the
rest of the input.

## 8. The AlgZoo twin grid

Every cell of ARC's AlgZoo grid has a TGA twin: a two-layer, one-head model
with a readout token, on the same task and sequence length, with the
parameter count closest to ARC's model. That gives 116 cells over 78
distinct configs, trained from 5 seeds each (`10,000` steps × `2,048`
sequences) and decompiled seed by seed. All 390 seeds are published with
their decompiles and programs at
[stdlogits/tga-algzoo](https://huggingface.co/stdlogits/tga-algzoo).

![Twins beside ARC's models: twin minus ARC, in accuracy points or log RMSE
ratio, per cell of each task's hidden size × n grid](figures/zoo_vs_arc.png)

![How far each twin decompiles: the best seed's depth per cell, with every
seed's depth as small squares](figures/zoo_depth.png)

| Task | Cells | Twin ≥ ARC | of them param-matched (≤ 1.25×) | Best seed at depth ≥ 4 | Some seed at depth ≥ 4 |
|---|---:|---:|---:|---:|---:|
| `2nd_argmax` | 56 | 32 | 15 of 29 | 18 | 20 |
| `argmedian` | 20 | 13 | 8 of 12 | 1 | 4 |
| `median` | 20 | 10 | 4 of 12 | 5 | 8 |
| `longest_cycle` | 20 | 16 | 12 of 16 | 0 (max 3) | 0 (max 3) |

"Twin ≥ ARC" compares the best seed with ARC's number at the precision ARC's
charts show.

- **Against ARC, size decides who wins.** At matched size the twins trail
  most around 70–130 parameters, where a twin has $d = 2$. At `2nd_argmax`
  h8 n4 the twin is at `50.0%`
  where ARC's RNN is at `98.7%`, with 100 parameters to 104. `argmedian` at
  hidden size 8 trails by up to `20` points. Above that the twins catch up
  and pass. At `argmedian` h16 n11 the twin reaches `91.3%` against `46.0%`.
  On `median`, ARC's RNNs are exact to the precision shown from hidden size 8
  up at $n \le 5$, and the twins are not (RMSE `0.002`–`0.008`).
  *(Speculation)* Two dimensions may leave too little room to compare all $n$ values, while an RNN can carry a
  running comparison across the sequence. Training length is not the cause:
  52× longer runs, to ARC's $2^{30}$ sequences, leave the gap in place (next
  subsection).
- **Decompilation follows accuracy.** No `2nd_argmax` seed below `95%`
  accuracy passes any step (0 of 70). Of the 70 seeds above it, 54 reach
  depth 4 or 5. In `argmedian`, 3 of 50 seeds below `95%` pass even
  position-free layer 0. An inaccurate network does not run the pointer
  algorithm the ladder looks for, so the ladder finds nothing.
- **Some exact networks skip the pointer.** At $n = 2$–$3$, eight
  `2nd_argmax` and `argmedian` seeds at `99.9`–`100%` reach no step, with
  pointer agreement `0.13`–`0.50`. They answer without the single pointer
  readout the ladder assumes.
- **Most accurate `argmedian` seeds at $n = 5$–$11$ stop at depth 0–1**
  (15 of 20). In 13 of the 15 the one head keeps two context numbers, and the
  unit ridge reaches only `0.27`–`0.96`. This is section 7's moving query at
  the scale of the grid.
- **At $n = 3$, `2nd_argmax` and `argmedian` are the same task.** The second
  largest of three values is their median. Inputs depend only on the data
  seed and step, so twins with the same config and seed train identically
  in both tasks. Where cells of the two tasks map to the same config, they
  match number for number.
- **`median`:** the smallest twins ($d = 2$) reach a closed form at
  $n = 2$–$3$. Larger twins at $n = 3$–$5$ reach the soft pointer. At
  $n = 10$ no seed gets past token states (5 of 15 reach them), which is
  section 5's even-$n$ gap.
  At $n = 2$, where the median is the mean, the larger twins reach no step.
- **`longest_cycle`:** the twins have one head and $d = 2$–$5$, and most
  have no MLP. Every seed's agreement with the local rule is within `0.02`
  of its own accuracy: the twins run the local rule, some of them
  imperfectly. Six cells' best seeds reach the one-hop state.
  `zoo_longest_cycle_n5_d5_h1_m10` is exact, beyond the local rule's `98.3%`,
  so its 10-unit MLP builds 5-cycles. There the pair-test stand-in from
  section 7 keeps `0.989` of short answers and `0.837` of long ones.

*(Synthesis)* The twins make the earlier sections' pattern concrete. Depth
comes from accuracy and from the readout's shape. A twin that solves its task
with one pointer and one context number decompiles to a formula. One whose
query moves, or that solves a tiny task some other way, stops early.

### Training to ARC's sequence count

The grid trains each twin on `20.5M` sequences, and ARC trained its models on
$2^{30}$ (`1.07B`). To test whether that difference explains where the twins
trail, the seven smallest matched cells where they trail were trained again
for `524,288` steps × `2,048` sequences, which is ARC's count. Each run used
the same recipe scaled to the new length, all five seeds, one learning rate.
One cell (`2nd_argmax` h6 n4) trained on Apple's MPS backend and the rest on
CPU, with each cell's seeds kept on one device.

![The smallest trailing twins at the grid's length (orange) and ARC's
(blue), every seed, beside ARC's model](figures/zoo_long.png)

| Cell | Params, twin / ARC | ARC | Grid seeds (best) | Long seeds (best) |
|---|---:|---:|---:|---:|
| `2nd_argmax` h6 n4 | 72 / 66 | `86.5%` | `43.2`–`55.8%` | `47.0`–`58.1%` |
| `2nd_argmax` h8 n4 | 100 / 104 | `98.7%` | `46.5`–`50.0%` | `45.0`–`49.9%` |
| `2nd_argmax` h8 n5 | 104 / 112 | `88.2%` | `35.6`–`48.6%` | `31.1`–`45.2%` |
| `2nd_argmax` h8 n6 | 132 / 120 | `78.9%` | `33.3`–`43.6%` | `31.9`–`49.0%` |
| `argmedian` h8 n5 | 104 / 112 | `69.9%` | `38.1`–`49.6%` | `32.8`–`37.8%` |
| `median` h8 n5 (RMSE) | 68 / 80 | `0.039` | `0.069`–`0.133` | `0.042`–`0.123` |
| `longest_cycle` h3 n6 | 118 / 126 | `63.1%` | `54.7`–`55.4%` | `54.3`–`57.1%` |

- **The gap stays.** The best seed moves between `−12` and `+5` points, and
  ARC's lead was `8`–`49` points. In `median`, one seed of five ends at
  `0.042` against ARC's `0.039`, and the other four end at `0.085`–`0.123`.
  That reads as one lucky seed, since the spread across seeds is wider than
  the shift between the two lengths. Every `argmedian` seed ends lower than
  its grid run. The long run's warmup alone (`2%` of steps, `21M`
  sequences) is longer than the whole grid run, so a seed follows a
  different path at each length.
- **The plateau arrives early.** At the long runs' first eval (`34M`
  sequences, still at the peak learning rate), each seed already sits in
  the band it keeps. It wanders inside that band for about `800M`
  sequences. The cooldown in the last quarter then adds up to `9` points, as
  it does in the grid runs.
- **Decompile depth does not change.** Every `2nd_argmax` and `argmedian`
  seed stays at depth 0 at both lengths. In `median`, only the lucky seed
  reaches token states (two grid seeds did). `longest_cycle` stays at depth
  2–3.
- **The plateau is often a positional rule.** Seed 1 of `2nd_argmax` h8 n4
  scores `50.0%` after the long run. Over the 12 placements of the largest
  and second-largest value, it is right on six every time and wrong on the
  other six every time. It answers position 0 on `0.3%` of inputs.

  | max at ↓, second at → | 0 | 1 | 2 | 3 |
  |---|---:|---:|---:|---:|
  | 0 | | `100` | `0` | `100` |
  | 1 | `0` | | `0` | `100` |
  | 2 | `0` | `100` | | `100` |
  | 3 | `1` | `1` | `98` | |

  The same split, six always right and six never, appears in three of the
  five long h8 n4 seeds and in one of the five grid seeds. At n5 and n6, 19
  of 20 seeds have placements they never get right (`4`–`20` of `20` or
  `30`). Longer training made the h8 n4 rules sharper, and none of them
  escaped.

*(Synthesis)* At `70`–`130` parameters, the twins' shortfall against ARC
comes from where training lands, not from how long it runs. The $d = 2$
twins settle within about `10M` sequences, often on a rule keyed to
positions. A billion sequences at one learning rate then sharpen that rule
rather than replace it. *(Speculation)* Two dimensions may hold a comparison
of a fixed pair of positions but not a running maximum. That would make the
position-keyed rule the best this shape can find. A matched-size sweep over
shapes ($d = 3$ without an MLP, for instance) or over learning rates would
separate capacity from landscape. Neither has been run.

## 9. Circuits of the twins that decompile furthest

Section 6 traced six hand-picked models. `tga-algzoo zoo circuits` traces every
twin seed, all 390, in about four minutes on CPU; the graphs are in
`data/summary/zoo_circuits/`, and each seed's diagram is published with its
weights. This section reads the 74 seeds that the ladder takes to depth 4 or 5.
Two measurements were added to each graph:

- **Pointer:** the share of inputs whose most-attended value token, at the
  readout, is the answer.
- **EOT block:** the share of answers that change when layer 0's value tokens
  may not attend to the readout (EOT) token. Their softmax then runs over the
  other tokens only.

The counts below cover the 34 `2nd_argmax` and `argmedian` seeds at
$n \ge 4$. At $n = 2$–$3$ the circuits are small, and the two tasks share
their $n = 3$ runs (section 8).

![The readout's QK channels in every twin traced at depth 4–5: the score term
each channel adds, by the key's rank, with the pointer share and the EOT block
in each title](figures/zoo_readouts.png)

- **With an MLP, one channel carries the pointer.** In 9 of the 15 MLP
  seeds, a single readout channel scores the answer's rank at `10`–`51` and
  every other rank well below it. The readout then puts `0.97`–`0.99` of its
  attention on the answer. In 8 of the 9, a layer-0 MLP unit singles out the
  largest value and feeds that channel's key (edges `0.17`–`0.79`). The unit
  index differs by seed: `MLP 0`, `7`, `5` and `1` in seeds 0–3 of
  `2nd_argmax` h8 n4. This is section 6's `2nd10_tga_d8_m8_eot` circuit,
  found again at three more lengths. In
  `argmedian` n5 the channel is fed by two such units, one on the largest
  value and one on the smallest, as in section 6's `argmed7`.

  ![Unit circuit of zoo_2nd_argmax_n4_d8_h1_m8_s1: x → L0 MLP 7, which flags
  the largest value → L1 QK 0.4, which scores the second largest at
  +48](figures/circuit_zoo_2nd_argmax_n4_d8_h1_m8_s1.png)

- **Without an MLP, the key is softer and often split.** 13 of the 16
  attention-only `2nd_argmax` seeds have a readout channel that is low on the
  largest value and high on the values below it. In 10 it is highest on the
  second largest and falls below that; in 3 it stays flat below. Their
  readout terms reach `0.7`–`18` (the corner numbers), against `10`–`51` with
  an MLP. In 11 of the 13, a second channel shares the work. It is high and
  flat over the top two values and falls below them, and the two sum to a
  peak at the second largest. The other three seeds show no clear shape.

  ![Unit circuit of zoo_2nd_argmax_n8_d10_h1_m0_s1: the "not the largest"
  channel L1 QK 0.6 reads layer-0 OV units, and the "large" channel L1 QK 0.1
  reads the value directly](figures/circuit_zoo_2nd_argmax_n8_d10_h1_m0_s1.png)

- **The readout token is layer 0's null key.** Layer 0's attention leans
  to larger values: in every `2nd_argmax` seed, the smallest token gives
  `0.53`–`0.96` of its attention to larger ones. In the seeds that use the
  EOT, the largest token has nothing larger to attend to and sends
  `0.23`–`0.41` of its attention to the EOT token instead. The smallest token
  sends `0.01`–`0.08`. Blocking that attention changes `63`–`99%` of answers
  in 24 of the 34 seeds, with or without an MLP. Blocking each token's
  attention to itself changes a median of `7%`. So attention to the EOT
  token works as a soft "nothing larger than me" flag, and in those seeds
  the readout's max flag depends on it. In eight seeds blocking changes
  under `10%` of answers: they do not use it.
- **Closed forms skip the null key.** Counting distinct `2nd_argmax` and
  `argmedian` seeds at $n \ge 3$, blocking the EOT changes under `10%` of
  answers in 6 of the 8 depth-5 seeds. It does so in only 6 of the 33
  depth-4 seeds. *(Speculation)* With the
  sink, a token's layer-0 state is a ratio taken over the whole softmax, sink
  included. The closed-form step fits a linear rule in a few numbers, and
  that may not reach such a ratio, while the ridge (depth 4) can.
- **`median` n3: neither the largest nor the smallest.** All four traced
  seeds read with two mirrored channels, one low on the largest value and
  one low on the smallest. Their sum peaks at the median. This is the same
  rule as `argmed7`'s two flags, here written straight into the readout's
  keys.

  ![Unit circuit of zoo_median_n3_d2_h1_m2_s0](figures/circuit_zoo_median_n3_d2_h1_m2_s0.png)

- **Depth 4 does not mean a sparse circuit or a sharp pointer.** Circuits
  keep `29`–`95%` of units. In 16 of the 34 seeds the readout's
  most-attended token is the answer on fewer than `90%` of inputs, and on as
  few as `9%`. `2nd_argmax_n4_d5_h1_m0_s3` keeps 19 of 20 units. Its
  readout channels change slowly with rank, none peaks at the answer, and
  the readout points at the answer on `30%` of inputs. Yet it decompiles at
  depth 4 (fidelity `0.976`). The ladder's ridge describes each token's
  state and the argmax over tokens. It does not describe how the readout
  gets there. In `argmedian` n7 seed 1, the two main channels are steps
  that switch at the median, one on the values above it and one on those
  below. Neither peaks there, and the readout puts only `0.16` of its
  attention on the answer.

  ![Unit circuit of zoo_2nd_argmax_n4_d5_h1_m0_s3: 19 of 20 units kept, no
  sparse spine](figures/circuit_zoo_2nd_argmax_n4_d5_h1_m0_s3.png)

- **The values carry part of the answer too.** If the readout attends
  uniformly to every value token, `4`–`69%` of answers survive (median
  `28%`), against `10`–`25%` by chance. That holds in seeds with sharp
  pointers too: 69% survive in `argmedian` n5, where the pointer is `1.00`.
- **Seed 4 is the diffuse one.** At $d = 8$, seed 4 gives the least sparse
  circuit at $n = 4$, 5 and 6 (24, 36 and 37 of 48 units, pointer
  `0.09`–`0.45`). Across lengths a seed shares only its embedding
  initialization, not its projections, so this may be chance.

*(Synthesis)* Across the zoo, the decompilable twins share one idea: rank
is read against a reference. In layer 0 the reference is the EOT token,
which a token attends to when nothing is larger than it. In layer 1 it is a
flag on the largest (and, for medians, the smallest) value. With an MLP the
flag is one sharp unit and the pointer is one channel. Without one, the flag
stays soft and the pointer is a sum of two channels. Where several seeds of
one config reach depth 4, most build the same circuit with different unit
indices. The ladder's depth measures how simply the answer can be written
down, not how simply the network computes it: some depth-4 seeds have the
densest circuits in the zoo.
