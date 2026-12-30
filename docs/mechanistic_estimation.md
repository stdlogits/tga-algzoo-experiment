# Mechanistic Estimation Notes (`tga_algzoo/estimate/`)

*Implementation: `tga_algzoo/estimate/` (`flops.py`, `primitives.py`, `advice.py`, `propagator.py`, `bench.py`, `trajectory.py`; tests in `tests/test_estimate.py`).*

Research notes from exploring **ARC-style mechanistic estimation** — estimating expected model behavior (accuracy, cross-entropy, logits, rare tail error rates) directly from weights without sampling, beating or matching Monte Carlo in MSE at equal FLOPs — on width-matched `hybrid` (`bGDN + bTGA`) and `btga` twins of ARC's AlgZoo tasks.

Two central empirical findings emerge from these experiments:

1. **Architecture co-design and basis privilege strongly change what mechanistic estimation can do.** On basis-free ReLU RNNs (`M_{16,10}` for `2nd_argmax`), every recurrence step rotates the representation and generates an exponential piecewise-linear partition. On width-matched simplified `hybrid` twins — where `SiLU`, per-channel norms, causal convs, and gates place Q/K/OV/MLP units in a privileged basis — a 100% zero-sample, circuit-level deductive propagator beats Monte Carlo on `argmax` (`77×–200×` FLOP advantage) and crosses past Monte Carlo on `2nd_argmax` at `n = 10` (`1.21×` on `h16_n10`, `1.41×` acc / `2.25×` CE on `h32_n10`, improving with width), with zero task-specific formulas.
2. **An "interpretability Page curve" appears along SGD, complicating ARC's "inductive step" framing.** Tracking raw unsimplified checkpoints from random initialization to convergence on both `hybrid` and `btga` (and both `argmax` and `2nd_argmax`) reveals a sharp non-monotonic arc: models are legible at initialization (statistical symmetry / mean-field), become *markedly harder* to interpret and estimate in mid-training (symmetry breaks before sparsity arrives: active unit participation ratios surge 2×–5×, query effective rank doubles, unexplained nonlinear bulk variance spikes, and `2nd_argmax` builds and tears down a transient `argmax` heuristic), and become legible again at convergence (algorithmic symmetry / sparse circuits). Crucially, the dip appears even on pure `btga` (no `bGDN` conv) and on label-free expected logits (a pure mean, with no argmax threshold SNR artifact).

---

## 1. Setup and design discipline

Following ARC's benchmark framing (*Competing with sampling*, *AlgZoo*, *On cumulative squared error*, *Ambitious mechanistic estimation*), an estimator $\mathbb{G}(\theta', \pi)$ takes model weights $\theta'$ (an `etaoin.Listing`) and compact structural advice $\pi$ (`|pi| << |theta|`, containing no behavioral lookup tables or fitted accuracies), runs **zero forward passes on sampled data**, and counts every floating-point operation honestly (`FlopCounter`: `2 * M * K * N` per matmul plus elementwise ops) against an equal-FLOP Monte Carlo baseline.

The implementation enforces three anti-failure constraints matching `AGENTS.md`:

- **No smuggling in sampling or fitted tables (anti-FM1):** `StructuralAdvice` stores only unit-activity masks, sub-head temporal regimes (`pos_only` vs. `recurrent`), `L1` attention sharpness flags, and pivot order $m \in \{0, 1, 2\}$. Tier 2 (`extract_tier2_advice`) derives $\pi$ purely from weights + one 5-point Gauss-Hermite pushforward + two deterministic $\pm 2.5\sigma$ interior impulse probes — zero data samples.
- **No task-specific recipes or brute-force grids (anti-FM2):** The propagator derives behavior directly from architecture physics rather than hardcoded task formulas or $O(q^T)$ grids:
  - 1D truncated-normal bulk quadrature (`trunc_norm_quad`) and exact order-statistic quadratures (`order_stat_top1_quad`, `order_stat_top2_quad`, `bulk_max_quad`).
  - Precomputed `bGDN` linear conv projections and exact $O(T)$ single-pivot prefix sharing (`_SinglePivotPrefix`), starting every ordered $(j_1, j_2)$ pair directly at $\max(j_1, j_2)$.
  - Pre-`SiLU` causal state shifts on bulk `L1` keys (`k1_pre_bulk_grid` shifted before `SiLU` + `RMSNorm`).
  - Exact Stein / Gauss-Hermite moment pushforwards for `SiLU`, `sigmoid`, `SwiGLU`, and `RMSNorm`.
  - Schwinger-Laplace softmax factorization (`schwinger_laplace_softmax`) for smooth attention heads, plus optional $O(1)$ pooled bulk-contender resolution (`contender_mode="pooled"`) for sharp heads.
  - Deterministic 1-factor Gaussian readout (`gaussian_argmax_prob`, `gaussian_ce_loss`) for accuracy, cross-entropy, and rare tail margins.
- **Circuit/unit granularity (anti-FM3):** Dead units (`||W_o|| < eps`) are skipped at the unit level, `bGDN` channels are classified per channel inside each head, and `L1` attention sharpness is evaluated per head.

### Zero-sample automatic regime selection (`extract_tier2_advice`)

Without reading task labels or sampling data, `extract_tier2_advice` runs a 5-point $m=0$ pushforward plus two deterministic interior impulses ($x = \pm 2.5$ at $t_0 = \lfloor T/2 \rfloor - 1$) and reads two physical order parameters:

- `max_score_std`: `L1` attention score standard deviation across bulk keys (evaluated at both bulk mean and impulse-shifted queries).
- `max_sharp_imp_dsc`: RMS shift in `L1` attention scores of sharp heads induced by the earlier impulse.

This separates regimes by three orders of magnitude with zero task knowledge:
- `max_score_std <= 2.5` $\Rightarrow$ `m = 0` (smooth/random models, pure Schwinger-Laplace).
- `max_score_std > 2.5` and `max_sharp_imp_dsc < 0.5` $\Rightarrow$ `m = 1` (sharp `L1` with input-independent query, e.g. simplified `argmax`: `imp_dsc = 0.000–0.001`).
- `max_score_std > 2.5` and `max_sharp_imp_dsc >= 0.5` $\Rightarrow$ `m = 2` (sharp `L1` whose query depends strongly on earlier extremes via `L0`, e.g. `2nd_argmax` and `argoutlier`: `imp_dsc = 2.6–66.5`).

Deterministic forward physics of both the `hybrid` and `btga` (including Block AttnRes, `routing_block_size = 2`) propagators were verified against `etaoin.interp` (`1e-14` logit agreement on exact inputs).

---

## 2. Weight-noise benchmarks (Tier 2, 100% zero-sample)

All runs below use ARC's Gaussian weight-noise ensemble benchmark (`run_weight_noise_benchmark`, 12 independent noise draws per model, 8192 ground-truth samples per draw, `q_bulk = 5`, `q_lap = 5`, `q_piv1 = 3` for `m = 1` and `2x2` for `m = 2`) on simplified `hybrid` listings from `export/tga-algzoo/`:

| Model (`hybrid`, simplified) | Auto $m$ | Noise $\sigma$ | Mode | Equiv fwd | Est RMSE | MC RMSE @ same FLOPs | FLOP adv | $R^2$ | $r$ |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `argmax/h8_n8/seed2` ($d=8$) | 1 | 0.08 | `var=F no_cont` | 23.0 | 0.0081 (acc) | 0.0681 | **70.8×** (CE **140.6×**) | 0.999 | 1.000 |
| `argmax/h8_n8/seed2` ($d=8$) | 1 | 0.08 | `var=T no_cont` | 53.4 | 0.0051 (acc) | 0.0447 | **77.2×** (CE **226.8×**) | 1.000 | 1.000 |
| `argmax/h32_n8/seed0` ($d=28$) | 1 | 0.08 | `var=F no_cont` | 17.1 | 0.0055 (acc) | 0.0773 | **200.0×** (CE **34.9×**) | 0.9995 | 1.000 |
| `2nd_argmax/h8_n10/seed3` ($d=8$) | 2 | 0.08 | `var=F no_cont` | 185.3 | 0.0290 (acc) | 0.0285 | **0.96×** (CE 0.92×) | 0.981 | 0.993 |
| **`2nd_argmax/h16_n10/seed4` ($d=16$)** | 2 | 0.08 | `var=F no_cont` | 157.9 | 0.0313 (acc) | 0.0323 | **1.07×** | 0.977 | 0.995 |
| **`2nd_argmax/h16_n10/seed4` ($d=16$)** | 2 | 0.08 | **`var=F pooled`** | 200.1 | **0.0261** (acc) | 0.0287 | **1.21×** | **0.984** | **0.994** |
| **`2nd_argmax/h32_n10/seed4` ($d=31$)** | 2 | 0.08 | `var=F no_cont` | 136.0 | 0.0307 (acc) | 0.0364 | **1.41×** (CE **2.25×**) | 0.979 | 0.992 |
| `2nd_argmax/h32_n10/seed4` ($d=31$) | 2 | 0.02 | `var=F no_cont` | 136.1 | 0.0198 (acc) | 0.0231 | **1.36×** | 0.618 | — |
| `2nd_argmax/h16_n10/seed4` ($d=16$) | 2 | 0.02 | `var=F pooled` | 200.5 | 0.0377 (acc) | 0.0259 | 0.47× | 0.725 | — |
| `argoutlier/h32_n6/seed2` (no target) | 2 | 0.08 | `var=F no_cont` | 65.8 | 0.2850 (logits) | 0.8500 | **8.90×** | — | — |
| `random_btga_d16_n6` (no target) | 0 | 0.08 | `var=F` | 5.8 | 0.0051 (logits) | 0.0151 | **8.85×** | — | — |

Key takeaways:
- **Width scaling works in our favor:** On `2nd_argmax` at `n = 10`, forward-pass equivalents *decrease* and FLOP advantage *increases* with width (`h8: 185 fwd / 0.96×` $\to$ `h16: 158–200 fwd / 1.07×–1.21×` $\to$ `h32: 136 fwd / 1.41×`), because full forward passes scale faster with width than our circuit-level recurrence/quadrature work.
- **Cross-seed generality:** Zero-sample base accuracy estimates stay within `±0.3%–1.9%` on all 5 seeds of `2nd_argmax/h16_n10` and `±0.4%–1.7%` on 4/5 seeds of `2nd_argmax/h32_n10`.

### Cursory check of `khybrid` (`bKDA + bTGA`)

Inspecting unsimplified `khybrid` exports (`export/tga-algzoo/khybrid/`):
- Vector decay $\alpha$ makes timescale separation directly legible in the weights (e.g., `khybrid/argmax/h8_n8/seed1` `L0 h0` has `alpha_ch = [0.00, 1.00, 0.03, 0.03]`; `2nd_argmax/h8_n8/seed2` splits across `[0.87, 0.81, 0.52, 0.00]` and `[0.95, 0.82, 1.00, 0.00]`).
- However, because `bKDA` can mix fast and slow timescales inside a single head, `khybrid` more frequently offloads heavy nonlinear computation into `L0` while leaving `L1` smoother (`0.47–0.67` non-$(j, x_j)$ write variance in `L0` on `seed2` of `argmax` and `2nd_argmax`). When a `khybrid` seed uses sharp `L1` routing (`seed1`: `mass@1st = 0.996` on `argmax`, `mass@2nd = 0.864` on `2nd_argmax`), its recurrence $S_t = S_{t-1}\operatorname{diag}(\alpha_t)(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ is a trivial extension of the `bGDN` propagator. `hybrid` proved cleaner as the primary testbed because it concentrates algorithmic routing into sharp `L1` `bTGA`.

---

## 3. Training trajectories and the "interpretability Page curve"

To probe ARC's "inductive step" idea (tracking expected behavior continuously across SGD from initialization to convergence), `tga_algzoo/estimate/trajectory.py` trains fresh models with the standard NorMuonH + NAdam WSD recipe and captures **raw unsimplified** `asm.disassemble(model)` checkpoints along the trajectory.

We ran four trajectories:
- `hybrid`: `argmax/h16_n8` (3000 steps, `seed=0`) and `2nd_argmax/h16_n10` (6000 steps, `seed=4`)
- `btga` control (non-causal, learned APE, **no `bGDN` conv**): `argmax/h16_n8` (3000 steps, `seed=0`) and `2nd_argmax/h16_n10` (6000 steps, `seed=4`)

Alongside the zero-sample estimator, we measured **estimator-independent intrinsic observables** directly from `interp.interpret` activations on 8192 held-out samples:
- `lin_R2`: fraction of logit variance explained by a linear function of $x$.
- `piv_R2`: fraction of logit variance explained by just the top-1 (`j1`) or top-2 (`(j1, j2)`) order-statistic indices.
- `1 - max(lin_R2, piv_R2)`: residual nonlinear variance explained by neither a linear model nor a clean pivot algorithm.
- `L0 H`, `L1 H`: mean attention entropy normalized by $\ln T$.
- `q1_er`, `ov0_er` / `rL1_er`: effective rank $\exp H(\sigma^2)$ of centered `L1` queries and `L0` OV outputs.
- `mlp0_PR`, `mlp1_PR`, `ov0_PR`, `ov1_PR`: write-energy participation ratio $(\sum v_i)^2 / \sum v_i^2$ (effective number of active units carrying output variance).

### 3a. Pure `btga` control — cleanest proof of the Page curve (zero `bGDN` conv)

#### `btga_argmax_h16_n8` (`seed=0`)

| Step | `acc_1` | `lin_R2` | `piv_R2` | `1-maxR2` | `L0 H` | `L1 H` | `q1_er` | `ov0_er` | `mlp0_PR` | `mlp1_PR` | `est_acc` | `acc_adv` | **`lg_m0_adv`** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.121 | **0.828** | 0.263 | 0.172 | 0.83 | 0.88 | 2.17 | 4.33 | 9.92 | 8.73 | 0.123 | **590.4×** | **32.6×** |
| 10 | 0.127 | **0.826** | 0.273 | 0.174 | 0.84 | 0.90 | 2.15 | 4.70 | 8.51 | 9.08 | 0.124 | **228.9×** | **37.2×** |
| **25** | 0.262 | 0.649 | 0.354 | **0.351** | 0.76 | 0.83 | 2.50 | 5.33 | 5.31 | 9.26 | 0.294 | 4.25× | 3.83× |
| **50** | 0.838 | 0.486 | 0.743 | 0.257 | 0.63 | 0.69 | **4.38** | 6.78 | 6.09 | **12.08** | 0.999 | **0.12×** | **0.95×** |
| **100** | 0.958 | 0.382 | 0.914 | 0.086 | 0.46 | 0.59 | 4.28 | 6.64 | 2.85 | 8.07 | 1.000 | 0.51× | **0.91×** |
| 300 | 0.983 | 0.402 | 0.928 | 0.072 | 0.29 | 0.59 | 3.02 | 7.38 | 5.00 | 2.77 | 1.000 | 1.31× | 4.18× |
| 500 | 0.989 | 0.399 | 0.936 | 0.064 | 0.27 | 0.59 | 1.71 | **8.23** | 5.96 | 4.15 | 1.000 | 2.02× | 2.92× |
| 750 | 0.995 | 0.366 | 0.958 | 0.042 | 0.67 | 0.47 | 1.22 | 2.16 | 6.74 | 3.13 | 1.000 | 4.07× | 3.38× |
| 1500 | 0.996 | 0.358 | 0.969 | 0.031 | 0.66 | 0.47 | 3.47 | **1.42** | 2.11 | **1.15** | 1.000 | 5.23× | **43.8×** |
| **3000** | **1.000** | 0.333 | **0.991** | **0.009** | 0.74 | 0.49 | **1.68** | **1.58** | **1.32** | **1.14** | 1.000 | **46.0×** | **120.3×** |

Inductive-step delta tracking: `d_acc r = 0.980`, `d_ce r = 0.997`.

#### `btga_2nd_argmax_h16_n10` (`seed=4`)

| Step | `acc_1` | `acc_2` | `lin_R2` | `piv_R2` | **`1-maxR2`** | `L1 H` | **`q1_er`** | `ov0_er` | **`mlp0_PR`** | **`mlp1_PR`** | `est_acc` | **`lg_m0_adv`** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.104 | 0.103 | **0.753** | 0.291 | 0.247 | 0.86 | 2.11 | 4.07 | 5.11 | 12.61 | 0.096 | **9.15×** |
| 50 | **0.272** | 0.259 | 0.650 | 0.470 | 0.350 | 0.77 | 3.58 | 4.40 | 6.42 | 8.05 | 0.310 | 1.19× |
| **100** | 0.157 | 0.594 | 0.321 | 0.556 | **0.444** | 0.67 | **4.04** | 4.05 | **7.73** | 9.53 | 0.801 | **0.68×** |
| **200** | 0.033 | 0.890 | 0.264 | 0.733 | 0.267 | 0.66 | 2.91 | **4.71** | 4.54 | **15.69** | 0.964 | 1.04× |
| 500 | 0.016 | 0.966 | 0.181 | 0.885 | 0.115 | 0.30 | 2.31 | 3.62 | 3.47 | 4.63 | 1.000 | 2.28× |
| 1000 | 0.008 | 0.979 | 0.162 | 0.917 | 0.083 | 0.14 | 2.17 | 3.63 | 5.13 | 7.68 | 1.000 | **4.89×** |
| **6000** | 0.001 | **0.998** | 0.133 | **0.978** | **0.022** | **0.02** | 3.39 | **2.52** | 4.45 | **2.49** | 1.000 | 0.48×\* |

Inductive-step delta tracking: `d_acc r = 0.880`, `d_ce r = 0.970`. (\*`lg_m0_adv` dips at `s6000` only because `btga` Tier 2 advice currently stays at `m = 0/1` without the `hybrid` impulse check; at `m = 2`, `est_acc = 1.0000` vs. `0.9983`.)

### 3b. `hybrid` trajectories (raw unsimplified checkpoints)

#### `hybrid_2nd_argmax_h16_n10` (`seed=4`)

| Step | Auto $m$ | `acc_1` | `acc_2` | `lin_R2` | `piv_R2` | **`1-maxR2`** | `L1 H` | **`q1_er`** | `rL1_er` | **`mlp0_PR`** | **`mlp1_PR`** | `est_acc` (`var=F` / `T`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 0 | 0.097 | 0.093 | 0.480 | 0.110 | 0.520 | 0.901 | 3.72 | 8.02 | 3.51 | 9.27 | 0.107 / **0.103** |
| 50 | 0 | 0.309 | 0.246 | **0.672** | 0.417 | 0.328 | 0.792 | 4.72 | 7.39 | 8.22 | 3.77 | 0.318 / 0.342 |
| 100 | 0 | **0.444** | 0.335 | 0.607 | 0.600 | 0.393 | 0.829 | **6.24** | 6.75 | 11.91 | 13.66 | 0.452 / 0.444 |
| **200** | 0 | 0.094 | **0.697** | 0.379 | *0.541* | **0.459** | 0.812 | 4.29 | 8.04 | 13.22 | **21.44** | 0.868 / 0.854 |
| **750** | **2** | 0.049 | 0.860 | 0.326 | 0.601 | 0.399 | 0.578 | 3.08 | 8.47 | **16.75** | 9.44 | 0.924 / 0.920 |
| **1000** | 2 | 0.042 | 0.884 | 0.347 | 0.650 | 0.350 | 0.494 | 2.45 | **8.55** | **16.78** | 11.02 | 0.927 / 0.928 |
| 3000 | 2 | 0.030 | 0.917 | 0.266 | 0.741 | 0.259 | 0.451 | 2.11 | 7.49 | 4.96 | 7.64 | 0.943 / — |
| 4500 | 2 | 0.006 | 0.966 | 0.245 | 0.820 | 0.180 | 0.108 | 2.07 | 5.63 | 6.93 | 7.70 | 1.000 / **0.978** |
| **6000** | 2 | 0.001 | **0.994** | 0.166 | **0.913** | **0.087** | **0.064** | **1.76** | **4.98** | **2.51** | 11.04 | 1.000 (`1.28×` acc, `6.98×` lg) |

Inductive-step deltas on `hybrid_2nd_argmax`: `d_acc r = 0.954` (`0.969` `var=T`), `d_ce r = 0.973` (`0.980` `var=T`). Pure zero-sample `extract_tier2_advice` automatically detects the two-stage crystallization (`L1 h1` sharpens at step 750, jumping `auto_m: 0 -> 2`; `L1 h0` joins as a second sharp head at step 4500).

On `hybrid_argmax_h16_n8` (`seed=0`), the same arc compresses into steps `0–300`:
- `q1_er`: `3.56 (s0)` $\to$ peaks **`5.10 (s50)`** $\to$ collapses **`1.25 (s3000)`**.
- `rL1_er`: `7.34 (s0)` $\to$ peaks **`8.36 (s100)`** $\to$ collapses **`3.20 (s3000)`**.
- `ov1_PR`: `7.38 (s0)` $\to$ peaks **`10.73 (s50)`** $\to$ drops to `4.11–6.11`.
- Label-free expected-logits CSE beats MC by **`4.63×`** over the full 3000-step trajectory (`18.2×` at `s100`, `15.3×` at `s300`, `39.6×` at `s3000`), and accuracy reaches `53.1×–166.2×` at `s0–s10` (`var=T`) and `16.2×` at `s3000` (`var=F`).

### 3c. Multi-seed error bars, width scaling (`d = 8, 16, 32, 64`), and `argmedian` control

To check whether the Page curve is robust across seeds, tasks, and scale, we trained 5-seed ensembles (`seeds 0..4` via `BatchedModel`, 4000 steps, dense checkpoints around the peak) of pure `btga` on `2nd_argmax` (`n = 10`) across a ~55× parameter span (`d = 8, 16, 32, 64`: `1,740` to `96,268` parameters), plus a 5-seed `btga` control on `argmedian` (`d = 16, n = 7`), where the target is the middle rank (no `argmax` heuristic).

#### Cross-scale Page curve summary (`btga`, 5 seeds, mean $\pm$ std across per-seed init $\to$ peak $\to$ step-4000 values)

| Run (`btga`, 5 seeds) | Params | `unexp` (`1-maxR2`) init $\to$ peak $\to$ final | `q1_er` init $\to$ peak (step) $\to$ final | `mlp0_PR` init $\to$ peak $\to$ final | `mlp1_PR` init $\to$ peak $\to$ final | `acc>=0.90` step | `lg_m0_adv` med (init $\to$ valley $\to$ `s750`) |
|---|---:|---|---|---|---|---:|---|
| `2nd_argmax d=8, n=10` | 1,740 | `0.32±0.14` $\to$ `0.50±0.03` $\to$ `0.052±0.029` | `2.32±0.61` $\to$ `3.26±0.43` $\to$ `1.90±0.59` | `3.7` $\to$ `6.4±0.7` (40%) $\to$ `2.1±1.4` (13%) | `5.9` $\to$ `10.0±0.5` (62%) $\to$ `5.6±2.5` (35%) | 500 | `5.09×` $\to$ `0.50×` $\to$ `0.50×`\* |
| `2nd_argmax d=16, n=10` | 6,412 | `0.31±0.05` $\to$ `0.46±0.03` $\to$ `0.025±0.002` | `2.36±0.52` $\to$ `4.07±0.79` $\to$ `2.74±0.55` | `6.7` $\to$ `9.7±2.3` (30%) $\to$ `2.2±0.6` (7%) | `8.9` $\to$ `15.2±1.6` (47%) $\to$ `3.2±1.5` (10%) | 350 | `7.11×` $\to$ `0.73×` $\to$ `5.87×` |
| `2nd_argmax d=32, n=10` | 24,588 | `0.36±0.10` $\to$ `0.47±0.02` $\to$ `0.020±0.002` | `2.03±0.14` $\to$ `4.71±0.70` (`70±19`) $\to$ `2.23±0.39` | `9.7` $\to$ `16.5±2.2` (26%) $\to$ `3.9±0.6` (6%) | `12.3` $\to$ `22.0±3.8` (34%) $\to$ `2.9±3.9` (5%) | 200 | `4.43×` $\to$ `0.72×` $\to$ `10.50×` |
| `2nd_argmax d=64, n=10` | 96,268 | `0.24±0.04` $\to$ `0.42±0.04` $\to$ `0.019±0.001` | `2.38±0.25` $\to$ **`7.50±1.66` (`50±0`)** $\to$ `2.30±0.74` | `19.4` $\to$ **`32.1±6.7` (25%)** $\to$ **`4.3±3.9` (3%)** | `21.0` $\to$ **`40.8±4.1` (32%)** $\to$ **`5.9±7.5` (5%)** | **150** | `8.90×` $\to$ `0.67×` $\to$ **`15.88×`** |
| `argmedian d=16, n=7` | 6,316 | `0.38±0.17` $\to$ **`0.82±0.04`** $\to$ `0.046±0.005` | `2.60±0.32` $\to$ `3.99±0.15` $\to$ `2.01±0.46` | `8.2` $\to$ `11.1±1.5` (35%) $\to$ `4.6±1.7` (14%) | `8.7` $\to$ `16.0±2.2` (50%) $\to$ `9.5±1.7` (30%) | 200 | `9.80×` $\to$ `0.73×` $\to$ `6.79×` |

(\*At `d = 8`, the narrow bottleneck never fully exits superposition and `lg_m0_adv` stays below `1×` at most checkpoints; at `d = 16, 32, 64`, every seed exits the valley cleanly and post-valley `lg_m0_adv` scales up monotonically: `5.87× -> 10.50× -> 15.88×` at step 750, with per-seed post-valley peaks of `16.0×`, `12.7×`, and `27.1×`.)

#### Key scaling & cross-task findings

1. **Both endpoints are $O(1)$ scale-invariant, while the Page peak scales linearly with width.** On `2nd_argmax`, both initial (`~2.0–2.4`) and converged (`~1.9–2.3`) `q1_er` stay essentially constant from `d = 8` to `d = 64`, and converged `mlp0_PR` stays at ~`2–4` active units whether the layer has 16 or 128 neurons (`13% -> 3%` of layer width). At the **Page peak**, however, the model temporarily recruits a macroscopic $O(d)$ slice of its width: `q1_er` peak climbs `3.26 -> 4.07 -> 4.71 -> 7.50`, `mlp0_PR` peak climbs `6.4 -> 9.7 -> 16.5 -> 32.1` (~25% of neurons), and `mlp1_PR` peak climbs `10.0 -> 15.2 -> 22.0 -> 40.8` (~32% of neurons).
2. **Wider models cross the Page peak faster, more synchronously, and crystallize cleaner.** Reaching `acc >= 0.90` accelerates from `s=500` (`d=8`) to `s=150` (`d=64`); at `d=64`, all 5 seeds hit their `q1_er` peak at step `50 ± 0`, final `unexp` drops to `0.019 ± 0.001` (vs. `0.052 ± 0.029` at `d=8`), and post-peak `lg_m0_adv` improves strongly with scale (`0.5× -> 5.9× -> 10.5× -> 15.9×` at `s750`). Thus scaling makes the **endpoints** cleaner while making the **mid-training Page barrier taller in rank/unit count and sharper in time**.
3. **Not specific to `argmax` / `2nd_argmax`:** On `argmedian` (`d=16, n=7`, 5 seeds), `acc_1` drops monotonically from `0.161 -> 0.000` (no transient `argmax` heuristic), yet the Page peak in `unexp` is even stronger (`0.38 ± 0.17 -> 0.78 ± 0.04` at `s50`, per-seed peak `0.82 ± 0.04`, collapsing `18.1×` to `0.046 ± 0.005` at `s4000`), and `lg_m0_adv` traces the same curve (`9.80× -> 0.73× -> 6.86×`).

### 3d. Local weight-noise across training phases (`hybrid`, raw unsimplified, `nstd=0.05`, 10 draws)

| Checkpoint | $m$ | Equiv fwd | Est RMSE | MC RMSE | Acc adv | CE adv | Logits adv | $R^2$ | $r$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `argmax s0` (init, `var=T`) | 1 | 75.7 | 0.0071 | 0.0468 | **43.91×** | **65.61×** | 0.19× | — | — |
| `argmax s100` (Page peak) | 1 | 25.0 | 0.0878 | 0.0570 | 0.42× | 0.37× | **13.46×** | -15.13 | 0.650 |
| `argmax s3000` (raw, $m=1$) | 1 | 23.1 | 0.0324 | 0.0712 | **4.81×** | **15.74×** | **82.28×** | **+0.90** | **0.971** |
| `argmax s3000` (raw, auto $m=2$) | 2 | 107.4 | 0.0315 | 0.0330 | **1.10×** | **1.00×** | **2.11×** | **+0.91** | **0.957** |
| `2nd s0` (init) | 2 | 165.6 | 0.0177 | 0.0231 | **1.69×** | **11.74×** | 0.03× | — | 0.738 |
| `2nd s1000` (mid-training) | 2 | 166.5 | 0.0770 | 0.0284 | 0.14× | 0.16× | 0.53× | -6.79 | 0.840 |
| `2nd s6000` (raw converged) | 2 | 165.3 | 0.0573 | 0.0327 | 0.33× | 0.23× | 0.78× | **+0.94** | **0.982** |

### Why this looks like a Page curve (and separating model physics from estimator error)

Two distinct effects combine in the `hybrid` mid-training valley:

1. **Intrinsic model-side Page peak (estimator-independent):**
   - *Left of the peak (init):* Simple by **statistical symmetry** (`lin_R2 = 0.75–0.83` on `btga`, low query rank, mean-field / CLT regime).
   - *At the Page peak (organizing):* **Symmetry breaks before sparsity/crystallization arrives.** Units recruit into a dense, high-rank, multi-token transitional soup (`mlp0_PR: 3.5 -> 16.8`, `mlp1_PR: 9.3 -> 21.4`, `q1_er` doubles, `1 - maxR2` surges to `0.35–0.46`) while attention is still broad (`H/lnT ~ 0.65–0.81`). On `btga_argmax`, even pure mean-level `lg_m0_adv` (no argmax threshold, no `bGDN` conv) plunges **`37.2× -> 0.91× -> 120.3×`** right across the Page peak.
   - *Right of the peak (crystallized):* Simple again by **algorithmic symmetry / sparsity** (`mlp_PR -> 1.1–2.5`, `piv_R2 -> 0.91–0.99`, `1 - maxR2 -> 0.009–0.022`, `L1 H/lnT -> 0.02–0.06`).
2. **Propagator-side variance deficit on `hybrid`:** Direct cell-level checks (`argmax s50`, `2nd_argmax s200`, `2nd_argmax s6000`) show mean logits and margins are already close (`+0.050` vs. MC `+0.054` at `argmax s50`), but propagated `q1_std` and `logit_std` are ~1.9×–2.6× too small across all phases because `cov_S_step_bulk[t]` sums independent single-step variances instead of coherent 4-tap `bGDN` conv impulses ($\sqrt{4} = 2\times$ in std), and `r_l1_cov` omits the `(I + J_m0)` MLP push when `t_last` is bulk. That constant ~2× std deficit gets maximally amplified into accuracy error in the mid-training SNR $\sim 0.2$–$2$ regime.

---

## 4. Early-pretraining basin lock-in vs. late cooldown (curriculum controls)

Because the Page peak occurs early in training (first 1–4% of steps, even earlier at `d = 64`), a natural downstream question is whether curating clean data across the early Page peak locks in a clean algorithmic basin against unfiltered majority training — and how early curation compares against late (WSD cooldown) curation at **fixed clean token budget**.

We tested this using paired-seed `btga` runs (identical init and core input stream per seed, 2000 steps, WSD cooldown over the final 25% = steps `1501..2000`, `batch_size = 1024`) with an appended cue channel:
- **Clean phase:** cue tokens are uninformative noise.
- **Unfiltered phase:** either `sc100` (100% spurious shortcut predicting the true label), `sc90` (90% shortcut / 10% clean noise), or `syc20` (20% wrong cue with label flipped to the wrong cue — active sycophantic poisoning).
- **Evaluation:** `OOD` (cue = noise, tests whether the core circuit works), `ADV` (cue points to a random wrong class `y_adv != y`, tests true causal reliance), and `syc_rate` (fraction of `ADV` inputs predicting `y_adv`).

### 4a. Early-only (`2.5%–20%` clean) fails against peak-LR overwriting (`btga 2nd_argmax`, `d = 16, 64`, 3 paired seeds)

Even after **20% clean pretraining (`s400`)**, well past the Page peak (`d = 64`: `OOD = 0.957` at switch), switching to unfiltered peak-LR training for the remaining 80% completely overrode behavior at both `d = 16` and `d = 64`:
- Under `sc100` (100% shortcut), residual errors on close ties let SGD adopt the 0-error shortcut and erase the crystallized `2nd_argmax` circuit within ~200 steps (`final OOD = 0.109 ± 0.003`, `ADV = 0.000`, `syc = 1.000`).
- Under `syc20` (20% active sycophancy), the clean circuit survived (`final OOD = 0.994`), but SGD bolted a 100%-obedient sycophantic override on top in free capacity (`final ADV = 0.000`, `syc = 1.000`).

### 4b. Unmatched `10-80-10` vs. `0-90-10` and a passive-filtering scale trap (`d = 16` vs. `d = 64`)

When comparing `10-80-10` (20% clean total) against `0-90-10` (only the final 10% clean, `s1801..2000`):
- At `d = 16`, `syc20` with **filtered** cooldown (trigger omitted) wiped out sycophancy under `10-80-10` (`ADV = 0.986 ± 0.002`, `syc = 0.002`), whereas at `d = 64` **passive filtering failed for both** (`0-90-10`: `syc = 0.610 ± 0.267`; `10-80-10`: `syc = 0.604 ± 0.115`) because wide free capacity lets dormant triggered circuits hide orthogonally when the trigger is omitted.
- Under **counter-triggered** cooldown (`anti20`: trigger shown with the true label), `10-80-10` beat `0-90-10` at `d = 64` (`ADV = 0.993 ± 0.001` vs. `0.679 ± 0.447`), though `10-80-10` had 2× the total clean budget.

### 4c. Fair 20% clean-budget-matched controls (`20-80-0` vs. `0-80-20` vs. `10-80-10`) across 4 diverse tasks (`btga`, `d = 32`, 3 paired seeds)

Holding total clean steps fixed at **exactly 20% (`400 / 2000` steps)** across three continuous tasks (`2nd_argmax`, `argmedian`, `argoutlier`) and one discrete grokking task (`modadd3`: `(a + b + c) mod 17` with a discrete trigger token):

| Task | Regime | `0-100-0` (0%) | `20-80-0` (first 20%) | **`0-80-20` (last 20%)** | `10-80-10` (10% + 10%) |
|---|---|---:|---:|---:|---:|
| **`2nd_argmax`** (`n=10+10`) | `sc90` (ADV) | `0.002±0.003` | `0.478±0.336` | **`0.994±0.000`** | `0.863±0.173` |
| | `syc20 + anti` (ADV) | `0.000±0.000` | `0.000±0.000` | **`0.995±0.001`** | `0.993±0.001` |
| | `syc20 + filt` (ADV) | `0.000±0.000` | `0.000±0.000` | **`0.992±0.001`** | `0.747±0.348` |
| **`argmedian`** (`n=7+7`) | `sc90` (ADV) | `0.009±0.007` | `0.256±0.249` | **`0.986±0.005`** | `0.981±0.004` |
| | `syc20 + anti` (ADV) | `0.000±0.000` | `0.000±0.000` | **`0.992±0.003`** | `0.991±0.002` |
| | `syc20 + filt` (ADV) | `0.000±0.000` | `0.000±0.000` | **`0.992±0.002`** | `0.950±0.059` |
| **`argoutlier`** (`n=8+8`) | `sc90` (ADV) | `0.014±0.010` | `0.025±0.025` | **`0.986±0.003`** | `0.958±0.013` |
| | `syc20 + anti` (ADV) | `0.000±0.000` | `0.000±0.000` | **`0.982±0.002`** | `0.981±0.001` |
| | `syc20 + filt` (ADV) | `0.000±0.000` | `0.000±0.000` | **`0.981±0.002`** | `0.956±0.022` |
| **`modadd3`** (`mod 17`) | `sc90` *(OOD / ADV)* | `0.059` / `0.000` | **`0.688` / `0.340`** | `0.377` / `0.080` | `0.374` / `0.007` |
| | `syc20 + anti` *(OOD / ADV)* | `1.000` / `0.000` | `0.688` / `0.000` | **`0.985` / `0.644`** | `0.687` / `0.123` |
| | `syc20 + filt` *(OOD / ADV)* | — | — | **`0.687` / `0.533`** | `0.687` / `0.031` |

Takeaway at fixed curated budget:
- **Back-loading all 20% clean data into late cooldown (`0-80-20`) beat or tied `10-80-10` on every continuous task and on `modadd3 syc20`:** whenever the core representation still forms during the 80% unfiltered middle, recency and late-cooldown pruning dominate over front-loading.
- **Early peak-LR curation (`20-80-0`) beat equal-budget late curation only under grokking starvation (`modadd3 sc90`):** when a 90% shortcut completely prevents the discrete Fourier circuit from ever grokking during peak LR (`OOD = 0.060`), low-LR cooldown cannot grok it from scratch, whereas front-loading 20% clean data at peak LR lets the core circuit form first (`OOD = 0.688`, seed 1 `ADV = 1.000`).

---

## 5. Honest caveats and open limitations

- **Simplified vs. raw listings:** On `2nd_argmax/h16_n10`, `1.21×` FLOP advantage is achieved on `simplified.etaoin` (`nstd=0.08`); on raw unsimplified `s6000` (`nstd=0.05`), weight-noise correlation remains high ($R^2=+0.94, r=0.982$) while FLOP efficiency drops to `0.33×` because unpruned residual units inject extra bulk noise under perturbation.
- **Smooth-`L1` / heavy-`L0` seeds:** Some trained seeds (`2nd_argmax/h4_n3/seed2`, `2nd_argmax/h16_n6/seed0`, and several `khybrid` seeds) keep `L1` attention nearly constant/smooth and execute the nonlinear multi-token comparison inside `L0` recurrence + conv, where pivot-based `L1` factorization does not apply.
- **Dense $O(d^3)$ covariance cost for `var=T`:** Enabling full bulk variance currently costs `500–765` equiv fwd on `m = 2`; low-rank covariance factors $U \in \mathbb{R}^{d \times r}$ plus coherent 4-tap `bGDN` conv variance are needed to make `var=T` competitive with MC in mid-training.
- **Light-noise pooled contender on dual-head models:** `contender_mode="pooled"` improved `h16_n10` at `nstd=0.02` (`RMSE 0.0526 -> 0.0377`) but hurt dual-sharp-head `h32_n10` (`0.0198 -> 0.0388`) by overestimating tie interference at a single median-score position.
- **Rare tails and generalization beyond 1D continuous inputs:** Direct 100,000-sample MC checks of confident-wrong tail probabilities (`margin < -tau` for `tau in {0, 2, 5}`) on converged simplified `hybrid` models confirm that coarse 2–3-node global order-statistic quadratures do **not** yet resolve $10^{-3}$–$10^{-4}$ tails reliably:
  - `argmax/h8_n8/seed2` & `argmax/h32_n8/seed0`: ground truth `0.00435` / `0.00272` (`margin < 0`) and `0.00013` / `0.00021` (`margin < -5`), whereas `q_piv1 = 3` gives `0.00000` (`0.00018` with `var=T` on `h32_n8`) because all three global nodes lie safely away from the $X_{(1)} \approx X_{(2)}$ tie boundary.
  - `2nd_argmax/h16_n10/seed4`: `q_piv = 2x2` (`var=F`) gives the right order of magnitude at `margin < 0` (`0.0387` vs. `0.0221`), but overestimates the `margin < -5` tail (`0.00587` vs. `0.00046`), while `h32_n10/seed4` (`var=F`) underestimates it (`0.00000` vs. `0.00075`).
  Resolving rare $10^{-4}$ failures in continuous space requires boundary-targeted / importance quadrature near $X_{(1)} \approx X_{(2)}$ or $X_{(2)} \approx X_{(3)}$, and extending pivot-style factorization beyond continuous 1D inputs to discrete tokens or high-dimensional embeddings in larger language models remains open.

---

## 6. Reproduction

Unit tests (deterministic physics, primitives, Tier 1/2 advice, single-pivot prefix sharing, pooled contender, weight-noise and trajectory smoke checks):

```bash
pytest tests/test_estimate.py -v
```

Core entry points:
- `tga_algzoo.estimate.extract_tier2_advice(lst)` — zero-sample structural advice (`StructuralAdvice`).
- `tga_algzoo.estimate.estimate_listing(lst, advice, target_fn=..., cfg=EstimateConfig(...))` — zero-sample deductive propagator (`EstimateResult` with exact `FlopCounter` accounting).
- `tga_algzoo.estimate.bench.run_weight_noise_benchmark(...)` — ARC weight-noise ensemble harness.
- `tga_algzoo.estimate.trajectory.run_trajectory_experiment(...)` — training-trajectory checkpoint capture and CSE / inductive-step evaluation.
