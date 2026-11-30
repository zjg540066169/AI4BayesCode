## Reduced-rank / spline / spatial patterns (HSGP, B-spline, ICAR)

The recipes above cover full-rank GPs (Cholesky of `K(X, X)` per draw).
For **basis-expanded / non-centered structured priors** -- HSGP, splines,
ICAR, BYM2 -- a different architectural pattern applies:

| Example | Pattern | When to use |
|---|---|---|
| `HSGPRegression.cpp` | 1-D Hilbert-space reduced-rank GP. `f(x) = sum_m sqrt(spd(ell)_m) * z_m * phi_m(x)`. The basis domain `(-L, L)`, `L = 1.5 max\|x\|` of the constructor's `x` (`L = 1` when that is 0), is fixed at construction: `set_current` and `predict_at` raise `ai4b::stop` for an `x` with `max\|x\| >= L`. | Smooth function regression with O(M) cost (vs O(N^3) full GP). M = 20-50 basis. brms-style. |
| `BSplineRegression.cpp` | Penalised B-spline. `f(x) = Bsp(x) . (sds * z)` non-centered. | 1-D smoothing without GP cost. Smoothing parameter `sds` learned from data. |

**Architectural rule for these patterns** (different from the full-rank
GP recipes above):

1. Make EVERY positive scalar a POSITIVE slice of `joint_nuts_block`
   (sampled on the log scale; the block adds log|J|).
2. Put ALL parameters (`Intercept`, all positive scales, all latent vectors)
   into ONE `joint_nuts_block`.
3. Set `cfg.use_dense_metric = true` under a `// Sampling note:` line,
   with `dense_metric_pilot_iters = max(2000, 100*d)`,
   `dense_metric_adapt_iters = 2000` and `n_warmup_first_call =
   dense_metric_pilot_iters + 1000` (Check #18); for HSGP also
   `cfg.target_accept_rate = 0.95` (`HSGPRegression.cpp`). The Welford pilot
   covariance handles the (Intercept, basis-coef-mean) ridge AND the
   (positive-scale, latent vec) funnel in one pass.
4. Write no Jacobian term in the user log-density: the block adds
   log|J| for each POSITIVE slice (validator.md #5, #11.3, #24(b)).

**Why POSITIVE slices + dense metric (not identity)**:
on the funnel/ridge geometry of HSGP/spline/ICAR an identity metric
consistently produces ESS = 1-3 on the smoothing scale or chain-stuck
behaviour at moderate chain lengths. Turn on the dense metric so the
Welford pilot covariance can capture the off-diagonal coupling; the
pilot runs on the unconstrained vector, where a POSITIVE slice is on the
log scale.

**This family is a MEASURED exception to the "START DIAGONAL" default**
(`codegen_cpp.md` Sec.4a). Adjacent spline bases have overlapping
support, so the coefficients are strongly correlated by construction --
the coupling is OFF-DIAGONAL and a per-axis metric cannot represent it.
Measured on the shipped `BSplineRegression` example (N = 100, 10 interior
knots, 13 parameters; 2 chains at different seeds, 1500 warmup + 2000
kept draws, cross-chain rank R-hat):

| metric | max rank R-hat | min ess_ratio | wall (2 chains) |
|---|---|---|---|
| adapted diagonal | 1.0288 (`z[8]`) | 0.0059 (`z[8]`) | 3.3s + 2.9s |
| **dense (shipped)** | **1.0017** (`sds`) | **0.3488** (`sds`) | **0.9s + 0.8s** |

Dense wins on all three axes: **59x the effective sample size**, R-hat
inside the strict 1.01 bar where diagonal misses it, and 3.6x FASTER --
diagonal mixes so poorly that NUTS builds much deeper trees per draw.
Note the diagonal `ess_ratio = 0.0059` sits right at the 0.005
escalation floor, i.e. diagonal is not merely slower, it is close to
failing the runtime gate outright. Start dense here; do NOT "start
diagonal and escalate" for this pattern.

**Why not separate blocks per parameter**: blocking
`(Intercept | amp | ell | z)` separately preserves the
within-block strong correlations as cross-block conditionals, and the
per-block step size adapts to those tight correlations. The chain
mixes within each block but takes O(rho) sweeps to traverse the joint
posterior, where rho is the cross-block correlation; for HSGP/spline/
ICAR rho is large enough that this dominates the wall time.

**Pattern check before writing the cpp.** The general rule elsewhere is
START DIAGONAL and escalate on measured evidence; THIS family is the
documented exception -- start dense (see the measurement table above).
Never gate the metric on dimension alone.
- Joint-block dim >= 5 with at least one POSITIVE scalar
  AND a basis-coefficient or latent vector?
  -> use `joint_nuts_block` with the scalars as POSITIVE slices (the block
     adds log|J|), and set `use_dense_metric = true` from the
     start (with the Check #18 settings of item 3, and for HSGP
     `target_accept_rate = 0.95`): the basis
     coefficients are correlated by construction, so the
     diagonal metric has nothing to adapt to.
- Joint-block dim < 5, all POSITIVE, no latent vector?
  -> `joint_nuts_block` with identity metric is fine
     (this is what `GPRegression.cpp` does for its three
     hyperparameters). Once a latent vector joins the block --
     `GPClassification.cpp` carries `z[N]` alongside its two
     hyperparameters -- switch to the diagonal metric.
