---
name: AI4BayesCode-hierarchical-re
audience: |
  Code-generating agent. Triggered from `codegen.md` when the user
  prompt contains a hierarchical random-effects pattern. ALWAYS read
  this in full before emitting a hierarchical sampler.
description: |
  Authoritative recipe for code-generating samplers for any
  hierarchical model with group-level Gaussian random effects
  (theta_j ~ Normal(mu, sigma)). Covers pattern recognition,
  the funnel geometry problem, the default non-centered
  reparameterization, joint_nuts_block slice ordering,
  log-density and gradient structure, dense-metric escalation
  rule, crossed-effects (multiple hierarchies), and a
  validator checklist. NO new blocks are required for any
  Gaussian-RE model -- `joint_nuts_block` already in the
  library handles every case described here.
---

# Hierarchical random effects -- codegen recipe

## 1. When this skill applies

Trigger on any user prompt containing all of:

1. A vector of group-level effects sampled from a normal:
   `theta_j ~ Normal(mu, sigma_alpha)` for `j = 1, ..., J`.
2. The group effects entering the likelihood through a group-index
   lookup: e.g. `y_n ~ Normal(theta_{group(n)} + ..., sigma_y)`,
   `y_n ~ Bernoulli(invlogit(theta_{group(n)} + ...))`,
   `y_n ~ Poisson(exp(theta_{group(n)} + ...))`.
3. Hyperpriors on `(mu, sigma_alpha)` that are NOT trivially
   constant in the prompt (i.e. some prior is specified, even if
   improper / noninformative).

Pattern names you will see in prompts:
- "varying-intercept regression with partial pooling"
- "random intercept" / "random slope" / "random effect"
- "exchangeable" group effects
- "multilevel model"
- "hospital effect" / "subject effect" / "school effect" / etc.
- "crossed effects" (apply this skill TWICE -- see Sec.6)

Concrete pattern classes this applies to:
- single-RE-level model with 1 fixed slope (Gaussian likelihood)
- single-RE-level model with 2 fixed slopes (Gaussian likelihood)
- the same model whether the prompt writes it centered or non-centered
  -- the codegen rule below is NC regardless (see Check #24 name rule)
- CROSSED effects (groups + scenarios -- see Sec.6)
- binomial-likelihood RE models (same recipe applies -- see Sec.7)

## 2. The funnel geometry -- why naive composition silently fails

The naive composition is to assign one `nuts_block` per parameter:

```
nuts_block(mu)             reads (alpha, sigma_alpha)
nuts_block(sigma_alpha)    reads (alpha, mu)
nuts_block(alpha[1..J])    reads (y, mu, sigma_alpha, sigma_y)
nuts_block(sigma_y)        reads (y, alpha, ...)
```

This converges to the correct posterior in the limit but mixes
catastrophically because of the **funnel** (Neal 2003,
Betancourt-Girolami 2015):

- When `sigma_alpha` is small, `alpha_j | (mu, sigma_alpha)` is
  highly concentrated around `mu`. The chain's NUTS step on
  `alpha_j` is over-confident; the next `sigma_alpha` proposal
  is rejected; `sigma_alpha` stays small. Funnel.
- The joint posterior has thin regions in `(sigma_alpha, alpha_j)`
  that no per-block NUTS can step across with a diagonal mass
  matrix. Even a properly-tuned single-parameter NUTS step is
  wrong-scaled for the geometry.

**Empirical evidence (sim1 cross-impl rhat against Stan reference):**

| Pattern | Naive composition | rhat | cov vs truth |
|---|---|---|---|
| single-RE Gaussian, centered | modular | high (>1.5) | **collapses well below nominal vs reference** |
| single-RE Gaussian, NC reparam | modular (with NC reparam) | high (>2) | **collapses far below nominal vs reference** |
| binomial-RE | modular | high (>2) | **collapses far below nominal vs reference** |

The "noncentered" variant fails just as badly as the centered one,
because **the funnel returns when alpha_raw and sigma_alpha are in
separate Gibbs blocks** -- the conditional `alpha_raw | sigma_alpha`
still has `sigma_alpha`-dependent geometry under the data likelihood
(the inverse funnel; Betancourt-Girolami Sec.3.3). Block separation IS
the bug, not the parameterization choice.

## 3. The MANDATORY rule

For any hierarchical model matching Sec.1, the wrapper MUST:

1. Use a **single `joint_nuts_block`** block targeting all of
   `(mu, sigma_alpha, sigma_y, alpha_raw[1..J], beta)` together --
   never split these across multiple blocks.
2. Use the **non-centered reparameterization**:
   `alpha_j = mu + sigma_alpha * alpha_raw_j`,
   with `alpha_raw_j ~ Normal(0, 1)` as the SAMPLED parameter.
   A level kept centered or partially non-centered requires a
   `// Sampling note: <reason>` line, the reason stating the data
   property (e.g. many observations per group), within the 20 lines
   above the code that declares that level (its slot in the joint
   log-density layout) -- Check #24(a).
3. Register a deterministic refresher `register_refresher("alpha", ...)`
   that computes `alpha = mu + sigma_alpha * alpha_raw` from shared_data,
   and list `alpha` in `declare_invalidates(<joint block name>, {...})`,
   so y_rep and downstream generated quantities are computed from the
   current `alpha`.

This rule applies REGARDLESS of:
- Whether the user prompt uses centered or non-centered notation.
  Implement NC by default (item 2).
- The number of groups J. There is no "small enough J" exception.
- The number of fixed-effects coefficients P. Always include `beta`
  in the same joint block.

## 4. Slice ordering for `joint_nuts_block`

Build the joint vector in this order (this is a convention; the
log-density function does its own slicing, but consistency makes
debugging much easier):

```
slice 0: mu_alpha           dim = 1, type = real_constraint
slice 1: sigma_alpha        dim = 1, type = positive_constraint
slice 2: sigma_y            dim = 1, type = positive_constraint
slice 3: alpha_raw          dim = J, type = real_constraint
slice 4: beta               dim = P, type = real_constraint   (omit if P = 0)
```

Total joint dim: `3 + J + P`. For a single-RE model with J=12, P=1
this is 16-dim; with J=12, P=2 it is 17-dim.

**Composite ordering**: this joint block is the ONLY child block of
the wrapper's `composite_block`. Do NOT add separate sibling blocks
for `mu`, `sigma_alpha`, `sigma_y`, or any subset of `alpha_raw`.

## 5. Log-density structure

The user supplies `joint_nuts_block_config::log_density_grad`
on the **natural-scale** concatenated vector. The block applies
per-slice constraint transforms internally (log for positive,
identity for real) and adds `log|J|` for each -- your function ONLY
writes the natural-scale density and natural-scale gradient.

```cpp
cfg.log_density_grad = [&, J, P, group_idx_key, y_key, x_key,
                       mu_prior_mean, mu_prior_sd,
                       sigma_alpha_prior_scale, sigma_y_prior_scale,
                       beta_prior_sd]
    (const arma::vec& theta_cat,
     const block_context& ctx,
     arma::vec* grad_nat) -> double {

    if (theta_cat.n_elem != 3 + J + P)                 // size guard
        ai4b::stop("joint log-density: theta_cat has length %d, expected 3 + J + P = %d",
                   (int)theta_cat.n_elem, (int)(3 + J + P));

    // 1. Slice the joint vector.
    const double mu          = theta_cat[0];
    const double sigma_alpha = theta_cat[1];     // > 0 (constraint enforced)
    const double sigma_y     = theta_cat[2];     // > 0 (constraint enforced)
    const arma::vec alpha_raw = theta_cat.subvec(3, 3 + J - 1);
    arma::vec beta;
    if (P > 0) beta = theta_cat.subvec(3 + J, 3 + J + P - 1);

    // 2. Reconstruct alpha = mu + sigma_alpha * alpha_raw.
    const arma::vec alpha = mu + sigma_alpha * alpha_raw;

    // 3. Read data + group index from ctx.
    const arma::vec& y    = ctx.at(y_key);
    const arma::vec& gidx = ctx.at(group_idx_key);   // 1-indexed double
    const std::size_t N = y.n_elem;
    arma::mat X;
    if (P > 0) {
        const arma::vec& X_flat = ctx.at(x_key);
        X = arma::mat(const_cast<double*>(X_flat.memptr()), N, P, false, true);
    }

    // 4. Likelihood: y_n ~ Normal(alpha_{g(n)} + (X*beta)_n, sigma_y).
    double log_lik = -static_cast<double>(N) * std::log(sigma_y);
    arma::vec resid(N);
    for (std::size_t n = 0; n < N; ++n) {
        const std::size_t g = static_cast<std::size_t>(std::lround(gidx[n])) - 1;
        double mu_n = alpha[g];
        if (P > 0) {
            for (std::size_t p = 0; p < P; ++p) mu_n += X(n, p) * beta[p];
        }
        resid[n] = y[n] - mu_n;
        log_lik -= 0.5 * resid[n] * resid[n] / (sigma_y * sigma_y);
    }

    // 5. Priors.
    // mu: Normal(mu_prior_mean, mu_prior_sd^2). Skip if flat (mu_prior_sd = +inf).
    double log_prior_mu = 0.0;
    if (std::isfinite(mu_prior_sd)) {
        const double dmu = (mu - mu_prior_mean) / mu_prior_sd;
        log_prior_mu = -0.5 * dmu * dmu;
    }

    // sigma_alpha: HalfNormal(0, sigma_alpha_prior_scale).
    // log p(sigma_alpha) = const - 0.5 * sigma_alpha^2 / scale^2
    // sigma_alpha_prior_scale MUST be finite. The +inf branch below selects
    // Jeffreys, which is IMPROPER for a group-level scale (Gelman 2006) and
    // collapses tau to ~0 with a clean R-hat -- see codegen_priors.md Sec.2a.
    // It is kept only for the non-hierarchical scales that reuse this code.
    double log_prior_sigma_alpha;
    if (std::isfinite(sigma_alpha_prior_scale)) {
        log_prior_sigma_alpha =
            -0.5 * sigma_alpha * sigma_alpha
            / (sigma_alpha_prior_scale * sigma_alpha_prior_scale);
    } else {
        // Jeffreys: log p prop.to -log(sigma_alpha). NB: positive_constraint
        // adds +log(sigma_alpha) Jacobian, so the natural-scale log_p is just
        // -log(sigma_alpha) and the two cancel on the unconstrained scale.
        // That cancellation is exactly the problem for a GROUP-LEVEL scale:
        // nothing bounds log(sigma_alpha) from below, the likelihood does not
        // vanish as sigma_alpha -> 0 under the non-centered parameterization,
        // and the posterior is improper. Do not select this branch for tau /
        // sigma_alpha.
        log_prior_sigma_alpha = -std::log(sigma_alpha);
    }

    // sigma_y: HalfNormal(0, sigma_y_prior_scale) (same pattern).
    double log_prior_sigma_y;
    if (std::isfinite(sigma_y_prior_scale)) {
        log_prior_sigma_y =
            -0.5 * sigma_y * sigma_y
            / (sigma_y_prior_scale * sigma_y_prior_scale);
    } else {
        log_prior_sigma_y = -std::log(sigma_y);
    }

    // alpha_raw ~ Normal(0, 1).
    double log_prior_alpha_raw = 0.0;
    for (std::size_t j = 0; j < J; ++j) {
        log_prior_alpha_raw -= 0.5 * alpha_raw[j] * alpha_raw[j];
    }

    // beta ~ Normal(0, beta_prior_sd^2). Skip if flat.
    double log_prior_beta = 0.0;
    if (std::isfinite(beta_prior_sd) && P > 0) {
        for (std::size_t p = 0; p < P; ++p) {
            const double db = beta[p] / beta_prior_sd;
            log_prior_beta -= 0.5 * db * db;
        }
    }

    const double lp = log_lik + log_prior_mu
                    + log_prior_sigma_alpha + log_prior_sigma_y
                    + log_prior_alpha_raw + log_prior_beta;

    if (grad_nat) {
        // Hand-computed natural-scale gradient.
        // 5a. d/dmu of log_lik: sum_n (y_n - mu_n) / sigma_y^2 (the same
        //     residual contributes to alpha_g). d alpha_g / d mu = 1.
        //     So d log_lik / d mu = sum_n resid[n] / sigma_y^2.
        // 5b. d/dsigma_alpha: d alpha_g / d sigma_alpha = alpha_raw[g_n].
        //     d log_lik / d sigma_alpha
        //       = sum_n (resid[n] / sigma_y^2) * alpha_raw[g_n].
        // 5c. d/dsigma_y: -N/sigma_y + sum_n resid[n]^2 / sigma_y^3.
        // 5d. d/dalpha_raw_j: sigma_alpha * sum_{n: g(n)=j} (resid[n]/sigma_y^2)
        //                  - alpha_raw_j (from prior).
        // 5e. d/dbeta_p: sum_n (resid[n] / sigma_y^2) * X(n, p)
        //                - beta_p / beta_prior_sd^2 (if proper).

        grad_nat->zeros(theta_cat.n_elem);
        const double inv_sy2 = 1.0 / (sigma_y * sigma_y);
        double dmu = 0.0;
        double dsa = 0.0;
        double dsy_lik_part = 0.0;
        for (std::size_t n = 0; n < N; ++n) {
            const std::size_t g = static_cast<std::size_t>(std::lround(gidx[n])) - 1;
            const double w_n = resid[n] * inv_sy2;
            dmu               += w_n;
            dsa               += w_n * alpha_raw[g];
            dsy_lik_part      += resid[n] * resid[n];
            (*grad_nat)[3 + g] += sigma_alpha * w_n;
            if (P > 0) {
                for (std::size_t p = 0; p < P; ++p) {
                    (*grad_nat)[3 + J + p] += w_n * X(n, p);
                }
            }
        }
        (*grad_nat)[0] = dmu;
        (*grad_nat)[1] = dsa;
        (*grad_nat)[2] = -static_cast<double>(N) / sigma_y
                       + dsy_lik_part / (sigma_y * sigma_y * sigma_y);

        // Add prior contributions to gradient.
        if (std::isfinite(mu_prior_sd)) {
            (*grad_nat)[0] -= (mu - mu_prior_mean)
                            / (mu_prior_sd * mu_prior_sd);
        }
        if (std::isfinite(sigma_alpha_prior_scale)) {
            (*grad_nat)[1] -= sigma_alpha
                            / (sigma_alpha_prior_scale
                               * sigma_alpha_prior_scale);
        } else {
            (*grad_nat)[1] -= 1.0 / sigma_alpha;
        }
        if (std::isfinite(sigma_y_prior_scale)) {
            (*grad_nat)[2] -= sigma_y
                            / (sigma_y_prior_scale * sigma_y_prior_scale);
        } else {
            (*grad_nat)[2] -= 1.0 / sigma_y;
        }
        for (std::size_t j = 0; j < J; ++j) {
            (*grad_nat)[3 + j] -= alpha_raw[j];
        }
        if (std::isfinite(beta_prior_sd) && P > 0) {
            for (std::size_t p = 0; p < P; ++p) {
                (*grad_nat)[3 + J + p] -=
                    beta[p] / (beta_prior_sd * beta_prior_sd);
            }
        }
    }
    return lp;
};
```

**Check #12 (autodiff gradient verification) is REQUIRED** for this
hand-coded gradient. Before shipping, the validator writes an
AD-twin in its own scratch directory -- an `autodiff::var` log-density
written from the confirmed model -- and verifies max_grad and max_dlp
< 1e-8 on 5-20 random `(mu, sigma_alpha, sigma_y, alpha_raw, beta)`
points, then deletes it. See
`validator.md` Sec.0 and Sec.12.

## 6. Crossed effects (two crossed RE levels)

For two independent hierarchies sharing `sigma_y`:

```
y_n ~ Normal(a_{g(n)} + b_{s(n)}, sigma_y)
a_g ~ Normal(mu_a, sigma_a)    g = 1..G
b_s ~ Normal(mu_b, sigma_b)    s = 1..S
```

Use TWO `joint_nuts_block` instances:

- **Block 1** (slice ordering): `(mu_a, sigma_a, sigma_y, a_raw[G])`
- **Block 2** (slice ordering): `(mu_b, sigma_b, b_raw[S])`
  -- Block 2 reads `sigma_y` from `ctx`, treats it as a constant
  during its own NUTS trajectory.

Composite Gibbs sweep:
1. Block 1 steps -> updates `(mu_a, sigma_a, sigma_y, a_raw)`.
2. Block 2 steps -> reads new `sigma_y` from ctx, updates
   `(mu_b, sigma_b, b_raw)` against current `sigma_y`.

Both blocks compute their own residuals using the OTHER hierarchy's
current `a` (or `b`) values. The wrapper registers refreshers for
`a = mu_a + sigma_a * a_raw` and `b = mu_b + sigma_b * b_raw`,
invalidated by Block 1 and Block 2 respectively, so each block's
log-density is evaluated at the other hierarchy's current value.

This is correct under the standard Gibbs-on-conditional argument:
each block targets its own conditional given the other block's
current state. **DO NOT** put both hierarchies into ONE
`joint_nuts_block` with all `(mu_a, sigma_a, mu_b, sigma_b,
sigma_y, a_raw, b_raw)` jointly -- the joint dim becomes
`3 + G + S`, a needlessly large block that would likely need the
dense metric. Two-block Gibbs avoids that and is mathematically
equivalent because the two RE structures are conditionally
independent given `sigma_y`.

## 7. Non-Gaussian likelihoods (binomial, Poisson, etc.)

The recipe in Sec.3-5 generalizes: replace the Gaussian log-likelihood
with the appropriate family. For example, binomial:

```
y_n ~ Binomial(n_n, p_n)
logit(p_n) = alpha_{g(n)} + (X * beta)_n
alpha_j    = mu + sigma_alpha * alpha_raw_j  (NC, same as Sec.3)
```

The joint slice now has NO `sigma_y`:
```
slice 0: mu_alpha           dim = 1, type = real
slice 1: sigma_alpha        dim = 1, type = positive
slice 2: alpha_raw          dim = J, type = real
slice 3: beta               dim = P, type = real
```

Log-likelihood becomes
`log p(y | alpha, beta) = sum_n [y_n * eta_n - n_n * log1p(exp(eta_n))]`
where `eta_n = alpha_{g(n)} + (X * beta)_n`.

The gradient has the same SHAPE as Sec.5 with the binomial residual
`r_n = y_n - n_n * sigmoid(eta_n)` in place of `resid_n / sigma_y^2` -- but
**do not copy Sec.5's code**: dropping `sigma_y` shifts every slice offset
down by one. Sec.5's layout is `[mu, sigma_alpha, sigma_y, alpha_raw(J),
beta(P)]` and hard-codes `(*grad_nat)[3 + g]` / `[3 + J + p]`; the 4-slice
layout here needs `[2 + g]` and `[2 + J + p]`. A literal copy writes the
beta gradient one slot PAST the end of a length-(2 + J + P) vector --
`arma::operator[]` is unchecked, so it does not crash. It returns a wrong
posterior at R-hat 1.02-1.07, with three of four parameters under the 1.05
gate. Write the offsets out for THIS layout:

```
guard (ai4b::stop): theta_cat.n_elem == 2 + J + P
grad[0]         = d/d mu_alpha
grad[1]         = d/d sigma_alpha
grad[2 + g]     = d/d alpha_raw_g      g = 0..J-1
grad[2 + J + p] = d/d beta_p           p = 0..P-1
```
Check #12's FD-vs-AD comparison catches an offset error, but only if the
verify file exercises every slice -- give it non-zero values in all four.

For Poisson `y_n ~ Poisson(exp(eta_n))`, the residual becomes
`y_n - exp(eta_n)`. Same structure, same recipe.

This covers binomial-RE models (including ones with interaction terms)
and any GLMM with a single hierarchy.

## 8. Metric escalation (Check #18)

Escalate the metric when EITHER signal shows the diagonal metric is inadequate
at the 20k+20k budget -- MEASURE, do NOT predict from dimension or model family:

- 2-chain rhat > 1.01 on the joint posterior (diagonal cannot converge), OR
- LOW ess_ratio EVEN WHEN R-hat PASSES (ess_ratio = min-ESS / n_keep in the
  WARN/FAIL zone the runner already flags, < ~0.01). A diagonal metric can reach
  rhat < 1.05 at 20k draws while being an order of magnitude LESS EFFICIENT than
  dense on a correlated geometry. R-hat is BLIND to this -- it only needs enough
  draws to converge; ess_ratio measures the per-draw efficiency that R-hat and
  E-BFMI miss.

Low per-draw ess_ratio is usually a GEOMETRY / metric problem, not a draw-count
problem -- so on low ess_ratio, try the DENSE metric FIRST, before adding draws
(more draws do NOT raise ess_ratio if the metric is the wrong shape).

ESCALATE BY MEASUREMENT, keep only if it helps (do NOT enable dense blindly):
1. Regenerate with `cfg.use_dense_metric = true` and the rest of Check #18
   (justification below, pilot / warmup / adapt iters): a new attempt, which a
   new validator runs from L1 (`validator.md` Sec.0.5).
2. If its ess_ratio materially improves on the earlier report's (>= ~2-3x) ->
   KEEP dense.
3. If it does NOT improve (or dense diverges / is much slower) -> REVERT to
   diagonal (another `.cpp` change, re-checked the same way). The inefficiency is NOT a rotated-metric problem; the real fix is a
   reparameterization (NC for a residual funnel) or a specialized block
   (`gmrf_precision_block` / `gmrf_whitened_ess_block` for spatial ICAR / CAR;
   whitened single joint_nuts_block for dense GP latents). A speculative dense metric can be SLOWER
   and can FAIL on some geometries -- that is why this is measure-then-keep.

```cpp
cfg.use_dense_metric = true;
// Sampling note: <param_a> and <param_b> are strongly correlated, so the
// sampler uses a full covariance metric rather than a per-axis one.
//
// (NOT in the delivered file: the diagonal numbers come from the earlier
// validator report, which the generator passes to the new validator
// (validator.md Sec.0.2); the validator records old -> new in its report.)
```

Geometries where the diagonal metric is frequently inefficient (still CONFIRM by
the ESS / R-hat measurement above -- do NOT gate on dimension or family):
- large `J` hierarchical RE (`mu_alpha` <-> `alpha_raw` cross-correlation in the
  data-rich-group regime)
- spatial correlation (ICAR / CAR / BYM latent -- neighbors are correlated by
  construction; prefer a specialized `gmrf_*` block, and if the latent is kept in
  a `joint_nuts_block` the dense metric is usually needed)
- GP / HSGP / spline latents (already flagged dense-required in `codegen_cpp.md`)
- Highly variable group sizes (some `n_j` >> others -- scale heterogeneity
  within `alpha_raw`)
- Heavy-tail random effects where `sigma_alpha_prior_scale` is
  large and the chain visits the tail

## 9. Validator checklist for hierarchical RE wrappers

Before declaring a hierarchical wrapper complete, verify:

- [ ] Single `joint_nuts_block` (or two for crossed effects);
      NO separate `nuts_block` for any of
      `(mu_alpha, sigma_alpha, sigma_y, alpha_raw, beta)`.
- [ ] Slice ordering matches Sec.4 (or Sec.6 for crossed).
- [ ] `alpha_raw` is the sampled parameter; `alpha = mu + sigma_alpha
      * alpha_raw` is computed by a refresher that the joint block
      invalidates and written to `shared_data["alpha"]`.
- [ ] If `get_current()` returns the derived `alpha`, `set_current`
      accepts it as a read-only key: no state change, no warning
      (`skills/stateful_interface.md` Sec.4.3).
- [ ] `y_rep` stochastic refresher reads `alpha` (not `alpha_raw`)
      and `beta` from shared_data.
- [ ] Hand-coded gradient + autodiff verification (Check #12) PASS.
- [ ] 2-chain rhat at 20k+20k < 1.05 on `(mu_alpha, sigma_alpha,
      sigma_y, alpha_raw)`. If not, or if it is above 1.01 (Sec.8):
      enable `use_dense_metric` with Check #18 justification.
- [ ] Cross-impl rhat against Stan reference (sim1) < 1.05 on
      `(mu_alpha, sigma_alpha, sigma_y, alpha)` with appropriate
      relabeling (none needed -- alpha_raw + recovered alpha are
      identifiable; no label switching at the group-effect level).

## 10. Anti-patterns to reject in review

These are the top failure modes that produced near-zero coverage on
broken single-RE and binomial-RE hierarchical models. Reject these
patterns at review:

1. `nuts_block(sigma_alpha)` and `nuts_block(alpha)` as separate
   children. The funnel is between these two -- they MUST be in
   the same joint block.
2. `categorical_gibbs` or any other Gibbs sampling on the group
   index `g(n)`. The group index is a fixed observed feature, NOT
   a latent.
3. Centered parameterization (`alpha ~ Normal(mu, sigma)` directly,
   without the alpha_raw layer) inside the joint block, with no
   `// Sampling note:` line stating the data property (Sec.3 item 2). Even joint
   NUTS can struggle with the centered funnel under diagonal metric;
   NC is structurally cleaner.
4. Putting `alpha` (the RE values) in shared_data as a SAMPLED key.
   `alpha` is DERIVED from `(mu, sigma_alpha, alpha_raw)`. Register
   it via `register_refresher` (Sec.3 item 3); do
   NOT ship a `nuts_block(alpha)`.
5. Multiple Gibbs sweeps over disjoint subsets of
   `(mu, sigma_alpha, alpha_raw)`. Even if each conditional is
   correct, the funnel reasserts across sweeps. Joint update
   ALWAYS.

---

This skill exists because the code-gen agent's natural choice
("one nuts_block per parameter, that's the default in
codegen_cpp.md") silently produces a wrong sampler for hierarchical
models. The correct answer is in the library -- `joint_nuts_block`
and the NC reparameterization are both shipped -- but the agent has
to be TOLD to use them as the default for this pattern. That's
what this skill does.
