## genbart_block (GPL-2.0+)

**Generic tree-ensemble primitive** for Bayesian BART with ANY
plug-in likelihood. Implements Linero 2022 (arXiv:2202.09924)
reversible-jump MCMC with Laplace-approximated BIRTH / DEATH / CHANGE
tree proposals; user supplies only `log_f(y, lambda, obs_i)` and
(optionally) `score` / `obs_info` on a subclass of
`genbart::likelihood`. Tree-ensemble output is `r(x)` on the
LINEAR-PREDICTOR scale -- interpretation depends on the attached
likelihood.

`current()` returns a length-N arma::vec of r(X_i).

### When to use -- REDUCE to `bart_block` FIRST (general rule, not just VC-BART)

`genbart_block` is the GENERIC engine (Linero 2022 reversible-jump MCMC with
Laplace-approximated leaf proposals) and is **substantially slower** than
`bart_block`'s conjugate Gaussian-leaf backfitting (`score` / `obs_info` are
called n times per tree update). **It is a LAST RESORT, not a default.**

The recurring failure mode: the AI sees a "non-standard" BART model and jumps
straight to `genbart_block` + a custom likelihood. **Do not.** First ask *"is
there a GAUSSIAN working representation of the tree function `f`?"* and walk this
reduction ladder -- each rung keeps you in fast conjugate `bart_block`:

1. **Gaussian response, constant noise** -> `bart_block` directly.
2. **Latent-Gaussian / augmentable likelihood** -- a data augmentation makes the
   conditional Gaussian in `f` (e.g. probit via Albert-Chib) -> the augmentation
   block + `bart_block` (`probit_aug_block` + `bart_block(binary=true)`).
3. **Additive / multiplicative combination of ensembles** -- VC-BART,
   varying-coefficient, additive-BART -> one `bart_block` per ensemble via Gibbs
   backfitting; `weights_key` carries any per-obs covariate multiplier `x_ij`
   (see the `bart_block` card "Composite / varying-coefficient BART via
   BACKFITTING").
4. **Known per-observation weights / variances** -- heteroscedastic with KNOWN
   `v_i`, meta-analysis with known SEs -> `bart_block` + `weights_key`
   (`w_i = 1/sqrt(v_i)`).
5. **Conditional-on-the-other-blocks is Gaussian in `f`** -- set the Gaussian
   working response each sweep via `working_response_key` + `bart_block`.

**Use `genbart_block` ONLY when EVERY rung fails** -- the likelihood is genuinely
non-Gaussian in `f` with no augmentation / weighting / backfitting reduction:
Logistic / Poisson / NB / AFT / Beta / Gamma_shape / Beta-Binomial /
unknown-variance heteroscedastic / user-supplied. (For those, `genbart_block` +
the matching `genbart::lik::*` is correct and expected.)

### Shipped likelihoods (`genbart::lik::*`)

| Likelihood class | Response | Nuisance param(s) | Reference example |
|---|---|---|---|
| `normal_lik(sigma_init, nu, lambda)`      | y  in  R, Normal                 | sigma              | (Linero 2022 Sec.4.1 regression; use BartNoise for the tuned CRAN BART R package alternative) |
| `logistic_lik()`                          | y  in  {0,1}, Bernoulli-sigmoid  | --                  | `examples/GBartLogistic.cpp` |
| `poisson_lik()`                           | y  in  N, Poisson-log-link       | --                  | `examples/GBartPoisson.cpp`  |
| `negative_binomial_lik(kappa_init)`       | y  in  N, NB(mu, kappa)           | kappa (RW-MH)      | (compose from `GBartPoisson.cpp` + this likelihood header) |
| `heteroscedastic_lik(phi_init, a0, b0)`    | y  in  R, mean=variance=exp(r)   | phi (Gamma Gibbs)  | `examples/GBartHeteroscedastic.cpp` |
| `aft_log_logistic_lik(sigma_init, ...)`   | y_log = log time + censoring  | sigma (RW-MH)      | (compose from `GBartPoisson.cpp` + this likelihood header) |
| `aft_generalized_gamma_lik(...)`           | log time + censoring          | 2 nuisances        | (planned) |
| `gamma_shape_lik(...)`                    | y > 0, Gamma with shape r(x)   | rate (nuisance)    | (planned) |
| `beta_lik(phi_init, ...)`                 | y  in  (0,1), Beta               | phi (RW-MH)        | (planned) |
| `beta_binomial_lik(...)`                  | overdispersed counts          | rho (RW-MH)        | (planned) |

Beyond these, users can write custom likelihoods: subclass
`genbart::likelihood` and override at minimum `log_f`; the base class
supplies finite-difference `score` / `obs_info` defaults. Analytic
overrides are strongly recommended for speed since Laplace leaf
proposals call them n times per tree update.

### Configuration

```cpp
genbart_block_config cfg;
cfg.name        = "r";           // shared_data key storing r(X)
cfg.x_train     = X;
cfg.y_init      = y;
cfg.offset_init = arma::vec();             // empty = zeros
cfg.lik         = likelihood_.get();       // non-owning pointer
cfg.ntrees      = 50;                       // Linero 2022: 50 for softer
                                            // likelihoods (logistic/NB/
                                            // beta/AFT); 200 for well-
                                            // identified (normal/Poisson/
                                            // heteroscedastic)
cfg.y_key       = "";            // empty = fixed training data; non-
                                 // empty = refresh Y from shared_data
                                 // each sweep (nested MCMC use case)
cfg.offset_key  = "";            // similarly for offset
// cfg.hypers default to Linero 2022 Sec.3.3 (adaptive half-Cauchy on
// sigma_mu with c = 1/sqrt(ntrees); DART off).
```

### Nested MCMC

`GBart*` wrappers' `set_current(state_map)` accepts any subset of
`{X, y}` (GBartMultinomial also its parameter `log_phi_aug`,
GBartHeteroscedastic its parameter `phi`); the read-only keys of
`get_current()` (`r` and the keys derived from it, e.g. `rate`, `p`) are accepted and
change nothing, and any other key is ignored with one warning
(`skills/stateful_interface.md` Sec.4). Outer samplers push
updated working responses / imputed covariates between sweeps:

```r
for (iter in seq_len(n_iter)) {
    # ... outer sampler produces y_new / X_new ...
    m$set_current(list(X = X_new, y = y_new))
    m$step(1L)
}
```

### DART sparsity

`genbart::rjmcmc_hypers::dart_active = true` enables Linero 2018's
sparse-Dirichlet prior on split-variable probabilities. Same "ask the
user; expose constructor args only on opt-in" recipe as `bart_block`
-- see `skills/codegen.md` follow-up questions. Recommended defaults
when opted-in: `dart_active = TRUE`, `dart_const_theta = FALSE`.

### RNG

genBART uses R's global RNG via `genbart::arn` (same pattern as the
legacy `bart_block`). Reproducibility
requires `set.seed()` in R BEFORE the MCMC loop; the construction-time
seed on `GBart*` wrappers only affects the mutable `predict_rng_`
stream used by stochastic refreshers.

### Performance

End-to-end 4-chain diagnostics on `GBartPoisson(N=200, p=3, ntrees=200)`:
per-sweep wall time ~0.01 s; 4 x (4000 burnin + 10000 keep) sequential
total ~441 s; max Rhat = 1.004; all 200 per-obs R-hat < 1.05 and
ESS_bulk > 400.

Any file including `bart_block.hpp` or `genbart_block.hpp` inherits
GPL-3.0-or-later (the project license; the vendored BART / genBART
kernels are GPL-2.0-or-later upstream, which is GPL-3-compatible).
