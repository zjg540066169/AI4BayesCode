---
name: AI4BayesCode-codegen-cpp
description: |
  C++ file emission for AI4BayesCode samplers -- modular vs joint NUTS
  coupling analysis, GPL-3.0+ boilerplate header, natural-scale
  log-density lambda template with constraints::wrap pattern,
  posterior-predictive y_rep stochastic refresher (per-observation-
  family templates: Gaussian / Bernoulli / Poisson / Multinomial /
  BART-noise), Check #12 gradient verification via autodiff (with
  throwaway verify_<ClassName>.cpp companion file), Assembly order
  inside constructor, Class shape (core-6 state contract + kernel-control
  category via kernel_control_mixin CRTP + mutable predict_rng_).
  Extracted from codegen.md (sections 4a, 5, 6, 6a, 6b, 7, 8). The
  entry-point skill `codegen.md` points here for all C++-emission
  guidance.
---

> **KERNEL-CONTROL SHIPPED (2026-07-20).** The `freeze / unfreeze /
> get_frozen` category and the `AI4BAYESCODE_BIND_KERNEL_CONTROL` /
> `AI4BAYESCODE_PYBIND_KERNEL_CONTROL` macros are live. New wrappers
> MUST inherit `AI4BayesCode::kernel_control_mixin<Derived>` (CRTP) and
> emit both macros as the last clause of their RCPP_MODULE and
> PYBIND11_MODULE class_-fluent-chains respectively (see the templates
> below). The pybind macro's signature is `AI4BAYESCODE_PYBIND_KERNEL_CONTROL(CLASSNAME)`
> -- takes only the class name (not the module var) because it emits
> `.def(...)` inside the class_-fluent-chain, not `M.def(...)` on the
> module.

# AI4BayesCode codegen -- C++ file emission

Companion skill to `codegen.md`. Load this when writing the generated
`.cpp` file: boilerplate, log-density lambdas, posterior-predictive
layer, Check #12 gradient verification, assembly order, class shape.

For prior elicitation and block selection, see `codegen_priors.md`.
For the R runner template, see `codegen_r_runner.md`.

---

## 4a. Coupling analysis: modular vs joint NUTS

**MANDATORY: if the sampler will contain a `joint_nuts_block`, read
`skills/joint_nuts_failure.md` Modes 1-3 in full BEFORE writing the block.**
Mode 1 (funnel) decides what the block must CONTAIN and makes NCR mandatory on
a match -- a pre-generation decision, not a post-mortem.

The framework supports both `nuts_block` (one parameter, one NUTS
trajectory per Gibbs sweep) and `joint_nuts_block` (several named
sub-parameters, one joint NUTS trajectory per sweep). **`joint_nuts_block`
is the DEFAULT** for continuous parameters not owned by a specialized
block: you write ONE joint natural-scale log-density (likelihood + all
priors + per-slice constraints) and the block runs NUTS over the
concatenated unconstrained vector. Modular `nuts_block` is a LOW-priority
fallback, and only for a MULTI-dimensional group -- a post-NCR funnel branch
or deliberate isolation. A genuinely SCALAR parameter broken out on its own
goes to `univariate_slice_sampling_block` (codegen_priors.md Sec.2b.1): no
step size to freeze, no gradient to write. Coupled continuous parameters mix ~10x slower per
ESS when split and FREEZE outright on funnels, so joint is the default,
not an optimization. (Specialized / conjugate-Gibbs blocks still take
precedence WHEN THEY GENUINELY APPLY -- for EFFICIENCY, not correctness:
an AI-written joint log-density is validator-checkable term by term, so
correctness no longer requires picking from the built-in menu. Never
force a poorly-matching block; if none fits AND NUTS is structurally
inapplicable, see `codegen_priors.md Sec.2c` Exception 4.)

### Coupling heuristics (apply during code generation)

Work through each pair / group of continuous parameters in the
likelihood and classify:

| Pattern in likelihood | Coupling | Default |
|---|---|---|
| `y ~ f(theta_i - b_j)`, `y ~ f(alpha - beta)` -- shift invariance | **High** | `joint_nuts_block(theta, b)` |
| `y ~ N(alpha + X beta, sigma^2)` -- additive linear mean | **High** | `joint_nuts_block(alpha, beta, sigma)` |
| `y ~ N(X beta + Z u, sigma^2)`, `u ~ N(0, tau^2)` -- fixed + random effect sharing mean | **High** | `joint_nuts_block(alpha, beta, u_raw, tau, sigma)` -- non-centered `u = tau * u_raw`, so tau belongs with the raw effects it multiplies (Mode 1). Then read the hierarchical row below, which governs. |
| Correlation between continuous params visible in the generative model | **High** | joint |
| Hierarchical hyperparameter over vector of children: `u_i ~ N(mu_u, tau^2)` -- hyper and children both continuous | **High** (REQUIRED) | **MANDATORY: read `skills/hierarchical_re.md` in full BEFORE generating code.** Single `joint_nuts_block` over `(mu_u, tau, [sigma_y if Gaussian likelihood], u_raw, beta)` with **non-centered (NC) reparameterization** `u_i = mu_u + tau * z_i, z_i ~ N(0, 1)`. NEVER split these across separate `nuts_block`s -- the funnel between `(tau, u_i)` returns immediately, even with NC, because separated Gibbs steps re-create the inverse funnel (Betancourt-Girolami 2015 Sec.3.3). Empirical failure mode: coverage collapses well below nominal vs the reference across single-RE hierarchical models (centered and non-centered) and a binomial-RE model -- caused by separate-block composition, not by the parameterization label. The rule applies regardless of G (no "small enough G" exception). Set `cfg.use_dense_metric = true` as a Check #18 escalation when 2-chain rhat > 1.01 OR ess_ratio is low (the WARN/FAIL zone) at 20k+20k on the joint posterior -- START DIAGONAL, measure, then escalate, and measure-then-keep (keep dense only if ESS materially improves, else revert -- see `hierarchical_re.md Sec.8`); do NOT gate dense on a dimension threshold (large G makes dense *likely*, not mandatory -- confirm via R-hat/ESS). For CROSSED effects (e.g. `a_g + b_s` with shared `sigma_y`): TWO joint_nuts_block instances, one per RE level, sharing `sigma_y` via shared_data; see `hierarchical_re.md Sec.6`. |
| **Multivariate hierarchical** with d-dim per-unit random effects: `u_i ~ MultiNormal(0, Sigma)` where `Sigma` has d scale parameters `sigma_1..sigma_d` and possibly correlations `rho_{jk}` (e.g., bivariate normal latent species effect, random intercept + slope, multi-output GLMM) | **High** | **`joint_nuts_block` over `(sigma_1..sigma_d` POSITIVE`, [rho_jk` REAL via z-transform`], u_raw[G*d]` REAL`)`** -- the d scales, the d*(d-1)/2 correlations, and the G*d non-centered raw effects are all multiplicatively / Cholesky-coupled and CANNOT be separated into independent NUTS blocks without catastrophic cross-impl bias (same bug class as univariate hierarchical-LM: separated POSITIVE-scale + REAL-vec joint NUTS gives wrong cross-impl posteriors even when single-chain rhat looks fine). at large `G*d` dense metric is often needed, but **start diagonal and escalate to `cfg.use_dense_metric = true` as a Check #18 step only when R2/R3 diagnostics show diagonal is inadequate (rhat > 1.01 OR low ess_ratio), measure-then-keep per `hierarchical_re.md Sec.8`** (measure, don't predict -- no fixed dimension threshold). For `Sigma` parameterization: the simplest correct path is `Sigma = diag(sigma) * L_corr * L_corr' * diag(sigma)` with `L_corr` a `CHOLESKY_CORR` slice of the same joint block as `(sigma, u_raw)`. For d=2 with a single correlation `rho`, a reparameterization `rho = 2*sigmoid(z_rho) - 1` keeps `z_rho` in the joint block as REAL. |
| BART tree ensemble + residual sigma (BART has its own kernel) | Low | `bart_block` + `univariate_slice_sampling_block(sigma)` (specialized, NOT joint) |
| Polya-Gamma augmented logistic (conjugate after augmentation) | Low | **`pg_logistic_block`** -- 10-100x faster than NUTS-on-logistic for p < 1000. **LINEAR LOGISTIC ONLY -- NOT for logistic BART** (use `genbart_block + logistic_lik` instead; PG breaks BART's tree-scale identifiability). |
| Poisson / NB / heteroscedastic / AFT / beta / gamma_shape BART | Medium | **`genbart_block` with the matching `genbart::lik::*`** (Linero 2022 RJMCMC with Laplace leaf proposals; the single primitive handles all 10 shipped likelihoods + user-supplied). WARNING **genbart's RJMCMC is much slower than `bart_block` -- this row is for genuinely NON-Gaussian responses ONLY. A plain Gaussian mean is `bart_block` (NOT `genbart_block + normal_lik`); an additive / varying-coefficient Gaussian BART (VC-BART) is backfitting `bart_block`s + `weights_key`, see the `bart_block` card -- NOT a custom genbart likelihood.** Reference examples shipped: `examples/GBartPoisson.cpp` (count regression), `GBartHeteroscedastic.cpp` (mean = variance = exp(r)). For NB / AFT / beta / gamma_shape / beta_binomial, the agent should compose from `GBartPoisson.cpp` + the corresponding `genbart::lik::*` likelihood header in `bart_pure_cpp/src/GENBART/likelihoods/`. |
| Bernoulli BART (binary classification) | Medium | **`genbart_block + logistic_lik`** directly (no augmentation) -- see `examples/GBartLogistic.cpp`. Do NOT use `pg_logistic_block + bart_block` -- PG's kappa = y - 0.5 pseudo-response breaks BART's Gaussian-observation tree-scale identifiability. |
| Multinomial logistic BART (C >= 2 classes) | Medium | **C-1 x `genbart_block(poisson_lik, offset_key="log_phi_aug")` + one `poisson_multinomial_aug_block`** via the Baker 1994 / Forster 2010 gamma trick in the Murray 2021 Sec.3.1 reference-category identified architecture. See `examples/GBartMultinomial.cpp`. For binary (C=2) prefer the simpler `GBartLogistic` direct path. |
| Dirichlet-Categorical conjugate | Low | `dirichlet_gibbs_block` + `categorical_gibbs_block` |
| GP regression with **Gaussian** observation likelihood | (no latent f sampled) | **Marginal-likelihood architecture**: integrate f out, sample only `(amplitude, lengthscale, sigma)` from `y ~ N(0, K + sigma^2 I)` via one `joint_nuts_block` (3 POSITIVE slices). Analytic gradient via Rasmussen & Williams Sec.5.5 Eq. (5.9) `0.5 tr((alpha alpha' - K^-1) dK/dtheta)`. NO ESS, NO latent f or z. See `examples/GPRegression.cpp`. Matches Stan / libgp / GaussianProcesses. |
| Latent **dense GP** + **non-Gaussian** likelihood (GP classification, GP regression with Poisson / Student-t / NB observations) | **High** -- `(amp, f)` is a funnel, and whitening alone does not fix it if `(amp, ell)` and `z` are then Gibbs-alternated | **Whitened, in ONE `joint_nuts_block`**: reparameterise `f = L(amp, ell) * z` with `z ~ N(0, I)`, and put `[{amp,1,POSITIVE},{ell,1,POSITIVE},{z,N,REAL}]` in a SINGLE `joint_nuts_block` (diagonal metric). The GP prior's `-0.5 log\|K\|` cancels against the whitening Jacobian, so the density is `loglik(y \| L z) - 0.5 z'z + log p(amp) + log p(ell)`. Use a MULTIPLICATIVE jitter `K = amp^2 (R + eps I)` so that `L = amp * L_R` holds exactly and `d/d amp = (r . f) / amp` is O(N) (`r = d loglik / d f`); only the lengthscale needs the Cholesky derivative `dL = L Phi(L^-1 dK L^-T)`, `Phi(A) = tril(A)` with the diagonal halved (Murray 2016). Do NOT split this into a hyperparameter block plus an `elliptical_slice_sampling_block` on z: with z held fixed `p(theta \| z, y)` is far sharper than `p(theta \| y)`, so the alternation random-walks -- measured on `examples/GPClassification.cpp`'s own dataset at 4 chains x (1000 + 2000), amp R-hat 1.62 (ESS 7) diagonal / 1.10 (ESS 28) dense, against 1.001 (ESS 1937) for the single joint block. See `examples/GPClassification.cpp`. |
| Latent **sparse GMRF** (Q sparse PSD: CAR / ICAR / RW1 / RW2 / 2D lattice GMRF) + **non-Gaussian** likelihood (Poisson / Bernoulli / Student-t / NB / log-Gaussian Cox) | N/A for the latent x | **`gmrf_whitened_ess_block`** (Murray 2010 ESS on the IMPLICIT GMRF prior; Rue 2001 sparse-Cholesky permuted backsolve for prior draws). User supplies `Q_fn(ctx) -> arma::sp_mat` and `log_lik(x, ctx) -> double`. Strictly more efficient than the dense `elliptical_slice_sampling_block` path when Q is sparse (e.g. 4-NN / 6-NN lattice -- Q has O(n) non-zeros, dense Sigma has n^2 non-zeros). Sum-to-zero preserved exactly by ESS rotation linearity. Compose with ONE `joint_nuts_block` over the hyperparameters (intercept REAL, precision `kappa` POSITIVE, ...); its log-density includes log p(x \| kappa) = 0.5 rank(Q_base) log kappa - 0.5 kappa x'Q_base x (`Q = kappa * Q_base`), and x is in its `declare_dependencies` list (the elliptical step accepts on log_lik alone). See `block_catalogue/index.md` `gmrf_whitened_ess_block` section for the example recipe and verified convergence budgets at N=16 / N=64. |
| GP hyperparameters under the **whitened ESS** path -- known `(amp, ell)` **banana ridge** | **High** for `(log_amp, log_ell)` | Do not use this path: `(amp, ell, z)` go in ONE `joint_nuts_block` (the dense-GP row above, `examples/GPClassification.cpp`). See `block_catalogue/index.md` "GP convergence troubleshooting ladder". |
| 1-D time-series GP | N/A | `celerite_gp_block` + `univariate_slice_sampling_block` on hyperparameters |
| **Reduced-rank GP (HSGP / Hilbert-space GP)** -- `f(x) = sum_m sqrt(spd(ell)_m) * z_m * phi_m(x)` | **High** -- `(amp, ell, z[M])` is a 3-way funnel + (Intercept, sum z phi) ridge | ONE `joint_nuts_block` with `cfg.use_dense_metric = true` (with the Check #18 settings listed under the decision tree) and `cfg.target_accept_rate = 0.95` over `(Intercept, amp, ell, sigma, z[M])`, with amp, ell, sigma POSITIVE slices (the block adds their log-Jacobian; the log-density has no Jacobian term). Identity metric on this geometry produces ESS=1-3 on amp/ell, so the dense metric is required here. See `examples/HSGPRegression.cpp`. |
| **Penalised B-spline / smoothing spline** -- `f(x) = Bsp(x) . (sds * z)` non-centered | **High** -- (Intercept, basis-coef-mean) ridge + (sds, z) funnel | Same pattern as HSGP: ONE `joint_nuts_block` with `use_dense_metric = true` (with the Check #18 settings listed under the decision tree) over `(Intercept, sds, sigma, z[K_s])`, with sds, sigma POSITIVE slices (no Jacobian term in the log-density). See `examples/BSplineRegression.cpp`. |
| **ICAR / BYM / spatial CAR random effect** + **Gaussian** observation | Improper prior on phi (sum-to-zero needed) + (Intercept, mean phi) ridge | **Hybrid composite**: `gmrf_precision_block` over `phi[N]` (Rue 2001 sparse-Cholesky direct draw + hard sum-to-zero projection) + one `joint_nuts_block` over Intercept (REAL), `tau` (POSITIVE), `sigma` (POSITIVE) with `use_diagonal_metric = true`. The GMRF block samples phi via the exact Gaussian full-conditional in canonical form `Q = tau R + (1/sigma^2) diag(n_i)`; the joint log-density depends on phi through shared_data. ~60x faster than a NUTS-only joint workaround. Use Half-Normal sigma prior (NOT Jeffreys) -- ICAR can absorb all variance, Half-Normal pushes back at sigma -> 0. See `examples/ICARSpatialGMRF.cpp`. |
| **ICAR / CAR / RW1 / RW2 sparse-precision random effect** + **non-Gaussian** observation (Poisson / Bernoulli / NB) | Improper prior on the latent (sum-to-zero needed for ICAR-style) + (Intercept, mean latent) ridge + likelihood-induced extra curvature | **Hybrid composite**: **`gmrf_whitened_ess_block`** over the latent (Murray 2010 ESS on the implicit GMRF prior via Rue 2001 sparse-Cholesky backsolve; sum-to-zero preserved by ESS rotation linearity) + ONE `joint_nuts_block` over the hyperparameters (intercept REAL, precision `kappa` POSITIVE, any non-spatial random effect scales POSITIVE); its log-density includes log p(x \| kappa) = 0.5 rank(Q_base) log kappa - 0.5 kappa x'Q_base x (`Q = kappa * Q_base`), and x is in its `declare_dependencies` list (the elliptical step accepts on log_lik alone). User supplies `Q_fn(ctx) -> arma::sp_mat` and `log_lik(x, ctx) -> double` (the user's observation log-density evaluated at the proposed latent). See `block_catalogue/index.md` `gmrf_whitened_ess_block` section for the example recipe and verified convergence budgets at N=16 / N=64. |
| **Hidden discrete latent** (HMM / Ising / Potts / MRF on graph) **+ Normal emission** (Gaussian observation per latent class, possibly with per-class sigma_k) | Low for emission params given z (conjugate); High for z under spatial / sequential prior | **Hybrid composite**: specialized prior block for z (`hmm_block` for HMM, `binary_gibbs_block` for binary Ising/MRF, `categorical_gibbs_block` for K-state Potts) + `cluster_atom_block` for per-class `(mu_k, sigma_k)` by default (`normal_gamma_cluster_gibbs_block` only on an exact Normal-Gamma match; treat z as the cluster partition; `hmm_block` / `binary_gibbs_block` / `ising_cluster_block` labels are 0-based, so for those publish z + 1 under a refresher key and point `z_key`, the counts refresher and the atom log-density to it). Label switching handled via post-hoc sort in runner. AVOID (not recommended) a `joint_nuts_block` with a `delta > 0` ordering constraint here -- NUTS dual-averaging interacts badly with slow-mixing z and can bias the posterior for (mu_k, sigma_k). |
| **BNP mixture (Dirichlet Process / Pitman-Yor) -- unknown number of components K** | **Allocation z is discrete; pi is a stick-breaking simplex (correlated by construction); the per-cluster atoms may or may not be conjugate -- CHECK, do not assume** | **Truncated SBP (Ishwaran-James 2001)**: `categorical_gibbs_block` (z) + `stick_breaking_block` (pi, with DP or PY a_fn / b_fn) + **`cluster_atom_block` for the atoms BY DEFAULT** (swap in `normal_gamma_cluster_gibbs_block` (mu, lambda diagonal Normal-Gamma) only on an EXACT conjugate match) + `univariate_slice_sampling_block` on log(alpha) (a scalar in its own block; the DP/PY examples all do this) + `stick_label_swap_block` as the last child (it rewrites `z` and the atom keys, so with `cluster_atom_block` list the atom keys in the atom block's `declare_dependencies`; see both cards). While a block that owns `z`, the atom keys, `pi` or `stick_V` is frozen (whole or one of its keys), `step()` of the shipped DP / PY / DPGamma wrappers first sets each frozen block to its shared value (`set_current`) and, unless the label-swap block is already frozen, freezes it with zero accepted moves for those sweeps and unfreezes it afterwards (`hold_label_swap_()` in `examples/DPGaussianMixture.cpp`). Without this hold the label-swap move changes the values of a frozen block during `step()`, a validator #26 (c) FAIL. **If the per-component prior is NOT Normal-Gamma (or NIW), the cluster-atom step is `cluster_atom_block`, NOT a `joint_nuts_block` over all K components** -- see the note below the table. For alpha as a derived function of other parameters, register a `register_refresher("alpha", ...)`. CRP-marginal Neal Alg 2/8 NOT shipped; Jain-Neal split-merge is `split_merge_block` (row below). See `examples/DPGaussianMixture.cpp` / `examples/PYGaussianMixture.cpp` / `examples/DPGaussianMixture_DerivedAlpha.cpp`. **Caveat**: DP truncated SBP intrinsically over-clusters on well-separated fixtures (see the DP block notes in `block_catalogue/index.md`). When K is known, prefer the finite-K wrapper below. |
| **Finite-K Gaussian mixture (K known)** | Allocation z discrete; pi Dirichlet conjugate; the per-cluster atoms may or may not be conjugate -- CHECK, do not assume | `categorical_gibbs_block` (z) + `dirichlet_gibbs_block` (pi, posterior alpha/K + counts) + `cluster_atom_block` for the atoms BY DEFAULT (swap in `normal_gamma_cluster_gibbs_block` (mu, lambda diagonal) only on an EXACT conjugate match). K and alpha are CONSTRUCTOR ARGS. See `examples/FiniteGaussianMixture.cpp`. **Recovers truth mu within 0.21 sigma on the same fixture where DP over-clusters** -- use this when K is known via domain knowledge or model selection. |
| **DPMM with split-merge acceleration (mode-escape via Jain-Neal 2004)** | Cluster partition has slow single-i Gibbs mixing | Add `split_merge_block` as a child AFTER `categorical_gibbs_block` in any DPMM composite (DP / PY / Finite). Both write to `z`; composite allows multi-children writing the same key. List `z` in the split_merge block's `declare_dependencies`, and call `declare_invalidates(<split_merge name>, {"cluster_counts"})` and `declare_shared_history("z")` (recipe in `block_catalogue/split_merge_block.md`). See `block_catalogue/index.md` `split_merge_block` Sec. for details and acceptance asymmetry note. |
| Independent prior branches with no shared latent (e.g. two disjoint submodels) | Low | modular per parameter |

### Decision procedure

1. Use a **specialized shipped block** when it GENUINELY applies (BART,
   genbart, PG, Dirichlet / categorical conjugate, ESS for latent
   Gaussian, GMRF, celerite for 1-D GP, ...). These win on EFFICIENCY
   (and are correct-by-construction). Never force a poorly-matching one.
2. For recognized High-coupling patterns in the table above, group the
   parameters into ONE `joint_nuts_block`.
3. **All remaining continuous parameters -> ONE `joint_nuts_block` over a
   hand-written joint log-density. This is the DEFAULT.** Do NOT fragment
   a coupled model into separate `nuts_block`s, and do NOT contort it to
   fit a built-in block.
4. A **SCALAR** parameter broken out into its own block takes
   `univariate_slice_sampling_block` -- see codegen_priors.md Sec.2b.1.
5. A standalone `nuts_block` is the **LOW-priority** fallback and only
   for a MULTI-dimensional group: a post-NCR funnel branch, or
   deliberate isolation.
5. **Structural gap (`codegen_priors.md Sec.2c` Exception 4):** if -- judged
   at generation time -- no block fits AND NUTS is structurally
   inapplicable (e.g. a bespoke tree ensemble, a novel trans-dimensional
   move), author a custom block/sampler with the plain-language
   "// Sampling note: ..." comment (the Exception-4 justification goes in
   the L2 verdict table). Last resort; never a runtime swap.

### Mixture-component parameters: `cluster_atom_block` is the DEFAULT

A mixture with explicit allocations `z` has a cluster-ATOM step, and it is its
own decision. Given `z` the components are conditionally independent (Ishwaran
& James 2001 blocked Gibbs step (a), Eq. 18).

**Start at `cluster_atom_block` and stay there unless the per-component prior
is an EXACT conjugate match to one of the two specialised blocks.** It accepts
any prior and any component density, so it is always a valid answer; the
conjugate blocks are the optimisation, not the baseline.

| per-component prior | block |
|---|---|
| **anything -- THE DEFAULT** | **`cluster_atom_block`** |
| EXACTLY diagonal Normal-Gamma | `normal_gamma_cluster_gibbs_block` (exact) |
| EXACTLY Normal-Inverse-Wishart | `niw_cluster_gibbs_block` (exact) |

"Exactly" means the prior IS that conjugate pair, not merely close to it. A
Normal location with an independent half-Normal / half-Cauchy / log-Normal
scale is NOT Normal-Gamma -- it takes the default.

**Never sweep the component parameters into one `joint_nuts_block` over all K
of them.** That is the reflex when no conjugate block matches, and it is the
failure this default exists to prevent: a truncated mixture keeps most components EMPTY,
an empty component's conditional is its PRIOR (one to two orders of magnitude
wider than an occupied one's), and which components are empty changes every
sweep as `z` moves. One trajectory has one step size, it must be frozen after
warmup to stay valid (Check #20), and it cannot track that. Measured on a
truncated-DP mixture (K = 10, 20 datasets, 20k+20k), the fraction of sweeps in
which the location vector did not move AT ALL: one joint block **74%**,
per-component NUTS **15%**, `cluster_atom_block` **0%**; median cross-chain
rank R-hat 1.1018 / 1.0866 / 1.0018.

### Coupling outside the table (no Sec.4a match)

When Sec.4a lists no matching pattern, the DEFAULT is still ONE
`joint_nuts_block` over a hand-written joint log-density for the coupled
/ unclaimed continuous parameters. You do NOT need to recognize a named
model class to justify joint -- writing the model's own log-density is
the point. Just satisfy the correctness checklist below.

**The general principle.** Identify whether the likelihood, as written,
makes two (or more) parameters jointly identifiable but each
individually weakly identified -- i.e., the data constrains some
function `g(theta_i, theta_j, ...)` more tightly than it constrains
the individual parameters. When this holds, the posterior is correlated
regardless of prior anchoring, and joint sampling may be warranted. Any
structural argument tracing back to this property counts.

**Non-exhaustive examples** of common likelihood-level patterns that
produce posterior correlation. These are illustrations of the kind of
structural argument expected, **not an enumeration**:

1. **Linear-combination invariance.** The likelihood depends on
   `(theta_i + theta_j)` or `(theta_i - theta_j)` but not strongly on
   either alone -- the data constrains the combination more tightly than
   the individuals.
2. **Multiplicative coupling.** The likelihood enters as a product
   `f(theta_i * theta_j)` (or `f(theta_i / theta_j)`) and is only weakly
   affected by holding the product fixed while varying the factors.
3. **Shared-role-in-derived-quantity.** Two parameters appear inside
   the same internal quantity (a variance, a mean, a scale, a
   probability) and the observable contribution of that quantity is
   what the data informs.
4. **Cancellation in a recurrence.** In any time-iterated or recursive
   expression involving past states / errors / values, two coefficients
   applied at different positions can produce a near-zero net effect
   over many steps, leaving them only weakly identified relative to each
   other.
5. **Explicit reparameterization invariance.** There exists a
   transformation `T(theta_i, theta_j) -> (theta_i', theta_j')` such
   that the likelihood is invariant up to data-scale anchoring (prior
   pulls them apart, but data does not).

**Other structural arguments are equally valid** as long as they trace
back to the likelihood as written. **Do not invoke a coupling pattern
by recognizing the model's name** -- that argument is not portable
across novel models the catalogue hasn't seen.

Joint NUTS IS the default for coupled / unclaimed continuous parameters.
The list below is the **correctness checklist you MUST satisfy when
hand-writing the joint log-density** (enforced by Check #11 / #24 / #12)
-- it is not a reason to fall back to modular.

### Joint NUTS correctness checklist (satisfy when writing a joint log-density)

Writing the joint log-posterior by hand concentrates the **semantic-bug
surface** into one function. Verify each item (the validator enforces
them):

1. **Missing prior term.** A joint log-posterior over
   `(theta_1, ..., theta_k)` must include `log p(theta_i)` for EVERY
   `i`. Forget one and the sampler silently targets a different
   posterior. Modular keeps each prior local to its block's lambda, so
   the failure mode does not exist.
2. **Double-counted Jacobian.** The block adds
   `+log|d theta_natural / d theta_unc|` for each constrained slice
   (positive, simplex, correlation); the joint log-density must not add
   it again (Check #11.3).
3. **Gradient bugs.** A single k-dim gradient is harder to verify by
   inspection than `k` individual 1-D gradients. Off-by-one, sign, and
   chain-rule errors are common.
4. **Initial-value compatibility.** All `k` parameters must
   simultaneously be in valid support; modular blocks each have local
   init checks.
5. **Identity-metric joint NUTS still struggles on tilted ridges.**
   Joint NUTS makes correlated proposals only via the gradient
   direction; severely anisotropic geometries need a dense metric
   (Check #18). Enable it on `joint_nuts_block` with
   `cfg.use_dense_metric = true`.

### Writing the joint log-density (mandatory checks)

`joint_nuts_block` is the default; when you write its log-density you MUST:

- (a) State the coupling / model structure in one sentence (header
  comment).
- (b) Include ALL prior terms and NO Jacobian terms (the config declares
  each constrained slice's kind, and the block adds its log|J|), and verify by
  inspection (count `log p` terms = number of parameters). Check #11
  audits this.
- (c) Either identity metric is geometrically acceptable, OR
  reparameterize and set `cfg.use_dense_metric = true` with
  a Check #18 justification.

(b) is mandatory and is NOT a reason to fragment a coupled model into
modular blocks -- it is the same prior / Jacobian content you would need
either way. A standalone `nuts_block` is fine only for a genuinely
separable MULTI-dimensional group (the low-priority fallback); a separable
SCALAR takes `univariate_slice_sampling_block`.

Document in the header comment:

- If shipping joint (the default), write the plain-language NOTE defined
  in Sec.4a: `// NOTE: <names> are sampled jointly with NUTS -- they are
  tightly coupled through the likelihood, and joint updates mix better
  than one-at-a-time updates.` (The subset / metric / verified-terms
  bookkeeping goes in the L2 verdict table, not the delivered file.)
- If shipping a standalone modular `nuts_block` (fallback), write:
  `// NOTE: <param> is sampled on its own -- it is separable from the
  rest because <plain reason>.`

### Label switching: prefer post-hoc; in-sampler constraints are a discouraged fallback

Label switching (the symmetry between exchangeable component labels in
mixture / clustering / discrete-allocation models) should PREFERABLY be
resolved **POST-HOC in the runner**, with convergence judged on
label-invariant (order-statistic) R-hat, i.e. a per-draw sort of the
exchangeable keys as `order_components = TRUE` does (the Stephens 2000 +
Hungarian recipe in `label_switching.md` depends on pooled reference draws
and a DGP truth). The generator writes two vectors in the runner from the
composite, both empty for a model without exchangeable components:
`EXCHANGEABLE_KEYS`, the history keys whose columns are exchangeable
component slots (mixture / DP / PY component atoms, weights and sticks,
e.g. `mu`, `lambda` / `sigma` / `shape` / `rate` per component, `pi`,
`stick_V`; HMM per-state parameters; LDA `theta` and `phi`), and
`UNGATED_KEYS`, the history keys left out of the R2 gate (per-observation
allocations `z`, LDA token `z`, label-swap accept counters). Before R-hat
and ESS in the R2 gate, each draw (row) of an `EXCHANGEABLE_KEYS` key is
replaced by its sorted values (`label_switching.md` Sec.2). Breaking label
switching inside the C++ sampler via a structural constraint -- such as:

- Ordered K-vector constraint on a labeled parameter (e.g.,
  `mu_1 < mu_2 < ... < mu_K`)
- Monotone reparameterization between labeled parameters
- Positive-cut (`delta > 0`) reparam intended to enforce a specific
  labeling

-- is a **NOT-RECOMMENDED fallback (discouraged, not forbidden)**. Such
constraints interact badly with slow-mixing discrete-allocation companion
blocks (per `system_design.md` Sec.11.2(b)): the chain mixes on the constrained
scale and L2 / single-chain diagnostics may pass, but the natural-scale
posterior can be silently biased (invisible to R-hat / ESS but visible in
coverage and cross-implementation comparison). So reach for an in-sampler
constraint ONLY when a model genuinely cannot be resolved post-hoc -- some
models legitimately require it.

Choose your sampler (modular NUTS / joint NUTS / conjugate Gibbs / etc.)
based on Sec.4a + Sec.4b purely from coupling / conjugacy / efficiency
considerations -- independent of the label-switching question; prefer handling
label switching downstream in the runner.

### Note the joint sampling choice (plain language, no validator talk)

Whenever the generated sampler uses `joint_nuts_block`, add a short
comment at the top of the `.cpp` and in the delivered example stating
WHICH parameters are sampled jointly and WHY, in words the
non-programmer audience can read:

```
# NOTE: <names> are sampled jointly with NUTS -- they are tightly
# coupled through the likelihood, and joint updates mix better than
# one-at-a-time updates.
```

Do NOT emit validator jargon into delivered files: no "semantic-bug
surface", no "modular NUTS" comparisons, no "verify with Check #11"
instructions. That risk assessment is aimed at YOU, the generating
agent -- Check #11 (slicing, prior completeness, Jacobian, write-back
offsets) is checked by the validator at L2 and has already PASSED by the time any file
is delivered; telling the user to go verify it is stale the moment
they read it, and warning them their sampler is "higher bug surface"
undermines the system's own default choice. The internal pressure
stays internal: the joint-NUTS correctness checklist above + validator
Check #11.

### Post-run performance hint (in the R runner)

Report the run's timing at the end of the R runner, so a slow runner (e.g.
one that stayed modular as a fallback) is visible:

```r
n_sweeps_total <- 2L * (n_burnin + n_keep)
message(sprintf("[timing] %.1fs across %d sweeps (%.3fs / sweep)",
                total_wall_sec, n_sweeps_total,
                total_wall_sec / n_sweeps_total))
```

`total_wall_sec` is set in the R2 block of the runner (see
`codegen_r_runner.md` and `validator.md Sec.R2`). Do NOT sum per-chain
times (`c1$wall_sec + c2$wall_sec`) when the chains run in parallel --
that double-counts.

Do NOT call `ai4bayescode_perf_hint()`: it is deprecated. It asked the caller
to pass two numbers the run object already carries, and judged them against a
fixed 0.5s/sweep threshold that ignores the size of the model. If per-sweep
time looks high and the sampler has tightly-coupled continuous parameters
(additive linear mean, shift invariance, fixed+random effects sharing a mean),
the remedy is the same as it always was -- regenerate with `joint_nuts_block`
over the coupled parameters; see `examples/IRT1PL_joint.cpp`.

See `codegen_r_runner.md` for the full runner template (the helper is
emitted into the runner, not part of AI4BayesCode core).

### Metric choice: prefer the adapted DIAGONAL metric (full dense = last resort)

The step size is ALWAYS capped (`max_step_size = pi`, default), so a
low-curvature boundary (Beta/binomial near 0/1, an overdispersed start)
can no longer run the dual averaging into a frozen chain -- that freeze
guard is automatic and needs no flag.

For the METRIC of a joint block, the adapted DIAGONAL metric is the
recommended default (the Stan / NumPyro default; the robust middle
ground). Do NOT enable the FULL-DENSE metric speculatively -- it is a
known fragility (2026-05-01: 70% of sim1 replicates stuck while every
single-dataset gate passed; corroborated 2026-06-16 by an external
developer: dense froze sd=0 / ESS~2 while a diagonal/identity metric
mixed cleanly).

**Decision tree:**

1. **Reparameterize first.** Centered hierarchical -> non-center; funnel ->
   Betancourt non-centered; heavy-tailed positive -> log-transform;
   multiplicative noise -> additive log-space. Removes anisotropy at the
   model level.

2. **Use the adapted DIAGONAL metric** for any non-trivial joint block:
   `cfg.use_diagonal_metric = true` (keep `use_dense_metric = false`). It
   rescales each axis by its posterior SD (windowed Welford), fixing
   axis-aligned ill-conditioning -- positive params spanning orders of
   magnitude in scale, the common "one tight direction" case -- WITHOUT
   the full-dense path's fragility. Measured on SDs (1, 10, 100): the
   wide axis goes from ESS ~350 (identity, biased SD) to ESS ~6500
   (diagonal, correct SD). This is the recommended default for generated
   joint samplers. For a tiny, already-unit-scale block, the IDENTITY
   metric (`use_diagonal_metric = false`; step-size only, NOT diagonal)
   is fine and skips the 1000-iter windowed warmup (`GaussianLocationScale.cpp`,
   two unit-scale coordinates, is such a block). Do NOT emit a
   metric NOTE into the runner or example: "try the full-dense path
   (Check #18)" is homework the R user has NO lever to perform
   (use_dense_metric is a C++ generation-time config, and Check #18 is
   an internal validator item) -- the diagonal-vs-dense escalation is
   YOUR regeneration decision on the validator's report (Check #18;
   `validator.md` Sec.0.5), never a user-facing instruction.

3. **Enable dense metric only when** ONE of:
   - The user explicitly requests it after seeing diagonal R-hat
     failure;
   - A documented diagonal-failure case applies. FOUR are listed below;
     note that case 2 is a REPARAMETERIZE case, not a
     dense-justification one:
     1. GP banana ridge in heteroscedastic / hierarchical / multi-
        output GP per `codegen_priors.md Sec.2b` + `block_catalogue/index.md`
        "GP convergence troubleshooting ladder";
     2. **Centered hierarchical with G >= 3 groups inside a joint
        block** (e.g., `joint_nuts_block` over `(mu_u, u_1..u_G)`
        with `u_i ~ N(mu_u, tau)` directly, NOT
        `u_i = mu_u + tau * z_i`). This produces a (mu_u, u) ridge
        whose diagonal-metric step size collapses to the narrow
        per-axis width -- empirically observed to cause
        ESS_AI/ESS_Stan ratios of 1/100 to 1/500 even when rhat
        looks fine. **REQUIRED FIX is non-centered reparameterization**
        `u_i = mu_u + tau * z_i, z_i ~ N(0, 1)` which keeps diagonal
        sufficient. A centered scale-governed effect fails validator
        Check #24(a) unless a `// Sampling note: <reason>` line stating the
        data property (e.g. many observations per group) stands within the
        20 lines above the code that declares that level -- dense metric is
        NOT an accepted substitute for
        NCR (the funnel freezes under any static metric). This is therefore
        a "reparameterize" case, NOT a dense-justification case;
     3. **Multivariate hierarchical** (large `G*d`) per the Sec.4a coupling
        table row "Multivariate hierarchical", WHERE R2/R3 diagnostics show
        the diagonal metric is inadequate (measured, not gated on a fixed
        dimension threshold);
     4. **Reduced-rank basis smoothers -- spline / HSGP / ICAR**
        (`block_catalogue/reduced_rank_spline_spatial_patterns.md`).
        Adjacent bases have overlapping support, so the coefficients are
        correlated BY CONSTRUCTION and the coupling is off-diagonal --
        a per-axis metric cannot represent it. Measured on the shipped
        `BSplineRegression` example (13 params, 2 chains, 1500 + 2000):
        diagonal gives max rank R-hat 1.0288 and ess_ratio 0.0059 (at the
        0.005 escalation floor), dense gives 1.0017 and 0.3488 -- 59x the
        effective sample size AND 3.6x faster wall clock. START DENSE for
        this family; do not "start diagonal and escalate".
   - The model class is documented to require dense in
     `block_catalogue/index.md`.

   Enabling triggers Check #18, which requires:
   - inline plain-language `// Sampling note: ...` comment (no check number)
   - `dense_metric_pilot_iters >= max(2000, 100 * d)`
   - `n_warmup_first_call >= pilot_iters + 1000`
   - `dense_metric_adapt_iters >= 2000`

**Three-phase warmup (`cfg.use_three_phase_warmup`) -- OPT-IN extreme-cond
escalation (default OFF since 2026-06-20).** Single-pilot is the default and
recommended warmup for dense: a broad 31-model corpus showed single-pilot gives
5-23x higher keep-phase ESS/s than three-phase and converges across all realistic
cond (the earlier "3-phase is the dense default" was REVERTED). Set
`cfg.use_three_phase_warmup = true` ONLY for a documented extreme-cond bootstrap
failure -- a high-curvature / ridge-trapping target (sparse spatial / temporal
random effects on large grids, ICAR) where the single identity pilot's Welford
covariance is biased by transient trapping on a low-dim ridge AND single-pilot
dense still gives R-hat > 1.05 at production budget. Three-phase is Stan-style
windowed warmup: Phase I 75 iter (step-size only, identity mass), Phase II 5
expanding windows 25->50->100->200->500 (each resets Welford + updates mass; recursive
self-correction across windows fixes ridge trapping), Phase III 50 iter (final
step-size tune, frozen mass). Total 1000 warmup iter. It is SLOWER in keep-phase
for ordinary targets (its short Phase III + dual-averaging epsilon_bar lag
under-tune the step), so it is an escalation, not a default. HARD RULE: three-phase
requires the dense metric -- diagonal + three-phase is gated off (under-tunes the
step ~38x). NOTE (2026-06-20 flip validation): the shipped HSGP example's
three-phase path was actually BROKEN (R-hat 1.017) and single-pilot FIXED it
(1.0015, 6x ESS). See system_design.md Sec.13.

**Why not enable dense (or three-phase) speculatively:** dense metric is single-
shot Welford with no windowed self-correction; speculative dense fails silently in
30-70% of replicates while single-dataset 2-chain validators pass. The 2026-05-01
retrospective on a piecewise-trend time-series model showed every L2 (13/13) and L3
(4k+4k 2-chain R-hat < 1.005, BPV inside the pass band) gate passing while sim1 cross-
impl R-hat median was 2.0 with 70% replicates having `ess_bulk = NA` (chain stuck) --
the model was identifiable; the metric choice was the bug, and DIAGONAL recovered it.
The lever that catches this pre-ship: start diagonal + escalate on diagnostics
(Check #18); do not turn on dense or three-phase by guess.

**Existing examples to migrate:** any wrapper currently shipping
with `cfg.use_dense_metric = true` AND no Check #18 justification
must be retrofitted (add justification or flip to false) before
the next merge. Audit grep:
`grep -rn "use_dense_metric *= *true" examples/`.

---

## 5. File boilerplate (copy into every generated .cpp, without the two comment paragraphs addressed to you: "THIS HEADER IS WHAT THE USER READS ..." and "Rcpp only exists in the R build ...")

Every generated `.cpp` MUST begin with the project's GPL-3.0-or-later
license header (AI4BayesCode is distributed under GPL-3.0+ -- see
`LICENSE` at the repo root; any file linking against the vendored
BART kernel in `bart_pure_cpp/` inherits GPL regardless). Do NOT emit an
Apache-2.0 header; the core is no longer Apache.

Generated files are standalone -- they do not ship with a COPYING /
LICENSE file next to them, so the header must NOT point to "the repo
root". The SPDX identifier plus the gnu.org URL is the complete,
self-contained license reference.

```cpp
// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later; see https://www.gnu.org/licenses/gpl-3.0.html).
// ============================================================================
//  <ClassName>.cpp -- <one-line description of the model>
//
//  <2-4 line model description: likelihood, parameters, priors>
//
//  @example:R / @example:python  -- MANDATORY runnable DGP block(s) for the
//  chosen backend(s); see "Header @example block" below.
// ============================================================================
//
//  THIS HEADER IS WHAT THE USER READS. ai4bayescode_doc("<ClassName>") /
//  AI4BayesCode.doc("<ClassName>") prints the first ~18 lines of it verbatim,
//  so it must describe the MODEL and nothing else. Do NOT write:
//    - a changelog, version numbers, or dates ("v0.5", "2026-04-20")
//    - what an earlier attempt got wrong, or what is deferred to a later one
//    - internal vocabulary: tier labels, block numbers, validator check
//      numbers, or references to skills/*.md, which the reader cannot open
//    - instructions addressed to the code generator rather than to the reader
//      ("DO NOT copy this pattern")
//    - "rewrite of <this same file>" -- the reader has only this file
//  Anything of that kind belongs in a commit message, not in the header. If a
//  limitation genuinely affects how the model should be USED, state it as a
//  property of the model in plain terms, not as project history.

// [[Rcpp::depends(RcppArmadillo)]]
#ifndef MCMC_ENABLE_ARMA_WRAPPERS
# define MCMC_ENABLE_ARMA_WRAPPERS
#endif
#ifndef ARMA_DONT_USE_WRAPPER
# define ARMA_DONT_USE_WRAPPER
#endif
// Rcpp only exists in the R build. The standalone `int main()` demo that
// Sec.5's authoring order asks for FIRST is compiled without it, and the
// Python build has no Rcpp either -- so this include must be guarded. Every
// shipped example does exactly this.
#ifdef AI4BAYESCODE_RCPP_MODULE
#include <RcppArmadillo.h>
#else
#include <armadillo>
#endif
#include "AI4BayesCode/block_sampler.hpp"
#include "AI4BayesCode/shared_data.hpp"
#include "AI4BayesCode/nuts_block.hpp"
#include "AI4BayesCode/composite_block.hpp"
#include "AI4BayesCode/constraints.hpp"
#include "AI4BayesCode/backend_neutral.hpp"       // ai4b::stop / ai4b::warning / ai4b::warn_ignored_*_keys
#include "AI4BayesCode/kernel_control_mixin.hpp"  // freeze / unfreeze / get_frozen / clear_history + binding macros
#include "AI4BayesCode/rcpp_wrap.hpp"             // Sec.9 module declarations
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::nuts_block;
using AI4BayesCode::nuts_block_config;
namespace constraints = AI4BayesCode::constraints;
```

For BART blocks, also `#include "AI4BayesCode/bart_block.hpp"` (the BART
kernel is GPL-2.0-or-later upstream; this is a transitive dependency,
not an additional license obligation beyond the project's own
GPL-3.0+).  For joint NUTS blocks, also
`#include "AI4BayesCode/joint_nuts_block.hpp"`. For GP models, add the
relevant headers (`elliptical_slice_sampling_block.hpp`,
`celerite_gp_block.hpp`, `celerite_marginal_likelihood.hpp`,
`libgp_kernels_unity.h`, `univariate_slice_sampling_block.hpp`) as
needed. Put all log-density functions in an anonymous `namespace { }`.

### Header `@example` block (mandatory) -- runnable DGP for `doc()`

The header MUST carry a small, **runnable** example with a self-contained
data-generating process (DGP), tagged by language, placed at the END of the
top comment block (after the model description, before `// [[Rcpp::depends`).
`ai4bayescode_doc()` (R) / `AI4BayesCode.doc()` (Python) parse this and show it
as the copy-paste Example; if the block for the caller's language is absent,
`doc()` falls back to an auto-generated `new(...)` stub -- so a missing block
never breaks the card, it just degrades to the stub.

Format (every line is a `//` comment; `doc()` strips the `// ` prefix):

```cpp
// @example:R
//   library(AI4BayesCode)
//   set.seed(1); N <- 200
//   <DGP: simulate data VALID for THIS model's likelihood>
//   ai4bayescode_source("<ClassName>.cpp")   # compile+load; RELATIVE path ONLY
//   # ---- Everyday use: parallel chains + diagnosis ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(<ClassName>, <data args>,
//                          rng_seed = as.integer(seed), keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   ai4bayescode_diagnose(run$histories[[1]])
//   pred <- predict(run, list(<input> = <new values>), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                                           # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   # NAME every non-data argument. Only data is passed positionally; anything
//   # left out takes its C++ default.
//   m <- new(<ClassName>, <data args>, rng_seed = 7L, keep_history = TRUE)
//   m$step(2000); str(m$get_current())
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(1); N = 200
//   <DGP: the same simulation in numpy>
//   Mod = AI4BayesCode.source("<ClassName>.cpp")   # RELATIVE path ONLY
//   # ---- Everyday use: parallel chains + diagnosis ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.<ClassName>(<data args>, rng_seed=int(seed), keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000)
//   AI4BayesCode.diagnose(chains[0]["hist"])
//   pred = AI4BayesCode.predict(chains, {"<input>": <new values>}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                                      # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.<ClassName>(<data args>, rng_seed=7, keep_history=True)
//   m.step(2000); print(m.get_current())
// @example:end
```

Rules:

- **Emit ONLY the block(s) for the runtime backend chosen in Sec.1.** R -> just
  `@example:R`; Python -> just `@example:python`; Both R+Python -> both. (The
  shipped library examples carry both.)
- **The DGP must produce data VALID for the model's likelihood** -- Bernoulli
  outcomes in {0,1}, Poisson / NB counts as non-negative integers, a simplex
  that sums to 1, a connected graph for ICAR (node_idx + edges + N_nodes
  mutually consistent), design matrix and response with matching N, etc. A
  generic `rnorm` is correct ONLY for a Gaussian response. The whole point is
  copy-paste-runnable: it must actually run and return finite draws.
- **No trigonometric terms in the DGP of a BART-family model.** If the model
  contains a `bart_block` or `genbart_block`, the simulated mean, rate or
  coefficient function must not contain `sin`, `cos`, `tan` or another periodic
  function. A sum of piecewise-constant trees approximates a periodic function
  with many splits, so at the sample size and chain length of the example and
  the Layer-3 harness the recovery checks fail because of the DGP, not because
  of the sampler. Use continuous terms: piecewise-linear terms (`pmax(x1, 0)`),
  low-order polynomials (`x2^2`) and interactions (`x1 * x2`). A jump such as
  `2 * (x1 > 0)` slows the cross-chain mixing of the per-observation fit of a
  `genbart_block` near the jump. The rule covers the `@example` blocks, the
  `int main()` demo and the runner, which share this DGP.
- **Show prediction after `run_chains`**, with `pool = FALSE` written out and
  the first chain taken from the result, exactly as in the template:
  `pred <- predict(run, list(<input> = <new values>), pool = FALSE)` and
  `pred_chain1 <- pred[[1]]` (Python: `pool=False` and `pred[0]`). The keys
  are the model's declared data inputs (`get_dag()`), at new values from the
  same DGP (e.g. a held-out slice); a model with a `bart_block` /
  `genbart_block` / `softbart_block` child also passes `keep_tree = TRUE`
  (Python: `keep_tree=True`) in the factory and in the stateful `new()` /
  `Mod.<ClassName>()` of the Advanced block; a model without data inputs uses
  `predict(run, pool = FALSE)` (the training data). A model whose
  `predict_at()` returns nothing (a prior-only model) leaves these lines out.
- **Exchangeable components** (a model with a non-empty `EXCHANGEABLE_KEYS`,
  Sec.4a "Label switching"): before the `diagnose` line, add
  `print(ai4bayescode_rhat_summary(run, keys = c(<EXCHANGEABLE_KEYS>, <one-column keys>), order_components = TRUE))  # label-invariant (sorted per draw)`
  (Python: `print(AI4BayesCode.rhat_summary(chains, keys=[<EXCHANGEABLE_KEYS>, <one-column keys>], order_components=True))`),
  as the DP / PY mixture and LDA examples do; sorting leaves a one-column key
  unchanged, and a vector key outside `EXCHANGEABLE_KEYS` goes in a second call
  without `order_components`.
- **Keep it compact** (<= ~8 lines per backend besides the DGP and the two
  prediction lines) and **use the installed-package API
  with a RELATIVE path**: R -> `ai4bayescode_source("<ClassName>.cpp")`
  then `new(<ClassName>, ...)`; Python -> `Mod = AI4BayesCode.source("<ClassName>.cpp")`
  then `Mod.<ClassName>(...)`. The path is ALWAYS the relative
  `<ClassName>.cpp` -- **NEVER an absolute `/Users/...` path, NEVER
  `AI4BayesCode_path=`, NEVER a `source(".../AI4BayesCode_helpers.R")` runner line.**
  Absolute paths break on another machine or if the folder moves, and the
  `@example` `doc()` shows runs inside the installed package.
- **Single source of the DGP**: the toy data here is the SAME simulation the
  runner skill (`codegen_r_runner.md` / `codegen_python_runner.md`) uses for the
  Layer-3 harness -- write it once here; the runner copies it from the `.cpp`.

### Authoring order -- C++ demo FIRST, then the comment, then the runner

The example DGP has THREE views that must stay consistent; author them in this
order:

1. **C++ standalone demo first.** Write the `int main()` that simulates data
   from known parameters, fits the block, and checks recovery (the
   frontend-independent demo). This `int main()` is the **canonical DGP** -- the
   single source of truth for the example data. In a shipped library example it
   lives at the end of the file, guarded so it is active ONLY as a plain binary:

   ```cpp
   #if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
   #include <cstdio>
   int main() { /* simulate -> fit -> check recovery */ }
   #endif
   ```

2. **Then the `@example:<lang>` header comment(s)**, written from that
   same canonical DGP -- a compact copy that leads with
   `ai4bayescode_run_chains` / `AI4BayesCode.run_chains`. Author these
   WITH the .cpp, in this phase.
3. **The R / Python runner comes LATER**, in the runner-emission phase
   after the `.cpp` is written (`start.md` phase table), and it is run only
   by the validator after its L2 (`codegen.md` Sec.11 HARD ORDERING GATE).
   Do not write it here; it translates the same DGP a third time.

**Validation keeps all three in sync.** The runner copies its DGP FROM the
`.cpp`, never the reverse: the runner, the `int main()` demo and the `@example`
comment are three renderings of ONE DGP. Editing the `@example` block or the
demo is a `.cpp` edit, re-checked by a new validator from L1
(`validator.md` Sec.0.5). After L2, the validator's R1 confirms the `@example`
block(s) actually run, and (for library examples) R2 confirms
that two independent chains converge (rank-normalized R-hat); the embedded
block itself stays single-chain (the 2-chain convergence run is a validation
step, never shipped in the example).

### Joint NUTS log-density template (the default path; see Sec.4a)

When the coupling analysis triggers `joint_nuts_block`, write ONE joint
log-density function that takes the CONCATENATED vector and fills the
full gradient. The slicing convention must match the `sub_params`
order declared in the config.

```cpp
// Example: joint (theta, b) with layout [theta (N); b (J)]
double joint_theta_b_log_density(const arma::vec& theta_cat,
                                 const block_context& ctx,
                                 arma::vec* grad) {
    const std::size_t N = /* ... from ctx or captured ... */;
    const std::size_t J = /* ... from ctx or captured ... */;
    if (theta_cat.n_elem != N + J) {
        ai4b::stop("joint log-density: theta_cat has length " +
                   std::to_string(theta_cat.n_elem) + ", expected N + J");  // dimension assert
    }
    auto theta = theta_cat.subvec(0,     N - 1);        // layout: [theta (N); b (J)]
    auto b     = theta_cat.subvec(N, N + J - 1);

    double lp = 0.0;
    if (grad) { grad->set_size(N + J); grad->zeros(); }

    // (1) every sub-param's prior contributes
    // (2) all entries on REAL scale (no mixed scales)
    // (3) identity transform -> no Jacobian
    // (4) likelihood: write d/dtheta_i to grad[i],
    //     write d/db_j to grad[N + j]
    // (5) compute likelihood and gradient via BLAS per Sec.6.1; the slice
    //     convention in (4) applies to where the gradient is ASSIGNED,
    //     NOT to how it's computed. See Sec.6.1 "Joint case" for the
    //     canonical (regular BLAS slice + irregular gather/scatter)
    //     pattern.

    if (!std::isfinite(lp)) return -std::numeric_limits<double>::infinity();
    return lp;
}

// Assembly inside constructor:
joint_nuts_block_config cfg;
cfg.name = "theta_b_joint";                        // block name, not parameter name
cfg.sub_params.push_back({ "theta", N });          // offsets [0, N)
cfg.sub_params.push_back({ "b",     J });          // offsets [N, N+J)
cfg.initial_cat = arma::join_cols(theta_init, b_init);
cfg.log_density_grad = &joint_theta_b_log_density;
cfg.n_warmup_first_call = 1000;                    // joint blocks need more runway
impl_->add_child(std::make_unique<joint_nuts_block>(std::move(cfg)));
```

The `declare_dependencies` call is keyed by the **block name**, not by
individual sub-parameter names:

```cpp
impl_->data().declare_dependencies(
    "theta_b_joint", {"Y", "M", "sigma_b"});  // block name, union of sub-param reads
```

Sub-parameter names (`theta`, `b`, ...) appear in shared_data as
individual keys automatically -- the joint block writes each slice back
to its own key via `current_named_outputs()`.

**Every `*_key` you set must appear in that block's dependency list.** A
block's optional terms (`offset_key`, `entry_time_key`, `sigma_key`,
`y_key`, `n_key`, ...) take the empty string to mean "not used in this
model". Naming a key and then omitting it from `declare_dependencies`
throws at the first `step()` that reads it, with the key and the fix in the
message --
it used to be silently ignored, which dropped the term from the
conditional and produced a wrong posterior that passed every convergence
check. Set the key and declare it in the same edit.

**Hard rules for joint_nuts_block:**
- Every sub-parameter name must be unique within the block AND must be
  the same name downstream blocks read via `declare_dependencies`.
- The slicing order in the log-density MUST match the `sub_params`
  order in the config. Document the layout in a comment above the
  log-density function (validator Check #11.1).
- Per-slice constraints are supported directly -- each sub-parameter
  may declare its own constraint (REAL / POSITIVE / SIMPLEX /
  CHOLESKY_CORR / COV_MATRIX / ...) and the block applies the
  transform + log|Jacobian| internally. Mixing constraint types within
  a single block is fine; you do NOT need to split a positive / simplex
  parameter into a separate `nuts_block`.
- In the `.cpp` header and the delivered example, add the
  plain-language joint-sampling NOTE from Sec.4a: which parameters are
  sampled jointly and why. NO check number, no "requires Check #11" --
  Check #11 is checked by the validator at L2 and has already passed by delivery.

---

## 6. Log-density lambda template

```cpp
cfg.log_density_grad =
    [](const arma::vec& theta_unc, const block_context& ctx,
       arma::vec* grad) {
        return constraints::<KIND>::wrap(
            theta_unc, grad,
            [&](const arma::vec& theta_nat, arma::vec* grad_nat) -> double {
                // AI-WRITTEN: natural-scale log p + gradient
                // Read from ctx. Write lp and *grad_nat.
                // DO NOT include Jacobian. DO NOT touch theta_unc.
                return lp;
            });
    };
```

---

## 6.1 Vectorized gradient computation -- armadillo / BLAS (mandatory for GLMs)

The natural-scale log-density inside the `wrap(...)` lambda **MUST** be
written using armadillo's high-level matrix / vector operators rather
than nested `for` loops over `(i, j)` index pairs. armadillo's `*`, `.t()`,
`solve(...)`, `chol(...)`, `dot(...)` operators dispatch to the linked
BLAS / LAPACK (Apple Accelerate on macOS, OpenBLAS / MKL elsewhere),
which is 10-50x faster than a hand-rolled scalar inner loop on the
exact same math.

The cost of a slow gradient is multiplicative across the whole MCMC:
each NUTS step makes O(10-100) gradient calls. A 10x slow gradient =
10x slow chain. Concrete observed gap on a small (N=80, p=7)
Bernoulli logistic regression: scalar-loop AI 45.9s vs Stan
`bernoulli_logit_glm` 4.2s, an 11x gap that is entirely from this rule
being violated.

### Storage rule

Pre-store the design matrix and any token / observation index arrays
in `shared_data` (a matrix as its column-major `arma::vec`, the only
stored type) once, in the constructor, under the model's own name.
Do NOT index that flat vector element by element in the log-density.

```cpp
// In constructor -- once, at construction:
impl_->data().set("X", arma::vectorise(X));   // column-major flat (N*p)
impl_->data().set("y", y);                    // arma::vec (N)

// In the log-density lambda -- a zero-copy view of the flat X:
const arma::vec& X_flat = ctx.at("X");
const arma::mat X(const_cast<double*>(X_flat.memptr()),
                  N, p, /*copy_aux=*/false, /*strict=*/true);
const arma::vec& y = ctx.at("y");

arma::vec eta = X * theta_nat;            // (N x p)(p x 1) = (N x 1) -- BLAS gemv
```

`block_context` has no `at_mat()`; `ctx.at("X")` returns the flat
`arma::vec`, so reconstruct a non-owning mat **once** at the top of the
lambda (zero copy):

```cpp
// The KEY is the model's own variable name -- "X", never "X_flat" or
// "X_mat_flat". Flattening is how a matrix travels through state_map; it is
// not something the user should have to know. `X_flat` below is a LOCAL
// name for the flat view, which is fine.
const arma::vec& X_flat = ctx.at("X");
const arma::mat X(const_cast<double*>(X_flat.memptr()),
                  N, p, /*copy_aux=*/false, /*strict=*/true);
arma::vec eta = X * theta_nat;            // BLAS gemv from here on
```

(`const_cast` is safe because `strict=true` makes the mat read-only.)

### Dimension comment rule

Every BLAS expression in the log-density MUST be annotated with the
shape of each operand and the result. This forces the AI to compute
dimensions before writing, and gives the human reviewer a one-second
sanity check:

```cpp
arma::vec eta   = X * theta_nat;          // (N x p)(p x 1) = (N x 1)
arma::vec p_hat = 1.0 / (1.0 + arma::exp(-eta));   // (N x 1) elementwise
double    lp    = arma::dot(y, eta) - arma::accu(arma::log1p(arma::exp(eta)));
                                          //  scalar - scalar = scalar
if (grad_nat) {
    *grad_nat = X.t() * (y - p_hat);      // (p x N)(N x 1) = (p x 1)
}
```

If a line lacks a dimension comment, the AI is operating without
verifying its shape contract -- a leading source of silent gradient
bugs. This is enforced as part of Check #12 review (the dimension
comments must be present and correct).

### Per-observation-family templates

Use these as starting points; substitute the right `theta_nat`
slicing and the model's prior contribution. Every line is annotated
with shapes. All three patterns achieve Stan-tier per-iteration speed
for typical GLM dimensions (N <= 10^4, p <= 10^2).

#### Bernoulli logistic regression

```cpp
// y in {0, 1}^N, X is N x p, theta_nat = beta (p x 1)
const arma::vec& X_flat = ctx.at("X");    // (N*p) column-major, pre-stored
const arma::mat X(const_cast<double*>(X_flat.memptr()),
                  N, p, /*copy_aux=*/false, /*strict=*/true);   // (N x p) view
const arma::vec& y = ctx.at("y");         // (N x 1)

arma::vec eta = X * theta_nat;            // (N x p)(p x 1) = (N x 1)
// log p(y) = sum_i [ y_i eta_i - log(1 + exp(eta_i)) ]
//          = dot(y, eta) - accu(log1p(exp(eta)))
double lp = arma::dot(y, eta);
for (auto& e : eta) lp -= (e > 0
        ? e + std::log1p(std::exp(-e))     // numerically stable softplus
        : std::log1p(std::exp(e)));

if (grad_nat) {
    arma::vec p_hat = 1.0 / (1.0 + arma::exp(-eta));   // (N x 1)
    *grad_nat = X.t() * (y - p_hat);      // (p x N)(N x 1) = (p x 1)
}
```

#### Gaussian regression (known sigma)

```cpp
// y, X, theta_nat = beta. sigma scalar from ctx.
arma::vec eta  = X * theta_nat;            // (N x 1)
arma::vec res  = y - eta;                   // (N x 1)
double inv_s2  = 1.0 / (sigma * sigma);
double lp      = -0.5 * arma::dot(res, res) * inv_s2 - N * std::log(sigma);
if (grad_nat) {
    *grad_nat = X.t() * res * inv_s2;       // (p x 1)
}
```

#### Poisson log-regression

```cpp
// y in N_0^N (counts), eta = log rate, theta_nat = beta
arma::vec eta = X * theta_nat;              // (N x 1)
arma::vec mu  = arma::exp(eta);             // (N x 1)
double lp     = arma::dot(y, eta) - arma::accu(mu);   // -sum(lgamma(y+1)) is constant; drop
if (grad_nat) {
    *grad_nat = X.t() * (y - mu);           // (p x 1)
}
```

#### Gaussian likelihood with sigma sampled

When sigma is also a parameter (gradient w.r.t. sigma), add the sigma
contribution; X * theta_nat etc. are the same.

```cpp
arma::vec eta = X * beta_nat;               // (N x 1)
arma::vec res = y - eta;                    // (N x 1)
double sse    = arma::dot(res, res);        // scalar
double lp     = -0.5 * sse / (sigma * sigma) - N * std::log(sigma);
if (grad_beta)  *grad_beta  = X.t() * res / (sigma * sigma);   // (p x 1)
if (grad_sigma) *grad_sigma = -static_cast<double>(N) / sigma + sse / std::pow(sigma, 3);
```

#### Joint case (`joint_nuts_block`)

In a joint log-density the gradient is a CONCATENATED vector -- the
slice convention from Check #11.1 says where each piece is written,
NOT how it is computed. Compute via BLAS, then assign into the
appropriate slice. Use scalar loops ONLY for irregular gather /
scatter (e.g., random-effects indexed by a per-observation group ID).

Canonical pattern -- joint `(alpha, beta, u)` for a hierarchical
linear model with `g_idx[n]  in  {0..G-1}` mapping observation n to
its group, `theta_cat = [alpha (1); beta (p); u (G)]`:

```cpp
// Slice the concatenated vector -- must match the sub_params order.
const double alpha = theta_cat[0];
auto beta = theta_cat.subvec(1,         1 + p - 1);
auto u    = theta_cat.subvec(1 + p, 1 + p + G - 1);

// Irregular gather: u_n[i] = u[g_idx[i]]. Scalar loop is correct.
arma::vec u_n(N);
for (std::size_t n = 0; n < N; ++n) {
    u_n[n] = u[static_cast<std::size_t>(g_idx[n])];
}

// Linear predictor and residual via BLAS.
arma::vec mu  = alpha + X * arma::vec(beta) + u_n;       // (N x p)(p x 1) + (N x 1)
arma::vec res = y - mu;                                  // (N x 1)
double lp     = -0.5 * arma::dot(res, res) / sigma2;     // scalar

if (grad) {
    arma::vec g_mu = res / sigma2;                       // (N x 1)
    (*grad)[0]                  += arma::accu(g_mu);     // alpha slice -- sum
    grad->subvec(1, 1 + p - 1)  += X.t() * g_mu;         // beta slice -- BLAS gemv
    // Irregular scatter into u slice. Scalar loop is correct.
    for (std::size_t n = 0; n < N; ++n) {
        (*grad)[1 + p + static_cast<std::size_t>(g_idx[n])] += g_mu[n];
    }
}
```

Two anti-patterns this rules out: (i) a nested `for (i) for (j)`
over `X_flat[i + j * N] * beta[j]` to compute `X * beta` -- replace
with `X * arma::vec(beta)`; (ii) a scalar accumulation of
`grad[1 + j] += g_mu[i] * X_flat[i + j * N]` to scatter the beta
gradient -- replace with `grad->subvec(1, 1 + p - 1) += X.t() * g_mu`.

### What NOT to write

```cpp
// ANTI-PATTERN -- DO NOT EMIT THIS
for (size_t i = 0; i < N; ++i) {
    double eta_i = 0.0;
    for (size_t j = 0; j < p; ++j) eta_i += X_flat[i + j * N] * theta_nat[j];
    lp += y[i] * eta_i - softplus(eta_i);
    double resid = y[i] - sigmoid(eta_i);
    for (size_t j = 0; j < p; ++j) (*grad_nat)[j] += resid * X_flat[i + j * N];
}
```

Two scalar inner loops over `j` per observation. No SIMD, no BLAS,
no cache blocking. ~10-50x slower than the `X * theta_nat` /
`X.t() * (y - p)` two-line equivalent.

### Elementwise helper functions -- armadillo expressions, NOT scalar loops in disguise

A second anti-pattern that silently undoes the BLAS gain: writing
helper functions like `softplus_vec`, `sigmoid_vec`, `inv_logit_vec`
as a `for` loop inside a `arma::vec`-returning wrapper. The function
LOOKS vectorized from the outside but is fully scalar inside.

```cpp
// ANTI-PATTERN -- DO NOT EMIT THIS
inline arma::vec sigmoid_vec(const arma::vec& z) {
    arma::vec out(z.n_elem);                             // heap alloc
    for (std::size_t i = 0; i < z.n_elem; ++i) {         // scalar loop
        out[i] = (z[i] >= 0.0)
            ? 1.0 / (1.0 + std::exp(-z[i]))
            : std::exp(z[i]) / (1.0 + std::exp(z[i]));
    }
    return out;
}
```

Two costs: (a) the inner loop is scalar (no SIMD); (b) every call
allocates a fresh `arma::vec out(N)` (heap allocation, ~50-100ns
overhead each). Each gradient evaluation typically calls these
helpers 2-4 times, so 2-4 heap allocations per call. Across 40k
NUTS iterations x ~500 leapfrog steps that's tens of millions of
allocations -- measurable slowdown.

Use armadillo's elementwise primitives instead. Each operator
(`arma::exp`, `arma::log1p`, `arma::abs`, `arma::clamp`, scalar
arithmetic on vec) is implemented as a SIMD-vectorized expression
template. The whole expression evaluates lazily with ONE allocation
of the final result.

```cpp
// PREFERRED -- armadillo expression, lazy evaluation, SIMD
inline arma::vec sigmoid_arma(const arma::vec& z) {
    return 1.0 / (1.0 + arma::exp(-z));                  // 1 alloc, SIMD
}

inline arma::vec softplus_arma(const arma::vec& z) {
    // log(1 + exp(z)) numerically stable: |z| + log1p(exp(-|z|)) for z<=0,
    // z + log1p(exp(-z)) for z>0 -- combine via abs:
    arma::vec az = arma::abs(z);                         // 1 alloc
    return arma::log1p(arma::exp(-az))                   // expression, 1 alloc total
         + arma::clamp(z, 0.0, arma::datum::inf);
}

// log_inv_logit and log1m_inv_logit (numerically stable):
inline arma::vec log_inv_logit_arma(const arma::vec& z) {
    return -softplus_arma(-z);                           // log(sigma(z))
}
```

Even simpler -- when the helper is called once and the result is used
once, INLINE the expression directly in the log-density to skip the
function-call boundary entirely:

```cpp
arma::vec eta = X * theta_nat;
arma::vec p_hat = 1.0 / (1.0 + arma::exp(-eta));         // sigmoid inline
double lp = arma::dot(y, eta) - arma::accu(arma::log1p(arma::exp(-arma::abs(eta))))
           - arma::accu(arma::clamp(eta, 0.0, arma::datum::inf));   // softplus inline
if (grad_nat) *grad_nat = X.t() * (y - p_hat);
```

### Log-densities: stay stable in the DEGENERATE LIMIT

A weakly-identified param with a flat limit (NegBin kappa->inf = Poisson; t nu->inf
= Normal) lets a chain wander up that tail; if the closed form subtracts two huge
intermediates there, catastrophic cancellation -> garbage lp/grad -> the chain
FREEZES (sd->0, one dead chain). Passes a nominal-point Check #12, dies only on
weakly-identified data. Keep every term BOUNDED in the limit. NegBin y~NB(mu,kappa):
naive `kappa*log(kappa)-(y+kappa)*log(kappa+mu)` (two ~1e70 terms -> O(mu)) = noise.
Stable (same density):

```cpp
double s = 0.0;                    // = lgamma(y+kappa)-lgamma(kappa)-y*log(kappa+mu)
for (int i = 0; i < y_int; ++i) s += std::log1p((double(i) - mu) / (kappa + mu));
double lp = s - lgamma(y + 1.0) + y*std::log(mu) - kappa*std::log1p(mu / kappa);
// d lp/d kappa (lik) = sum_{i<y} 1/(kappa+i) - log1p(mu/kappa) + (mu-y)/(kappa+mu)
```

Prefer log1p/log1mexp, an lgamma-diff as a Pochhammer sum. Do NOT clamp the param
to "fix" it -- a clamp truncates the posterior = bias.

### Why this isn't dangerous (despite "BLAS feels risky")

Three reasons the BLAS form is at least as safe as the loop form for
AI-generated code:

1. **Dimension errors are LOUD with armadillo, SILENT with loops.**
   `X * theta_nat` where `X.n_cols != theta_nat.n_elem` throws an
   immediate `std::logic_error` with a message naming the mismatched
   dimensions. A scalar loop with the wrong inner bound will happily
   read past the end of `theta_nat` (UB) or simply compute the wrong
   sum without complaint. The smoke test `worker(1)` catches all
   armadillo-thrown dim errors in seconds; loop-bound errors only
   surface when downstream metrics (rhat, coverage) drift.

2. **Check #12 (autodiff verify) catches semantic errors regardless
   of writing style.** A wrong gradient written as `X.t() * z` vs.
   `-X.t() * z` (sign flipped) fails Check #12 the same way as the
   loop equivalent. The dimension-comment rule above adds a second
   layer: AI verifies shape contract before writing.

3. **Cross-impl rhat catches anything subtle.** Stan is the
   reference; if the AI gradient is wrong, rhat against Stan goes >
   1.5 instantly.

Check #12 AD log-density: the validator writes it from the confirmed model,
not from the production code (`validator.md` Sec.0.3, template Sec.6b).
It may use armadillo operations (autodiff::var supports `*`, `.t()`,
`dot`) for speed, but it is never modelled on the production code.

### Performance gain in production

| Pattern (Bernoulli logistic, N=80, p=7) | wall (40k iter) | Notes |
|---|---|---|
| Stan `bernoulli_logit_glm` | 4.2s | reference |
| AI scalar nested-loop | 45.9s | observed |
| AI armadillo `X * theta` | ~5-10s (projected) | matches Stan to within constant factor |

For larger problems (e.g., a multilevel logistic with N~=1000 and ~50
total parameters), the gap widens -- scalar loop scales worse than
BLAS. The rule above is the cheapest single intervention for sampler
throughput.

---

## 6a. Posterior-predictive layer (PPC)

Every generated sampler MUST register a **stochastic refresher** for the
observation layer in the wrapper's constructor, and declare the predict
DAG edges from the parameters that enter the likelihood into a `y_rep`
node. This is what makes `predict_at(list())` return a posterior-
predictive `y_rep` matrix -- the input to validator Layer 3 R3.

### Why this is mandatory

The validator's Layer 3 R3 (Bayesian p-values + PSIS-LOO) consumes
`pp$y_rep` from `model$predict_at(list())`. If the wrapper has no
stochastic refresher for y_rep, R3 cannot run, and the generator has
shipped a sampler whose posterior the validator cannot check. Failing
to register the refresher is a semantic hole equivalent to failing
Check #1 (wrong observation distribution).

### What to add, step by step

For a model with observation `y_i | theta ~ p(y | theta, ...)`:

**1. In the wrapper constructor**, right after the Gibbs-DAG declarations:

```cpp
// Predict DAG: every likelihood parent -> y_rep
impl_->data().declare_predict_edges("mu",    {"y_rep"});
impl_->data().declare_predict_edges("sigma", {"y_rep"});
// (for models with covariates, X -> derived -> y_rep too)

// Reserve a y_rep slot so downstream refreshers have somewhere to write.
// Length matches training y.
impl_->data().set("y_rep", arma::vec(y.n_elem, arma::fill::zeros));

// Stochastic refresher for the observation layer. Signature:
//   arma::vec(const shared_data_t& d, std::mt19937_64& rng)
impl_->data().register_stochastic_refresher(
    "y_rep",
    // No declared data input: N_obs is computed per call from y (dynamic N);
    // only a fixed-N model (stateful_interface.md Sec.4.6) may instead capture
    // it as [N_obs = y.n_elem]; Hard rule 2.
    [](const AI4BayesCode::shared_data_t& d,
       std::mt19937_64& rng) {
        const std::size_t N_obs = d.get("y").n_elem;   // per call
        const double mu_    = d.get("mu")[0];
        const double sigma_ = d.get("sigma")[0];
        std::normal_distribution<double> norm(0.0, 1.0);   // N(mean 0, SD 1), SD not variance; E[X] = 0
        arma::vec y_rep(N_obs);
        for (std::size_t i = 0; i < N_obs; ++i) {
            y_rep[i] = mu_ + sigma_ * norm(rng);
        }
        return y_rep;
    });
```

**2. Add the mutable predict RNG member** to the wrapper class (see Sec.8).
Thread it into every `impl_->predict_at(replaced, predict_rng_)` call.
`predict_at` stays `const`.

**3. In the `predict_at(state_map)` method**, the `y_rep` key will
already be in the returned `block_context` -- just convert to
a one-row `arma::mat` entry in the returned `history_map` (one row per
retained draw on the history path, Sec.8). No special case
needed on the wrapper side.

### Per-observation-family templates (refresher + pointwise_loglik)

Pick the row matching the model's observation likelihood. The left
column is the stochastic refresher body (goes inside the lambda in
step 1 above); the right column is the R-side `pointwise_loglik` helper
(emitted into the runner, consumed by Layer 3 R3).

#### Gaussian: `y_i ~ N(mu_i, sigma^2)`

Refresher:
```cpp
std::normal_distribution<double> norm(0.0, 1.0);   // N(mean 0, SD 1), SD not variance; E[X] = 0
arma::vec y_rep(N_obs);
for (std::size_t i = 0; i < N_obs; ++i) {
    y_rep[i] = mu_vec[i] + sigma * norm(rng);
}
return y_rep;
```
Pointwise log-lik (R):
```r
pointwise_loglik <- function(hist, y) {
    # hist holds block outputs only: hist$mu exists when mu is a sampled slot
    # (location model); for a derived mu (regression) rebuild it per draw from
    # the stored parameters and the data, e.g. alpha_d + X %*% beta_d.
    mu_d    <- hist$mu      # (iter,) or (iter x N)
    sigma_d <- hist$sigma   # (iter,)
    S <- length(sigma_d); N <- length(y)
    LL <- matrix(NA_real_, S, N)
    for (d in seq_len(S)) {
        mu_row <- if (is.matrix(mu_d)) mu_d[d, ] else rep(mu_d[d], N)
        LL[d, ] <- dnorm(y, mu_row, sigma_d[d], log = TRUE)
    }
    LL
}
```
Pointwise log-lik (Python):
```python
def pointwise_loglik(hist, y):
    # hist: get_history() dict of (iter x k) arrays; mu as in the R form
    y       = np.asarray(y, dtype=float).ravel()
    sigma_d = np.asarray(hist["sigma"], dtype=float).reshape(-1)              # (iter,)
    mu_d    = np.asarray(hist["mu"], dtype=float).reshape(len(sigma_d), -1)   # (iter x 1) or (iter x N)
    z = (y[None, :] - mu_d) / sigma_d[:, None]
    return -0.5 * np.log(2 * np.pi) - np.log(sigma_d)[:, None] - 0.5 * z**2   # (iter x N), dnorm(log = TRUE)
```

#### Bernoulli: `y_i ~ Bern(p)`

Refresher:
```cpp
std::bernoulli_distribution bern(p);   // P(X=1) = p; E[X] = p
arma::vec y_rep(N_obs);
for (std::size_t i = 0; i < N_obs; ++i) {
    y_rep[i] = bern(rng) ? 1.0 : 0.0;
}
return y_rep;
```
Pointwise log-lik (R):
```r
pointwise_loglik <- function(hist, y) {
    p_d <- hist$p
    S <- length(p_d); N <- length(y)
    LL <- matrix(NA_real_, S, N)
    for (d in seq_len(S)) LL[d, ] <- dbinom(y, 1, p_d[d], log = TRUE)
    LL
}
```
Pointwise log-lik (Python):
```python
def pointwise_loglik(hist, y):
    y   = np.asarray(y, dtype=float).ravel()
    p_d = np.asarray(hist["p"], dtype=float).reshape(-1)                      # (iter,)
    with np.errstate(divide="ignore"):                                        # p = 0 or 1 gives -Inf, as dbinom
        return np.where(y[None, :] == 1, np.log(p_d)[:, None], np.log1p(-p_d)[:, None])   # (iter x N)
```

#### Poisson: `y_i ~ Poisson(f_i)`, f_i = exp(log_f_i)

Refresher:
```cpp
arma::vec y_rep(N_obs);
for (std::size_t i = 0; i < N_obs; ++i) {
    std::poisson_distribution<int> pois(std::exp(log_f[i]));   // Poisson, rate exp(log_f[i]); E[X] = exp(log_f[i])
    y_rep[i] = static_cast<double>(pois(rng));
}
return y_rep;
```
Pointwise log-lik (R):
```r
pointwise_loglik <- function(hist, y) {
    lf_d <- hist$log_f        # (iter x N) matrix
    S <- nrow(lf_d); N <- length(y)
    LL <- matrix(NA_real_, S, N)
    for (d in seq_len(S)) {
        LL[d, ] <- dpois(y, exp(lf_d[d, ]), log = TRUE)
    }
    LL
}
```
Pointwise log-lik (Python):
```python
from scipy.special import gammaln
def pointwise_loglik(hist, y):
    y    = np.asarray(y, dtype=float).ravel()
    lf_d = np.asarray(hist["log_f"], dtype=float).reshape(-1, y.size)         # (iter x N)
    return y[None, :] * lf_d - np.exp(lf_d) - gammaln(y + 1)[None, :]         # dpois(y, exp(lf), log = TRUE)
```

#### Multinomial counts: `y ~ Multinomial(N_tot, theta)`

Refresher:
```cpp
const arma::vec& theta = d.get("theta");
std::discrete_distribution<int> cat(theta.begin(), theta.end());   // P(X=k) = theta_k / sum(theta); E[counts_k] = N_total * theta_k / sum(theta)
arma::vec counts(theta.n_elem, arma::fill::zeros);
for (int n = 0; n < N_total; ++n) {
    counts[static_cast<std::size_t>(cat(rng))] += 1.0;
}
return counts;
```
Pointwise log-lik (R): use category-level log-multinomial,
`dmultinom(y, size = sum(y), prob = theta, log = TRUE)`, broadcast per
draw. Python, with `from scipy.special import gammaln, xlogy` and
`th = theta_d / theta_d.sum(axis=1, keepdims=True)` (`theta_d`: iter x K):
`gammaln(y.sum() + 1) - gammaln(y + 1).sum() + xlogy(y[None, :], th).sum(axis=1, keepdims=True)`. Note: LOO is per-observation; for Multinomial the "observation
unit" is the count vector, so LL has shape `iter x 1`.

#### BART-noise: `y_i ~ N(f_bart_i, sigma^2)`

Refresher: same shape as Gaussian, use `f_bart[i]` as the mean.

Pointwise log-lik (R):
```r
pointwise_loglik <- function(hist, y) {
    F_mat <- hist$f_bart   # iter x N
    sig_d <- hist$sigma
    S <- length(sig_d); N <- length(y)
    LL <- matrix(NA_real_, S, N)
    for (d in seq_len(S)) LL[d, ] <- dnorm(y, F_mat[d, ], sig_d[d], log = TRUE)
    LL
}
```
Pointwise log-lik (Python):
```python
def pointwise_loglik(hist, y):
    y     = np.asarray(y, dtype=float).ravel()
    F_mat = np.asarray(hist["f_bart"], dtype=float).reshape(-1, y.size)       # (iter x N)
    sig_d = np.asarray(hist["sigma"], dtype=float).reshape(-1)                # (iter,)
    z = (y[None, :] - F_mat) / sig_d[:, None]
    return -0.5 * np.log(2 * np.pi) - np.log(sig_d)[:, None] - 0.5 * z**2     # dnorm(log = TRUE)
```

### Hard rules

1. **Every sampler registers a stochastic refresher for y_rep** unless
   the model genuinely has no observation layer (rare). If the
   observation likelihood is not in the table above, pick the closest
   analogue and document the choice in a header comment in the `.cpp`.
   Register a replicate for EVERY observed variable, and make every
   variable that depends on a data input a predict-DAG node (validator
   Check #6 (E)).
2. **Length of y_rep matches the training y** by default; a refresher
   downstream of a data input MUST size y_rep inside the lambda from that
   input (`X_flat.n_elem / p`), never from a captured N, so
   `predict_at(list(X = X_new))` returns X_new's row count (Sec.7a;
   `stateful_interface.md` Sec.5.3). A model with no declared data input
   and a fixed N (`stateful_interface.md` Sec.4.6) may capture N
   (`set_current` raises for a `y` of another length); otherwise its
   refresher computes N inside the lambda from the observed DATA key
   (`d.get("y").n_elem`, step 1 above), which gives a dynamic N, and `y`,
   used there only for its length, is not a predict parent (validator #6 (C)).
3. **The refresher MUST NOT use `std::random_device{}()`** inside its
   body -- always use the supplied `rng` argument. See validator
   Check #13 (RNG separation).
4. **A sampler may skip y_rep** only if the code-gen can prove the
   observation is deterministic given parameters (vanishingly rare).
5. **NEVER collapse intermediate deterministic latents into the y_rep
   refresher.** The Gibbs sampler MAY marginalize / collapse an
   intermediate latent for efficiency (that's a sampling decision and
   belongs to the Gibbs DAG, not the predict DAG). But the predict
   DAG MUST reconstruct the full generative chain as shown to the user
   for verification -- every node from the user-verified DAG appears
   in `shared_data`, every edge appears in `declare_predict_edges` or `declare_context_edges`,
   and every deterministic intermediate gets its own
   `register_refresher` so `predict_at` walks the chain explicitly.
   The acceptance test: after codegen, `get_dag()$predict_edges` and
   `$context_edges` keys  U  values,  U  `data_inputs`, MUST contain the
   node set of the user-verified DAG, any extra node appearing only in
   context edges (modulo the `y_rep` renaming of the observed `y` node). See Sec.6c below for the canonical multi-layer pattern
   and validator.md Check #6 for the structural check.
6. **Every distribution call carries a comment with its parameterization
   and E[X]** (validator Check #1, `rcpp_api.md` Sec.11).

---

## 6c. Multi-layer predict DAGs -- preserve every intermediate

**The single most failure-prone codegen pattern.** When the user-
verified DAG has an intermediate deterministic latent like

```
flowchart TD
    X      --> f_bart
    Z      --> Zbeta
    beta   --> Zbeta
    f_bart --> theta
    Zbeta  --> theta
    tau    --> theta
    theta_raw --> theta
    theta  --> y
    v2     --> y
```

the AI is strongly tempted to inline `theta = f_bart + Zbeta + tau *
theta_raw` directly into the `y_rep` refresher body and collapse the
DAG to

```
declare_predict_edges("f_bart", {"y_rep"});
declare_predict_edges("Zbeta",  {"y_rep"});
declare_predict_edges("tau",    {"y_rep"});
declare_predict_edges("v2",     {"y_rep"});
// theta and theta_raw silently dropped
```

This is **WRONG** for two reasons:

1. **DAG visualization lies to the user.** `ai4bayescode_plot_dag(model)` no longer
   matches the DAG they approved at the verification step. The
   collapsed DAG drops `theta` and `theta_raw`. The user signed off
   on a multi-layer generative story; the code ships a single-layer
   story.

2. **`predict_at` with intermediate replacement breaks.** If the
   wrapper has to install `theta` in the `replaced` context of
   `impl_->predict_at` (e.g. to
   propagate a posterior summary of theta through the observation
   layer without resampling), there is no `theta` node in the DAG to
   replace. The framework's DAG walk has nothing to anchor on.

### Correct pattern: two-layer refreshers

Reconstruct **every node** in the user-verified DAG. Pick the right
refresher kind per node:

- **Deterministic intermediate** (a function of its parents, no
  randomness given parents): `register_refresher(key, fn)`. Example:
  `theta = f_bart + Zbeta + tau * theta_raw`.
- **Stochastic intermediate** (a draw from a distribution given
  parents -- rare; usually only the terminal y_rep is stochastic):
  `register_stochastic_refresher(key, fn)`.
- **Stochastic terminal** (y_rep): `register_stochastic_refresher`,
  reads ONLY direct generative parents from the user-verified DAG
  (here: `theta` and `v2`, NOT `f_bart`, `Zbeta`, `tau`, `theta_raw`).

```cpp
// === Shared-data slots -- one per node in the user-verified DAG. ===
impl_->data().set("Zbeta",  arma::vec(N, arma::fill::zeros));
impl_->data().set("theta",  arma::vec(N, arma::fill::zeros));
impl_->data().set("y_rep",  arma::vec(N, arma::fill::zeros));
// (X, Z, v2 enter via .set or declare_data_input upstream;
//  f_bart, beta, tau, theta_raw come from their respective blocks.)

// === Predict DAG -- every edge from the user-verified DAG. ===
// Layer 0: X -> f_bart (forest node; f_bart supplied per draw as in
// BartNoise.cpp, since impl_->predict_at raises for a node with no
// refresher), Z, beta -> Zbeta.
impl_->data().declare_predict_edges("X",         {"f_bart"});
impl_->data().declare_predict_edges("Z",         {"Zbeta"});
impl_->data().declare_predict_edges("beta",      {"Zbeta"});
// Layer 1: feeders into the deterministic intermediate.
impl_->data().declare_predict_edges("f_bart",    {"theta"});
impl_->data().declare_predict_edges("Zbeta",     {"theta"});
impl_->data().declare_predict_edges("tau",       {"theta"});
impl_->data().declare_predict_edges("theta_raw", {"theta"});
// Layer 2: theta + observation noise feeders into y_rep.
impl_->data().declare_predict_edges("theta",     {"y_rep"});
impl_->data().declare_predict_edges("v2",        {"y_rep"});
// (X, Z and v2 are data_inputs -- X and Z enter through the Layer 0
//  edges, v2 through Layer 2.) NAME THEM AS THE MODEL NAMES THEM: a design matrix is
//  "Z", never "Z_flat" / "Z_mat_flat". These strings are what the user
//  types into predict_at(), so an internal detail like flattening must
//  not appear in them.
// Data inputs indexed by the SAME observations are declared as ONE GROUP.
// A prediction at new data has to replace all of them together: the ones
// left out keep their training values, which no longer line up with the
// replaced ones, so every node downstream of a withheld member is NOT
// PREDICTABLE for that call and is simply absent from predict_at's result.
// Everything reachable WITHOUT it is still computed -- prediction goes as
// far as the graph allows and stops there.
//
// Group ONLY what is genuinely co-indexed. An input that is not indexed by
// observation -- an initial condition, a knot grid, a hyperparameter vector
// -- stays valid when the observations are replaced and must NOT be grouped,
// or predictions that legitimately reuse it are blocked.
//
// WHAT predict_at MUST DO WITH A PARTIAL CALL. Work out, from the predict
// edges just declared, which outputs are still reachable when the caller
// supplies only some of a group. Then:
//
//   * some outputs reachable -> compute THOSE and omit the rest. Never
//     refuse the call. An output is reachable when every one of its declared
//     ancestors is either replaced by the caller or is training-side and
//     stays valid; it is not reachable when it mixes the two.
//   * nothing reachable -> an explicit error naming what is missing is right,
//     and better than an empty result.
//
// This holds whether predict_at forwards to impl_->predict_at or computes
// its outputs directly. Forwarding gets the answer for free, because the
// graph is what decides; a wrapper that computes directly -- because its
// outputs are forests or kernels that must be RE-EVALUATED at the new data
// rather than refreshed from shared_data -- has to implement the same answer
// by hand, and it is still the DECLARED GRAPH that says what the answer is.
//
// The mistake to avoid is reasoning "these inputs are co-indexed, therefore
// a prediction needs all of them". Co-indexing says the withheld member's
// values no longer line up; it does NOT say every output depends on it. If
// an output's declared ancestors do not include the withheld member, that
// output is predictable and refusing it is a bug. Check the edges you just
// wrote before writing any guard: a guard that contradicts them is wrong.
impl_->data().declare_data_input_group({"X", "Z", "v2"});

// === Deterministic refresher for the intermediate Zbeta: d.get on Z and beta only. ===
impl_->data().register_refresher(
    "Zbeta",
    [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
        const arma::vec& Z_flat = d.get("Z");                // (N*q) column-major
        const arma::vec& beta   = d.get("beta");             // (q x 1)
        const arma::mat  Z(const_cast<double*>(Z_flat.memptr()),
                           Z_flat.n_elem / beta.n_elem, beta.n_elem,
                           /*copy_aux=*/false, /*strict=*/true);   // (N x q) view
        return Z * beta;                                     // (N x q)(q x 1) = (N x 1)
    });

// === Deterministic refresher for the intermediate theta. ===
impl_->data().register_refresher(
    "theta",
    [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
        const arma::vec& f_bart    = d.get("f_bart");
        const arma::vec& Zbeta     = d.get("Zbeta");
        const double     tau_      = d.get("tau")[0];
        const arma::vec& theta_raw = d.get("theta_raw");
        // theta = f_bart + Zbeta + tau * theta_raw  (NCP).
        return f_bart + Zbeta + tau_ * theta_raw;
    });

// === Stochastic refresher for y_rep -- reads ONLY theta and v2. ===
impl_->data().register_stochastic_refresher(
    "y_rep",
    [](const AI4BayesCode::shared_data_t& d, std::mt19937_64& rng) {
        const arma::vec& theta = d.get("theta");
        const arma::vec& v2    = d.get("v2");
        const std::size_t N    = theta.n_elem;
        std::normal_distribution<double> norm(0.0, 1.0);   // N(mean 0, SD 1), SD not variance; E[X] = 0
        arma::vec y_rep(N);
        for (std::size_t i = 0; i < N; ++i) {
            y_rep[i] = theta[i] + std::sqrt(v2[i]) * norm(rng);
        }
        return y_rep;
    });
```

### Acceptance test (run mentally before shipping)

1. List every node in the user-verified mermaid DAG (here: `X`,
   `Z`, `beta`, `tau`, `theta_raw`, `f_bart`,
   `Zbeta`, `theta`, `y`, `v2`).
2. Read the generated wrapper. Collect:
   - keys appearing as source or target of `declare_predict_edges`,
   - keys appearing as source or target of `declare_context_edges`,
   - keys appearing in `declare_data_input`.
3. Rename `y` -> `y_rep` in the user-verified set (this is the only
   permitted renaming).
4. Every user-verified node must be collected, and a collected node outside
   that set must appear only in `declare_context_edges` (validator.md
   Check #6 (A).4). Otherwise FIX before shipping
   -- never let the DAG drift from what the user approved.

### Sampling vs prediction -- Gibbs may collapse, predict may NOT

You may legitimately marginalize an intermediate at SAMPLING time
for efficiency. Example: if `theta = f_bart + Zbeta + tau *
theta_raw` is a non-centered parameterization, the Gibbs sweep can
target `(f_bart, Zbeta, tau, theta_raw)` directly without ever
materializing a `theta` block -- that's a coupling decision on the
Gibbs DAG, NOT a license to collapse the predict DAG. **The predict
DAG always reconstructs the full generative chain**, with
`register_refresher("theta", ...)` providing the explicit
recomputation rule. Conversely, a centered parameterization that
HAS a `theta` block in the Gibbs DAG is also fine -- both
parameterizations produce the same generative DAG. The predict DAG
is invariant to sampler parameterization choices.

### Generative-DAG context edges (`declare_context_edges`) -- required

After the predict-DAG edges, emit `declare_context_edges(from, {to})`
for the model's **prior / hyperprior** structure so `ai4bayescode_plot_dag(model)`
renders the full generative story (solid predict sub-DAG + faded
prior context). These are VIZ-ONLY: predict_at's BFS never reads
`context_edges_` (shared_data.hpp). Rules:

1. Topology is **read from the model's own prior code, never
   invented**. For every named shared_data slot that parameterizes a
   sampled parameter's prior, add `hyperslot -> param`. Examples:
   `sigma^2 ~ IG(nu/2,nu*lambda/2)` with slots `sigma_nu, sigma_lambda`
   => `sigma_nu->sigma`, `sigma_lambda->sigma`. `theta ~ Dir(alpha)`
   with slot `alpha` => `alpha->theta`.
2. A sampled "forest/kernel" parameter feeding a deterministic mean
   node gets a context edge too: `BART->f_bart`, `genBART->r`,
   `amplitude->K_matrix`, `lengthscale->K_matrix` (parallel to the
   `BART->f_bart` edge in `examples/BartNoise.cpp`).
3. If a model's priors are hardcoded constants with NO named slot
   (`mu ~ N(0,100^2)`, `sigma ~ Jeffreys`, `beta ~ N(0,10^2)`),
   emit NO context edges -- the generative DAG then correctly equals
   the predict DAG. Do not fabricate constant-prior nodes.
4. **Disjointness invariant:** a context edge `hyperparam -> param`
   MUST NOT also appear in `declare_predict_edges`. Posterior
   prediction conditions on the MCMC draws of `param`, not on
   re-sampling its prior; putting the prior edge in the predict DAG
   would wrongly trigger BFS recomputation of `param`. Keep
   `predict_edges_` and `context_edges_` disjoint.

Gold standard: `examples/BartNoise.cpp` (hyperprior slots
`sigma_nu`/`sigma_lambda` -> `sigma`, forest `BART` -> `f_bart`, all
disjoint from its three predict edges). 31 of the 43 shipped examples
declare context edges.

---

## 6b. Gradient verification via autodiff (mandatory -- validator Check #12)

The production `.cpp` carries only the hand-written log-density +
analytic gradient. **No autodiff / Eigen code goes into the delivered
file.** Check #12 happens in a THROWAWAY companion file that the
validator subagent creates in its own scratch directory, runs, and
deletes before it returns (`validator.md` Sec.0). The user never sees
verification code.

### Workflow

```
                 GENERATION (generator)  /  L2 (validator)
                 -------------------------------------------------

  1. Generator writes production example: <ClassName>.cpp
     (hand-written log-density + analytic grad only; no verification code)

  2. The validator writes the verify companion in ITS OWN scratch directory:
     - Copies the hand-written log-density functions verbatim from step 1
       (called as written, never edited)
     - Writes an autodiff::var-compatible log-density FROM THE CONFIRMED
       MODEL, in the coordinates and block split step 1 uses -- not a
       templated copy of step 1, which would repeat its mistakes
     - Adds a self-contained `int main()` (NO Rcpp / pybind -- the file is
       compiled and run directly, so the check works under any backend)

  3. The validator compiles + runs it with a plain c++ invocation (see the
     template below). The file compares gradients and log-density
     DIFFERENCES (the additive constant cancels), asserts its own
     thresholds and exits non-zero on failure: `max_grad_<block>` and
     `max_dlp_<block>` < 1e-8 for AD-differentiable blocks, < 1e-5 for
     FD-based blocks (see "Fallback" below).

  4. The validator deletes the file before it returns, and reports
     max_grad and max_dlp per block. The user's folder never contains verification
     code. On FAIL the report names the block whose diff exceeds; the
     GENERATOR fixes the production file and a new validator runs again
     from L1 (`validator.md` Sec.0.5). Common bugs are listed at the
     bottom of this section.

                       PRODUCTION TIME
                       ---------------

  User runs Rcpp::sourceCpp("MyModel.cpp") -- the file contains only
  production code. No autodiff runtime dep, no performance overhead,
  no verification artifacts. 100% clean.
```

### Companion file template (verify_<ClassName>.cpp, in the validator's scratch directory)

```cpp
// Check #12 (gradient verification) for <ClassName>.cpp. THROWAWAY -- written by the
// validator subagent in its own scratch directory, deleted before it returns.

// [[Rcpp::depends(RcppArmadillo)]]
#ifndef MCMC_ENABLE_ARMA_WRAPPERS
# define MCMC_ENABLE_ARMA_WRAPPERS
#endif
#ifndef ARMA_DONT_USE_WRAPPER
# define ARMA_DONT_USE_WRAPPER
#endif
// This file is self-contained -- no Rcpp, no pybind -- so it includes
// Armadillo directly. The compile recipe below must therefore put
// RcppArmadillo's include directory (R backend) or the Armadillo directory
// that AI4BayesCode.source() uses (Python backend) on the path: the repo
// vendors no armadillo of its own.
#include <armadillo>

#include "AI4BayesCode/block_sampler.hpp"
#include "AI4BayesCode/shared_data.hpp"
#include "AI4BayesCode/constraints.hpp"
#include "AI4BayesCode/autodiff_wrap.hpp"

// For blocks needing AD verification (no special functions in lp body):
#include <autodiff/reverse/var.hpp>
#include <autodiff/reverse/var/eigen.hpp>

#include <cmath>
#include <limits>
#include <random>

using AI4BayesCode::block_context;
namespace cs  = AI4BayesCode::constraints;
namespace adw = AI4BayesCode::autodiff_wrap;

// ---- (1) COPIES of hand-written log-density functions from production ----
// VERBATIM from <ClassName>.cpp -- same math, same grad formula, unedited.
namespace {

double <block1>_log_density(const arma::vec& theta_nat,
                             const block_context& ctx,
                             arma::vec* grad_nat) {
    // ... same body as in production file ...
}
// ... and every other NUTS block's log-density ...

// ---- (2) Templated (AD-compatible) log-density FROM THE CONFIRMED MODEL ----
// Written from the signed-off equations, NOT copied from (1). Same
// coordinates, block split and target (conditional / marginal / augmented)
// as (1); constants may differ, because only
// log-density DIFFERENCES are compared. Returns only the scalar lp; no
// gradient. T = autodiff::var at call time. Math functions use unqualified
// `log`, `exp`, etc. for ADL.
template <typename Vec>
auto <block1>_lp_ad(const Vec& theta_nat, const block_context& ctx) {
    using T = typename std::decay<decltype(theta_nat[0])>::type;
    T lp = T(0);
    // ... the model's lp, written from the confirmed equations, no grad writes ...
    return lp;
}

// ---- (2b) Plain double log-density FROM THE CONFIRMED MODEL for the FD-backed
// blocks (lgamma / digamma etc.), so their value is checked independently too ----
double <block_special>_lp_spec(const arma::vec& theta_nat, const block_context& ctx) {
    // ... the model's lp for this block, written from the confirmed equations ...
}

// ---- (3) FD helper for non-AD blocks (lgamma / digamma etc.) ----
template <typename WrapFn>
arma::vec fd_grad(const arma::vec& theta_unc, WrapFn wrap_fn,
                   double h = 1e-5) {
    const std::size_t n = theta_unc.n_elem;
    arma::vec g(n);
    for (std::size_t i = 0; i < n; ++i) {
        arma::vec tp = theta_unc; tp[i] += h;
        arma::vec tm = theta_unc; tm[i] -= h;
        g[i] = (wrap_fn(tp, nullptr) - wrap_fn(tm, nullptr)) / (2.0 * h);
    }
    return g;
}

} // anonymous namespace

// BACKEND-NEUTRAL: a self-contained int main(). No Rcpp, no pybind --
// this file is compiled and RUN directly (see "The validator runs it" below),
// so the check works identically whether the user's backend is R, Python,
// or neither. It is throwaway: the validator deletes it before it returns.
int main() {
    const int n_points = 20;
    const int seed     = 42;

    // Build the synthetic data this model needs, then one block_context per
    // NUTS block, populated with data + any other blocks' current values
    // (fixed to reasonable defaults).

    std::mt19937_64 rng(static_cast<std::uint64_t>(seed));
    std::uniform_real_distribution<double> unif_real(-2.0, 2.0);
    std::uniform_real_distribution<double> unif_log (-1.0, 1.5);

    // One block_context per NUTS block and each block's unconstrained dim.
    block_context ctx_<block1> = { /* {"key", arma::vec}, ... */ };
    block_context ctx_<bs>     = { /* ... */ };
    const std::size_t dim_<block1> = /* ... */, dim_<bs> = /* ... */;

    double max_grad_<block1> = 0.0, max_dlp_<block1> = 0.0;
    double max_grad_<block_special> = 0.0, max_dlp_<block_special> = 0.0;
    // ...

    // One reference point per block, drawn once; log-density differences are
    // taken to it, so the two versions may differ by an additive constant.
    arma::vec g_ref(dim_<block1>);
    const arma::vec th_ref_<block1>{ /* random unconstrained */ };
    const double lp_hw_ref_<block1> = cs::<kind>::wrap(th_ref_<block1>, &g_ref /* , bounds for bounded kinds */,
        [&](const arma::vec& t, arma::vec* g) { return <block1>_log_density(t, ctx_<block1>, g); });
    const double lp_ad_ref_<block1> = adw::wrap_<kind>(th_ref_<block1>, &g_ref /* , {slice_spec...} for bounded kinds (wrap_mixed) */,
        [&](const auto& t) { return <block1>_lp_ad(t, ctx_<block1>); });
    // FD-backed blocks: reference values on the natural scale.
    // (kind real has no constrain(): pass the unconstrained vector directly.)
    const arma::vec th_ref_nat_<bs> = cs::<kind>::constrain(arma::vec{ /* random unconstrained */ } /* , bounds for bounded kinds */);
    const double lp_hw_nat_ref_<bs> = <block_special>_log_density(th_ref_nat_<bs>, ctx_<bs>, nullptr);
    const double lp_spec_ref_<bs>   = <block_special>_lp_spec(th_ref_nat_<bs>, ctx_<bs>);

    for (int k = 0; k < n_points; ++k) {
        // --- AD verification for blocks without special functions ---
        {
            arma::vec th{ /* random unconstrained */ };
            arma::vec g_hw(dim_<block1>), g_ad(dim_<block1>);
            double lp_hw = cs::<kind>::wrap(th, &g_hw /* , bounds for bounded kinds */,
                [&](const arma::vec& t, arma::vec* g) {
                    return <block1>_log_density(t, ctx_<block1>, g);
                });
            double lp_ad = adw::wrap_<kind>(th, &g_ad /* , {slice_spec...} for bounded kinds (wrap_mixed) */,
                [&](const auto& t) { return <block1>_lp_ad(t, ctx_<block1>); });
            // Log-density DIFFERENCE to a fixed reference point th_ref (drawn
            // once before the loop, lp_hw_ref / lp_ad_ref evaluated there):
            // the additive constant cancels.
            const double dlp_hw = lp_hw - lp_hw_ref_<block1>;
            const double dlp_ad = lp_ad - lp_ad_ref_<block1>;
            max_dlp_<block1>  = std::max(max_dlp_<block1>,
                std::abs(dlp_hw - dlp_ad));
            max_grad_<block1> = std::max(max_grad_<block1>,
                arma::max(arma::abs(g_hw - g_ad)));
        }

        // --- FD verification for blocks whose lp uses lgamma / digamma etc. ---
        // the autodiff library does NOT overload these special functions, so we
        // fall back to central finite-difference of the hand-written
        // wrap. FD precision ~= 1e-5.
        {
            arma::vec th{ /* random unconstrained */ };
            auto wf = [&](const arma::vec& t, arma::vec* g) {
                return cs::<kind>::wrap(t, g /* , bounds for bounded kinds */,
                    [&](const arma::vec& tn, arma::vec* gn) {
                        return <block_special>_log_density(tn, ctx_<bs>, gn);
                    });
            };
            arma::vec g_hw(dim_<bs>);
            const double lp_hw = wf(th, &g_hw);
            arma::vec g_fd = fd_grad(th, wf);
            // Value check against the model-derived lp (natural scale, so
            // compare the production lp on the same natural-scale point).
            // (kind real has no constrain(): pass th directly.)
            const double dlp_hw = <block_special>_log_density(cs::<kind>::constrain(th /* , bounds for bounded kinds */), ctx_<bs>, nullptr)
                                  - lp_hw_nat_ref_<bs>;
            const double dlp_spec = <block_special>_lp_spec(cs::<kind>::constrain(th /* , bounds for bounded kinds */), ctx_<bs>)
                                  - lp_spec_ref_<bs>;
            max_grad_<block_special> = std::max(max_grad_<block_special>,
                arma::max(arma::abs(g_hw - g_fd)));
            max_dlp_<block_special>  = std::max(max_dlp_<block_special>,
                std::abs(dlp_hw - dlp_spec));
            (void) lp_hw;
        }
    }

    // Verdict in-file: AD-backed blocks < 1e-8, FD-backed blocks < 1e-5.
    bool ok = true;
    auto report = [&](const char* nm, double dg, double dl, double tol) {
        const bool pass = (dg < tol) && (dl < tol);
        ok = ok && pass;
        std::printf("  [%s] %-28s max_grad = %.3e  max_dlp = %.3e  (tol %.0e)\n",
                    pass ? "PASS" : "FAIL", nm, dg, dl, tol);
    };
    report("<block1>",        max_grad_<block1>,        max_dlp_<block1>,        1e-8);
    report("<block_special>", max_grad_<block_special>, max_dlp_<block_special>, 1e-5);
    // ...one report() per block; use 1e-5 for FD-backed blocks...

    std::printf("%s  (n_points = %d, seed = %d)\n",
                ok ? "[CHECK 12 PASS]" : "[CHECK 12 FAIL]", n_points, seed);
    return ok ? 0 : 1;
}
```

### Constraint-kind selector (picks the right AD wrap)

`cs::<kind>` / `adw::wrap_<kind>` follow the block's constraint:

| Block's constraint | hand-written wrap | AD wrap |
|---|---|---|
| `real` (any dim)            | `cs::real::wrap`            | `adw::wrap_real` |
| `positive` scalar           | `cs::positive::wrap`        | `adw::wrap_positive` |
| `simplex` K-dim             | `cs::simplex::wrap`         | `adw::wrap_simplex` |
| `lower_bounded(lo)`         | `cs::lower_bounded::wrap`   | `adw::wrap_mixed` with `slice_spec::lower(dim, lo)` |
| `upper_bounded(hi)`         | `cs::upper_bounded::wrap`   | `adw::wrap_mixed` with `slice_spec::upper(dim, hi)` |
| `interval(lo, hi)`          | `cs::interval::wrap`        | `adw::wrap_mixed` with `slice_spec::interval(dim, lo, hi)` |
| **mixed joint** (e.g. real + positive in one block) | n/a (hand-written signs each slice) | `adw::wrap_mixed({slice_spec::real(d1), slice_spec::positive(d2), ...})` |

**Joint blocks with real-only slices** (`joint_nuts_block`): use direct
`autodiff::gradient` in the verify function -- the concatenated vector
has identity transform so no wrap needed; just build `VectorXvar`,
call the templated lp, compute `gradient()`.

**Joint blocks with mixed constraint slices** (`joint_nuts_block` with
per-slice constraints, e.g. real + positive): the production block
handles transforms + log|Jacobian| internally; the user-written
`joint_log_density` operates on the natural scale. Verify by direct
`autodiff::gradient` on the natural-scale lp (no Jacobian needed in the
verify -- the user's lp doesn't include one either). The transforms and
log|J| are library code, tested by `tests/test_joint_nuts_block_constraints.cpp`.

### Fallback: FD verification for lgamma / digamma

The autodiff library does not provide overloads for `lgamma`, `digamma`,
`beta`, or similar R-specific special functions. Blocks whose lp body
uses `R::lgammafn`, `R::digamma`, etc. cannot be verified via autodiff --
use **central finite-difference** instead (see the `fd_grad` helper
above). Tolerance: `< 1e-5` (FD precision ceiling with `h = 1e-5`).

Both verification mechanisms catch the main bug class (arithmetic errors in
the hand-written gradient): FD confirms grad matches numerical
derivative of lp; AD confirms grad matches reverse-mode autodiff.

**FD is VERIFICATION-ONLY -- NEVER assign it to `cfg.log_density_grad`.** An FD
gradient costs 2*D density evals per leapfrog and destroys NUTS's cheap-gradient
premise (easily 100x+ slower). If a block's gradient is neither analytic nor
autodiff-able (e.g. through a general eigendecomposition), EITHER hand-derive it
(eigenvalue gradients ARE analytic: `d lambda / dA = w v^T / (w^T v)`) OR sample
that block gradient-free (slice / RW-Metropolis / ESS) -- never FD-in-NUTS.

**"Partial FD" is still FD-in-NUTS.** Splitting "analytic for slot A + FD for slot
B" inside one joint_nuts_block still costs 2*k density evals per leapfrog for the
k FD slots -- same NUTS-cost blowup. FACTOR the model instead: non-smooth slots
-> a gradient-free CHILD block (slice / RW-Metropolis / ESS); smooth slots ->
NUTS with analytic gradient. "Eigenvalue non-smooth at collisions" is not a pass
-- collisions are measure-zero; the spectral-radius (dominant eigenvalue)
gradient is well-defined a.s.

### Symmetric PSD inputs to arma: enforce symmetry EXPLICITLY

"Mathematically symmetric" != "bit-exact symmetric". User-supplied matrices arrive
with O(eps) asymmetry; accumulating N of them grows it to N*eps; `arma::chol` /
`inv_sympd` / `solve_sympd` then spam "given matrix is not symmetric" per call
(cosmetically loud, not a bug -- arma still uses one triangle). Before every such
call, symmetrize:

```cpp
arma::mat Sym = 0.5 * (M + M.t());
arma::chol(L, Sym, "lower");
```

Do NOT gate on `is_symmetric(tol)` -- it returns true on that same eps asymmetry,
so the conditional fix branch is never taken. Symmetrize unconditionally.

### Verify at EXTREME params, not just a nominal point

Check #12 at one nominal draw misses a density that cancels only in a degenerate
tail (above). Also eval lp+grad at stressed points: each POSITIVE param at its limit
(dispersion/precision/df = 1e6, 1e12) -- lp must stay FINITE and match the limit
model (NB->Poisson, t->Normal), FD/AD still agreeing; each INTERVAL param near both
edges. A non-finite lp or FD/AD mismatch = unstable there; rewrite (don't clamp).

### The validator runs it

Compile and run it directly -- no R, no Python, no package install:

```bash
# ARMA_INC: the repo vendors no armadillo of its own -- the headers live
# inside RcppArmadillo, so ask R where they are. On a machine with the system
# libarmadillo-dev package instead, leave ARMA_INC empty. Use ONE of the two
# ARMA_INC lines. R backend:
ARMA_INC=$(Rscript -e 'cat(system.file("include", package="RcppArmadillo"))')
# Python backend (R not required): the Armadillo directory that
# AI4BayesCode.source() compiles against, and <include> is the directory that
# python3 -c 'import AI4BayesCode; print(AI4BayesCode.vendored_include_path())'
# prints.
ARMA_INC=$(python3 -c 'from AI4BayesCode.source import _find_armadillo; print(_find_armadillo() or "")')
SCRATCH=<the validator's own scratch directory>

c++ -std=c++17 -O2 -I<include> -I<include>/mcmclib \
    -I<include>/mcmclib/BaseMatrixOps/include -I<include>/eigen \
    ${ARMA_INC:+-I$ARMA_INC} \
    -DMCMC_ENABLE_ARMA_WRAPPERS -DARMA_DONT_USE_WRAPPER \
    "$SCRATCH"/verify_<ClassName>.cpp -o "$SCRATCH"/verify_<ClassName> \
    -framework Accelerate        # macOS; use -lblas -llapack on Linux
"$SCRATCH"/verify_<ClassName>
```

On Windows there is no system `c++`, BLAS or `-framework`. Build with the MinGW-w64
toolchain the R or Python backend already uses, in one line. Git Bash and PowerShell
both accept it as written: keep every quote and the forward slashes. In PowerShell,
start the line with `& ` (a line that begins with a quoted path is otherwise not run).
If the user's profile path has characters outside plain ASCII (a Chinese user name,
say), the MinGW-w64 assembler and linker cannot open it: first set TMP and TEMP to a
plain-ASCII folder such as `C:/ai4b_tmp`, and use that folder as `<scratch>`.

- Rtools (default folder `C:/rtools45`, or the one in `RTOOLS45_HOME`; `rtools44` for
  R 4.4). Its Armadillo and static OpenBLAS sit in `x86_64-w64-mingw32.static.posix`, so
  the program needs no DLL:
  ```
  "C:/rtools45/x86_64-w64-mingw32.static.posix/bin/g++.exe" -std=gnu++17 -O2 "-Wa,-mbig-obj" -I"<include>" -I"<include>/mcmclib" -I"<include>/mcmclib/BaseMatrixOps/include" -I"<include>/eigen" -I"C:/rtools45/x86_64-w64-mingw32.static.posix/include" -DMCMC_ENABLE_ARMA_WRAPPERS -DARMA_DONT_USE_WRAPPER "<scratch>/verify_<ClassName>.cpp" -o "<scratch>/verify_<ClassName>.exe" -L"C:/rtools45/x86_64-w64-mingw32.static.posix/lib" -lopenblas -lgfortran -lquadmath -fopenmp
  ```
- MSYS2 (`C:/msys64/ucrt64`). Its Armadillo calls BLAS and LAPACK with 64-bit integers,
  so it must link the 64-bit-integer OpenBLAS (`-lopenblas_64`); a 32-bit one gives
  silently wrong determinants and pivots. Put `C:/msys64/ucrt64/bin` first on PATH before
  compiling and before running the `.exe`: the compiler and OpenBLAS load their DLLs
  from there (PowerShell: `$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"`, Git Bash:
  `export PATH="/c/msys64/ucrt64/bin:$PATH"`):
  ```
  "C:/msys64/ucrt64/bin/g++.exe" -std=gnu++17 -O2 "-Wa,-mbig-obj" -I"<include>" -I"<include>/mcmclib" -I"<include>/mcmclib/BaseMatrixOps/include" -I"<include>/eigen" -DMCMC_ENABLE_ARMA_WRAPPERS -DARMA_DONT_USE_WRAPPER -DARMA_DONT_USE_SUPERLU -DARMA_DONT_USE_ARPACK "<scratch>/verify_<ClassName>.cpp" -o "<scratch>/verify_<ClassName>.exe" -lopenblas_64
  ```

It prints one PASS/FAIL line per block and exits non-zero on failure, so
the thresholds live in the file (AD-backed < 1e-8, FD-backed < 1e-5)
rather than in a language-specific driver. On a zero exit status, Check #12
has passed; the validator deletes the file before it returns.

If `max_grad` or `max_dlp` exceeds its threshold, the validator reports the block and
whether the gradient or the log-density difference disagrees; the
generator opens the hand-written code and fixes it. Typical bugs:
- sign error in a term (`d/dx(-0.5 x^2) = -x`, not `+x`)
- factor missing (forgot `2` from `d/dx x^2 = 2x`)
- wrong denominator (`sigma^2` vs `sigma^3` in sigma gradient)
- double-counted Jacobian (user added `+ log(sigma)` inside the
  natural-scale function while `constraints::positive::wrap` is
  already adding it)

The production `<ClassName>.cpp` is delivered unchanged -- no #ifdef,
no scaffolding, no Eigen, no autodiff references.

### Templated function gotchas

When you write the templated (AD) version:

- Use `T` (the template parameter) as the scalar type, not `double`.
- Use `lp = lp - ...` / `lp = lp - 0.5 * r * r / sigma2;` style
  instead of `lp += ...;` -- some autodiff types don't support compound
  assignment robustly.
- Initialise `T lp = T(0);` (not `double lp = 0.0`).
- Math functions: `log`, `exp`, `sqrt`, `pow` -- these are
  ADL-overloaded for `autodiff::var`; plain `std::log` etc. will NOT
  see autodiff overloads. Just call `log(x)` unqualified.
- **No mutation of `ctx`**. Read-only. The same ctx is used across
  verify iterations.
- For positive / simplex / ordered / etc. parameters, the templated
  function always sees the NATURAL-scale value (e.g. sigma > 0, not
  log(sigma)) -- just like the hand-written function.

---

## 6d. Custom genBART likelihood (when the 10 shipped families don't fit)

When the user's model has a likelihood that is NOT one of the 10
shipped `genbart::lik::*` classes (Normal / Logistic / Poisson / NB /
Heteroscedastic / AFT log-logistic / AFT generalized gamma /
Gamma_shape / Beta / Beta-Binomial), the codegen agent can emit a
custom subclass of `genbart::likelihood` inside the generated `.cpp`.
The contract is minimal -- only `log_f` and `name()` are mandatory;
`score` and `obs_info` have finite-difference defaults but analytic
overrides are strongly recommended for speed (called n times per tree
update).

### Template (anonymous namespace inside the `.cpp`)

```cpp
namespace {
class my_custom_lik : public genbart::likelihood {
public:
    explicit my_custom_lik(/* user-supplied nuisance init, prior hypers */)
        : sigma_(...) {}

    double log_f(double y, double lambda, std::size_t /*obs_i*/) const override {
        // NATURAL-scale log p(y | lambda). Must return -inf
        // (not NaN) off-support.
        const double z = (y - lambda) / sigma_;
        return -0.5 * std::log(2.0 * M_PI) - std::log(sigma_) - 0.5 * z * z;
    }

    double score(double y, double lambda, std::size_t /*obs_i*/) const override {
        // d log_f / d lambda. Defaults to central FD if omitted.
        return (y - lambda) / (sigma_ * sigma_);
    }

    double obs_info(double /*y*/, double lambda, std::size_t /*obs_i*/) const override {
        // -d^2 log_f / d lambda^2 (observed info; primary input to the
        // Laplace leaf posterior). Must be non-negative; lower bound
        // handled by the framework's v_precision_lb clamp.
        return 1.0 / (sigma_ * sigma_);
    }

    // Optional: update nuisance parameter(s) in a Gibbs / RW-MH step
    // after each full tree sweep. See normal_lik / negative_binomial_lik
    // for examples.
    void update_nuisance(const std::vector<double>& y,
                         const std::vector<double>& lambda,
                         genbart::rn& gen) override {
        // ... RW-MH or conjugate Gibbs on sigma_ ...
    }

    // Optional: precompute per-observation constants when Y is set.
    void prepare(const std::vector<double>& y) override {
        // ... cache lgamma, lchoose, delta lookups, etc. ...
    }

    const char* name() const override { return "my_custom"; }
    std::size_t num_nuisance() const override { return 1; }
    std::vector<double> nuisance_snapshot() const override {
        return std::vector<double>{sigma_};
    }

private:
    double sigma_;
};
} // namespace
```

### Wiring into the wrapper

Inside the wrapper constructor, own the likelihood via a
`std::unique_ptr<genbart::likelihood>` member and pass `.get()` to
`genbart_block_config::lik`:

```cpp
likelihood_ = std::make_unique<my_custom_lik>(sigma_init);

genbart_block_config cfg;
cfg.name     = "r";
cfg.x_train  = X;
cfg.y_init   = y;
cfg.lik      = likelihood_.get();
cfg.ntrees   = ntrees;
cfg.hypers   = genbart::rjmcmc_hypers{};
impl_->add_child(std::make_unique<genbart_block>(std::move(cfg)));
```

The y_rep stochastic refresher (Sec.6a) still needs to know how to sample
from the likelihood; the codegen agent writes the family-specific draw
body (`rnorm`, `rpois`, rejection sampler for a general-purpose
custom family, etc.); the body obtains each nuisance parameter with `d.get`
from its own slot (a refresher over `likelihood_.get()` listed in
`declare_invalidates("r", ...)`, a `<nuisance> -> y_rep` edge, and a
per-sweep buffer for history mode), as `GBartHeteroscedastic.cpp` does
with `phi`.

### Safety checklist for custom likelihoods

- `log_f` MUST return `-std::numeric_limits<double>::infinity()`
  (never NaN) outside the support.
- `obs_info` MUST be non-negative.
- Any `exp`/`log` on unbounded lambda should use the same clamp pattern
  as `genbart::lik::poisson_lik` (safe_exp: clamp at +/-50) to avoid
  overflow inside the Laplace proposal.
- If the likelihood needs per-observation metadata (censoring
  indicators, trial counts, etc.), store in subclass state (vector
  keyed by `obs_i`) and consult via the `obs_i` argument; each such DATA
  argument still takes a `set_current` setter that also writes this
  subclass state (`stateful_interface.md` Sec.4.4).
- If update_nuisance uses RW-MH, tune `prop_sd` so acceptance rate
  lands in [0.2, 0.5] per Linero 2022 Sec.3.4 recommendations.

---

## 7. Assembly order (inside constructor)

The contract for the constructor and every member function of the wrapper
class is `skills/stateful_interface.md`; the templates of Sec.7-9 follow it.

1. Install data (under the constructor's argument names) + initial values: `impl_->data().set("y", y);`
2. Declare dependencies: `impl_->data().declare_dependencies("mu", {"y", "sigma"});`
3. (Optional) Register refreshers for deterministic derived quantities:
   `impl_->data().register_refresher("alpha", [](const AI4BayesCode::shared_data_t& d) -> arma::vec { ... });`
4. **For every refresher, declare which block invalidates it** --
   `impl_->data().declare_invalidates("<block_name>", {"alpha", ...});`

   This is the step that makes a derived quantity actually recompute.
   `register_refresher` only says HOW to compute `alpha`; `declare_invalidates`
   says WHEN. Without it, `refresh_derived_for()` finds nothing to refresh
   after that block steps, so `shared_data["alpha"]` keeps its INITIAL value
   for the whole run: `get_current()$alpha` is wrong forever, and a stateless
   `predict_at()` that reads it produces y_rep from a stale parameter -- with
   no error and no diagnostic. 24 of the 26 shipped examples that register a
   refresher also call this.

   Rule of thumb: every key you pass to `register_refresher` must appear in
   the invalidate list of whichever block(s) it is computed from.
5. **Seed the derived quantities once, before the first step**:
   `impl_->data().refresh_all();` after the last `add_child` of step 7, as
   the last line of setup. Otherwise
   `get_current()` and `predict_at()` on a freshly-constructed model read the
   placeholder the refresher was registered against. 16 shipped examples do this.
   A derived key that `set_current` recomputes itself (Sec.7a, "Derived keys
   after set_current") is declared with
   `impl_->data().declare_refreshed_after_set_current({"<key>", ...});`.
   `freeze("<block>")` then leaves that key out of its warning that the
   frozen block holds the keys of its `declare_invalidates` list stale, and
   emits no such warning when no key remains.
6. **Declare predict DAG edges** into `y_rep` and **register the y_rep
   stochastic refresher** (see Sec.6a above).
7. Add child blocks in Gibbs-sweep order: `impl_->add_child(...)`.

---

## 7a. set_current(X, y) dispatcher -- dynamic-N canonical pattern

**Hard rule (system_design.md Sec.7 rule 4 + rule 6).** If `X` or `y`
appears as a `set_current` key:
- **`p` (number of predictors) is strict** -- internal block state
  (beta, gamma, tau2, mixture cluster vectors, etc.) is allocated
  with length `p` at construction. Changing `p` requires
  reconstructing the wrapper; the dispatcher MUST reject p
  mismatches with a clear "reconstruct the wrapper" error message.
- **`N` (number of observations) is dynamic** -- Gibbs blocks read
  `N` dynamically from `y.n_elem` / `X.n_elem / p` inside their
  log-density / refresher lambdas. The dispatcher MUST update the
  cached `N_` field whenever `X` changes and, when `N` changes,
  resize the `y_rep` slot and clear the history (the mixin's
  `clear_history()`) in `keep_history_` mode.
- **Cross-check** `X.nrow` against `y.length` when both are in the
  same call. While they differ (`X` written alone with a new N), `step()`
  raises `ai4b::stop` naming both keys and both lengths, before any sweep.
- **Validate before writing**: every check that can raise precedes the
  first write, so a call that raises changes nothing.

`set_current`'s PRIMARY purpose is letting an outer sampler push DATA
inward -- imputed covariates, a working response from a sibling block, newly
arrived observations (missing data / hierarchical working latents / online
Bayes). "Data" means whatever the constructor takes as data, under the
model's own names; `X` and `y` in this section's title are just the commonest
case. An incomplete or wrong interface is the most severe bug class for the
generated samplers.

Before writing `set_current`, list separately:
  - what must flow OUT (parameters; `get_current()` reports these), and
  - what must flow IN (data an outer loop refreshes: covariates, offsets,
    exposures, any reference copy `step()` uses; `get_current(TRUE)` adds
    each DATA key under its constructor name).
Then, for EVERY written key, classify it as
  - **data** -- must survive `step()` unchanged, or
  - **parameter** -- `step()` is expected to resample it,
and write that classification into the `.method("set_current", ...)` doc
string. The distinction can differ WITHIN one key: in a censored-data
augmentation the censored cells are parameters and the observed cells are
data. Say so explicitly. `get_current(TRUE)` then returns the observed data
under the constructor name, and `get_current()` the imputed cells as a
separate parameter key.

A restore-from-reference-copy at the top of a sweep, e.g.

    if (cens[i] < 0.5) Z[i] = Z_obs[i];   // observed cells are data

is correct and worth keeping, but note what it does: it makes `Z_obs` the
value `step()` actually reads, so a setter that writes only `Z` is reverted on
the next sweep. Whatever the kernel reads is what the setter must write. A
defensive invariant that never fires in ordinary operation does nothing except
block the paths you have not anticipated yet, so it MUST ship with an explicit,
tested channel for the legitimate case. `set_current` appends no history row:
a child loader that records one (`bart_block::set_X` / `set_Y` / `set_data`)
runs with history recording off (BartNoise's `no_history_row_`).

**Read-only outputs are ACCEPTED and inert, not rejected.** Having settled what must be
writable, the remaining `get_current()` keys are derived quantities the sampler
produced -- a BART forest's `f_bart`, a genBART `r`, a fitted latent field.
`set_current` must accept those and do nothing with them, so that
`set_current(get_current())` round-trips: the map you hand back is the one you
were given. Accepting them has to be INERT -- the state after the call must be
bit-identical, not merely error-free. An unknown key (a typo, a STRUCTURE
argument name) is ignored, with ONE warning: the first statement of
`set_current` is `ai4b::warn_ignored_set_current_keys("<ClassName>::set_current",
params, {<every accepted key>});`, which names it and lists the accepted keys
(parameters, DATA keys, read-only keys); the accepted keys of the same call
are applied. Note this rule is about TOLERATING keys; it never tells
you which keys must be WRITTEN, which is the question above.

State this in the `.method("set_current", ...)` doc string, naming the
read-only keys and the route that DOES restore them (`set_tree()` for a
forest), and the STRUCTURE arguments, fixed at construction (the full list:
`stateful_interface.md` Sec.4.9). Never reject a key that `get_current()`
returns: `set_current(get_current())` produces no warning and changes nothing.

**A non-centered parameterization publishes the SAMPLED coordinate.**
If the model samples `z` and derives `u = tau * z`, the per-step history holds
`z` and `tau`; `u` exists only in `get_current()`. That asymmetry is fine, but
it is invisible to a reader who calls `get_history()` and finds no `u`, so the
model header MUST state the relation and which surface has which key -- e.g.
`u_g = tau * z_u_g (DERIVED)`, as `HierarchicalLM_joint.cpp` and
`IRT1PL_joint.cpp` do. Without that line the reader silently gets NULL.

### Canonical template

```cpp
void set_current(const AI4BayesCode::state_map& params) {
    // 1. Keys outside this list are ignored, with ONE warning.
    ai4b::warn_ignored_set_current_keys("<ClassName>::set_current", params,
        {"beta", "sigma",            // parameters (gamma, tau2, ...)
         "X", "y"});                 // DATA, constructor names
                                     // + every read-only key of get_current()

    // state_map is a name -> arma::vec map, so a design MATRIX arrives
    // FLATTENED: recover N as X.n_elem / p (p is fixed by block state).
    auto it_X = params.find("X");
    auto it_y = params.find("y");
    bool history_cleared = false;   // true once the X write clears the history

    // 2. Validate every key; nothing is written before this block ends.
    std::size_t N_new = N_;          // X's N if X is in the call, else the current N
    if (it_X != params.end()) {
        const arma::vec& X_new = it_X->second;
        if (X_new.n_elem == 0 || X_new.n_elem % p_ != 0) {
            ai4b::stop(
                "set_current: X length " + std::to_string(X_new.n_elem) +
                " is not a positive multiple of p = " + std::to_string(p_) +
                ". p is fixed by internal block state; reconstruct the "
                "wrapper to change p.");
        }
        N_new = X_new.n_elem / p_;
    }
    // Cross-check y against that N (also when y arrives alone).
    if (it_y != params.end() && it_y->second.n_elem != N_new) {
        ai4b::stop(
            "set_current: X implies N = " + std::to_string(N_new) +
            " but y has length " +
            std::to_string(it_y->second.n_elem));
    }
    // ... validate each parameter key (sigma, beta, ...) the same way:
    //     length, sign, range ...

    // 3. Write every copy step() uses: each parameter into its child
    //    (child.set_current) and shared_data, then the DATA keys.
    // ... write the parameter keys ...

    // -------- X write --------
    if (it_X != params.end()) {
        impl_->data().set("X", it_X->second);

        if (N_new != N_) {
            // y_rep slot resize so the refresher writes into a
            // right-sized buffer. The refresher reads N dynamically from
            // X.n_elem / p; do NOT capture N from constructor scope.
            impl_->data().set("y_rep", arma::vec(N_new, arma::fill::zeros));
            // History buffers from the previous N are now incomparable.
            // The condition is keep_history_ alone: do NOT add
            // `impl_->history_size() > 1`, which is false with 1 stored
            // draw (history_size() returns 1 with 0 and with 1 stored draw).
            // Call the mixin's clear_history(), NOT impl_->clear_history():
            // it also calls clear_extra_history_(), which empties the
            // wrapper's own per-sweep members.
            if (keep_history_) {
                clear_history();
                history_cleared = true;
            }
        }
        N_ = N_new;   // refresh cached N (system_design.md Sec.7 rule 6)
    }

    // -------- y write (validated in step 2) --------
    if (it_y != params.end()) impl_->data().set("y", it_y->second);

    // 4. Refresh every derived key the written values feed ("Derived keys
    //    after set_current" below).

    // Last statement: under R a warning can end the call before later writes.
    if (history_cleared)
        ai4b::warning(
            "set_current: X row count changed -- clearing history "
            "buffers (mixed-N history is unsupported).");
}

// While X and y differ in N (X written alone with a new N), step() raises
// before any sweep.
void step(int n_steps) {
    const std::size_t N_X = impl_->data().get("X").n_elem / p_;
    const std::size_t N_y = impl_->data().get("y").n_elem;
    if (N_X != N_y)
        ai4b::stop("<ClassName>::step: X has %d rows and y has length %d; write "
                   "the other key with the same N first", (int)N_X, (int)N_y);
    for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
}
```

### Derived keys after set_current

`impl_->data().set(...)` recomputes no derived key. A derived key that
`get_current()` or `predict_at()` uses is recomputed
inside `set_current` with `impl_->data().refresh_key("<key>")` (or
`refresh_derived_for("<block>")`, or `impl_->sync_child(i)` after a child
loader) after its inputs are written; every check that can raise precedes
the first write
(`SpikeSlabRJMCMC`: `eta` = X beta, after `beta` and after `X`). A write that
leaves a value unchanged leaves every derived key bit-identical, so
`set_current(get_current())` round-trips: skip the refresh, or recompute
exactly as `step()` does. A key that
only `step()` uses may instead be marked in `set_current` and recomputed by
`step(n > 0)` before the first sweep (`SpikeSlabRJMCMC`: `sse`). Declare each
key handled in one of these two ways with
`impl_->data().declare_refreshed_after_set_current(...)` (Sec.7 step 5), and
only if every `set_current` path handles it.

### Refresher capture rule (must hold)

The y_rep stochastic refresher (and any other refresher that uses X/y)
must compute N dynamically -- capture `p` (a true constant) from the
constructor scope but compute N from the data on each call (a fixed-N
model without a declared data input may capture N, Sec.6a Hard rule 2):

```cpp
// CORRECT -- N is derived from the scratch context dynamically
impl_->data().register_stochastic_refresher(
    "y_rep",
    [p](const AI4BayesCode::shared_data_t& d, std::mt19937_64& rng) {
        const arma::vec& X_flat = d.get("X");
        const std::size_t N_cur = X_flat.n_elem / p;   // DYNAMIC
        // ...
    });

// WRONG -- N captured from constructor scope; predict_at(list(X=X_new))
// with different N reads / writes out of bounds.
impl_->data().register_stochastic_refresher(
    "y_rep",
    [N, p](const AI4BayesCode::shared_data_t& d, std::mt19937_64& rng) {
        // N is the construction-time value; X_new size is ignored
        // ...
    });
```

### Anti-pattern (legacy wrappers -- DO NOT REPLICATE)

```cpp
// LEGACY (system_design Sec.7 rule 4 violation):
if (X_new.n_elem != N_ * p_)
    throw std::runtime_error("X dimensions must match construction");
// -- compares against frozen N_; rejects any legitimate N change.
```

If you ABSOLUTELY must keep N strict (e.g. because the model's prior
or block-state genuinely depends on training N -- rare; HMM hidden-state
length is one example), then say so explicitly in the error:

```cpp
// STRICT-N legitimate use (HMM, ARMA, change-point -- N is a model
// invariant, not just a data dimension):
if (X_new.n_elem / p_ != N_)
    ai4b::stop(
        "set_current: this model fixes N = %d at construction because "
        "<REASON>. To change N, reconstruct the wrapper.", (int)N_);
```

The validator's R1 `set_current` checks (validator.md, Layer 3 -- five
mandatory checks, any one failing is an R1 FAIL) and its L2 Check #6
`set_current` dispatcher sibling check accept EITHER the dynamic-N
canonical template OR the strict-N pattern with documented reason.

---

## 8. Class shape

```cpp
#include "AI4BayesCode/kernel_control_mixin.hpp"   // kernel-control CRTP + macros

class <ClassName>
    : public AI4BayesCode::kernel_control_mixin<<ClassName>> {   // ALWAYS inherit mixin
    friend class AI4BayesCode::kernel_control_mixin<<ClassName>>;   // ALWAYS the first line of the body
public:
    <ClassName>(/* DATA args (no default; arma::vec / arma::mat / int / double / bool, integer data as arma::vec), STRUCTURE args (may be required), every SETTINGS arg with a LITERAL default, int rng_seed = 1, bool keep_history = false, bool keep_tree = false (BART-family child only); a count is int, never std::size_t */);
    void                      step();                             // no-arg = 1 sweep; body is just `{ step(1); }`
    void                      step(int n_steps);                  // loops impl_->step(rng_) n_steps times (dynamic N: after the N check of Sec.7a)
    AI4BayesCode::state_map   get_current() const;                // parameters; backend-neutral; Rcpp/pybind auto-convert
    AI4BayesCode::state_map   get_current(bool include_data) const;   // true: + every DATA key under its constructor name
    void                      set_current(const AI4BayesCode::state_map& params);
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data) const;   // = predict_at(new_data, false)
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data,
                                         bool last_draw_only) const;                     // the OVERLOAD pair (see PREDICTING AT THE LAST DRAW ONLY)
    AI4BayesCode::dag_info    get_dag() const;                    // = impl_->get_dag()
    AI4BayesCode::history_map get_history() const;                // = impl_->get_history()
    // CONDITIONAL kernel-control method -- emit ONLY if the composite contains any
    // child whose supports_readapt() is true (nuts_block / joint_nuts_block;
    // see Sec.9). Then also add the
    // readapt_rng_ member below. Both a 4-arg method and a 3-arg
    // backward-compat forwarder are required; see Sec.9.
    void readapt_NUTS(int n, bool reset, int max_tree_depth, double target_accept);
    void readapt_NUTS(int n, bool reset = false, int max_tree_depth = -1);
    // CONDITIONAL tree methods -- emit ONLY if the composite contains a
    // bart_block / genbart_block / softbart_block child; each forwards to the
    // BART child (bound as in Sec.9). set_tree loads the forest with history
    // recording off, then writes the child's current() to its derived key
    // (f_bart), as BartNoise.cpp does; k BART-family children:
    // stateful_interface.md Sec.11.
    std::string               get_tree() const;
    void                      set_tree(const std::string& tree_s);
    std::vector<std::string>  get_tree_history() const;
    // Kernel-control category (freeze / unfreeze / get_frozen / clear_history) is provided
    // automatically by the kernel_control_mixin<Derived> base class -- do NOT
    // declare them here. The mixin's forwarders read this->impl_ (composite
    // pointer) via the CRTP static_cast; ensure `impl_` is a member named
    // exactly `impl_`. It is PRIVATE, so the first line of the body (above)
    // declares the mixin a friend, in every wrapper:
    //
    //     class <ClassName> : public AI4BayesCode::kernel_control_mixin<<ClassName>> {
    //         friend class AI4BayesCode::kernel_control_mixin<<ClassName>>;
    //     public:
    //
    // Without it the R and Python builds fail at
    // AI4BAYESCODE_BIND_KERNEL_CONTROL with "'impl_' is a private member",
    // while the STANDALONE build still passes -- the mixin's forwarders are
    // #ifdef-guarded and never instantiated there. Since Sec.5's authoring
    // order compiles standalone FIRST, omitting this line looks green until
    // delivery.
    // The RCPP_MODULE / PYBIND11_MODULE macros
    // AI4BAYESCODE_BIND_KERNEL_CONTROL(<ClassName>) /
    // AI4BAYESCODE_PYBIND_KERNEL_CONTROL(<ClassName>) bind them.
private:
    std::mt19937_64                             rng_;
    mutable std::mt19937_64                     predict_rng_;  // Sec.6a
    mutable std::mt19937_64                     readapt_rng_;  // Sec.9, NUTS-family only
    std::unique_ptr<AI4BayesCode::composite_block> impl_;    // mixin reads this
    bool                                        keep_history_ = false;
    bool                                        keep_tree_ = false;   // BART-family child only
};
```

**Constructor body (canonical):** construct `impl_` with a NAME string --
`impl_(std::make_unique<composite_block>("<ClassName>"))` in the init list
(the ONLY ctor is `composite_block(std::string name)`; NEVER pass a bool) --
then, as the LAST statement of the constructor body, enable history with
`if (keep_history_) impl_->set_keep_history(true);` (a BART-family wrapper
stores `keep_tree` in `keep_tree_` and puts
`if (keep_tree_) impl_->set_keep_tree(true);` right before it). The wrapper's
`keep_history` argument is stored in `keep_history_`, NOT forwarded to the
`composite_block` constructor. See `examples/GaussianLocationScale.cpp`
(ctor init list ~line 162, body ~line 211).

**Return BACKEND-NEUTRAL types -- NEVER `Rcpp::List` in the class methods.** They
return `AI4BayesCode::state_map` (= `unordered_map<string, arma::vec>`),
`history_map` (= `unordered_map<string, arma::mat>`), and `dag_info`; Rcpp **and**
pybind11 auto-convert them (codegen.md Sec.1). Declaring them `Rcpp::List` is the
obsolete R-only style and forces a manual conversion that does not compile.

**CONSTRUCT `impl_` with a NAME string -- the ONLY constructor is
`composite_block(std::string name)`:**

```cpp
// In the wrapper constructor init list:
impl_(std::make_unique<composite_block>("<ClassName>")),
keep_history_(keep_history)
```

- `std::make_unique<composite_block>("<ClassName>")` -- the **ONLY**
  constructor is `composite_block(std::string name)`. **NEVER** pass a
  `bool` / `keep_history` to it: `std::make_unique<composite_block>(keep_history)`
  **DOES NOT COMPILE** (there is no `composite_block(bool)` ctor). The
  wrapper's `keep_history` argument is stored in the `keep_history_`
  field, NOT forwarded to the `composite_block` constructor.
- **Enable per-draw history via a SEPARATE call in the constructor body**
  (NOT a ctor argument): `if (keep_history_) impl_->set_keep_history(true);`
  as the LAST statement of the constructor.
  Ground truth: `examples/GaussianLocationScale.cpp` line ~162
  (`std::make_unique<composite_block>("GaussianLocationScale")`) and
  line ~211 (`if (keep_history_) impl_->set_keep_history(true);`).

**The engine `impl_` (a `composite_block`) exposes ONLY these methods -- do not
invent others:**
- `impl_->step(rng_)` -- ONE Gibbs sweep; **LOOP it** for `n_steps`. It takes the
  rng **by reference**, NOT `impl_->step(n, rng)`.
- `impl_->set_keep_history(true)` -- enable per-draw history (call in the
  constructor body when `keep_history_` is true; see above).
- `impl_->set_keep_tree(true)` -- BART-family: store the forest of every
  stored draw (call when `keep_tree_` is true, right before the
  `set_keep_history` line).
- `impl_->current_named_outputs()` -> `state_map` (the current draw).
- `impl_->get_history()` -> `history_map`; `impl_->get_dag()` -> `dag_info`.
- `impl_->data()` (the shared DataContext: `.set(...)`, `.get(...)`, `.declare_dependencies(...)`,
  `.declare_invalidates(...)`, `.declare_data_input(...)`, `.register_refresher(...)`,
  `.register_stochastic_refresher(...)`, `.refresh_all()`, `.refresh_key(...)`,
  `.refresh_derived_for(...)`, `.declare_refreshed_after_set_current(...)`,
  `.valid_predict_inputs()`), `impl_->add_child(std::make_unique<...block>(...))`.
- `impl_->child(i)` -> `block_sampler&` -- needed to write `set_current` for a
  joint block: copy `jblk.current()` (jblk =
  `dynamic_cast<joint_nuts_block&>(impl_->child(0))`), overwrite the
  sub-parameter slices on the NATURAL scale (`jblk.sub_param_offset(name)`,
  `jblk.sub_param_dim(name)`), call `jblk.set_current(cat)`, then
  `impl_->sync_child(0)`. Every joint example calls `jblk.set_current(cat)`;
  `GaussianLocationScale.cpp`, `HierarchicalLM_joint.cpp`,
  `ICARSpatialGMRF.cpp`, `IRT1PL_joint.cpp` and `LinearRegJointMixed.cpp`
  instead build `cat` from the shared values of the keys not supplied;
  these five and `GPClassification.cpp`, `GPRegression.cpp` and
  `ODE_SIR.cpp` write `jblk.current_named_outputs()` with
  `impl_->data().set` in place of `sync_child`. Either way the shared keys
  take the values the block publishes, never the supplied ones: a
  constrained slot round-trips through its transform (`exp(log v)` can
  differ from `v` in the last bit) and `step()` writes the block's value, so
  a slot written with its supplied value and then frozen changes at the next
  `step()` (validator R1 slot-level freeze). `jblk.set_current(cat)` is the only documented route to
  `set_current` for joint sub-parameters.
- `impl_->sync_child(i)` -- writes child i's named outputs to the shared data
  and refreshes the keys it invalidates (after a child loader).
- `impl_->history_size()` and `impl_->clear_history()` -- NOT called by
  Sec.7a's `set_current` template, which calls the mixin's `clear_history()`
  (`impl_->clear_history()`, then `clear_extra_history_()`). `history_size()`
  returns 1 with 0 and with 1 stored draw.
- `impl_->freeze(...)` / `unfreeze(...)` / `get_frozen()` are reached through
  the kernel_control_mixin, not called directly. `freeze("<block>")` emits a
  warning that the keys of `<block>`'s `declare_invalidates` list are held
  stale, leaving out the keys declared with
  `declare_refreshed_after_set_current` (Sec.7 step 5).

There is **NO `impl_->get_current()`**. Assemble the class's `get_current()`
from shared_data, one entry per parameter (plus the derived keys it reports,
such as `f_bart`), on every call. The overload `get_current(bool include_data)`
adds, for `true`, every DATA constructor argument under its constructor name,
in the encoding `set_current` takes:

```cpp
AI4BayesCode::state_map get_current() const {
    AI4BayesCode::state_map out;
    out["mu"]    = impl_->data().get("mu");
    out["sigma"] = impl_->data().get("sigma");
    return out;
}

AI4BayesCode::state_map get_current(bool include_data) const {
    AI4BayesCode::state_map out = get_current();
    if (include_data) out["y"] = impl_->data().get("y");   // DATA, constructor name
    return out;
}
```

Two overloads, not one function with a default argument (that form does not
compile with `AI4BAYESCODE_BIND_GET_CURRENT`); Sec.9 binds them with
`AI4BAYESCODE_BIND_GET_CURRENT(<ClassName>)` /
`AI4BAYESCODE_PYBIND_GET_CURRENT(<ClassName>)`.

Do NOT `return impl_->current_named_outputs();`: `composite_block` does not
override it, so the base default returns `{ name() -> current() }` -- ONE entry
keyed by the wrapper's class name, holding the concatenation of every child's
vector. 40 of the 43 shipped examples assemble from `data().get(...)`
(OrderMCMCBN from its block's accessors; CategoricalIsingChainVI and
StructuredPottsVI take their VI keys from the VI block's accessors); none
returns `current_named_outputs()`.
The canonical, copy-this reference is `examples/GaussianLocationScale.cpp`
(its `get_current()` / `get_history` / `get_dag` bodies).

**NUTS-family note:** if the composite contains ANY child whose
`supports_readapt()` is true (`nuts_block`, `joint_nuts_block`, or a block
that owns a NUTS kernel), the wrapper MUST ALSO expose a conditional 7th
method `void readapt_NUTS(int n, bool reset, int max_tree_depth, double target_accept);`
plus a 3-arg backward-compat forwarder
`void readapt_NUTS(int n, bool reset = false, int max_tree_depth = -1);`
(the 3-arg form delegates to the 4-arg one with `target_accept = -1.0`,
the sentinel "leave current target unchanged"), and carry a 3rd RNG
member `mutable std::mt19937_64 readapt_rng_;` (seeded once in the ctor
init list). See Sec.9 "Conditional kernel-control method `readapt_NUTS`"
below for the exact wrapper-class additions and the
`examples/GaussianLocationScale.cpp` reference.

**History reset -- `clear_history()` and the `clear_extra_history_()` hook.**
`clear_history()` is provided by `kernel_control_mixin` and bound by both
`AI4BAYESCODE_BIND_KERNEL_CONTROL` and `AI4BAYESCODE_PYBIND_KERNEL_CONTROL` --
do NOT declare or bind it. It calls `impl_->clear_history()` and then the
wrapper's `clear_extra_history_()`; the current state, the RNG streams and the
tuning are unchanged. Until the next `step()`, `get_history()` and
`predict_at()` return the current draw as one row. A wrapper that records
per-sweep values in members
outside `impl_` (e.g. a `std::vector` that `step()` appends to and that
`get_history()` or `predict_at()` uses) MUST define a PUBLIC

```cpp
void clear_extra_history_() { <every such member>.clear(); }
```

that empties every such member, so that after `clear_history()` and `k >= 1` steps
every `get_history()` / `predict_at()` entry has `k` rows (`keep_history =
true`). In the class named in `kernel_control_mixin<...>`, a private hook is a
compile error unless that class declares the mixin a friend. Only that class's
hook is called: a hook declared in a class derived from a wrapper (`class Sub :
public Wrapper`) is not. Such a class declares instead
`void clear_history() { Wrapper::clear_history(); <own members>.clear(); }`,
which the binding macros call. A wrapper without such members defines no hook;
the mixin's no-op default applies.

Expose via `RCPP_MODULE(<ClassName>_module) { ... }`.

### Why `mutable std::mt19937_64 predict_rng_`

The wrapper owns TWO RNG streams (a NUTS-family wrapper also owns
`readapt_rng_`, Sec.9):
- `rng_` -- used by MCMC `step()`. Every `step()` call advances this stream.
- `predict_rng_` -- used by stochastic refreshers invoked via
  `predict_at` (y_rep sampling, see Sec.6a). Declared `mutable` so that
  `predict_at` can stay `const` while still advancing the RNG.

Both are seeded ONCE in the constructor from the user-provided seed
(with `predict_rng_` receiving the seed XORed with the golden-ratio
constant so the two streams are decoupled but reproducible):

```cpp
<ClassName>(..., int rng_seed = 1, bool keep_history = false)
    : rng_(rng_seed == 0
               ? std::mt19937_64{std::random_device{}()}
               : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
      predict_rng_(rng_seed == 0
               ? std::mt19937_64{std::random_device{}()}
               : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                 ^ 0x9E3779B97F4A7C15ULL}),
      ...
{ ... }
```

**Never call `std::random_device{}()` inside `predict_at`** -- it is
slow and non-reproducible on macOS (see validator Check #13). Seed
predict_rng_ once at construction and let it advance naturally across
predict_at calls.

### Initial values: NEVER expose by default

**Do NOT surface per-parameter initial values (e.g. `mu_init`,
`sigma_init`, `theta_init`, `beta_init`) as constructor arguments in
the generated class.** The wrapper must choose initial values
internally, deterministically, from the data and/or the prior -- for
example:
- Location (mu, alpha, beta): `mean(y)`, `0`, or `OLS(y ~ X)`
- Scale (sigma, tau): OLS residual SD when well-defined, else `sd(y)`
  (BART blocks: `bart_block::prior_sigest()` which is the calibrated
  `sigest`)
- Probability (p): the prior mean `a / (a + b)`, clamped away from 0/1
- Simplex (theta): the prior mean `alpha / sum(alpha)`
- Concentration (kappa, theta): `1.0` or the prior mean

Rationale: initial values affect MCMC warmup but not the target
posterior; exposing them pollutes the R-facing interface with knobs
that 99% of users don't need and can't set intelligently. A user who
genuinely wants overdispersed inits for R-hat diagnostics can call
`model$set_current(list(...))` **after** construction -- that's what
`set_current` is for.

**Exception (and the ONLY exception):** if the user explicitly asks
("expose `mu_init` as a constructor argument so I can tune it") during
the prior-elicitation flow, add it -- clearly marked `[init,
exposed by user request]` in the summary table. Do NOT offer it
proactively; only honor an explicit ask.

### predict_at method

Every generated class MUST include the backend-neutral overload pair
`AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map&) const`
(= `predict_at(new_data, false)`) and
`AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map&, bool last_draw_only) const`
(NEVER `Rcpp::List` -- see "Return BACKEND-NEUTRAL types" above;
the shipped examples use this signature). The behavior depends on (1) whether the model has data
inputs and (2) `use_history = keep_history_ && !last_draw_only`.

**WARNING Critical #1 (data_input forwarding):** if the constructor calls
`declare_data_input("...")` for ANY key, the `predict_at` wrapper
MUST accept that key in `new_data` and forward to
`impl_->predict_at(replaced, predict_rng_)`. **Do NOT hard-reject
non-empty `new_data` (throw if any data_input exists)** --
that silently breaks posterior predictive at new covariates
(compile + R-hat pass, but `predict_at(list(X = X_new))` errors or
uses the OLD X, producing meaningless predictions).

**WARNING Critical #2 (keep_history -> history-mode predict):** if the
class has a `keep_history_` field (constructor accepts `keep_history`
and stores per-draw history), `predict_at` MUST include a separate
branch, on `use_history` (never on `keep_history_` alone), that **loops
over all posterior draws** and returns an
`n_draws x N` matrix per refreshed key. A single-draw `predict_at`
under `keep_history_ = TRUE` is the silent-wrong-posterior-predictive
bug: the user expects the full posterior predictive distribution and
gets a single point estimate at the last MCMC iteration instead.

**WARNING Critical #3 (output = the declared predict DAG):**
`predict_at` accepts exactly the declared data inputs (any other key is
ignored with ONE warning that names it -- the call
`ai4b::warn_ignored_predict_keys("<ClassName>::predict_at", new_data,
impl_->data().valid_predict_inputs());` at the top of the templates below --
and is never passed to `impl_->predict_at`) and returns exactly the computed nodes
of the predict DAG (every target of `declare_predict_edges` that is not a
data input), in both branches. `predict_at(list())`
means every data input at its training value: install the training
value of a data input that `new_data` leaves out (unless it is withheld,
i.e. an unsupplied member of a partially supplied
`declare_data_input_group`; a group of which only members declared with
`declare_data_input_labels` are supplied withholds nothing), and return a
node the walk does not reach
(parents all parameters, a forest fit at the training X) from the
current state, or from each stored draw in history mode. See validator
Check #6.

**Refresher should use dynamic N**, not a captured constructor-time
`N`. Use `X_flat.n_elem / p` (or equivalent) so the refresher works
correctly when `predict_at(list(X = X_new))` provides a different
sample size:

```cpp
impl_->data().register_stochastic_refresher(
    "y_rep",
    [p](const AI4BayesCode::shared_data_t& d, std::mt19937_64& rng) {
        const arma::vec& X_flat = d.get("X");
        const std::size_t N_cur = X_flat.n_elem / p;   // DYNAMIC, not captured
        const arma::vec& beta   = d.get("beta");
        const double sigma      = d.get("sigma")[0];
        std::normal_distribution<double> norm(0.0, 1.0);   // N(mean 0, SD 1), SD not variance; E[X] = 0
        arma::vec y_rep(N_cur);
        for (std::size_t i = 0; i < N_cur; ++i) { /* ... */ }
        return y_rep;
    });
```

DO NOT capture `N` from the constructor scope (`[N, p](...)`) -- the
refresher then can't handle `predict_at(list(X = X_smaller))`.

#### Models with covariates (e.g. X in regression / BART)

**Required pattern: every covariate read by the y_rep refresher
must be BOTH `declare_data_input("X")` AND a source of
`declare_predict_edges("X", {"y_rep"})` (or to an intermediate
non-data-input).** As of the Pass-2 availability rule relaxation
(shared_data.hpp), these are NO LONGER mutually exclusive -- a
data_input with a default training value in shared_data counts as
"available" for any stochastic refresher that lists it as a
predict-DAG parent. predict_at(list()) samples y_rep at the
training X; predict_at(list(X = X_new)) replaces X in the scratch
context and the refresher samples at the new X. Both code paths
go through the SAME predict-DAG walk.

Why declare the edge AT ALL if the refresher reads `X` via
`d.get("X")` anyway? Two reasons, both critical:

1. **ai4bayescode_plot_dag visualisation.** Without the edge, `X` appears as an
   orphan node in the rendered DAG -- the user can't see that `X`
   produces `y_rep` in the generative story.
2. **Full-Reconstruction Discipline (validator Check #6 (B)/(C)/(D)).**
   Every key the refresher reads, except a DATA key whose value is
   used only for its size (validator #6 (C)), must be a declared
   direct parent of the refresher's output node.
   Reading an undeclared key is a silent contract violation; the
   validator's audit script flags it.

**Correct pattern (Gaussian regression):**

```cpp
impl_->data().declare_data_input("X");                       // X is replaceable
impl_->data().declare_predict_edges("X",     {"y_rep"});     // X -> y_rep (NEW)
impl_->data().declare_predict_edges("beta",  {"y_rep"});     // beta -> y_rep
impl_->data().declare_predict_edges("sigma", {"y_rep"});     // sigma -> y_rep
// Refresher reads d.get("X"), d.get("beta"), d.get("sigma") -- exactly
// the three declared parents.
```

**Also correct** (X feeds an intermediate non-data-input node, BART-
style): X -> f_bart (deterministic propagation via the bart_block's
`predict`), f_bart -> y_rep. Here X is on the predict DAG, but its
direct child is a *non*-data-input node, so y_rep's parents are all
available. See `examples/BartNoise.cpp` for this pattern.

Constructor declaration template:

Canonical wrapper template (non-BART; for BART see `BartNoise.cpp`,
which uses the same two-branch pattern with `bart_child.predict()`
and `bart_child.predict_history()` (one row per stored draw only with
`keep_tree = TRUE`) for history-mode):

```cpp
AI4BayesCode::history_map predict_at(
        const AI4BayesCode::state_map& new_data) const {
    return predict_at(new_data, /*last_draw_only=*/false);
}

AI4BayesCode::history_map predict_at(
        const AI4BayesCode::state_map& new_data, bool last_draw_only) const {
    const bool use_history = keep_history_ && !last_draw_only;
    // ---- Parse `new_data` once (shared by both modes) -------------
    // state_map is name -> arma::vec, so a design MATRIX arrives
    // FLATTENED (column-major, N_test * p).
    //
    // KEY NAMING -- the key is the MODEL's name for the variable ("X", "Z",
    // "y"), never a flattened alias ("X_flat", "Z_mat_flat", "phi_flat").
    // Flattening is how a matrix travels through state_map; the user did not
    // ask for it and should not have to know about it. These strings are the
    // ones they type:
    //
    //     m$predict_at(list(X = X_new))        # yes
    //     m$predict_at(list(X_flat = X_new))   # no -- what is X_flat?
    //
    // Use a `_flat` suffix freely for LOCAL C++ variables holding the flat
    // view; just never for a shared_data key that reaches predict_at().
    //
    // A key that is not a declared data input is ignored, with ONE warning
    // that names it and lists the declared data inputs; it is never passed
    // to impl_->predict_at, which raises for it. shared_data_t exposes
    // valid_predict_inputs() (the declared data-input keys, as an
    // unordered_set); there is NO is_data_input(key) and no
    // data_input_keys() member. Test membership with .count(key).
    ai4b::warn_ignored_predict_keys("<ClassName>::predict_at", new_data,
                                    impl_->data().valid_predict_inputs());
    bool has_X = false;
    arma::vec x_flat;
    auto it_X = new_data.find("X");
    if (it_X != new_data.end()) {
        x_flat = it_X->second;
        if (x_flat.n_elem == 0 || x_flat.n_elem % p_ != 0) {
            ai4b::stop(
                "<ClassName>::predict_at: X must be vectorised "
                "N_test * p (column-major); p = " + std::to_string(p_));
        }
        has_X = true;
    }
    // X to use this call: the user's new X if given, else the training X
    // (predict_at(list()) means every data input at its training value).
    const arma::vec& X_use = has_X ? x_flat : impl_->data().get("X");

    AI4BayesCode::history_map out;

    if (!use_history) {
        // ---- Single-draw path: one row, from the current state ----
        // replaced also holds the current value of every sampled key the
        // history path installs per draw, so a node whose parents are all
        // parameters is recomputed too.
        block_context replaced;
        replaced["X"]     = X_use;
        replaced["beta"]  = impl_->data().get("beta");
        replaced["sigma"] = impl_->data().get("sigma");
        block_context result = impl_->predict_at(replaced, predict_rng_);
        for (const auto& kv : result) {
            arma::mat m(1, kv.second.n_elem);
            for (std::size_t j = 0; j < kv.second.n_elem; ++j)
                m(0, j) = kv.second[j];
            out.emplace(kv.first, std::move(m));
        }
        return out;
    }

    // ---- History path: one row per retained draw --------------------
    // `composite_block::predict_at` accepts replaced keys in
    // `(data_inputs  U  block_names  U  declared predict-DAG sources)`.
    // The third set is what lets you replace ONE sub-output of a composite
    // block: `declare_predict_edges("beta", {"y_rep"})` makes "beta" a legal
    // key even though the block is named `gamma_beta_rj`.
    //
    // So `replaced[key] = ...` works whenever `key` has a predict edge -- and
    // if it does not, nothing downstream would recompute from it anyway.
    // Fall back to computing a node MANUALLY per draw only when the quantity
    // cannot be recovered from shared_data at all (a fitted BART forest at new
    // X, a GP kernel matrix), which is the same case that makes predict_at
    // raise its missing-refresher error.
    const AI4BayesCode::history_map hist = impl_->get_history();
    const arma::mat& beta_hist  = hist.at("beta");   // n_draws x p
    const arma::mat& sigma_hist = hist.at("sigma");  // n_draws x 1
    const arma::uword n_draws = beta_hist.n_rows;

    for (arma::uword d = 0; d < n_draws; ++d) {
        block_context replaced;                      // fresh per draw
        replaced["X"]     = X_use;
        replaced["beta"]  = beta_hist.row(d).t();
        replaced["sigma"] = sigma_hist.row(d).t();
        for (const auto& kv : impl_->predict_at(replaced, predict_rng_)) {
            auto it = out.find(kv.first);            // row d of every returned key
            if (it == out.end())
                it = out.emplace(kv.first, arma::mat(n_draws, kv.second.n_elem)).first;
            it->second.row(d) = kv.second.t();
        }
    }
    return out;
}
```

**When `impl_->predict_at` IS usable in history mode**: whenever every
sampled key the refresher reads is a data input, a child block name, or a
declared source of the predict DAG. The last case covers sub-outputs of a
composite block: `DirichletSimplex` replaces "theta", a sub-param of its
`theta_joint` block, because it declared
`declare_predict_edges("theta", {"y_rep"})`. Use the `replaced[key] = ...`
pattern -- see `BetaBernoulli.cpp`, `DirichletSimplex.cpp`.

Fall back to a manual per-draw computation only for a quantity that
shared_data cannot reproduce at all -- a fitted forest or kernel that has to
be re-evaluated by its own child (BartNoise.cpp, GPRegression.cpp).

The history-mode branch needs ALL the sampled keys that downstream
refreshers read. Enumerate each refresher's `d.get(...)` calls, pull
each key from `impl_->get_history()`, and set them in `replaced`
per draw; the single-draw path sets the same keys at their current values.
(Constants and `declare_data_input` keys are pulled from
`new_data` once, OUTSIDE the loop.)

Validate dimensions with `ai4b::stop`; a key that is not a declared data
input is ignored with the one warning above, never an error.
For BART children, call `bart_block::predict(X_new)` in the single-draw path
and `bart_block::predict_history(X_new)` in the history path, inject the
result into the `replaced` context before forwarding, and add it to the
output (`impl_->predict_at` returns no key of `replaced`). The forest of every
stored draw exists only with `keep_tree = TRUE`: with `keep_tree_` false and
more than one stored draw, the history path at new covariates raises
`ai4b::stop` with a message saying to construct with `keep_tree = TRUE`.

#### Models WITHOUT covariates (no `declare_data_input` calls)

Use this template ONLY when the constructor has no
`declare_data_input(...)` call:

The ONLY difference from the covariate case is that every key of `new_data`
is ignored, with the one warning -- the two branches below are otherwise
identical to the canonical wrapper. **`predict_at` still has to return `y_rep`**: validator Layer 3
R3 consumes `model$predict_at(list())$y_rep`, so a no-covariate model that
returns an empty map cannot be posterior-predictive-checked at all, and R3
silently has nothing to test.

```cpp
AI4BayesCode::history_map predict_at(
        const AI4BayesCode::state_map& new_data) const {
    return predict_at(new_data, /*last_draw_only=*/false);
}

AI4BayesCode::history_map predict_at(
        const AI4BayesCode::state_map& new_data, bool last_draw_only) const {
    const bool use_history = keep_history_ && !last_draw_only;
    // No declared data input: every key of new_data is ignored, with ONE
    // warning that names it.
    ai4b::warn_ignored_predict_keys("<ClassName>::predict_at", new_data,
                                    impl_->data().valid_predict_inputs());
    AI4BayesCode::history_map out;

    // Single-draw path: one row, from the CURRENT draw.
    if (!use_history) {
        block_context replaced;                      // sampled keys, current values
        replaced["mu"]    = impl_->data().get("mu");
        replaced["sigma"] = impl_->data().get("sigma");
        block_context result = impl_->predict_at(replaced, predict_rng_);
        for (const auto& kv : result) {
            arma::mat m(1, kv.second.n_elem);
            for (std::size_t j = 0; j < kv.second.n_elem; ++j)
                m(0, j) = kv.second[j];
            out.emplace(kv.first, std::move(m));
        }
        return out;
    }

    // History path: one row per retained draw. Same enumeration of sampled
    // keys as the covariate case -- see the canonical wrapper above.
    ...
}
```

Ground truth for the history path: `examples/BetaBernoulli.cpp` and
`examples/DirichletSimplex.cpp` (the sampled key is a block name or a
declared predict-DAG source, so the `replaced[key] = ...` pattern applies).

If you find yourself returning an empty `history_map()` -- from this branch
or any other -- STOP: that is the silent-broken-predict_at bug, and R3 will
report nothing rather than fail.

See `examples/BartNoise.cpp` for the canonical BART predict_at pattern,
`examples/GPRegression.cpp` for the GP + libgp kernel pattern (f integrated
out, recovered from the predictive equations), and
`examples/GPClassification.cpp` for the whitened variant (f = L z rebuilt
per draw before conditioning).

**Important:** predict_at is `const` -- it must NOT modify MCMC state.

---

## 9. Backend module declarations (R / Python / C++)

The `.cpp` file's tail declares how the class is exposed to the host
language. The same class body can serve all three backends as long as
all user-facing accessors return **backend-neutral types** from
`AI4BayesCode::types.hpp`:

| Accessor | Return type |
|---|---|
| `get_current()`, `get_current(bool)` | `AI4BayesCode::state_map` |
| `set_current()`  | takes `AI4BayesCode::state_map` |
| `get_history()`  | `AI4BayesCode::history_map` |
| `get_dag()`      | `AI4BayesCode::dag_info` |
| `predict_at()`   | returns `AI4BayesCode::history_map` (one row per draw) |
| `get_adaptation()` | `AI4BayesCode::adaptation_info` |

`Rcpp::wrap()` specializations (in `AI4BayesCode/rcpp_wrap.hpp`) and
pybind11 type casters (in `AI4BayesCode/pybind_casters.hpp`) convert these
to R lists / Python dicts automatically. Include the one that matches
your backend at the tail of the `.cpp`.

### Tail template -- choose based on `codegen.md` Sec.1, question 1
(which language the usage example is in)

#### Conditional kernel-control method `readapt_NUTS` (NUTS-family composites only)

<!-- FORK MARKER (2026-07-26 restore) [target_accept API expose, default=0.55]
     Section rewritten (from 060abe4's version) to document the 4-arg signature
     `readapt_NUTS(int n, bool reset, int max_tree_depth, double target_accept)`
     + 3-arg backward-compat forwarder. AI4BayesCode default target_accept is
     0.55 (not 0.8 -- a 0.8 wrapper default triggered a hierarchical funnel
     mixing regression on a stress model in earlier testing). REBASE NOTE:
     to switch back to a 0.8 default, change the "0.55" mentions here and
     in `skills/block_catalogue/{nuts,joint_nuts}_block.md`, then flip the
     initializer in `nuts_block.hpp` / `joint_nuts_block.hpp` (and restore
     060abe4's Change 2 pilot-freeze wrap in adapt_dense_metric_ /
     adapt_three_phase_warmup_ to keep F5.b passing). -->

**Rule:** if the wrapper's composite contains at least one
`nuts_block` or `joint_nuts_block`
child, the wrapper MUST expose a conditional kernel-control method
`readapt_NUTS` and carry a
3rd RNG member `readapt_rng_`. If the composite has no NUTS-family
child (pure BART, pure Gibbs, pure VI, pure HMM, pure SBP, pure
RJMCMC, pure slice), the wrapper has core-6 state methods + the
always-present kernel-control category (`freeze / unfreeze / get_frozen /
clear_history` via the mixin macro), 2 RNGs, and no `readapt_NUTS`
(a BART-family composite also has `get_tree / set_tree / get_tree_history`,
Sec.8). See
`system_design.md Sec.1` (core-6 + kernel-control formula, including
conditional `readapt_NUTS`), Sec.8 (3rd RNG), Sec.13 NUTS-family
contract, and `validator.md Sec.23` + `Sec.26`.

**ALWAYS register BOTH the 3-arg AND 4-arg forms.** The current
standard signature is
`readapt_NUTS(int n, bool reset, int max_tree_depth, double target_accept)`
plus a thin 3-arg backward-compat forwarder
`readapt_NUTS(int n, bool reset = false, int max_tree_depth = -1)` that
delegates to the 4-arg form with `target_accept = -1.0` (sentinel, "leave
current target unchanged"). Rcpp modules IGNORE C++ default args, so both
arities MUST be bound, with `AI4BAYESCODE_BIND_READAPT_NUTS(ClassName)`,
which emits both `.method("readapt_NUTS", ...)` overloads; pybind11 uses the
defaults given as `pybind11::arg(...) = v`, so
`AI4BAYESCODE_PYBIND_READAPT_NUTS(ClassName)` binds the 4-arg form alone,
with those defaults. Do NOT copy any shorter 2-arg
form seen in older examples. `max_tree_depth = -1` = "use each block's
configured depth" (the value the runner passes for essentially every
model); tuning to a positive value is RARE. `target_accept = -1.0` (or any
value <= 0 or > 1) = "leave each NUTS block's current target unchanged";
values in `(0, 1]` overwrite the block's dual-averaging target for this
call and all subsequent step()/readapt() calls (AI4BayesCode default is
`target_accept_rate = 0.55`, matching the vendored mcmclib default and
Hoffman-Gelman 2014). It behaves like Stan/PyMC `adapt_delta`: raising it
(0.8-0.99) takes smaller steps + more leapfrog work per iteration, which helps
stiff funnel / hierarchical / divergent geometries. (NOTE: through 2026-08-09 a
dual-averaging accept-stat bug -- the reference H0 drifted to the current sample
instead of the fixed trajectory start, deviating from HG2014 Alg 6 -- made
raising the target COLLAPSE the step size to max-tree-depth; FIXED 2026-08-10 in
`mcmclib/mcmc/nuts.hpp`, so raising is now safe.) Prefer 0.55; raise like
adapt_delta when a model diverges or mixes poorly. See `nuts_block_config` /
`joint_nuts_block_config` docs.

**Wrapper-class additions (NUTS-using wrappers only):**

```cpp
// Add to constructor init list, after predict_rng_(...)
readapt_rng_(rng_seed == 0
         ? std::mt19937_64{std::random_device{}()}
         : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                           ^ 0xBF58476D1CE4E5B9ULL}),

// Add to private member declarations, after predict_rng_
mutable std::mt19937_64 readapt_rng_;   // readapt_NUTS only (kernel-control method)

// Add to the wrapper's public method section (before private:)
/// Re-tune the sampler's step size (dual averaging; the mass matrix is
/// kept) without advancing the chain. Useful after set_current() changes
/// the data enough that the previous tuning no longer fits.
void readapt_NUTS(int n, bool reset, int max_tree_depth, double target_accept) {
    if (n < 0) ai4b::stop("readapt_NUTS: n must be non-negative");
    // composite_block::readapt_NUTS calls each NUTS child's readapt(), which
    // restores that child's chain state at its end; there is no
    // snapshot_state() API and no write-back here.
    // max_tree_depth: -1 = use each block's configured depth;
    //                 >0 = cap NUTS tree depth for these n adapt iters.
    // target_accept:  in (0, 1] overrides the block's dual-averaging
    //                 target (default 0.55); sentinel <= 0 or > 1 leaves
    //                 the current target unchanged.
    impl_->readapt_NUTS(static_cast<std::size_t>(n), reset, readapt_rng_,
                        max_tree_depth > 0
                            ? static_cast<std::size_t>(max_tree_depth) : 0,
                        target_accept);
}
/// 3-arg backward-compat overload. Rcpp modules ignore C++ default
/// args; both arities are exposed as separate bindings. From C++,
/// this forwarder keeps the pre-existing 3-arg call shape working.
void readapt_NUTS(int n, bool reset = false, int max_tree_depth = -1) {
    readapt_NUTS(n, reset, max_tree_depth, -1.0);
}
```

Mix constant `0xBF58476D1CE4E5B9ULL` (SplitMix64) MUST be the same
across all NUTS-using examples for consistency. Do not invent
alternates.

#### Emit BOTH module blocks -- the `.cpp` is ALWAYS dual-module

Always emit **both** the `RCPP_MODULE` block AND the `PYBIND11_MODULE` block
below, each under its own `#ifdef`, regardless of the runtime-backend answer
(codegen.md Sec.1). The same `.cpp` is then source-able in R
(`ai4bayescode_source` sets `-DAI4BAYESCODE_RCPP_MODULE`) AND in Python
(`AI4BayesCode.source` sets `-DAI4BAYESCODE_PYBIND_MODULE`) -- the backend
choice selects only the runner file, never which binding block(s) to write.

**Class declaration (all wrappers inherit `kernel_control_mixin`).**
Every wrapper class must inherit `AI4BayesCode::kernel_control_mixin<Derived>`
(CRTP) so it gets the R-facing forwarders for `freeze` / `unfreeze` /
`get_frozen`, and `clear_history()`, for free. Include the mixin header alongside the other
AI4BayesCode headers:

```cpp
#include "AI4BayesCode/kernel_control_mixin.hpp"

class <ClassName> : public AI4BayesCode::kernel_control_mixin<<ClassName>> {
    friend class AI4BayesCode::kernel_control_mixin<<ClassName>>;   // first line of the body
    // ... composite_block impl_; state; constructors; step / get_current / ...
};
```

**`RCPP_MODULE` block (R -- active when `AI4BAYESCODE_RCPP_MODULE` is defined):**

```cpp
#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(<ClassName>_module) {
    Rcpp::class_<ClassName>("<ClassName>")
        .constructor<...args...>("<docstring>")   // the full parameter-type list of the first declaration
        // Rcpp modules IGNORE C++ default args, so expose step() and step(int) as
        // two arity-dispatched overloads -> both `m$step()` and `m$step(n)` work.
        .method("step", (void (ClassName::*)())    &ClassName::step)
        .method("step", (void (ClassName::*)(int)) &ClassName::step)
        // get_current() and get_current(include_data): the macro binds both
        // arities; never a plain .method("get_current", ...).
        AI4BAYESCODE_BIND_GET_CURRENT(ClassName)
        .method("set_current",  &ClassName::set_current,
                "<doc string: parameter keys; each DATA key with its encoding and "
                "N rule; read-only keys and the member that restores each; "
                "STRUCTURE arguments, fixed at construction>")
        // predict_at is an OVERLOAD PAIR: Rcpp dispatches a method on ARITY
        // alone, so bind EACH arity with an explicit member-pointer cast --
        // one entry leaves the other call shape reporting no valid method.
        // Both come BEFORE AI4BAYESCODE_BIND_KERNEL_CONTROL, whose two-argument
        // predict_at misuse guard Rcpp calls instead when registered first.
        .method("predict_at",   (AI4BayesCode::history_map (ClassName::*)(const AI4BayesCode::state_map&) const)       &ClassName::predict_at)
        .method("predict_at",   (AI4BayesCode::history_map (ClassName::*)(const AI4BayesCode::state_map&, bool) const) &ClassName::predict_at)
        .method("get_dag",      &ClassName::get_dag)
        .method("get_history",  &ClassName::get_history)
        // CONDITIONAL, and the condition is a property of the MODEL, not of
        // your method list: emit this if and only if the composite CONTAINS a
        // NUTS-family child (supports_readapt() true: nuts_block /
        // joint_nuts_block). If it does, the
        // method is mandatory -- validator.md Check #23(0), no exception. A
        // NUTS chain that cannot be re-adapted cannot be used online or
        // sequentially, and the caller can only discover that by the method
        // being absent. A pure Gibbs / VI / BART model does NOT define
        // readapt_NUTS and must NOT emit this line.
        //
        // Use the macro. It binds BOTH arities, which is the whole reason it
        // exists: Rcpp modules dispatch on ARITY and ignore C++ default
        // arguments, so binding only (int, bool, int) leaves the documented
        // 4-argument call unreachable and binding only the 4-argument form
        // breaks every 3-argument call site.
        AI4BAYESCODE_BIND_READAPT_NUTS(ClassName)
        // CONDITIONAL -- emit if and only if the composite contains a
        // bart_block / genbart_block / softbart_block child (Sec.8).
        .method("get_tree",         &ClassName::get_tree)
        .method("set_tree",         &ClassName::set_tree)
        .method("get_tree_history", &ClassName::get_tree_history)
        // ALWAYS -- kernel-control category (interface.md Sec.1).
        // The macro emits `.method("freeze", ...)`, `.method("unfreeze", ...)`,
        // `.method("get_frozen", ...)`, `.method("clear_history", ...)` bound to the mixin's forwarders. It is
        // separate from AI4BAYESCODE_BIND_READAPT_NUTS because THIS one is
        // unconditional -- every wrapper inherits the mixin -- while
        // readapt_NUTS exists only on models that have a NUTS kernel.
        AI4BAYESCODE_BIND_KERNEL_CONTROL(ClassName);
}
#endif
```

Include `AI4BayesCode/rcpp_wrap.hpp` alongside the other AI4BayesCode headers.

PREDICTING AT THE LAST DRAW ONLY. A wrapper whose predict_at walks the
retained history takes a trailing switch, as an OVERLOAD so the existing
one-argument call keeps its meaning:

```cpp
history_map predict_at(const state_map& new_data) const {
    return predict_at(new_data, /*last_draw_only=*/false);
}
history_map predict_at(const state_map& new_data,
                       bool last_draw_only) const {
    const bool use_history = keep_history_ && !last_draw_only;
    ...                                  // branch on use_history
}
```

Branch on `use_history`, never on `keep_history_` directly. `true` takes the
single-draw path -- the one predict_at already takes when keep_history is
false -- WITHOUT giving up the retained history, which is what someone wants
who kept the history for diagnostics but needs one prediction rather than one
per draw.

An OVERLOAD, not a new method name: a caller writing `predict_at(x)` reaches
every sampler, including ones generated before the switch existed, and only
the two-argument form needs a newer one. A separate method would be absent on
those samplers, so code written against it would not run at all.

Bind BOTH arities. Rcpp dispatches a module method on ARITY ALONE, so each
arity needs its own `.method("predict_at", ...)` with an explicit
member-pointer cast to pick the overload, placed before
`AI4BAYESCODE_BIND_KERNEL_CONTROL`; pybind11 binds the two-argument one
with `pybind11::arg("last_draw_only") = false`. A wrapper that exposes its R
entry point as `predict_at_r(Rcpp::List)` needs the same pair there.

A wrapper whose `predict_at_r` checks the covariate's column count with
`ai4b::predict_input(new_data, "X", p_)` (rcpp_predict_guard.hpp) binds its
Python `predict_at` through the counterpart member, so that a 2-D numpy `X`
(flattened column-major, as R flattens a matrix) is checked the same way:

```cpp
#ifdef AI4BAYESCODE_PYBIND_MODULE
history_map predict_at_py(const AI4BayesCode::py_new_data& new_data,
                          bool last_draw_only) const {
    return predict_at(ai4b::predict_input(new_data, "X", p_), last_draw_only);
}
#endif
// in PYBIND11_MODULE:
//   .def("predict_at", &ClassName::predict_at_py,
//        pybind11::arg("new_data"), pybind11::arg("last_draw_only") = false)
```

NAMING CONSTRAINT ON CONSTRUCTOR PARAMETERS. R reaches a module constructor
through `methods::new(Class, ...)`, whose own first formal is named `Class`.
R's argument matching runs there FIRST, so a constructor parameter whose name
is a prefix of `Class` is bound to that formal instead of being forwarded, and
the call dies with a message about class definitions that names neither the
parameter nor the model. Never give a constructor parameter a name that is a
prefix of `Class`; spell the concept out instead. The same name must then be
used for the pybind11 arg label, so both frontends publish one name. Begin
each constructor declaration on its own line with `<ClassName>(` and no
`explicit`: the R parser locates the constructor by that pattern.

**`PYBIND11_MODULE` block (Python -- active when `AI4BAYESCODE_PYBIND_MODULE` is
defined). Emit this too, always -- right after the RCPP block:**

```cpp
#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"

PYBIND11_MODULE(<ClassName>, m) {
    AI4BayesCode::register_ai4bayescode_types(m);  // one-time DagInfo/AdaptationInfo bindings

    pybind11::class_<ClassName>(m, "<ClassName>")
        // Every `= default` here MIRRORS the default already written in the
        // C++ constructor signature; it is never the only place one lives.
        // The C++ signature is the source of the R defaults; the Python
        // defaults come only from this binding -- R recovers defaults by
        // parsing the signature, so a default that exists only in this
        // binding is optional in Python and mandatory in R. R can
        // reconstruct only a LITERAL default (bool, plain number with an
        // optional suffix or brace-init, `arma::vec()` / `arma::mat()`);
        // an expression, named constant, any other initialiser (`{}` included)
        // or string is treated as no default and the argument stays required
        // in R; one containing a comma (arma::vec(3, arma::fill::zeros),
        // {1.0, 2.0}) leaves the class with no named constructor.
        .def(pybind11::init<...args...>(),
             pybind11::arg("arg1"), pybind11::arg("arg2") = default_val, ...,
             "<docstring>")
        .def("step", (void (ClassName::*)())    &ClassName::step)          // model.step() = 1 sweep
        .def("step", (void (ClassName::*)(int)) &ClassName::step, pybind11::arg("n_steps"))
        // get_current(include_data=False); the macro replaces a plain
        // .def("get_current", ...), which does not compile with two overloads.
        AI4BAYESCODE_PYBIND_GET_CURRENT(ClassName)
        .def("set_current",  &ClassName::set_current, pybind11::arg("params"))
        // predict_at: cast to the two-argument overload and default the switch,
        // so predict_at(nd) and predict_at(nd, last_draw_only=True) both work.
        .def("predict_at",   (AI4BayesCode::history_map (ClassName::*)(const AI4BayesCode::state_map&, bool) const) &ClassName::predict_at,
             pybind11::arg("new_data"), pybind11::arg("last_draw_only") = false)
        .def("get_dag",      &ClassName::get_dag)
        .def("get_history",  &ClassName::get_history)
        // CONDITIONAL -- only emit if composite has NUTS-family child.
        // pybind11 uses the defaults given as pybind11::arg(...) = v, which
        // the macro writes for the 4-arg form, so ONE binding is enough
        // (unlike Rcpp above).
        AI4BAYESCODE_PYBIND_READAPT_NUTS(ClassName)
        // CONDITIONAL -- BART-family child only, as in the RCPP block.
        .def("get_tree",         &ClassName::get_tree)
        .def("set_tree",         &ClassName::set_tree, pybind11::arg("tree_s"))
        .def("get_tree_history", &ClassName::get_tree_history)
    // ALWAYS -- kernel-control category (interface.md Sec.1). No ';' before
    // it: the macro CONTINUES the .def chain and terminates the statement.
    // The macro emits `.def("freeze", ...)`, `.def("unfreeze", ...)`,
    // `.def("get_frozen", ...)`, `.def("clear_history", ...)` bound to the mixin's forwarders.
    AI4BAYESCODE_PYBIND_KERNEL_CONTROL(ClassName);
}
#endif
```

Python users invoke via `AI4BayesCode.source("MyModel.cpp")` (packaged; no path),
which sets `-DAI4BAYESCODE_PYBIND_MODULE` at compile time.

#### Dual-module (R + Python from the same .cpp -- all 43 shipped examples)

Guard both blocks; the active backend's `-D` define picks which one
compiles. See `examples/ODE_SIR.cpp` for a full dual-module reference.

#### C++ standalone (no host language -- testing or deployment)

Instead of a module block, emit a `main()` function at the end:

```cpp
int main(int argc, char** argv) {
    arma::vec y = load_from_csv(argv[1]);  // user-defined
    MyModel m(y, /*every exposed hyperparameter, positionally, in Sec.8 order*/ 10.0,
              /*rng_seed=*/42, /*keep_history=*/true);

    m.step(2000);  // warmup
    m.step(2000);  // keep

    auto hist = m.get_history();        // history_map
    auto dag  = m.get_dag();            // dag_info

    // Example: compute posterior mean of "mu"
    const auto& mu_hist = hist.at("mu");
    const double mu_pm = arma::mean(mu_hist.col(0));
    std::cout << "posterior mean(mu) = " << mu_pm << "\n";
    return 0;
}
```

Compile:
```
clang++ -std=c++17 -O2 \
    -I/path/to/AI4BayesCode/include \
    -I/path/to/AI4BayesCode/include/mcmclib \
    -I/path/to/AI4BayesCode/include/mcmclib/BaseMatrixOps/include \
    -DMCMC_ENABLE_ARMA_WRAPPERS -DARMA_DONT_USE_WRAPPER \
    MyModel.cpp -o MyModel -framework Accelerate
```

On Windows, use one of the two one-line recipes in "The validator runs it" above with
`MyModel.cpp -o MyModel.exe` (Rtools needs nothing else; with MSYS2, compile and run
from the "MSYS2 UCRT64" terminal, or with `C:/msys64/ucrt64/bin` first on PATH).

The `int main()` goes in ADDITION to both module blocks, each under its own
`#ifdef`, exactly as all 43 shipped examples do -- the `#if !defined(...)` fence
already keeps `main` out of the module builds. Never gate the binding blocks on
the runtime-backend answer. Useful
for benchmarking, embedding into a larger C++ program, or Docker
deployment.

### BART examples are dual-module like everything else

The BART kernels are pure C++ (`bart_pure_cpp/`): they store
data as `arma::mat` / `arma::vec` and draw from a seedable
`std::mt19937_64` (`bart_rng::set_seed`) in the pybind and standalone
builds (from R's generator in the Rcpp build, so there equal `rng_seed`
values give equal draws only after equal `set.seed()` calls), so nothing
about them requires R. Every BART-using example (BartNoise, SoftBartNoise, the four
GBart* wrappers, VCBart) ships BOTH module blocks plus the standalone
`int main()`, exactly like every other example. Generate BART models for
a Python backend normally -- there is no substitution rule.
