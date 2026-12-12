---
name: AI4BayesCode-codegen-priors
description: |
  Prior elicitation + block selection for AI4BayesCode code generation.
  Extracted from codegen.md (sections 2a, 2b, 2b.1, 2c-e, 3a). Covers:
  variance / scale prior discipline (Gelman 2006: Jeffreys default for an
  observation-noise scale, half-Normal for a group-level scale),
  block selection priority (specialized / structural blocks by
  applicability FIRST -> joint_nuts_block DEFAULT for the rest ->
  single nuts_block LOW and only for multi-dim -> gibbs avoided), the
  univariate slice sampler as the DEFAULT for any scalar sampled in its
  own block, Gibbs-block
  Checks #15/#16/#17, and the discrete-variable decision tree
  (Class 1-5) that governs when *_gibbs_block / rjmcmc_block /
  hmm_block is appropriate. The entry-point skill `codegen.md`
  points here for all prior + block decisions.
---

# AI4BayesCode codegen -- priors + block selection

Companion skill to `codegen.md`. Load this when resolving priors,
picking block types, auditing Gibbs usage, or classifying discrete
latents.

**MANDATORY -- every prior-clarifying question MUST be a structured
labeled-option prompt** (the mechanism is environment-dependent, per `start.md`
Sec.0 and `codegen.md` Sec.0): **in Claude Code, use the `AskUserQuestion` tool -- never
an inline "(a)/(b)/(c)" list; in an environment WITHOUT a structured-question tool
(Codex Default mode, Gemini CLI, plain chat), use the markdown labeled-option
fallback from `start.md` Sec.0.** Either way, NEVER skip the ask or silently use a
default. This applies to every "ask the user" moment below, including: prior on
variance / scale (Sec.2a), parameterization ambiguity (Sec."Parameterization
ambiguity"), missing hyperparameters on Gamma / Beta / Laplace / etc.,
conjugate-vs-NUTS block choice, and the discrete-variable decision tree (Sec.3a).
When this skill says "ask the user", "ask only when ...", or "propose them as
options", it is shorthand for "emit one structured labeled-option prompt". In
Claude Code specifically, inline option bullets are forbidden -- re-emit as
`AskUserQuestion`. The same rule is in `codegen.md` Sec.0.

**MANDATORY -- every prior-related `AskUserQuestion` call MUST include
a "Literature-informed" option** (or "LLM-informed" when web search
is unavailable). See the "Literature-informed prior elicitation"
section below for the elicitation workflow. Examples of questions
that must offer this option:
- Sec.2a: scale-prior choice (Jeffreys / HalfNormal / Inverse-Gamma /
  literature-informed).
- "Parameterization ambiguity": rate vs scale vs precision choice
  (defaults / user-specified / literature-informed).
- Missing hyperparameters on any informative-family prior (Gamma,
  Beta, Laplace, half-Cauchy, etc.).
- Any "(a) default / (b) alternative" picker.
Users should never have to ask "can you also try a literature-based
prior?" -- that option is always on offer.

**MANDATORY -- when prior elicitation completes and the workflow
moves to the model-confirmation step (DAG image + summary table in
`codegen.md` Sec.4), the DAG shown to the user MUST be a PREDICTION
DAG (generative / causal direction), NEVER a Gibbs / dependency
DAG.** This is the same MANDATORY rule stated in `codegen.md` Sec.3(b);
it is repeated here so that prior-elicitation transitions cannot
accidentally produce a Gibbs-style diagram. Concretely: edges go
from parents to children in the data-generating story, sibling
priors get no edges between them even when their Gibbs full
conditionals read each other (canonical counter-example:
spike-and-slab Laplace, where sigma and tau^2 are siblings -- both parents
of beta -- with no sigma<->tau^2 edge despite the slab term sigma^2tau^2 making the
Gibbs conditionals mutually dependent). See `codegen.md` Sec.3(b) for
the full rule and `system_design.md` Sec.4 for the Gibbs-vs-Predict
DAG distinction.

---

## 2a. Variance / scale parameter prior discipline (Gelman 2006)

The default depends on WHICH scale it is. The two cases differ in whether
the likelihood vanishes as the scale goes to zero, and that decides whether
the posterior is proper.

**OBSERVATION-NOISE scale (regression sigma, and any scale that appears
directly in the likelihood of >= 2 distinct observations) -- DEFAULT:**

    p(sigma) prop.to 1/sigma    (Jeffreys, scale-invariant noninformative)

**GROUP-LEVEL scale in a hierarchical model (tau, sigma_alpha -- the sd of
a random effect) -- DEFAULT:**

    tau ~ half-Normal(0, A),  A ~= 2.5 x data-scale

**Do NOT use Jeffreys on a group-level scale.** Gelman 2006 -- the paper
this section cites -- is the paper that shows p(tau) prop.to 1/tau
(equivalently, uniform on log tau) gives an IMPROPER POSTERIOR in the
hierarchical model: unlike the noise scale, the likelihood does not vanish
as tau -> 0, so the mass at log tau -> -inf diverges. Under the non-centered
parameterization, the default of this skill, it is strictly worse, because alpha_raw
absorbs the shrinkage and nothing at all penalises tau -> 0.

Nothing in the validator can see this. Measured on J = 8 groups, n_j = 10,
tau_true = 0.2, 20k + 20k, 2 chains: the Jeffreys default gives a posterior
mean tau of 0.0001 (max over 20k draws: 0.137) with R-hat 1.0000 on every
parameter, against 0.5806 under half-Normal(0, 5). Both chains agree on the
collapsed answer, so L3 R2 passes; R3's binary BPV gates on the mean, which
the intercept absorbs, so R3 passes too. The shipped
`examples/HierarchicalLM_joint.cpp` uses half-Normal(0, 5) on both tau and
sigma -- match it.

Equivalently p(log sigma) = constant. Parameterize as eta = log(sigma)
and the Jacobian of the transform exactly cancels the prior term --
the user's NATURAL-SCALE log-density contains the Jeffreys prior as
a `-log(sigma)` term, and `constraints::positive::wrap` adds the
`+log(sigma)` Jacobian, yielding a clean likelihood on eta-space.

**Precise arithmetic** (beware of common confusion): the likelihood
itself contains a `-N log(sigma)` term from the Gaussian normalization
`(2pi sigma^2)^{-N/2}`. That -N log(sigma) is part of the LIKELIHOOD,
NOT the prior; it does NOT cancel with the Jacobian. Only ONE
`-log(sigma)` (the Jeffreys prior term) cancels the ONE `+log(sigma)`
(the Jacobian). Example for Gaussian regression:

    natural-scale lp(sigma) = -(N+1) log(sigma) - SSE / (2 sigma^2)
                              ^^^^^^^^^^^^^^^^
                              -N log(sigma)  (likelihood normalization)
                              -log(sigma)    (Jeffreys prior)
                              = -(N+1) log(sigma)

    After wrap adds +log(sigma) Jacobian:
    unconstrained lp(eta)      = -N log(sigma) - SSE / (2 sigma^2)
                              = -N*eta - SSE / (2 exp(2eta))

See `examples/SpikeSlabRJMCMC.cpp` and
`examples/GaussianLocationScale.cpp` for reference implementations
of sigma with Jeffreys prior (a `univariate_slice_sampling_block` with
`constraints::positive::wrap`, and a POSITIVE `joint_nuts_block` slice,
respectively).

**PROHIBITED as default "noninformative":**

- `InverseGamma(epsilon, epsilon)` with small epsilon (Gelman 2006 Bayesian Analysis
  1(3):515-533 critique: improper at epsilon -> 0; posterior is highly
  sensitive to the choice of small epsilon; not actually noninformative).
- Any proper prior claiming to be "noninformative" without scale-
  invariance. `half-Cauchy` and `half-Normal` are WEAKLY informative,
  not noninformative -- use them only for a group-level scale
  (half-Normal, above) or as escape for sparse-info cases.

**ESCAPE when Jeffreys gives improper posterior (k=0 fallback):**

A scale parameter can receive ZERO effective data transiently --
e.g., slab variance in spike-and-slab when all gamma = 0
(sum_active beta^2 = 0); a per-group noise variance when a group has 0
members. Under Jeffreys, the conditional posterior in those states
is the improper prior itself and the chain is unstable.

**Recommended pattern** (used in `examples/SpikeSlabRJMCMC.cpp`):

1. **Keep Jeffreys as the main prior** -- whenever k >= 1 (nonzero
   effective data), the conditional is proper.
2. **Detect k=0 inside the natural-scale log-density** and return
   a **half-Normal(0, 1) fallback density**:
   ```cpp
   if (k == 0) {
       lp = -0.5 * tau * tau;   // half-Normal(0, 1)
       grad = -tau;
       return lp;
   }
   // normal case with k >= 1:
   lp = -(k+1) log(tau) - sum_b2 / (2 * sigma^2 * tau^2);
   ```
   The fallback softly pins tau near its reference scale (for the
   spike-and-slab sigma^2tau^2 parametrization, tau=1 is "signal scale =
   noise scale"). This is a transient state; as soon as any gamma_j
   activates, the main Jeffreys+likelihood density takes over and
   tau's posterior concentrates on the data-driven value.
3. **Initial-value guard** -- set initial state so k >= 1 at
   iteration 1 (e.g., marginal-OLS screening: pick the most-
   correlated predictor as the initial active signal).

This pattern keeps Jeffreys as the principled default for well-fed
posteriors and contains the degenerate state with minimal
intervention. It is the pattern the AI agent should use by default.

**For genuinely-sparse-info models** where k remains small
(< 5) throughout MCMC, half-Normal(0, A) with A ~= 2.5 x data-scale is
Gelman 2006's default weakly-informative choice. (This is a separate
condition from the hierarchical case above, which takes half-Normal at ANY
number of groups -- not only 2-3.) Don't use half-Cauchy unless
the scale parameter truly is hard to identify -- its polynomial tail
is slower for NUTS.

`examples/SpikeSlabRJMCMC.cpp` tau block uses Jeffreys + k=0
fallback. The Ishwaran & Rao 2005 JASA sigma^2tau^2 parametrization (tau
dimensionless) makes Jeffreys the natural choice on tau.

**Subtle warmup concern (known limitation).** If tau is sampled by
NUTS and k=0 is entered during its initial dual-averaging warmup,
the step size adapts against the half-Normal(0, 1) fallback geometry
(tight, low curvature), then may be suboptimal when k flips to >= 1 and the
geometry changes to Jeffreys + slab likelihood. In practice the
marginal-OLS `gamma_init` guarantees k >= 1 from iteration 1, so
the first warmup iteration is already in the "real" regime and
this concern is rare. If you write a new model where k=0 is a
likely early state (e.g., no good marginal-screening signal), run
an extra sanity warmup step before letting the chain sample.

**INFORMATIVE IG prior** is ONLY appropriate when the user explicitly
provides hyperparameters from external knowledge (e.g., BART's
calibrated IG using sigest -- see below). NEVER use IG as a default.

---

## 2b. Block selection priority

Selection is TWO-PHASE -- NOT "the first item in the list wins":

**Phase 1 -- specialized / structural blocks claim what they match
(checked FIRST, by applicability).** If the model's structure is targeted
by a specialized block -- discrete latent (HMM / Ising / Potts), random
parameter-space dimension (variable selection / model averaging ->
`rjmcmc_block`, per Sec.3a), sparse GMRF / CAR / ICAR, GP latent, tree
ensemble (BART), or a blessed conjugate structure -- route those parameters
to that block. For these, joint NUTS is at best slower and for some
(discrete latent, random dimension) is structurally INAPPLICABLE (NUTS
cannot sample discrete states or a point-mass spike). A specialized block
that genuinely matches the structure ALWAYS outranks joint NUTS.

**Phase 2 -- `joint_nuts_block` is the DEFAULT for everything left.** Every
continuous parameter NOT claimed in Phase 1 goes into ONE `joint_nuts_block`.
This is unchanged and is the common case. The only question Phase 2 raises is
what to do with a parameter you deliberately break OUT of the joint block: if
it is a SCALAR, it goes to `univariate_slice_sampling_block`, not to a
standalone `nuts_block` (item 2a below).

The numbered list below is a CATALOGUE of block types, NOT a priority
rank -- do NOT read "item 1" as "try this first":

1. **`joint_nuts_block`** -- **DEFAULT for continuous parameters.**
   Collect ALL continuous parameters not claimed by a specialized
   block (RJ / BART / HMM / GP / GMRF / whitelist Gibbs -- items 3+
   below, which are checked first by applicability) into ONE
   `joint_nuts_block` sampled over the concatenated unconstrained
   vector. Per-slice `joint_constraint` (REAL / POSITIVE) handles
   mixed support in a single block; the user's log-density stays
   natural-scale (the block adds each slice's Jacobian via
   `constraints::<kind>::wrap` -- system_design.md Sec.10.1).

   **Do NOT force a decomposition to fit existing blocks.** Block-
   decomposed per-parameter NUTS was a tooling concession; the
   generator can now write a correct joint natural-scale log-density
   directly. When a model has no matching specialized block, WRITE
   THE JOINT LOG-DENSITY rather than contorting the model into our
   block menu -- a single `joint_nuts_block` over a hand-written
   log-density is the flexible default. Coupled parameters
   (correlation -> 0.9 in collinear designs, hierarchical scales,
   VAR / spectral coupling) mix ~10x slower per ESS when split, and
   FREEZE outright on funnels -- so joint is the default, not an
   optimization.

   **Funnel pattern (S1; positive scale, variance, OR precision + raw
   effects) -> non-centered reparameterization** (the default for
   every scale-governed random effect). Commonly missed: the VARIANCE form
   (`var ~ InvGamma; raw_j ~ Normal(*, sqrt(var))`) and precision form
   (`prec ~ Gamma; Normal(*, 1/sqrt(prec))`) -- the Gaussian-hier / ARD /
   Neal-1996 BNN standard (weight-variance BNN / ridge / ARD), missed because "scale" never
   appears and `var` is conjugate (tempting a wrong Gibbs update; it
   FREEZES: a centered scale-governed hierarchical model -> ESS = NA, R-hat >> 1). The full
   recipe, the sqrt mapping, and the data-informativeness caveat (a level
   kept centered or partially non-centered for strongly-informative groups
   requires a `// Sampling note: <reason>` line, the reason stating that
   data property, within the 20 lines above the code that declares the
   level -- Check #24(a))
   live in **`skills/joint_nuts_failure.md` (Mode 1)** -- follow it; do
   not restate it here. Validator Check #24 enforces.

   **Ridge pattern (S2; correlated latents, NO scale funnel) -> marginalize /
   decorrelate.** GP / spline coefficients (collinear basis) or random-walk / AR
   states (prior-induced) ride a correlated ridge that NCR does NOT fix.
   MARGINALIZE a conjugate Gaussian-linear latent (kills funnel + ridge at
   once); else QR-decorrelate the basis, or use a dense metric for a state
   ridge. Full S1/S2 signature + fix ladder in `joint_nuts_failure.md` -- load
   it only if a pattern matches or R2 fails; do NOT restate here.

   Fill in `joint_nuts_block_config` directly (fields
   `log_density_grad` / `initial_cat`); POSITIVE and all per-slice
   constraints are fully supported, alongside the dense / 3-phase /
   diagonal metric paths. See `examples/HSGPRegression.cpp` and
   `examples/HierarchicalLM_MultivariateRE.cpp` for per-slice-constraint
   (POSITIVE, CHOLESKY_CORR) + dense-metric templates. Validator Check #11
   (+ #24).
2. **`nuts_block`** -- standalone NUTS. **LOW priority, and for a SCALAR
   parameter it is the wrong tool** -- a scalar broken out of the joint
   block goes to `univariate_slice_sampling_block` (item 2a). What is
   left for a standalone `nuts_block` is a MULTI-DIMENSIONAL group kept
   out of the joint block: a post-NCR funnel branch that cannot share
   the joint metric, or a high-dim block with obvious conditional
   independence the generator chooses to isolate. Always correct as a
   fallback (NUTS on a Jacobian-wrapped log-density is never
   wrong-target), just slower per ESS than joint when parameters are
   coupled. Validator Check #11 does not apply.

2a. **`univariate_slice_sampling_block`** -- **the default for a SCALAR
   parameter that is sampled in its own block.** Neal 2003 stepping-out
   + shrinkage. Same authoring burden as NUTS minus the gradient: the
   user writes one natural-scale log-density and nothing else, so
   Check #12 does not apply. It has no step size, so it cannot be
   frozen out of date -- which is the failure a scalar NUTS block is
   prone to, because Check #20 requires the step size to stay frozen
   after warmup while the scalar's conditional keeps moving with its
   Gibbs siblings. The nearest measurement is the truncated-DP one in
   `block_catalogue/cluster_atom_block.md`: a per-component
   `joint_nuts_block` (2 params per component, one frozen step size)
   froze 15% of sweeps at rank R-hat 1.0866, while the slice-backed
   block froze 0% at 1.0018. That arm is per-component, not a scalar
   block, so read it as evidence about a FROZEN STEP SIZE under a
   moving conditional -- the mechanism, which is identical for a
   scalar -- not as a scalar-vs-scalar benchmark.
   `initial_unc` MUST be length 1 -- that is what makes "scalar" the
   trigger. See Sec.2b.1.
3. **`rjmcmc_block`** -- trans-dimensional. Class 4; only applicable
   when the parameter space dimension is itself a random variable
   (state space is not a fixed-dim manifold). See Sec.3a below and
   Sec.11.2(a) of `system_design.md`.
4. **`bart_block` / `genbart_block`** -- tree-based nonparametric
   regression. Specialized; both pull in GPL-2.0-or-later.
   - `bart_block`: vanilla Gaussian BART via Bayesian backfitting
     (Chipman et al. 2010) with CONJUGATE closed-form Gaussian-leaf
     draws -- FAST. **This is the DEFAULT for any real-valued response
     with constant noise variance** (`y ~ N(BART(X), sigma^2)`,
     including probit BART via Albert-Chib augmentation). **Additive
     combinations of ensembles are ALSO `bart_block`, not genbart** --
     VC-BART / varying-coefficient (`mu = sum_j beta_j(Z) * x_j`, each
     `beta_j` its own BART) is built by composing one `bart_block` per
     ensemble via Gibbs backfitting, with `weights_key` carrying the
     per-obs `x_ij` scaling (see the `bart_block` card "Composite /
     varying-coefficient BART via BACKFITTING"). The AI tends to
     mis-route these to `genbart_block` + a custom likelihood -- don't.
   - `genbart_block`: Linero 2022 generalized-BART via **RJMCMC** with
     Laplace leaf proposals -- a GENERIC engine that is **substantially
     SLOWER than `bart_block`** (no conjugate leaf; every leaf update
     runs a Laplace approximation, `score`/`obs_info` called n times
     per tree). **It is a LAST RESORT.** Before choosing it, WALK THE
     `bart_block` REDUCTION LADDER (in the `genbart_block` card): (1)
     Gaussian direct, (2) data augmentation -> `bart_block` (e.g. probit),
     (3) additive/varying-coefficient via backfitting + `weights_key`,
     (4) known per-obs weights -> `weights_key`, (5) Gaussian working
     response -> `working_response_key`. Use `genbart_block` **ONLY when
     EVERY rung fails** -- a genuinely non-Gaussian likelihood in `f`
     (Logistic / Poisson / NB / AFT / Beta / Gamma_shape / Beta-Binomial /
     unknown-variance heteroscedastic / user-supplied). WARNING **Do NOT use
     `genbart_block + normal_lik` for a standard homoscedastic Gaussian
     regression -- that is exactly `bart_block`, only sampled far slower.** `normal_lik` exists for
     composition, not as the Gaussian default. (Custom families outside
     the 10 shipped: subclass `genbart::likelihood`; see
     `codegen_cpp.md Sec.6d`.)
5. **`hmm_block`** -- exact forward-filter backward-sample for
   finite-state Hidden Markov Models.

   **Bayesian-nonparametric mixture infrastructure (SHIPPED 2026-05-02):**
   - **`stick_breaking_block`** -- truncated stick-breaking simplex,
     covers DP / PY / ... / custom Beta-stick processes via user-supplied
     `a_fn` / `b_fn`. See `block_catalogue/index.md`.
   - **`normal_gamma_cluster_gibbs_block`** -- vectorized diagonal
     Normal-Gamma cluster sampler over K_trunc clusters with empty-
     cluster prior draws.
   - **`bnp_utils.hpp`** -- header-only CRP / PY weight + log-prior
     helpers for user-written log_probs_fn / refreshers.

   Reference examples: `DPGaussianMixture.cpp`, `PYGaussianMixture.cpp`,
   `DPGaussianMixture_DerivedAlpha.cpp`. The composition recipe is in
   `block_catalogue/index.md` "BNP example summary"; `gamma_gibbs_block`
   (closed-form scalar Gamma update; not for DP alpha under truncated SBP,
   `block_catalogue/bnp_example_summary.md`), `niw_cluster_gibbs_block`
   (full-covariance NIW) and `split_merge_block` (Jain-Neal 2004 partition
   acceleration) all SHIP; each has a header and a catalogue card.
6. **`pg_logistic_block`** -- Bayesian logistic regression via
   Polya-Gamma data augmentation, 10-100x faster than NUTS-on-logistic
   for p < 1000.
   WARNING **LINEAR LOGISTIC ONLY.** Hard-scope limitation: the predictor
   must be `X' beta`. **DO NOT use for logistic BART** (where f(X_i)
   is a tree ensemble) -- PG augmentation breaks BART's Gaussian-
   observation tree-location identifiability. For logistic BART,
   use `genbart_block + genbart::lik::logistic_lik` (see
   `examples/GBartLogistic.cpp`) instead.
   WARNING **Use `pg_logistic_block` ONLY with a PROPER, INFORMATIVE Gaussian
   prior on the coefficients** -- PG's stability rests on the prior's precision
   floor; NUTS needs none. Otherwise put the natural-scale logistic log-density
   in a `joint_nuts_block`. Route to NUTS when the coefficient prior is:
   (a) **flat / improper** (incl. a "numerically flat" `N(0, ~1e8)` faking one)
   -- PG runs away: on a (quasi-)separated dataset `omega -> 0`,
   `X'Omega X -> 0`, `beta`'s conditional variance -> inf, and `beta` -> `+/-1e9`
   (an absorbing state; R-hat explodes, coverage collapses);
   (b) **weakly-informative** -- the precision floor is thin, so prefer NUTS for
   robustness (this is the default -- do not "rescue" PG with a weak prior);
   (c) **non-Gaussian** -- the SHIPPED block takes only a fixed Gaussian
   `prior_cov`. (A Gaussian SCALE-MIXTURE prior -- Student-t / Laplace /
   horseshoe / Cauchy -- can in principle KEEP PG by adding its scale latent as
   an extra Gibbs block; this system instead routes such shrinkage priors to
   NUTS, see `joint_nuts_failure.md` Form G. A genuinely non-scale-mixture prior
   needs NUTS regardless.)
   NUTS targets the posterior directly (no collapsing `omega` augmentation) and
   is stable in all cases.
7. **Gaussian Process blocks** -- architecture chosen by the
   observation likelihood:

   ### Architectural rule (mandatory)

   | Observation likelihood | f admits closed-form integral? | Architecture |
   |---|---|---|
   | Gaussian | YES (`p(y\|theta) = N(y \| 0, K + sigma^2 I)`) | **Marginal**: sample only hyperparameters |
   | Bernoulli, Poisson, Student-t, Negative-Binomial, ... | NO | **Whitened joint NUTS**: sample `z ~ N(0, I)`, recover `f = L(amp, ell) * z` |

   Every reference GP library (Stan, libgp, GaussianProcesses, GPy,
   GPflow) follows the same rule: marginalize f when you can; sample
   a whitened latent when you must. AI4BayesCode follows this
   convention.

   ### Marginal architecture (Gaussian observations)

   See `examples/GPRegression.cpp`. One `joint_nuts_block` over
   the three positive hyperparameters (amplitude, lengthscale, sigma)
   targets `y ~ N(0, K + sigma^2 I)`. Analytic gradient via Rasmussen &
   Williams Sec.5.5 Eq. (5.9). f is recovered at predict time via the
   closed-form posterior conditional. NO `elliptical_slice_sampling_block`,
   NO latent f or z in the sampling state.

   ### Whitened architecture (non-Gaussian observations)

   See `examples/GPClassification.cpp`. The latent is reparameterised
   as `z ~ N(0, I)` and recovered as `f = L(amp, ell) * z` wherever a
   likelihood evaluation needs f. `(amp, ell, z)` all go in ONE
   `joint_nuts_block` -- sub_params `[{amp,1,POSITIVE},
   {ell,1,POSITIVE},{z,N,REAL}]`, diagonal metric -- targeting

       loglik(y | L z) - 0.5 z'z + log p(amp) + log p(ell)

   The GP prior's `-0.5 log|K|` cancels against the whitening
   Jacobian, so only z's unit-Normal survives. Whitening is what stops
   the `(amp ~= 0, f ~= 0)` collapse of the centered parameterisation:
   z's prior does not depend on `(amp, ell)`, so the hyperparameters
   see the data through the likelihood only.

   **Do NOT alternate.** Sampling z with an
   `elliptical_slice_sampling_block` and `(amp, ell)` in a separate
   block is whitened but still Gibbs, and with z held fixed
   `f = L(theta) z` is a deterministic function of theta, so
   `p(theta | z, y)` is far sharper than `p(theta | y)` and the
   alternation random-walks. Measured on `GPClassification.cpp`'s own
   dataset at 4 chains x (1000 + 2000): amp R-hat 1.62 (ESS 7) with a
   diagonal metric, 1.10 (ESS 28) with a dense one, versus 1.001
   (ESS 1937) for the single joint block.

   **Jitter multiplicatively.** Write `K = amp^2 (R + eps I)` rather
   than `amp^2 R + eps I`. Then `L = amp * L_R` holds exactly, so
   `df/d amp = f / amp` and the amplitude gradient is
   `(r . f) / amp` in O(N), with `r = d loglik / d f`. Only the
   lengthscale then needs the Cholesky derivative
   `dL = L Phi(L^-1 dK L^-T)`, `Phi(A) = tril(A)` with the diagonal
   halved (Murray 2016); `dK/d ell = amp^2 R .* r_ij^2 / ell^3` uses
   the UN-jittered R.

   See `block_catalogue/index.md` **"GP convergence troubleshooting
   ladder"** for the escalation order, and **"GP composition recipes"**
   for heteroscedastic / hierarchical / multi-output GP patterns.

   ### ODE models: FIRST decide whether the system is linear

   Before reaching for any integrator, write the right-hand side out and
   check whether it is LINEAR IN THE STATE with coefficients that do not
   depend on t:
       y'(t) = A(theta) y(t) + b(theta)
   Whether it holds is a property of the equations, not of the field the
   model comes from: decide it from the RHS. When it holds, the solution is EXACT: `ode::linear(A, b, y0,
   ts)` for the trajectory and `ode::linear_sens(A, b, y0, ts, dA, db, dy0)`
   for the trajectory plus analytic sensitivities, both in
   `AI4BayesCode/ode_linear.hpp`. The wrapper builds `A(theta)`, `b(theta)`,
   `y0(theta)` and their derivatives `dA/dtheta_j`, `db/dtheta_j`,
   `dy0/dtheta_j` in closed form -- they are elementary for a linear system
   -- as three vectors of the SAME length p, one entry per parameter (a
   quantity with no dependence on theta_j gets an explicit zero matrix or
   vector of the right shape; a shorter or empty vector throws) -- and
   `linear_sens` returns the same `ode::rk45_sens_result` that
   `ode::sens_chain(res, dlp_dy)` consumes, so the gradient contraction is
   identical to the rk45 path. A linear system MUST take this path; using
   rk45 on it is a validator failure. It is not a speed preference: on a
   linear ODE model the integrator's step-size noise sits on top of the
   posterior and defeats NUTS adaptation, and in the stiff region of parameter
   space -- which a chain visits constantly -- rk45 at the library tolerance
   is not merely slower but WRONG in the small component. Measured on a
   linear ODE model: 6x faster on benign parameters, ~500x in
   the stiff region, with rk45's small-component error at 1.8e-4 relative.

   Only when the RHS is genuinely nonlinear in y, or its coefficients depend
   on t, does the integrator below apply.

   ### Nonlinear ODE-model gradients: forward sensitivities by DEFAULT

   ODE likelihood on trajectory y(t; theta): DEFAULT gradient is ONE
   augmented solve `ode::rk45_sens_fd_inplace(f_ip, y0, ts, theta, ...)`
   (allocation-free) + `ode::sens_chain(res, dlp_dy)`. Model supplies an
   in-place RHS `void f_ip(double t, const double* y, const double* theta,
   double* dy)`; the LIBRARY finite-differences it (never hand-write a
   Jacobian; no runtime autodiff). dlp_dy(k,j) = d(log target)/d y_j at obs
   time k gives the ODE-mediated grad; ADD direct theta terms by hand
   (priors, noise scale); seed IC params via `S0`. Solve tol is FIXED at 1e-6
   by the library (`RK45_TOL_FLOOR` clamps any looser rtol/atol -- do NOT try
   to loosen it for speed; it is not a tunable).
   Ref `examples/ODE_SIR.cpp`. (Faster than central FD even at small p;
   OVERTURNS the old "not worth it at small p" note.)

   FALLBACK central FD (1 + 2p `ode::rk45` solves) when: (a) non-smooth
   RHS; (b) log target does not factor as d(log target)/d y * S + analytic
   direct terms (foolproof; hand weights risk a SEMANTIC bug); (c) over the
   in-place caps -- try heap `ode::rk45_sens_fd` first. autodiff
   `ode::rk45_sens` = validation only.
8. **`gmrf_precision_block`** -- Gaussian Markov Random Field latent
   (sparse precision matrix Q). Rue 2001 sparse-Cholesky direct
   sampler via Eigen SimplicialLLT + AMD reordering, with optional
   sum-to-zero constraint. Use for the latent component when its
   prior takes the form `pi(x) prop.to exp{-1/2 x^T Q x + b^T x}` with Q
   sparse PSD. Reference templates: `examples/GMRFPrior.cpp`,
   `examples/ICARSpatialGMRF.cpp`.
9. **`ising_cluster_block`** -- Discrete Markov Random Field on a
   user-supplied undirected graph. Swendsen-Wang 1987 bond-augmented
   cluster moves. Use when latent is x  in  {0..Q-1}^n with prior
   pi(x) prop.to exp{beta Sigma_{i~j} I[x_i = x_j]}. Reference template:
   `examples/IsingPrior.cpp`.
10. **`gmrf_whitened_ess_block`** -- Gaussian Markov Random Field latent
    (sparse precision Q) with **non-Gaussian** observation likelihood.
    Murray 2010 Elliptical Slice Sampling on the implicit GMRF prior:
    per step, refactor sparse Cholesky of Q, sample
    nu ~ N(0, Q^{-1}) via Rue 2001 backsolve, then ESS rotate
    `x' = x cos theta + nu sin theta` against the user-supplied
    log-likelihood. Optional sum-to-zero (preserved invariantly by the
    ESS rotation). Use whenever the latent's prior is
    `pi(x) prop.to exp{-1/2 x^T Q x}` (Q sparse PSD) AND the observation
    likelihood is non-Gaussian (Poisson, Bernoulli, Student-t, etc.) --
    i.e., the cases that `gmrf_precision_block` cannot handle as a
    direct conjugate draw. Example use case: spatial / temporal
    sparse random-effect models with non-Gaussian observation
    likelihoods. Empirical correctness: 95-98% coverage on simulated
    DGP across small-grid pilot fixtures.

**Note -- hidden discrete latent (HMM / Ising / Potts / MRF) + Normal
emission routing.** When the model has a discrete latent z with a
specialized prior (HMM / Ising / Potts / general MRF) AND a Gaussian
emission likelihood `y_i | z_i = k ~ N(mu_k, sigma_k)` (possibly with
per-class sigma_k), route as a hybrid composite: the specialized
prior block for z (`hmm_block`, `binary_gibbs_block`,
`categorical_gibbs_block` per the prior structure) + cluster-conjugate
`cluster_atom_block` for per-class `(mu_k, sigma_k)` by DEFAULT, swapping in
`normal_gamma_cluster_gibbs_block` only when that prior IS exactly Normal-Gamma
(treat z as the cluster partition; `hmm_block` / `binary_gibbs_block` /
`ising_cluster_block` labels are 0-based, so for those publish z + 1 under
a refresher key and point `z_key`, the counts refresher and the atom
log-density to it). DO NOT use NUTS on `(mu_k,
sigma_k)` with an identifying ordering constraint (e.g. `delta > 0`
to force mu_0 < mu_1) -- NUTS dual-averaging interacts badly with
slow-mixing z and silently biases the posterior on `(mu_k, sigma_k)`.
Label identification is handled post-hoc by sorting each draw's
components by mu_k and applying the same order to every per-class
parameter (`label_switching.md` Sec.3). See
`codegen_cpp.md` Sec.4a "Hidden discrete latent + Normal emission" row.

11. **`*_gibbs_block`** -- LAST RESORT. Use ONLY under a documented
   Exception (see below). Carries the highest silent-correctness
   risk in the library, because derivation errors in the `params_fn`
   produce wrong posteriors that pass all MCMC diagnostics.

**Exceptions that justify a `*_gibbs_block`:**

- **Exception 1 -- Discrete parameter.** NUTS cannot target discrete
  measures. Use `categorical_gibbs_block`, `binary_gibbs_block`,
  `dirichlet_gibbs_block`, `beta_gibbs_block` as appropriate.
- **Exception 2 -- `rjmcmc_block` kernel hook.** The `continuous_update`
  and `propose_sample` hooks of `rjmcmc_block` are contractually
  required to be direct iid conditional draws (NUTS would break
  detailed balance of the RJ chain). Typically a hand-written
  closed-form conditional sample (+ Check #17 whitelist + Check #15
  parity test).
- **Exception 3 -- Scalar / vector textbook conjugate with NUTS-wasteful
  efficiency profile.** Example: pi in spike-and-slab has only a
  length-p sufficient statistic and posterior Beta(a + Sigmagamma,
  b + p - Sigmagamma) -- NUTS warmup on 1-D tight-posterior scalar is
  wasteful. Another example: heavy-tail IG conditional triggering
  NUTS adaptation pathology (but prefer the Sec.2a pattern --
  Jeffreys + k=0 half-Normal(0,1) fallback -- over IG + Gibbs).
  **Vector-valued case: Albert-Chib (1993) latent z for any probit
  binary likelihood** (`y_i ~ Bernoulli(Phi(mu_i + offset_i))` ->
  `z_i ~ TN(mu_i + offset_i, 1, sign(2 y_i - 1) > 0)`). The conditional
  is a product of N independent truncated Normals -- a length-N
  closed-form vector conjugate sample where NUTS would be silly. Use
  `probit_aug_block` (whitelisted under Exception 3); see
  `examples/ProbitRegression.cpp` (Albert-Chib + NUTS on beta) for a
  reference composition (for a BART probit mean, compose `probit_aug_block`
  with a `bart_block` using `cfg.binary = true`). Do NOT inline the
  truncated-normal sampling in a wrapper -- use the library-blessed
  block.

**Hand-written Gibbs (inline distribution samplers outside of
blessed library blocks) is BANNED** except in Exception 2 whitelist.
Validator Check #17 is a static grep for `std::gamma_distribution`,
`Rcpp::rbeta`, etc. in example code and flags non-whitelisted usage.
Rationale: hand-rolled Gibbs requires the AI to correctly judge
conjugacy AND derive the update's parameters -- a silent-correctness
failure mode that is MORE error-prone than writing a joint NUTS
log-density (which the validator can check term-by-term). That is
precisely why Gibbs stays rare and `joint_nuts_block` is the default.

**Exception 4 -- AI-authored custom block/sampler (structural-gap last
resort).** When -- judged AT CODE-GENERATION TIME from the model's
structure, NOT by running and observing a bad R-hat -- (a) no
specialized or conjugate-Gibbs block fits the model, AND (b) neither
`joint_nuts_block` nor `nuts_block` is structurally appropriate (e.g. a
bespoke tree ensemble, or a novel trans-dimensional / discrete-structure
move that NUTS cannot express), the generator MAY author its own
block/sampler. This is the LAST resort -- exhaust the specialized blocks
and the joint-NUTS default first. It MUST carry an inline plain-language note in the delivered file:
`// Sampling note: <what this custom sampler does for THIS model, one line>.`
The full Exception-4 justification (why no library block fits, why NUTS is
structurally inapplicable, why the scheme targets the correct posterior)
belongs in the L2 verdict table, NOT in the delivered .cpp -- check
numbers, Exception numbering, and skill paths never ship to the user.
Within Exception 4, still PREFER a NUTS-based custom log-density over any
hand-written Gibbs -- hand-rolled conjugacy stays the most error-prone
path and remains governed by the Check #17 ban; Exception 4 is NOT a
backdoor for it. Custom code is gated by the full validator (compile +
2-chain R-hat / coverage / ESS + gradient Check #12 where applicable).
A custom block that keeps a history overrides `record_held_history()` to
append its held value; `composite_block::step()` calls it instead of
`step()` while the block is frozen.
The block choice is fixed at generation time and is NEVER swapped at
runtime -- a runtime try-fail-swap would waste a full MCMC run.

### 2b.1 univariate_slice_sampling_block -- the default for a SCALAR block

**Trigger: the parameter is a scalar AND you are giving it its own block.**
That is the whole rule. `joint_nuts_block` remains the default for
continuous parameters (Sec.2b Phase 2) and nothing about the joint path
changes; this section is only about what a parameter becomes once it is
broken out on its own.

**Why slice rather than a standalone `nuts_block` for a scalar.**

  1. **Nothing to freeze.** NUTS adapts a step size and must then keep it
     frozen (`n_warmup_per_step` must stay 0 -- Check #20, because
     re-adapting each sweep silently biases the posterior). A scalar
     block almost always sits in a Gibbs sweep whose siblings keep
     moving its conditional -- a concentration parameter whose occupied
     count flips, a noise scale conditioned on a redrawn tree ensemble
     or latent field, an inclusion-dependent variance. A frozen step
     size cannot follow that, and the block stalls. Slice re-brackets
     from scratch every step (stepping-out), so a moving conditional
     costs it nothing. Measured on a truncated-DP mixture (K = 10, 20
     datasets, 20k+20k), fraction of sweeps in which the parameter did
     not move AT ALL: a per-component `joint_nuts_block` **15%** (median
     cross-chain rank R-hat 1.0866), the slice-backed block **0%**
     (1.0018). That arm is per-component rather than scalar; what it
     measures is a frozen step size against a moving conditional, which
     is the same mechanism a scalar block faces.
  2. **It cannot lock up.** Slice is guaranteed to accept within finite
     shrinkage iterations -- the bracket converges onto the current
     point -- so there is no rejection-stall state at all. Compare the
     rejection lock-up documented at `nuts_block.hpp:242`.
  3. **No gradient to get wrong.** The user writes one natural-scale
     log-density returning a double. Check #12 (gradient verification)
     does not apply, because there is no hand-derived gradient to
     police -- and Check #12 exists precisely because gradients are the
     easy thing to get wrong once the density is right.

**When a scalar still belongs on `nuts_block`:** when its gradient shares
most of its computation with the density, so the gradient is nearly free
(e.g. a factorisation already formed for the log-density also yields the
derivative). Then NUTS's per-step gradient costs little and its longer
moves can pay. This is a narrow case -- state it explicitly when you use it.

**Slice is also the remedy when a scalar NUTS block fails.** If a
standalone `nuts_block` on a scalar shows near-zero movement or an R-hat
far above its siblings', do not reach for a larger warmup or (never) for
`n_warmup_per_step > 0`: swap the block to slice. See
`joint_nuts_failure.md` Level 3.

**Scope: strictly univariate.** `initial_unc` MUST have length 1; the
block throws otherwise. A multi-dim parameter goes to `joint_nuts_block`,
or to a standalone `nuts_block` if it is deliberately kept out of the
joint block.

**AI-safety profile (strictly safer than NUTS).** The user writes ONLY a
natural-scale log-density lambda -- and unlike the NUTS lambda, it does
not also have to produce a gradient, so Check #12 does not apply at all.
No conditional-posterior derivation either (unlike Gibbs). Library-level Check #15 parity test
(`tests_autodiff/block_tests/test_univariate_slice_sampling_block.cpp`)
verifies 10k draws match analytical mean/variance on three fixtures
(Normal / Gamma / Beta via real / positive / interval constraints).

**Scope: strictly univariate.** `initial_unc` MUST have length 1. For
multi-dim parameters use `nuts_block` / `joint_nuts_block` (or add a
future `hyperrectangle_slice_sampling_block` / similar variant as a
separate block).

**Current reference use case:** `examples/GPTimeSeries.cpp` -- amp, tau
and sigma are three scalar blocks on the celerite-marginalized
likelihood. It is also the case that celerite is a black-box C++ library
with no autodiff-through-Cholesky, so a NUTS gradient there would mean
re-implementing it; but under the rule above the scalars would take slice
regardless.

**JUSTIFICATION (Check #16):** library-provided specialized sampler for a
SCALAR continuous parameter -- the tuning-free default for a scalar block.
(Do not cite "Exception 1" here: Exception 1 in the Sec.2b table is the
DISCRETE-parameter exception, which is a different thing.)

Canonical usage pattern:

```cpp
#include "AI4BayesCode/univariate_slice_sampling_block.hpp"

univariate_slice_sampling_block_config cfg;
cfg.name         = "amp";
cfg.initial_unc  = arma::vec{std::log(amp_init)};  // length 1, unc scale
cfg.constrain    = constraints::positive::constrain;
cfg.unconstrain  = constraints::positive::unconstrain;
cfg.w            = 1.0;    // initial bracket width on unc scale
cfg.log_density  = [](const arma::vec& t_unc, const block_context& ctx) {
    return constraints::positive::wrap(t_unc, nullptr,
        [&](const arma::vec& t_nat, arma::vec* /*unused*/) -> double {
            // natural-scale lp (prior + likelihood); NO Jacobian, NO grad.
            // Jacobian handled by wrap; slice block does no FD.
            return lp;
        });
};
impl_->add_child(
    std::make_unique<univariate_slice_sampling_block>(std::move(cfg)));
```

NOTE: Do NOT add the slice block to the Check #17 whitelist (inline
distribution samplers) -- the slice block is a library-provided
specialized sampler, same category as `elliptical_slice_sampling_block`
and `*_gibbs_block` library blocks. Users writing examples don't emit
inline slice-sampling code; they use the library block.

---

## 2c. Check #15 -- Gibbs-block parity test (Option A library-level)

NOTE on current coverage: `tests_autodiff/block_tests/` holds one
`test_<block>.cpp` per covered block, not one per block (list the
directory). Other Gibbs blocks are covered by tests under `tests/` or by
their example's recovery check -- cite the test that actually exists,
never assume a per-block file in this directory.

The INTENT is that every `*_gibbs_block` shipped in the library has ONE
block-level parity test in `tests_autodiff/block_tests/`; for a block without one
the test is written when Check #15 fires: in sampler generation the validator
writes and runs it in its own scratch directory (`validator.md` Sec.0.3) and
records the result in the #15 row. Such a test verifies the SAMPLING MECHANISM: given fixed hyperparameters
(e.g., {alpha=5, beta=10} for a Beta distribution), 10,000 draws
match the analytic distribution's mean and variance within
tolerances 5% (mean) and 10% (variance).

Any example using a library `*_gibbs_block` with a **textbook
`params_fn`** (matches one of the canonical patterns below)
inherits correctness from the block-level test -- no per-usage
parity test is required.

Canonical textbook `params_fn` patterns:
- `beta_gibbs_block`: `{a_prior + sum(counts), b_prior + n - sum(counts)}`
- `dirichlet_gibbs_block`: `{alpha + counts}` (element-wise)
- `inv_gamma_gibbs_block` (DISCOURAGED as default -- see Sec.2a):
  `{a_prior + n/2, b_prior + sse/2}` for Gaussian-IG conjugate
- `categorical_gibbs_block`: likelihood-weighted probability vector

**Escape clause (per-usage parity test required):** if the
`params_fn` is non-textbook (uses conditional logic like
`if gamma[j] == 1`, uses active-subset indexing, or any other
derivation beyond plug-in of counts into a standard posterior), a
per-usage parity test is ALSO required (in sampler generation: written
and run by the validator in its scratch directory, not shipped; for a library
example: `tests_autodiff/test_<model>_<blockname>_gibbs_parity.cpp`).
Same 10,000-draw mean/variance comparison, same tolerances.

If validator finds a `*_gibbs_block` usage without a corresponding
parity test (block-level OR per-usage, depending on `params_fn`),
Layer 2 FAIL.

Check #15 also covers other specialized library samplers:
`elliptical_slice_sampling_block`,
`univariate_slice_sampling_block`,
`poisson_multinomial_aug_block`. Each has a corresponding parity
test in `tests_autodiff/block_tests/`.

## 2d. Check #16 -- Inline justification comment for every Gibbs usage

Every `*_gibbs_block` usage and every hand-written Gibbs step inside
an `rjmcmc_block` hook must have an inline comment above the block
construction / hook definition stating which Exception (from Sec.2b
above) justifies the choice. Format:

    // Sampling note: <plain one-line reason about THIS model>.

e.g. `// Sampling note: z is a discrete cluster label, drawn exactly from
its closed-form conditional.` NO check numbers, NO "Exception <N>", NO
skill-file or test paths -- the delivered file is read by a
non-programmer. The Exception number and the Check #15 parity-test path
are recorded in the L2 verdict table instead.

Validator static check: grep for `*_gibbs_block` usage without an
accompanying "Sampling note:" within 20 lines above -> Layer 2 FAIL.

## 2e. Check #17 -- No hand-written Gibbs samplers outside whitelist

Direct inline use of distribution samplers (e.g.,
`std::gamma_distribution`, `std::normal_distribution` returning a
posterior draw, `Rcpp::rbeta`, `Rcpp::rgamma`, `Rcpp::rdirichlet`,
`R::rgamma`) is PROHIBITED in example code, with a narrow whitelist:

- Inside `rjmcmc_block::propose_sample` (kernel contract)
- Inside `rjmcmc_block::continuous_update` (kernel contract, +
  Check #15 per-usage parity test required)
- Inside `register_stochastic_refresher` for posterior-predictive
  `y_rep` generation (NOT part of the Markov chain; no correctness
  impact on posterior)
- Inside `predict_at(state_map)` wrapper methods (NOT part of the
  Markov chain; same reasoning as stochastic refreshers)
- Inside the standalone `int main()` demo (simulated data; not part of the
  sampler)
- Inside library internal code (`include/AI4BayesCode/*_gibbs_block.hpp`
  and friends)
- Inside a Sec.2b Exception 4 custom block/sampler carrying the
  `// Sampling note: ...` comment (structural-gap
  last resort: no blessed block fits AND NUTS is structurally
  inapplicable). Hand-rolled conjugate Gibbs where a blessed block or
  NUTS would work is NOT covered by this carve-out.

Validator static check: grep for distribution samplers in
`examples/*.cpp` + filter by source context -> list non-whitelisted
hits -> Layer 2 FAIL.

**Documented legacy exception**: `examples/ARDLasso.cpp` is a
`composite_block` of four hand-written closed-form conditional leaf
blocks (`ard_conditional_block`; Park & Casella 2008 Bayesian LASSO
with Jeffreys-conjugate conditionals). Their draw functions use inline
`std::gamma_distribution` and `std::normal_distribution`, all wrapping
textbook closed-form conditionals. It remains in `examples/` as a
reference for the hand-written ARD pattern. The Check #17 static grep MAY
whitelist this file explicitly. DO NOT generate new samplers
following this pattern -- for
new continuous parameters, use `joint_nuts_block` (default) or
`nuts_block`. The only carve-out is Sec.2b Exception 4 (a genuine
structural gap where NUTS is inapplicable), and even there prefer a
NUTS-based custom log-density over hand-rolled Gibbs.

Why: hand-written Gibbs is the highest-risk silent-correctness bug
class in this library. An AI agent writing a one-off posterior draw
can get the formula wrong without any diagnostic catching the
error -- misjudging conjugacy or the update's parameters is easier than
getting a joint NUTS log-density wrong. Library-blessed `*_gibbs_block`
(with parity tests, inline justification) is the safe path. For any
continuous param not covered by Exceptions 1-3 of Sec.2b: USE
`joint_nuts_block` (default) / `nuts_block` INSTEAD. Hand-written
sampling is permitted ONLY under Sec.2b Exception 4 (no block fits AND
NUTS structurally inapplicable), with the plain-language sampling-note
comment and full validator gating.

---

## 2f. VI engine considerations (only when VI is selected)

The codegen.md Sec.3 VI engine trigger lets the user opt into pure VI
or hybrid (MCMC + VI). When VI is selected for ANY parameter,
revisit the prior choices for those VI'd parameters using this
checklist. Priors for parameters that stay on MCMC are unchanged.

Foundations: VI optimizes a finite ELBO over the variational
parameters lambda; if the prior contributes a non-finite term at the
typical eta scale, the optimizer diverges. MCMC tolerates a much
wider class of priors (improper, scale-invariant, etc.) because
the sampler only ever evaluates ratios. Implications:

**(1) Avoid genuinely improper priors on VI'd parameters.**
- Jeffreys `p(sigma) prop.to 1/sigma` on a VI'd scale: improper, but conditionally
  proper when the data effective count k >= 1. For VI, this typically
  WORKS at convergence but is fragile during early optimization
  when the natural-scale gradient explodes near sigma -> 0. Use the
  Sec.2a inline k=0 half-Normal(0, 1) fallback pattern, OR switch the
  VI'd sigma to half-Normal(0, A) with A ~= 2.5 x data-scale. For pure
  MCMC the Sec.2a defaults stand unchanged.
- Flat / uniform on R for a location parameter: never well-defined
  for VI without a data-informed reparameterization. Use a weakly
  informative N(0, 5^2) or similar.
- "Diffuse" priors with very large scale (N(0, 1e6^2), Gamma(1e-3,
  1e-3) on a precision): mathematically proper but pathological
  for VI initialization -- the unconstrained-space scale of the
  posterior is many orders of magnitude smaller than the prior
  scale, so initial sigma values are far from a useful neighborhood.
  Use weakly informative defaults (N(0, 5^2) or N(0, 10^2) on
  regression coefs; half-Normal(0, 2.5 x data-scale) on sigma).

**(2) Non-centered / unit-scale reparameterizations help VI.**
- For hierarchical models on MCMC, non-centering is sometimes a
  fix for Neal's funnel; for VI, non-centering is **almost
  always** preferred because mean-field on a centered hierarchical
  posterior fails badly (the prior-scale coupling between theta_j and
  tau creates posterior dependence that mean-field cannot capture).
  Default to non-centered for any VI'd hierarchical parameter.
- For BNN weights: keep them in the natural N(0, sigma^2) form (no
  reparameterization needed); the VI block sees them as
  `q(eta_jk) = N(eta_jk; mu_jk, sigma_var,jk^2)` directly. The prior sigma^2
  is a separate parameter (often kept on MCMC in hybrid mode).

**(3) Constraint transforms don't change.** `constraints::positive::wrap`
and friends work identically under VI -- VI's unconstrained-space
eta is exactly the same as NUTS's unconstrained-space draw, with
the same log|J|. No new prior-elicitation work is needed for the
transform.

**(4) Hyperpriors on hyperparameters (sigma2_alpha, sigma2_beta
in BNN, tau in Lasso, etc.)** typically belong on MCMC even in
hybrid mode -- they're scalar, well-behaved, and VI mean-field
underestimates their variance which propagates through to all
the dependent VI'd parameters. Default: hyperparams stay on
NUTS / NUTS-positive; only their many-coef children go on VI.

**(5) Spike-and-slab (Sec.3a Class 2a Gaussian-mixture spike or Sec.3a
Class 2b Dirac spike) under VI**: not supported in v1. Mean-field
VI cannot represent the inclusion-indicator posterior properly
(the q(gamma_j) marginal collapses to a deterministic 0 or 1 under
exclusive-KL optimization). If the user picks VI for a model with
spike-and-slab structure, the codegen agent MUST default the
inclusion-indicator block back to MCMC (rjmcmc or
`binary_gibbs_block`) and put VI only on the continuous parts.
Document this in the model summary.

See `system_design.md Sec.18.5` (variational family) and Sec.18.9
(caveats -- when to NOT use VI) for the architectural backing of
these rules.

---

## Parameterization ambiguity

Some distributions have multiple common parameterizations. When the
user specifies one of these, always confirm which form they mean
before writing the log-density:

| Distribution | Form A | Form B | How to ask |
|-------------|--------|--------|------------|
| Gamma | shape-**rate**: E[X] = shape/rate | shape-**scale**: E[X] = shape*scale | "Gamma(a, b) -- is b the rate or scale?" |
| Inverse-Gamma | shape-**scale**: E[X] = scale/(shape-1) | shape-**rate**: E[X] = 1/(rate*(shape-1)) | "InvGamma(a, b) -- is b the scale or rate?" |
| Normal | mean-**sd** | mean-**variance** | "Normal(0, 10) -- is 10 the sd or variance?" |
| Half-Normal | **sd** | **variance** | "HalfNormal(0, 10) -- is 10 the sd or variance?" |
| Wishart | df-**scale matrix** | df-**rate matrix** (inverse scale) | "Which Wishart convention?" |

The table above uses **rate** parameterization for Gamma as the default
(matching R's `dgamma(x, shape, rate)`). If the user says "Gamma(2, 3)"
without clarification, ask. Getting this wrong silently produces a
different prior with potentially very different behavior.

### Skip clarification at numeric fixed points

Before triggering a clarification question, check whether the specific
numeric values would yield *the same distribution* under both
parameterizations. If so, the ambiguity is vacuous and no question is
needed. The identity fixed points for all scale-family distributions
above are **0** and **1**.

| User input | Check | Ask? |
|---|---|---|
| `Normal(0, 1)`        | sigma=1 <=> sigma^2=1 (since 1^2=1)              | **No** |
| `Normal(0, 4)`        | sigma=4 vs sigma^2=4 (i.e. sigma=2) -- different   | **Yes** |
| `Gamma(1, 1)`         | rate=1 <=> scale=1                     | **No** |
| `Gamma(2, 1)`         | rate=1 <=> scale=1, shape irrelevant   | **No** |
| `Gamma(2, 3)`         | rate=3 vs scale=3 -> 9x different     | **Yes** |
| `HalfNormal(1)`       | sigma=1 <=> sigma^2=1                           | **No** |
| `InverseGamma(2, 1)`  | rate=1 <=> scale=1                     | **No** |
| `LogNormal(0, 1)`     | same as Normal fixed-point logic     | **No** |

**Rule of thumb:** for each scale-like argument, if its value is 0 or 1,
treat that argument as unambiguous. Ask only when at least one scale
argument is a non-trivial positive number.

This check belongs in the **pre-generation validation** phase: agents
that ask about every `Normal(0, 1)` or `Gamma(2, 1)` they see become
annoying without preventing any actual posterior errors. The question
is raised only when misinterpretation would measurably change the
prior.

## BART sigma override (default for BART-structured models)

For any model whose likelihood is `y ~ N(BART(X), sigma^2)` (or contains
a BART mean component), **override the generic Jeffreys `p(sigma) prop.to 1/sigma`
scale default** (the default-priors table) and use BART::wbart's calibrated
conjugate inverse-gamma:

    sigma^2 ~ InverseGamma(nu/2, nu*lambda/2),
    lambda  = sigest^2 * qchisq(0.1, nu) / nu,   (sigquant = 0.9 default)

where `sigest` is the OLS residual sd, computed automatically by
`bart_model` -- retrieve via `bart_block::current_sigma()` after the
BART child is added to the composite. Default `nu = 3`.

This is NOT weakly informative; it's deliberately informative because
the naive model `y = BART(X) + N(0, sigma^2)` with a non-informative
prior on sigma has a soft identifiability problem (a larger tree fit
trades off against a smaller sigma, and neither is pinned down by the
likelihood alone). Without this calibration, sigma can drift anywhere
that BART's under-fit bias permits.

Follow the exact same **decision flow** as for any other parameter:
- Present BART's calibrated IG as option (b) "Default"
- Offer option (c) literature-informed / alternative (HalfNormal, Gamma, etc.)
- Still ask the user -- don't silently force it
- But DO tell the user why it's the recommendation (identifiability)

The block sampling this is still a standard `univariate_slice_sampling_block`;
only the prior inside the log-density changes. See `examples/BartNoise.cpp` for
the reference template, and `skills/block_catalogue/index.md` for the bart_block
usage recipe.

## Literature-informed prior elicitation

When the user picks the literature-informed option in the prior decision flow (see
`codegen.md Sec.2`), use WebSearch and/or PubMed tools to find
domain-relevant studies that report effect sizes, parameter ranges, or
meta-analyses. Follow this workflow (inspired by
[Riegler et al. 2025, Sci. Rep.](https://doi.org/10.1038/s41598-025-18425-9)):

1. **Search**: query for the parameter's domain context (e.g. "typical
   regression coefficients BMI heart disease meta-analysis").
2. **Extract**: identify reported effect sizes, confidence intervals, or
   typical parameter ranges from the search results.
3. **Propose two prior sets**: generate at least two alternatives:
   - A **moderately informative** prior centered on the literature values
     with a standard deviation reflecting the reported uncertainty.
   - A **weakly informative** prior with wider tails as a conservative
     fallback.
4. **Present to user**: show both proposals with the source references,
   your reasoning, and a recommendation. Let the user pick. The proposals and
   their sources are reply text above the pick question (`start.md` Sec.0
   "Shown = reply text").
5. **Default to the wider prior.** Literature-derived priors are easy to
   make too narrow (Riegler et al. 2025 found moderately informative
   priors were often worse than weakly informative ones), so when the
   sources leave room for doubt, widen. Report the SOURCE and the
   resulting prior to the user; do not editorialise about how reliable
   the suggestion is -- pick the defensible default and say what it is.

Example interaction:

> User: "y ~ N(mu + beta * BMI, sigma^2), no prior on beta"
>
> Claude: "I searched for typical BMI-outcome associations. Based on
> [Smith et al. 2020, JAMA], a 1-unit BMI increase is associated with
> a 0.5-2.0 unit change in outcome Y. I suggest:
>   (a) Moderately informative: beta ~ Normal(1.0, 1.0)
>   (b) Weakly informative: beta ~ Normal(0, 10)
> (b) is the default unless you have strong domain knowledge supporting
> the literature values. Which would you like? Which do you prefer?"

## Exposing hyperparameters as constructor arguments

When the user picks option (b) "expose as arguments" in the prior
decision flow, add the hyperparameters to the constructor signature
and store them in `shared_data_t` so the log-density lambda can read
them from `ctx`:

```cpp
// Constructor: pass hyperparameters. Only data is required: every exposed
// hyperparameter carries a LITERAL default in the C++ signature (the value
// pre-generation validation settled on), and the seed is named rng_seed as
// in the class shape (codegen_cpp.md Sec.8).
MyModel(const arma::vec& y, double prior_mu_sd = 10.0, double prior_sigma_sd = 5.0,
        int rng_seed = 1, bool keep_history = false)

// Store in shared_data
impl_->data().set("prior_mu_sd", arma::vec{prior_mu_sd});

// Read in log-density
const double prior_sd = ctx.at("prior_mu_sd")[0];
lp += -0.5 * mu * mu / (prior_sd * prior_sd);
```

---

## 3a. Discrete-variable decision tree (RUN THIS BEFORE Workflow Sec.4)

If the user's model has ANY discrete latent variable (a variable
$z$ that takes values in a finite / countable set, NOT a continuous
real / simplex / interval), classify it via this tree and follow
the branch. **You MUST NOT improvise a new pattern.** The
architectural reasons live in `skills/system_design.md` Sec.11 --
you don't need to understand the math, just follow the rule.

```
Discrete latent z found?
+-- z's structure -------------------------------------------------

    CLASS 1: per-observation K-way, {z_i} conditionally independent
             given continuous theta.  Examples: Gaussian mixture,
             latent-class, ZIP / ZINB, mixture regression, LCA.
    -> USE `categorical_gibbs_block` (or `binary_gibbs_block` if K=2).
      pi can go in `dirichlet_gibbs_block` (conjugate) or nuts_block
      on simplex. Component params (mu, sigma, beta) go in
      `cluster_atom_block` (`normal_gamma_cluster_gibbs_block` /
      `niw_cluster_gibbs_block` only on an exact conjugate match, Sec.2b).
      z is sampled directly; it appears in get_current() / get_history().
      Do NOT marginalize z.

    CLASS 1b: BINARY outcome y_i with PROBIT link via Albert-Chib (1993)
              data augmentation. Latent z_i is CONTINUOUS, not discrete,
              but is structurally the "discrete-augmenting" variable.
              Examples: probit linear regression, probit BART, probit
              GLMs with shrinkage / hierarchical structure.
    -> USE `probit_aug_block` for the latent z (Exception 3 -- closed-
      form vector conjugate sample). Compose with the appropriate
      Gaussian-likelihood block for the mean structure:
        - linear mean (beta):    nuts_block on beta with N(0, prior_sd^2) prior;
                              see `examples/ProbitRegression.cpp`
        - BART mean f(X):     bart_block with `cfg.binary = true` so the
                              leaf prior tau matches BART::pbart's
                              `3 / (k * sqrt(ntrees))`
        - GP latent f:        MARGINALISE f out. Given the augmented
                              z, the likelihood is Gaussian
                              (`z_i | f_i ~ N(f_i, 1)`), so
                              `z ~ N(0, K + I)` and only the covariance
                              hyperparameters are sampled -- one
                              `joint_nuts_block`, Rasmussen & Williams
                              Eq. (5.9) gradient, exactly
                              `examples/GPRegression.cpp` with sigma
                              pinned to 1. Do NOT sample an explicit f
                              with `elliptical_slice_sampling_block`:
                              its elliptical proposal cancels
                              `log p(f | amp, ell)`, so hyperparameter
                              blocks that omit that term are drawn from
                              their PRIORS
      sigma is FIXED at 1 (probit identifiability) -- `probit_aug_block`
      hardcodes this; do NOT add a sigma block.

    CLASS 2a: continuous spike-and-slab. Both components have positive
              Gaussian variance (tight spike tau_0 > 0 plus wider slab tau_1).
    -> USE `binary_gibbs_block` for gamma_j + nuts_block for beta_j.
      Gibbs is valid (both Gaussians have positive density everywhere).
      When tau_0/tau_1 < 0.01 (VERY tight spike), the Gibbs chain mixes
      slowly; in that specific case you may marginalize gamma inside beta's
      NUTS lambda using a log-sum-exp on the 2-component prior. Only
      do this if the user explicitly asks or tau_0 is pathologically
      tight. Default: plain Gibbs.

    CLASS 2b: Dirac spike-and-slab (beta_j is EXACTLY 0 when gamma_j = 0;
              point-mass component, not just a tight Gaussian).
    -> *** SUPPORTED via `rjmcmc_block` v0. ***
      Use `examples/SpikeSlabRJMCMC.cpp` as the reference template.
      Model -- Ishwaran & Rao 2005 JASA sigma-scaled slab form:
        beta_j | gamma_j=1, sigma, tau ~ N(0, sigma^2 * tau^2)
      (tau is dimensionless, signal-to-noise-ratio scale; sigma and
       tau are posterior-decorrelated under this parametrization ->
       clean geometry on both.)
      Structure (see Sec.2a, Sec.2b):
        - pi:    beta_gibbs_block (Exception 3 -- scalar textbook
                 conjugate; has library parity test Check #15)
        - sigma: univariate_slice_sampling_block with Jeffreys
                 p(sigma) prop.to 1/sigma
        - tau:   univariate_slice_sampling_block with Jeffreys
                 p(tau) prop.to 1/tau, with
                 k=0 fallback to half-Normal(0,1) pin (see Sec.2a's
                 "ESCAPE" rule -- tau is dimensionless so 1 is the
                 natural reference scale)
        - (gamma, beta): rjmcmc_block with hand-written Gibbs in
                 continuous_update hook (Exception 2 -- kernel
                 contract; has per-usage parity test Check #15)
      gamma_init: marginal-OLS screening -- set gamma_j = 1 for the
      min(3, p) predictors with the largest |X_j'y|, and beta on that
      subset by joint OLS. Guarantees k >= 1 from iteration 1, avoiding
      the improper-posterior transient under Jeffreys on tau.
      Constructor takes only (X, y, a_pi_prior = 1.0, b_pi_prior = 1.0,
      rng_seed = 1, keep_history = false) -- no hyperparameters on
      sigma/tau thanks to scale-invariant Jeffreys priors.
      Do NOT attempt:
        - `binary_gibbs_block` + fixing beta=0 when gamma=0: state space
          $\{(0,0)\} \cup \{1\}\times\mathbb{R}$ is not a fixed-dim
          manifold; Gibbs is NOT irreducible.
        - marginalizing gamma + NUTS on beta: marginal prior is a mixed
          Lebesgue + atomic measure; NUTS silently samples the slab
          only, producing a wrong posterior (R-hat / LOO still look
          clean -- silent correctness bug).
      Critical pattern for good mixing: supply the `continuous_update`
      hook to rjmcmc_block_config (Gibbs from conditional posterior
      of beta_j | gamma_j=1). Closed-form for linear Gaussian
      models -- see spike_slab_continuous_update in
      SpikeSlabRJMCMC.cpp. Without this, beta_j is stuck at its
      birth-time value and sigma^2 is inflated.
      A per-coordinate slab distribution parameter requires the filtered
      R-hat of `validator.md` R2.s in the runner, with its (key -> indicator)
      pair listed in `INCL_PAIRS`.
      See system_design.md Sec.10.2 for the Jacobian story (identity-
      coordinate means no user Jacobian even here).
      If the user prefers continuous relaxation or horseshoe, those
      alternatives are still perfectly valid and simpler -- propose
      them as options (a), (b); v0 rjmcmc_block is option (c).
      **Statically enforced by validator Check #25**: once a model is
      classified Class 2b (Dirac spike), the generated sampler MUST use
      `rjmcmc_block` for (gamma, beta). Check #25 flags the two ways this
      goes wrong -- `binary_gibbs_block`/fix-beta=0 (reducible: the gamma
      indicator ratchets to all-in and FREEZES; both R2 chains then contain
      the same constant gamma columns, whose R-hat is NA and is dropped from
      max R-hat, so R2 does not detect it) and
      marginalize-gamma-into-a-NUTS-lambda (NOT detectable at runtime: it
      silently samples the slab only, R-hat/LOO stay clean). Neither is
      detected at runtime, which is the reason a STATIC check is required.

    CLASS 3: Markov-structured discrete (HMM z_{1:T}, change-point,
             regime-switching, anything where z_t depends on z_{t-1}).
    -> *** SUPPORTED via `hmm_block`. ***
      Use `examples/HMMGaussian2State.cpp` as the reference template --
      2-state Gaussian-emission HMM demonstrating the block with
      fixed A / pi / emission params. For a full Bayesian HMM where
      A / pi / emission params are also sampled, add sibling blocks:
        - A rows: `dirichlet_gibbs_block` per row
        - pi     : `dirichlet_gibbs_block`
        - emission means / variances: `cluster_atom_block` by DEFAULT (or
          `normal_gamma_cluster_gibbs_block` when the per-component prior is
          exactly Normal-Gamma) per Sec.2b (treat z + 1 as the cluster
          partition: `hmm_block` labels are 0-based, the cluster blocks and
          `bnp::counts_from_z` take 1-based labels, so publish z + 1 under a
          refresher key and point `z_key`, the counts refresher and the atom
          log-density to it). Do NOT put `(mu_k, sigma_k)` in a
          `nuts_block`: NUTS dual-averaging interacts badly with the
          slow-mixing z and silently biases those posteriors.
        - z      : `hmm_block` (this entry)
      Exact O(T*K^2) forward-filter backward-sample (Fruhwirth-Schnatter
      2006 Ch. 11). Per-site Gibbs would mix catastrophically on the
      coupled latent z_{1:T}; FFBS samples the full sequence jointly.
      Parity test: `tests_autodiff/test_hmm_block.cpp` verifies
      empirical marginals against analytical Baum-Welch smoothing
      (max_abs_err < 0.2% on 10k draws).

    CLASS 4: model-size unknown (# mixture components, # change points,
             # basis functions). Parameter DIM itself varies.
    -> Two sub-branches depending on whether the problem is a BNP
      mixture (Dirichlet Process / Pitman-Yor / HDP):
        (a) BNP mixture -- TRUNCATED stick-breaking infrastructure
            SHIPPED 2026-05-02. Use the composition pattern from
            `DPGaussianMixture.cpp` / `PYGaussianMixture.cpp` /
            `DPGaussianMixture_DerivedAlpha.cpp`:
              - z          : `categorical_gibbs_block`
              - pi         : `stick_breaking_block` (DP / PY / custom
                              via user-supplied a_fn / b_fn)
              - cluster_params : `cluster_atom_block` by DEFAULT; use
                                 `normal_gamma_cluster_gibbs_block` (diagonal
                                 Gaussian) or `niw_cluster_gibbs_block` (full
                                 cov) only on an exact conjugate match
              - alpha      : `univariate_slice_sampling_block` on log(alpha)
                              with Gamma prior
              - alpha derived: `register_refresher("alpha", ...)`
                              (DPGaussianMixture_DerivedAlpha.cpp)
              - label swap : `stick_label_swap_block`, last child; it
                              rewrites z and the atom keys, so with
                              `cluster_atom_block` list the atom keys in
                              its declare_dependencies (both cards)
            CRP-marginal Neal Alg 2/3/8 is NOT shipped; it remains a
            future extension (Jain-Neal split-merge ships as
            `split_merge_block`; see its card). Truncated SBP
            mixes well for moderate-N problems and avoids the discrete-
            partition state-space changes.
        (b) Non-BNP (unknown # change points / basis functions /
            submodel structure) -- `rjmcmc_block` v0 (identity-
            coordinate) covers most cases. Use SpikeSlabRJMCMC.cpp
            as template; adapt log_joint, propose_sample,
            continuous_update for the new model.
      If the bijection is non-identity (e.g. Stephens 2000 split-
      merge with parameter rescaling), wait for v0.5 / v1 rjmcmc
      extensions (todo T5 / T6).

    CLASS 5a: Bayesian-network structure learning (categorical /
              discrete data, DAG topology G is the latent of interest,
              conditional probability tables theta marginalised analytically).
    -> *** SUPPORTED via `order_mcmc_block` (SHIPPED 2026-05-31). ***
      Use `examples/OrderMCMCBN.cpp` as the reference template; full
      end-to-end demo in `examples/OrderMCMCBN.cpp`. Scope (v1.2):
        - Discrete categorical observations (no BGe / Gaussian / mixed)
        - n <= 64 variables (FK 2003 Sec.4.2 64-bit parent-set bitmask)
        - max_parents k_max <= 5 default (tractability cliff at k~=7-8)
        - BDeu scoring (Heckerman-Geiger-Chickering 1995 + Buntine 1991)

      **MANDATORY -- DAG prior P(G). There is NO default; the block
      THROWS if you do not set it.** `cfg.structure_prior` takes
      `dag_prior::UNIFORM` or `dag_prior::FK_EQ2`, and its initial value
      `dag_prior::UNSET` is rejected at construction. The two priors give
      MEASURABLY DIFFERENT posteriors.

      **Two things are NOT this choice. Both have shipped as bugs:**
        - **The sampler is not the prior.** Friedman-Koller order MCMC is
          a SAMPLER; FK Eq 2 is a PRIOR. Running FK order MCMC under a
          uniform DAG prior is a normal, valid combination. "The spec
          wants FK order MCMC" is NOT a reason to set `FK_EQ2`.
        - **`max_parents` is not the prior.** It is an in-degree CAP,
          applied identically under both priors. Setting
          `cfg.max_parents = k_max` does NOT implement a uniform prior;
          a generated model once reported "uniform DAG prior ... is set
          by cfg.max_parents = k_max" and graded itself deviation-free
          while sampling under FK Eq 2.

      Take the value from the SPEC'S OWN WORDS whenever it states one,
      and record in the L2 report which sentence decided it. Ask only
      when the spec is genuinely silent about P(G):

      ```
      AskUserQuestion: "DAG prior P(G) on the Bayesian-network
      structure -- which form?"
        (a) Uniform DAG prior -- every DAG (with in-degree <= k_max)
            carries equal prior weight P(G) prop.to 1. Matches BiDAG
            (edgepf=1), bnlearn, and most reference BN packages.
        (b) Friedman-Koller 2003 per-family balancing -- penalises
            high fan-in, P(G) prop.to prod_j 1/C(p-1, |Pa_j|). FK paper's
            preferred default; argued to reflect domain priors better
            for empirical BN learning.
      ```

      (Agent-side: option (a) is
      `cfg.structure_prior = dag_prior::UNIFORM`, option (b) is
      `dag_prior::FK_EQ2`. The field name is NOT shown to the user --
      they are choosing a prior, not a config field.)

      **`structure_prior` is only HALF of P(G).** It controls the
      per-family fan-in term. The OTHER half is the sampler: with
      `cfg.method = order_mcmc_block_config::method_t::order` (Friedman-Koller
      order MCMC) the induced structure prior additionally weights each DAG
      by its number of linear extensions, so answering (a) "uniform P(G)" and
      leaving the sampler on `order` still does NOT deliver a uniform P(G).
      The block DEFAULT is `order_mcmc_block_config::method_t::partition`
      (Kuipers-Moffa 2017), which carries no such factor -- so (a) is
      honoured out of the box and you need do nothing.

      Only switch to `cfg.method = order_mcmc_block_config::method_t::order`
      when the user explicitly wants it, and say what it costs when you
      offer it:
        - it is 7-18x faster per sweep (measured at n = 5, 8, 12);
        - the SKELETON is recovered faithfully either way (7/7 vs bnlearn
          on ASIA);
        - the bias falls on edge ORIENTATION within a Markov equivalence
          class, so it is harmless if the user only needs the skeleton, is
          reproducing a published order-MCMC result, or is cross-checking
          against `BiDAG::orderMCMC`.
      Document whichever you set with an inline cite, as for the prior flag.

      If the spec says "Uniform DAG prior", `G ~ Uniform(DAGs)`, or
      "P(G) proportional to 1", that IS the answer: `dag_prior::UNIFORM`,
      no question needed. If it says "Friedman-Koller prior" or
      "per-family balancing", that is `dag_prior::FK_EQ2`. Ask only when
      the spec says nothing about P(G) at all.

      Document the chosen value with an inline cite in the generated
      .cpp wrapper, quoting the spec sentence that decided it:
        `cfg.structure_prior = dag_prior::UNIFORM;  // spec: "P(G) propto 1"`

      **L2 report requirement.** For any sampler using
      `order_mcmc_block`, the L2 report MUST state which DAG prior was
      chosen and quote the spec sentence behind it. A report that omits
      the prior cannot claim "no methodology deviations".

      SHIPPED since this text was first written -- use them:
        - Kuipers-Moffa 2017 partition MCMC via `cfg.method =
          order_mcmc_block_config::method_t::partition` (removes the FK
          Sec.4.1 structure-prior bias inside Markov equivalence classes)
        - BGe Gaussian score for continuous data via
          `cfg.continuous_data` (+ `cfg.bge_am` / `cfg.bge_aw`)
        - Edge-specific structural prior via `cfg.edge_log_prior` (n x n
          per-edge log-prior; entry (i, j) weights the edge j -> i)

      *Still not implemented*:
        - Mixed discrete + continuous BN (conditional Gaussian networks,
          Lauritzen 1992)
        - Tempered / parallel-tempered chains

    CLASS 5b: Ising / MRF / undirected graphical model structure
              learning over discrete states.
    -> *** NOT SUPPORTED. *** Action: decline and explain.
      Deferred -- no `ising_block` / `mrf_block` shipped in v1.2.

    LARGE K (K > 100) per observation:
    -> Gibbs per-obs sampling is still valid but slow. Use
      `categorical_gibbs_block`; warn user about per-sweep cost
      O(NK). No marginalization shortcut available in the framework.
```

**Key operational rules:**
- Class 2b IS supported via rjmcmc_block; always supply a
  `continuous_update` for good mixing.
- Class 3 IS supported via `hmm_block` (FFBS, O(T*K^2)).
- Class 5a (Bayesian-network structure learning) IS supported via
  `order_mcmc_block`; **`cfg.structure_prior` is MANDATORY -- the block
  throws if it is left `dag_prior::UNSET`.** Take it from the spec's own
  words (uniform vs FK Eq 2) and `AskUserQuestion` only when the spec is
  silent. Choosing FK order MCMC as the SAMPLER does not choose FK Eq 2
  as the PRIOR, and `max_parents` is an in-degree cap, not a prior.
- Class 5b (Ising / MRF) declined -- no library support in v1.2.
- Class 4 splits into BNP (truncated SBP via `stick_breaking_block` +
  `cluster_atom_block` by default, `normal_gamma_cluster_gibbs_block` on an
  exact conjugate match, + `stick_label_swap_block` (last child; with
  `cluster_atom_block`, list the atom keys in its `declare_dependencies`);
  see `DPGaussianMixture.cpp` /
  `PYGaussianMixture.cpp` / `DPGaussianMixture_DerivedAlpha.cpp`) vs
  non-BNP (`rjmcmc_block` v0 covers most).
