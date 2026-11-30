// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  SpikeSlabRJMCMC.cpp -- Dirac spike-and-slab variable selection via
//                         rjmcmc_block v0, following AI4BayesCode's "NUTS by
//                         default, Gibbs only under documented exception"
//                         and "scale-invariant Jeffreys" disciplines.
//
//  THE CANONICAL reference template for Class 2b Dirac spike-and-slab.
//
//  Model -- Ishwaran & Rao 2005 JASA "sigma-scaled slab" form
//  ----------------------------------------------------------
//      y_i           = X_i' beta + eps_i,   eps_i ~ N(0, sigma^2)   i = 1..N
//      gamma_j       ~ Bernoulli(pi)                                j = 1..p
//      beta_j | gamma_j = 0 = 0              (Dirac spike)
//      beta_j | gamma_j = 1, sigma, tau ~ N(0, sigma^2 * tau^2)
//              (Gaussian slab, SIGMA-SCALED -- tau is dimensionless,
//               representing signal-to-noise ratio)
//
//  Why sigma^2 * tau^2 and not just tau^2?
//  ---------------------------------------
//  (i)  Scale-invariance: rescaling (y, X) -> (c*y, c*X) rescales sigma
//       but leaves tau unchanged. tau is therefore a data-scale-free
//       quantity measuring "signal strength in units of noise sd" -- a
//       natural interpretable quantity.
//  (ii) Decorrelated posterior: sigma and tau are approximately
//       posterior-independent under this parametrization (their
//       conditional posteriors only weakly couple through sum_active
//       beta^2). Block-wise slice sampling mixes dramatically faster
//       because the target of each block is stable instead of shifting
//       with each update of the other.
//  (iii) Jeffreys p(tau) ∝ 1/tau becomes the natural noninformative
//       choice (tau is a scale parameter and Jeffreys is the
//       scale-invariant prior). See skills/codegen.md Sec.2a.
//
//  Priors
//  ------
//      pi    ~ Beta(a_pi, b_pi)                 (user-configured)
//      sigma ~ Jeffreys:  p(sigma) ∝ 1/sigma    (scale-invariant)
//      tau   ~ Jeffreys:  p(tau)   ∝ 1/tau      (scale-invariant;
//                                                tau dimensionless)
//
//  Ishwaran & Rao 2005 JASA 100:1215-1225 Eq. (3.1)-(3.2) uses this
//  exact sigma-scaled slab form, cited as the canonical modern Dirac
//  spike-and-slab formulation.
//  Gelman 2006 Bayesian Analysis 1(3):515-533 justifies the Jeffreys
//  choice on sigma and tau (vs. the critiqued InverseGamma(eps, eps)).
//
//  Block decomposition (FOUR blocks)
//  ---------------------------------
//    1. beta_gibbs_block  : pi | gamma      (scalar textbook
//                           Beta-Bernoulli conjugate)
//
//    2. univariate_slice  : sigma (log-transformed, Jeffreys prior +
//                           likelihood incl. slab-prior contribution
//                           from active beta_j ~ N(0, sigma^2 tau^2))
//
//    3. univariate_slice  : tau   (log-transformed, Jeffreys prior +
//                           slab likelihood contribution;
//                           dimensionless so no hyperparameter)
//
//    4. rjmcmc_block      : (gamma, beta) via identity-coord RJMCMC
//                           with hand-written Gibbs continuous_update
//                           for beta_j | gamma_j=1 (**Exception 2**:
//                           kernel contract; per-usage parity test
//
//  Order: rjmcmc_block runs LAST so pi, sigma, tau read from ctx are
//  the freshest draws from the current sweep.
//
//  Warm-start init (Ishwaran-Rao 2005 Sec.3.1)
//  ----------------------------------------
//  Under Jeffreys on tau with sigma-scaled slab, the conditional
//  posterior of tau at sum_active gamma = 0 is improper, and even
//  at k=1 with a small OLS coefficient the tau conditional is very
//  flat. The flat case determines no tuning value: sigma and tau
//  are univariate slice blocks, whose bracket is formed anew by
//  stepping-out at every sweep, with no adapted step size. The
//  improper case is ruled out by initializing at the top-k_screen most-
//  correlated predictors: idx = argsort_top_k |X_j'y|, gamma_init
//  set on those indices, beta_init = joint OLS on that subset.
//  k_screen = min(3, p). This ensures (i) k >= 1 from iteration 1
//  and (ii) the first sweep starts from a (k, sum_b2) close to the
//  true active set. If the chain subsequently visits k=0 (rare),
//  the tau_natural_log_density k=0 guard falls back to half-Normal(0,1)
//  until a gamma_j=1 move is accepted.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("SpikeSlabRJMCMC")
//   set.seed(20260621); N <- 300L; p <- 8L; sigma_true <- 1.0
//   beta_true <- numeric(p); beta_true[c(1,4,7)] <- c(2.5, -1.8, 1.2)  # actives {1,4,7}
//   X <- matrix(rnorm(N * p), N, p); X <- scale(X, center = TRUE, scale = FALSE)  # center cols (no intercept)
//   y <- as.numeric(X %*% beta_true + rnorm(N, 0, sigma_true)); y <- y - mean(y)  # center y
//   X_test <- matrix(rnorm(5 * p), 5, p)                                          # 5 held-out rows
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(SpikeSlabRJMCMC, X, y, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, list(X = X_test), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                               # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(SpikeSlabRJMCMC, X, y, rng_seed = 7L, keep_history = TRUE)  # Beta(1,1) on pi
//   m$step(2500); str(m$get_current())
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(20260621); N, p, sigma_true = 300, 8, 1.0
//   beta_true = np.zeros(p); beta_true[[0, 3, 6]] = [2.5, -1.8, 1.2]   # actives {1,4,7}
//   X = rng.standard_normal((N, p)); X = X - X.mean(axis=0)             # center cols (no intercept)
//   y = X @ beta_true + rng.normal(0.0, sigma_true, N); y = y - y.mean()  # center y
//   X_test = rng.standard_normal((5, p))                                  # 5 held-out rows
//   Mod = AI4BayesCode.example("SpikeSlabRJMCMC")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.SpikeSlabRJMCMC(X, y, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, {"X": X_test}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                            # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.SpikeSlabRJMCMC(X, y, rng_seed=7, keep_history=True)  # Beta(1,1) on pi
//   m.step(2500); print(m.get_current())              # gamma ~ {0,3,6} active, sigma ~ 1
// @example:end
// [[Rcpp::depends(RcppArmadillo)]]

#ifndef MCMC_ENABLE_ARMA_WRAPPERS
# define MCMC_ENABLE_ARMA_WRAPPERS
#endif
#ifndef ARMA_DONT_USE_WRAPPER
# define ARMA_DONT_USE_WRAPPER
#endif

#ifdef AI4BAYESCODE_RCPP_MODULE
#  include <RcppArmadillo.h>
#else
#  include <armadillo>
#endif

#include "AI4BayesCode/block_sampler.hpp"
#include "AI4BayesCode/backend_neutral.hpp"
#include "AI4BayesCode/shared_data.hpp"
#include "AI4BayesCode/composite_block.hpp"
#include "AI4BayesCode/rcpp_predict_guard.hpp"
#include "AI4BayesCode/beta_gibbs_block.hpp"
#include "AI4BayesCode/nuts_block.hpp"
#include "AI4BayesCode/univariate_slice_sampling_block.hpp"
#include "AI4BayesCode/constraints.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"
#include "AI4BayesCode/rjmcmc_block.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <utility>
#include <vector>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::beta_gibbs_block;
using AI4BayesCode::beta_gibbs_block_config;
using AI4BayesCode::beta_dist_params;
using AI4BayesCode::nuts_block;
using AI4BayesCode::nuts_block_config;
using AI4BayesCode::univariate_slice_sampling_block;
using AI4BayesCode::univariate_slice_sampling_block_config;
using AI4BayesCode::rjmcmc_block;
using AI4BayesCode::rjmcmc_block_config;

namespace constraints = AI4BayesCode::constraints;

namespace {

// ===========================================================================
// NATURAL-SCALE log-density functions for the slice blocks (sigma and tau).
// Jacobian (+log(param)) is added by constraints::positive::wrap -- these
// functions MUST NOT include it.
//
// Convention: the Jeffreys prior p(param) ∝ 1/param appears as -log(param)
// in the natural-scale density and is exactly cancelled by the wrap
// Jacobian, so the eta-scale density the user sees is just the likelihood
// (plus the Gaussian normalization's own -N log(sigma) term, which is
// likelihood, not prior -- see skills/codegen.md Sec.2a).
// ===========================================================================

// Derived key "sse": SSE = ||y - X*beta||^2 via armadillo / BLAS (skill
// Sec.6.1). sigma's slice sampler evaluates its density several times per
// sweep with beta fixed, so SSE is computed once per sweep instead: after the
// rjmcmc block writes beta, and before the first sweep after construction or
// set_current.
arma::vec spike_slab_sse(const AI4BayesCode::shared_data_t& d) {
    const arma::vec& y      = d.get("y");
    const arma::vec& X_flat = d.get("X");
    const arma::vec& beta   = d.get("beta");
    const std::size_t N = y.n_elem;
    const std::size_t p = beta.n_elem;
    // set_current(X) with a new row count and no y leaves X and y of
    // different lengths until y is set. The N x p view below requires
    // exactly N * p elements of X: with fewer it extends past the end of X,
    // with more its columns are misaligned.
    if (static_cast<std::size_t>(X_flat.n_elem) != N * p)
        ai4b::stop("X has %zu rows but y has length %zu; set X and y "
                   "together before step()",
                   p > 0 ? static_cast<std::size_t>(X_flat.n_elem) / p
                         : static_cast<std::size_t>(0),
                   N);
    const arma::mat X(const_cast<double*>(X_flat.memptr()),
                      N, p, /*copy_aux_mem=*/false, /*strict=*/true);
    arma::vec res = y - X * beta;                                  // length N
    return arma::vec{arma::dot(res, res)};
}

// p(sigma | y, X, beta, tau, gamma) -- natural-scale, sigma-scaled slab.
//
// Pieces, in sigma:
//   (a) Gaussian likelihood: L(sigma; y, beta, X)
//       log L = -N log(sigma) - SSE / (2 sigma^2)
//   (b) Slab prior on active beta: beta_j | gamma_j=1, sigma, tau ~ N(0, sigma^2 tau^2)
//       log p(beta_active | sigma, tau) = -0.5 k log(2 pi sigma^2 tau^2)
//                                         - sum_active beta^2 / (2 sigma^2 tau^2)
//       sigma-dependent part: -k log(sigma) - sum_b2 / (2 sigma^2 tau^2)
//   (c) Jeffreys prior: log p(sigma) = -log(sigma)
//
// lp_natural(sigma) = -(N + k + 1) log(sigma)
//                     - SSE / (2 sigma^2)
//                     - sum_b2 / (2 sigma^2 tau^2)
//
// grad (d/d sigma)  = -(N + k + 1)/sigma
//                     + SSE / sigma^3
//                     + sum_b2 / (sigma^3 tau^2)
double sigma_natural_log_density(const arma::vec& sigma_nat,
                                 const block_context& ctx,
                                 arma::vec* grad_nat) {
    const double sigma = sigma_nat[0];
    const arma::vec& y      = ctx.at("y");
    const arma::vec& beta   = ctx.at("beta");
    const arma::vec& gamma  = ctx.at("gamma");
    const double     tau    = ctx.at("tau")[0];
    const double     sse    = ctx.at("sse")[0];   // spike_slab_sse()
    const std::size_t N = y.n_elem;
    const std::size_t p = beta.n_elem;

    // Active-set count and ||beta_active||^2: irregular index pattern
    // (mask by gamma); scalar loop is correct.
    std::size_t k = 0;
    double sum_b2 = 0.0;
    for (std::size_t j = 0; j < p; ++j) {
        if (gamma[j] > 0.5) {
            ++k;
            sum_b2 += beta[j] * beta[j];
        }
    }

    const double N_d    = static_cast<double>(N);
    const double k_d    = static_cast<double>(k);
    const double sig2   = sigma * sigma;
    const double sig3   = sig2 * sigma;
    const double tau2   = tau * tau;

    const double lp =
        -(N_d + k_d + 1.0) * std::log(sigma)
        - 0.5 * sse / sig2
        - 0.5 * sum_b2 / (sig2 * tau2);

    if (grad_nat) {
        grad_nat->set_size(1);
        (*grad_nat)[0] =
            -(N_d + k_d + 1.0) / sigma
            + sse / sig3
            + sum_b2 / (sig3 * tau2);
    }
    return lp;
}

// p(tau | beta, gamma, sigma) -- natural-scale with Jeffreys prior.
//
// Pieces, in tau:
//   (a) Slab likelihood (sigma-scaled):
//       log p(beta_active | sigma, tau) tau-dependent part
//         = -k log(tau) - sum_b2 / (2 sigma^2 tau^2)
//   (b) Jeffreys prior: log p(tau) = -log(tau)
//
// lp_natural(tau) = -(k + 1) log(tau) - sum_b2 / (2 sigma^2 tau^2)
// grad (d/d tau)   = -(k + 1)/tau + sum_b2 / (sigma^2 tau^3)
//
// k = 0 guard
// ------------
// When sum_gamma = 0, tau is irrelevant (no active beta_j for the slab
// likelihood to apply to) and the posterior under Jeffreys would be
// improper. Fall back to a soft pin near the reference scale tau = 1
// via half-Normal(0, 1): log p(tau | k=0) = -0.5 * tau^2, grad = -tau.
// This is a transient state -- once any gamma_j = 1 is proposed and
// accepted, the slab likelihood dominates at the next sweep and tau's
// posterior concentrates on the data-driven value. The reference scale
// tau = 1 is the natural choice under the sigma^2 tau^2 parametrization
// (tau=1 means signal scale = noise scale).
double tau_natural_log_density(const arma::vec& tau_nat,
                               const block_context& ctx,
                               arma::vec* grad_nat) {
    const double tau = tau_nat[0];
    const arma::vec& gamma  = ctx.at("gamma");
    const arma::vec& beta   = ctx.at("beta");
    const double     sigma  = ctx.at("sigma")[0];
    const std::size_t p = beta.n_elem;

    std::size_t k = 0;
    double sum_b2 = 0.0;
    for (std::size_t j = 0; j < p; ++j) {
        if (gamma[j] > 0.5) {
            ++k;
            sum_b2 += beta[j] * beta[j];
        }
    }

    // Degenerate-state guard: when there is no slab-likelihood info on tau
    // (either k=0 = no active signals, OR k>=1 but all active beta_j are
    // exactly zero, which happens when a user's set_current overrides
    // gamma without setting beta), the Jeffreys-only conditional is
    // improper. Fall back to half-Normal(0, 1) pin near the reference
    // scale tau = 1. This is transient: once the continuous_update hook
    // draws nonzero beta_j (which it will on the next rjmcmc sweep given
    // xtx > 0), the main density takes over.
    if (k == 0 || sum_b2 == 0.0) {
        if (grad_nat) {
            grad_nat->set_size(1);
            (*grad_nat)[0] = -tau;
        }
        return -0.5 * tau * tau;
    }

    const double k_d   = static_cast<double>(k);
    const double tau2  = tau * tau;
    const double tau3  = tau2 * tau;
    const double sig2  = sigma * sigma;

    const double lp =
        -(k_d + 1.0) * std::log(tau)
        - 0.5 * sum_b2 / (sig2 * tau2);

    if (grad_nat) {
        grad_nat->set_size(1);
        (*grad_nat)[0] =
            -(k_d + 1.0) / tau
            + sum_b2 / (sig2 * tau3);
    }
    return lp;
}

// ===========================================================================
// rjmcmc_block hooks -- sigma-scaled slab (σ² τ² variance).
// ===========================================================================
double spike_slab_log_joint(const arma::vec& gamma,
                            const arma::vec& beta,
                            const block_context& ctx) {
    const arma::vec& y       = ctx.at("y");
    const arma::vec& X_flat  = ctx.at("X");
    const double     sigma   = ctx.at("sigma")[0];
    const double     tau     = ctx.at("tau")[0];
    const double     pi_val  = ctx.at("pi")[0];

    const std::size_t N = y.n_elem;
    const std::size_t p = beta.n_elem;

    if (!(sigma > 0.0) || !(tau > 0.0)) {
        return -std::numeric_limits<double>::infinity();
    }
    if (!(pi_val > 0.0 && pi_val < 1.0)) {
        return -std::numeric_limits<double>::infinity();
    }

    const double sigma2  = sigma * sigma;
    const double tau2    = tau   * tau;
    const double slabvar = sigma2 * tau2;    // <-- σ²τ²

    // SSE = ||y - X*beta||^2 via armadillo / BLAS (skill Sec.6.1).
    const arma::mat X(const_cast<double*>(X_flat.memptr()),
                      N, p, /*copy_aux_mem=*/false, /*strict=*/true);
    arma::vec res = y - X * beta;                                  // length N
    const double sse = arma::dot(res, res);
    double lp = -0.5 * static_cast<double>(N)
                   * std::log(2.0 * M_PI * sigma2)
                - sse / (2.0 * sigma2);

    std::size_t k = 0;
    for (std::size_t j = 0; j < p; ++j) {
        if (gamma[j] > 0.5) {
            ++k;
            lp += -0.5 * std::log(2.0 * M_PI * slabvar)
                  - beta[j] * beta[j] / (2.0 * slabvar);
        }
    }
    lp +=   static_cast<double>(k)       * std::log(pi_val)
          + static_cast<double>(p - k)   * std::log(1.0 - pi_val);
    return lp;
}

double spike_slab_propose_sample(std::mt19937_64& rng,
                                 std::size_t /*j*/,
                                 const block_context& ctx) {
    const double sigma = ctx.at("sigma")[0];
    const double tau   = ctx.at("tau")[0];
    std::normal_distribution<double> norm(0.0, sigma * tau);   // N(mean 0, SD sigma*tau), SD not variance; E[X] = 0
    return norm(rng);
}

double spike_slab_propose_logq(double beta_new,
                               std::size_t /*j*/,
                               const block_context& ctx) {
    const double sigma   = ctx.at("sigma")[0];
    const double tau     = ctx.at("tau")[0];
    const double slabvar = sigma * sigma * tau * tau;
    return -0.5 * std::log(2.0 * M_PI * slabvar)
           - beta_new * beta_new / (2.0 * slabvar);
}

// Hand-written conditional Gibbs for beta[j] | gamma[j]=1. Closed-form
// under sigma-scaled slab:
//   beta_j | rest ~ N(mu, v) with
//     prec = xtx / sigma^2 + 1 / (sigma^2 tau^2) = (xtx tau^2 + 1) / (sigma^2 tau^2)
//          = (xtx + 1/tau^2) / sigma^2
//     mu   = (xtr / sigma^2) / prec = xtr / (xtx + 1/tau^2)
//     v    = 1 / prec = sigma^2 / (xtx + 1/tau^2)
//     sd   = sigma / sqrt(xtx + 1/tau^2)
//
// Sampling note: Exception 2 (codegen.md Sec.2b) -- rjmcmc_block's
// continuous_update hook requires a direct conditional iid draw to preserve
// detailed balance. A NUTS step would not be conditionally iid and would
// break the RJ chain.
// Per-usage parity test: tests_autodiff/test_spikeslab_beta_conditional_parity.cpp.
double spike_slab_continuous_update(std::mt19937_64& rng,
                                    std::size_t j,
                                    const block_context& ctx) {
    const arma::vec& y       = ctx.at("y");
    const arma::vec& X_flat  = ctx.at("X");
    const arma::vec& gamma   = ctx.at("gamma");
    const arma::vec& beta    = ctx.at("beta");
    const double     sigma   = ctx.at("sigma")[0];
    const double     tau     = ctx.at("tau")[0];
    const std::size_t N = y.n_elem;
    const std::size_t p = beta.n_elem;

    const double tau2 = tau * tau;

    double xtr = 0.0, xtx = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        double rexcl = y[i];
        for (std::size_t k = 0; k < p; ++k) {
            if (k != j && gamma[k] > 0.5)
                rexcl -= X_flat[i + k * N] * beta[k];
        }
        const double xij = X_flat[i + j * N];
        xtr += xij * rexcl;
        xtx += xij * xij;
    }
    const double denom = xtx + 1.0 / tau2;
    const double mean  = xtr / denom;
    const double sd    = sigma / std::sqrt(denom);
    std::normal_distribution<double> norm(mean, sd);   // N(mean, SD sd), SD not variance; E[X] = mean
    return norm(rng);
}

} // anonymous namespace

// ============================================================================
//  SpikeSlabRJMCMC -- user-facing wrapper class
// ============================================================================

class SpikeSlabRJMCMC : public AI4BayesCode::kernel_control_mixin<SpikeSlabRJMCMC> {
    friend class AI4BayesCode::kernel_control_mixin<SpikeSlabRJMCMC>;
public:
    SpikeSlabRJMCMC(const arma::mat& X,
                    const arma::vec& y,
                    double           a_pi_prior = 1.0,
                    double           b_pi_prior = 1.0,
                    int              rng_seed = 1,
                    bool             keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>("SpikeSlabRJMCMC")),
          keep_history_(keep_history)
    {
        const std::size_t N = X.n_rows;
        const std::size_t p = X.n_cols;
        if (N == 0)       ai4b::stop("X must have at least 1 row");
        if (p == 0)       ai4b::stop("X must have at least 1 column");
        if (y.n_elem != N) ai4b::stop("y length must equal X row count");
        if (!(a_pi_prior > 0.0) || !(b_pi_prior > 0.0))
            ai4b::stop("a_pi / b_pi must be > 0");
        N_ = N; p_ = p;

        // Data in shared_data.
        impl_->data().set("y",    y);
        impl_->data().set("X",    arma::vectorise(X));
        impl_->data().set("N",    arma::vec{static_cast<double>(N)});
        impl_->data().set("p",    arma::vec{static_cast<double>(p)});
        impl_->data().set("a_pi", arma::vec{a_pi_prior});
        impl_->data().set("b_pi", arma::vec{b_pi_prior});

        // ---- Marginal-OLS screening for gamma_init / beta_init --------
        // Failure mode (1) is ruled out here; (2) does not arise:
        //
        //   (1) k=0 is a pathological state under Jeffreys on tau (its
        //       conditional becomes improper -- see the k=0 guard in
        //       tau_natural_log_density above). At least ONE predictor
        //       must be active from iteration 1.
        //
        //   (2) A degenerate start (top-1 active with a small OLS
        //       coefficient -> tiny sum_b2 -> very flat tau conditional)
        //       determines no tuning value of later sweeps: sigma and
        //       tau are univariate slice blocks; the bracket is formed
        //       anew by stepping-out at every sweep, and no step size is
        //       adapted.
        //
        // Fix: screen the top-k_screen predictors by |X_j' y| and
        // initialize their beta via JOINT OLS on that subset. This
        // starts the first sweep at k = k_screen >= 1, with a
        // (k, sum_b2) context close to the true active set.
        const std::size_t k_screen = std::min<std::size_t>(3, p);
        std::vector<std::pair<double, std::size_t>> xty_abs(p);
        for (std::size_t j = 0; j < p; ++j) {
            double xty = 0.0;
            for (std::size_t i = 0; i < N; ++i) xty += X(i, j) * y[i];
            xty_abs[j] = {std::abs(xty), j};
        }
        std::partial_sort(
            xty_abs.begin(), xty_abs.begin() + k_screen, xty_abs.end(),
            [](const std::pair<double, std::size_t>& a,
               const std::pair<double, std::size_t>& b) {
                return a.first > b.first;
            });

        arma::vec gamma_init(p, arma::fill::zeros);
        arma::vec beta_init (p, arma::fill::zeros);
        arma::uvec idx(k_screen);
        for (std::size_t r = 0; r < k_screen; ++r) {
            idx[r] = xty_abs[r].second;
            gamma_init[idx[r]] = 1.0;
        }
        // Joint OLS on the screened active subset. arma::solve returns
        // false on rank-deficient designs; in that case we leave
        // beta_init = 0. That triggers the sum_b2 == 0 half-Normal(0,1)
        // branch in tau_natural_log_density on the first call (safe
        // fallback), and self-corrects on the first rjmcmc sweep that
        // draws nonzero beta_j (xtx > 0 guarantees this).
        arma::mat Xs = X.cols(idx);
        arma::vec bs;
        if (arma::solve(bs, Xs, y)) {
            for (std::size_t r = 0; r < k_screen; ++r)
                beta_init[idx[r]] = bs[r];
        }

        const double ybar = arma::mean(y);
        double sample_var = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            const double d = y[i] - ybar;
            sample_var += d * d;
        }
        sample_var /= static_cast<double>(std::max<std::size_t>(N - 1, 1));
        const double sigma_init = std::max(std::sqrt(sample_var), 1e-3);
        // tau (dimensionless) init near 1: signal-to-noise scale = 1 at start.
        const double tau_init = 1.0;
        const double pi_init =
            a_pi_prior / (a_pi_prior + b_pi_prior);

        impl_->data().set("gamma", gamma_init);
        impl_->data().set("beta",  beta_init);
        impl_->data().set("sigma", arma::vec{sigma_init});
        impl_->data().set("tau",   arma::vec{tau_init});
        impl_->data().set("pi",    arma::vec{pi_init});

        // Dependency DAG.
        // Under sigma-scaled slab, sigma's conditional depends on tau, gamma,
        // beta (slab prior contributes to sigma's density). Similarly for tau.
        // sigma's density depends on X only through the derived key
        // "sse" = ||y - X beta||^2, recomputed after gamma_beta_rj writes beta
        // (and by step() after construction or set_current).
        impl_->data().register_refresher("sse", &spike_slab_sse);
        impl_->data().declare_invalidates("gamma_beta_rj", {"sse"});
        impl_->data().declare_dependencies(
            "pi",    {"gamma", "a_pi", "b_pi", "p"});
        impl_->data().declare_dependencies(
            "sigma", {"y", "sse", "beta", "gamma", "tau"});
        impl_->data().declare_dependencies(
            "tau",   {"beta", "gamma", "sigma"});
        impl_->data().declare_dependencies(
            "gamma_beta_rj",
            {"y", "X", "sigma", "tau", "pi"});

        // Predict DAG + y_rep refresher.
        // X, beta, sigma all directly produce y_rep in the generative
        // model y_rep ~ N(X*beta, sigma^2). All three are declared as
        // predict-edge parents so the DAG visualization (ai4bayescode_plot_dag) shows
        // X -> y_rep. X is also registered as a data_input so it can be
        // replaced via predict_at(list(X = X_new)).
        //
        // Pass-2 availability rule (shared_data.hpp): a parent is
        // available if (in changed) OR (has any value in shared_data),
        // i.e. data_inputs with their training default value count as
        // available. predict_at(list()) therefore samples y_rep at
        // training X; predict_at(list(X = X_new)) samples at the new X
        // (refresher reads scratch.X uniformly via d.get("X")).
        // ---- Full predict-DAG reconstruction (no collapsed eta). ------
        //   eta   = X * beta        (deterministic linear predictor)
        //   y_rep ~ N(eta, sigma^2) (stochastic; reads ONLY eta, sigma)
        // eta kept current during sampling via
        // declare_invalidates("gamma_beta_rj", {"eta"}) (the rjmcmc
        // block writes beta), at the end of this constructor, and in
        // set_current right after beta or X is written, so the stored eta
        // is X * beta of the current X and beta. predict_at installs X,
        // beta and sigma in `replaced`, so the walk recomputes eta from
        // them on both paths.
        impl_->data().set("eta", arma::vec(N, arma::fill::zeros));
        impl_->data().register_refresher(
            "eta",
            [p](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& beta_cur = d.get("beta");
                const arma::vec& X_flat   = d.get("X");
                const std::size_t N_cur   = X_flat.n_elem / p;
                arma::vec eta(N_cur);
                for (std::size_t i = 0; i < N_cur; ++i) {
                    double xb = 0.0;
                    for (std::size_t j = 0; j < p; ++j)
                        xb += X_flat[i + j * N_cur] * beta_cur[j];
                    eta[i] = xb;
                }
                return eta;
            });
        impl_->data().declare_invalidates("gamma_beta_rj", {"eta"});

        // "sse" (recomputed by step() before the first sweep after any
        // set_current) and "eta" (recomputed by set_current) are current
        // also while gamma_beta_rj is frozen, so freeze("gamma_beta_rj")
        // emits no warning that they are held stale.
        impl_->data().declare_refreshed_after_set_current({"sse", "eta"});

        // Predict DAG (full generative chain): X,beta -> eta ;
        // eta,sigma -> y_rep.
        impl_->data().declare_predict_edges("X",     {"eta"});
        impl_->data().declare_predict_edges("beta",  {"eta"});
        impl_->data().declare_predict_edges("eta",   {"y_rep"});
        impl_->data().declare_predict_edges("sigma", {"y_rep"});
        impl_->data().declare_data_input("X");

        // ---- Generative-DAG context (VIZ-ONLY; predict_at BFS never
        //      reads context_edges_). Ishwaran-Rao sigma-scaled slab:
        //      pi ~ Beta(a_pi, b_pi); gamma_j ~ Bernoulli(pi);
        //      beta_j | gamma_j, sigma, tau ~ N(0, sigma^2 tau^2).
        //      tau, sigma ~ Jeffreys (no hyperparam slot). Drawn faded
        //      by ai4bayescode_plot_dag.
        impl_->data().declare_context_edges("a_pi",  {"pi"});
        impl_->data().declare_context_edges("b_pi",  {"pi"});
        impl_->data().declare_context_edges("pi",    {"gamma"});
        impl_->data().declare_context_edges("gamma", {"beta"});
        impl_->data().declare_context_edges("sigma", {"beta"});
        impl_->data().declare_context_edges("tau",   {"beta"});
        impl_->data().set("y_rep", arma::vec(N, arma::fill::zeros));
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d,
               std::mt19937_64& rng) {
                // Reads ONLY its direct generative parents eta, sigma.
                // Same per-i normal draw order as the old collapsed
                // y_rep ⇒ bit-identical under a fixed predict RNG.
                const arma::vec& eta       = d.get("eta");
                const double     sigma_cur = d.get("sigma")[0];
                std::normal_distribution<double> norm(0.0, 1.0);   // N(mean 0, SD 1), SD not variance; E[X] = 0
                arma::vec y_rep(eta.n_elem);
                for (std::size_t i = 0; i < eta.n_elem; ++i)
                    y_rep[i] = eta[i] + sigma_cur * norm(rng);
                return y_rep;
            });

        // ================================================================
        // Block 1: pi (beta_gibbs_block)
        // Sampling note: Exception 3 from codegen.md Sec.2b --
        // scalar textbook Beta-Bernoulli conjugate. NUTS on 1-D tight-
        // posterior scalar is warmup-dominated and wasteful.
        // Covered by library parity test
        // tests_autodiff/block_tests/test_beta_gibbs_block.cpp.
        // ================================================================
        {
            beta_gibbs_block_config cfg;
            cfg.name          = "pi";
            cfg.initial_value = pi_init;
            cfg.params_fn     = [p](const block_context& ctx) -> beta_dist_params {
                const arma::vec& gamma = ctx.at("gamma");
                const double     a_pi  = ctx.at("a_pi")[0];
                const double     b_pi  = ctx.at("b_pi")[0];
                const double     sum_g = arma::sum(gamma);
                return beta_dist_params{
                    a_pi + sum_g,
                    b_pi + static_cast<double>(p) - sum_g};
            };
            impl_->add_child(std::make_unique<beta_gibbs_block>(std::move(cfg)));
        }

        // ================================================================
        // Block 2: sigma (univariate_slice_sampling_block, positive, Jeffreys)
        // Natural-scale density in sigma_natural_log_density(). Accounts
        // for the sigma-dependent slab-prior contribution from active beta.
        // ================================================================
        {
            univariate_slice_sampling_block_config cfg;
            cfg.name        = "sigma";
            cfg.initial_unc = arma::vec{std::log(sigma_init)};
            cfg.constrain   = constraints::positive::constrain;
            cfg.unconstrain = constraints::positive::unconstrain;
            cfg.log_density =
                [](const arma::vec& theta_unc, const block_context& ctx) {
                    return constraints::positive::wrap(
                        theta_unc, nullptr,
                        [&](const arma::vec& sigma_nat,
                            arma::vec* grad_nat) {
                            return sigma_natural_log_density(
                                sigma_nat, ctx, grad_nat);
                        });
                };
            impl_->add_child(std::make_unique<univariate_slice_sampling_block>(std::move(cfg)));
        }

        // ================================================================
        // Block 3: tau (univariate_slice_sampling_block, positive, Jeffreys)
        // Dimensionless scale; natural-scale density in
        // tau_natural_log_density().
        // ================================================================
        {
            univariate_slice_sampling_block_config cfg;
            cfg.name        = "tau";
            cfg.initial_unc = arma::vec{std::log(tau_init)};
            cfg.constrain   = constraints::positive::constrain;
            cfg.unconstrain = constraints::positive::unconstrain;
            cfg.log_density =
                [](const arma::vec& theta_unc, const block_context& ctx) {
                    return constraints::positive::wrap(
                        theta_unc, nullptr,
                        [&](const arma::vec& tau_nat,
                            arma::vec* grad_nat) {
                            return tau_natural_log_density(
                                tau_nat, ctx, grad_nat);
                        });
                };
            impl_->add_child(std::make_unique<univariate_slice_sampling_block>(std::move(cfg)));
        }

        // ================================================================
        // Block 4: rjmcmc_block for (gamma, beta), sigma-scaled slab.
        // continuous_update is a HAND-WRITTEN Gibbs step: the
        // rjmcmc_block kernel contract requires a direct conditional
        // draw here; a NUTS update would break detailed balance.
        //.
        // ================================================================
        {
            rjmcmc_block_config cfg;
            cfg.name              = "gamma_beta_rj";
            cfg.gamma_key         = "gamma";
            cfg.beta_key          = "beta";
            cfg.p                 = p;
            cfg.rw_scale          = 0.0;
            cfg.log_joint         = &spike_slab_log_joint;
            cfg.propose_sample    = &spike_slab_propose_sample;
            cfg.propose_logq      = &spike_slab_propose_logq;
            cfg.continuous_update = &spike_slab_continuous_update;
            cfg.gamma_init        = gamma_init;
            cfg.beta_init         = beta_init;
            impl_->add_child(std::make_unique<rjmcmc_block>(std::move(cfg)));
        }

        // eta from the initial X and beta, for predict_at before the first
        // sweep.
        impl_->data().refresh_key("eta");

        if (keep_history_) impl_->set_keep_history(true);
    }

    // ---- Canonical 6-method R interface ----

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        if (n_steps < 0) ai4b::stop("n_steps must be >= 0");
        // Within a sweep "sse" is refreshed after gamma_beta_rj; recompute it
        // here when construction or set_current may have changed y, X or beta.
        // It is recomputed here, before the first sweep, and not inside
        // set_current, because X and y can be set in separate set_current
        // calls, so an SSE computed between them would combine X and y of
        // different lengths (spike_slab_sse raises an error on that state). step(0)
        // computes nothing and can run between the two calls. This deferral
        // is valid only for keys used inside step(), as "sse" is (by sigma's
        // density only); a key used by get_current() or predict_at() has to
        // be refreshed inside set_current.
        // X may be written alone with a new N and y afterwards (set_current);
        // while their N differ, no sweep runs.
        if (n_steps > 0) {
            const std::size_t N_X = impl_->data().get("X").n_elem / p_;
            const std::size_t N_y = impl_->data().get("y").n_elem;
            if (N_X != N_y)
                ai4b::stop("X has %zu rows but y has length %zu; set X and y "
                           "together before step()", N_X, N_y);
        }
        if (n_steps > 0 && sse_stale_) {
            impl_->data().refresh_key("sse");
            sse_stale_ = false;
        }
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        // Each value is an arma::vec; scalars are length-1 (the frontend
        // converts state_map -> R named list / Python dict; length-1 vectors
        // surface as 1-element numeric vectors / numpy arrays).
        AI4BayesCode::state_map out;
        out["gamma"] = impl_->data().get("gamma");   // length p
        out["beta"]  = impl_->data().get("beta");    // length p
        out["sigma"] = impl_->data().get("sigma");   // length 1
        out["tau"]   = impl_->data().get("tau");     // length 1
        out["pi"]    = impl_->data().get("pi");      // length 1
        return out;
    }

    /// include_data = true adds the DATA keys under their constructor names,
    /// in the encoding set_current takes: X (N x p, flattened column-major)
    /// and y (length N).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["X"] = impl_->data().get("X");   // N * p, column-major
            out["y"] = impl_->data().get("y");   // length N
        }
        return out;
    }

    void set_current(const AI4BayesCode::state_map& params) {
        // A key outside this list changes nothing and gives one warning.
        ai4b::warn_ignored_set_current_keys("SpikeSlabRJMCMC::set_current", params,
            {"gamma", "beta", "sigma", "tau", "pi",   // parameters
             "X", "y"});                              // DATA, constructor names
        // Backend-neutral I/O: every value is an arma::vec (frontend already
        // converted R list / Python dict). X arrives as a VECTORISED N*p
        // arma::vec, column-major (element (i,j) at index i + j*N), matching
        // how X is stored in data() (arma::vectorise of the N x p design)
        // and how predict_at receives it.
        auto* pi_blk = dynamic_cast<beta_gibbs_block*>(&impl_->child(0));
        auto* sg_blk = dynamic_cast<univariate_slice_sampling_block*>(&impl_->child(1));
        auto* tu_blk = dynamic_cast<univariate_slice_sampling_block*>(&impl_->child(2));
        auto* rj_blk = dynamic_cast<rjmcmc_block*>(&impl_->child(3));

        const auto end      = params.end();
        const auto it_g     = params.find("gamma");
        const auto it_b     = params.find("beta");
        const auto it_sigma = params.find("sigma");
        const auto it_tau   = params.find("tau");
        const auto it_pi    = params.find("pi");
        const auto it_X     = params.find("X");
        const auto it_y     = params.find("y");

        // Every key is checked before the first write, so a call that raises
        // changes nothing.
        if (it_g != end && it_g->second.n_elem != p_)
            ai4b::stop("SpikeSlabRJMCMC::set_current: gamma has length %d, "
                       "expected p = %d", (int)it_g->second.n_elem, (int)p_);
        if (it_b != end && (it_b->second.n_elem != p_ || !it_b->second.is_finite()))
            ai4b::stop("SpikeSlabRJMCMC::set_current: beta must hold p = %d "
                       "finite values (got length %d)", (int)p_,
                       (int)it_b->second.n_elem);
        if (it_sigma != end &&
            !(it_sigma->second.n_elem == 1 && it_sigma->second[0] > 0.0))
            ai4b::stop("SpikeSlabRJMCMC::set_current: sigma must be one value > 0");
        if (it_tau != end &&
            !(it_tau->second.n_elem == 1 && it_tau->second[0] > 0.0))
            ai4b::stop("SpikeSlabRJMCMC::set_current: tau must be one value > 0");
        if (it_pi != end &&
            !(it_pi->second.n_elem == 1 && it_pi->second[0] > 0.0 &&
              it_pi->second[0] < 1.0))
            ai4b::stop("SpikeSlabRJMCMC::set_current: pi must be one value in (0, 1)");
        // ---- X / y: canonical dynamic-N pattern (codegen_cpp.md Sec.7a).
        // p is fixed (gamma / beta length); X (vectorised N*p, column-major)
        // sets N, alone or with y; y alone has the current N.
        std::size_t N_new = N_;
        if (it_X != end) {
            if (it_X->second.n_elem == 0 || it_X->second.n_elem % p_ != 0)
                ai4b::stop("SpikeSlabRJMCMC::set_current: X has %d elements, "
                           "not a positive multiple of p = %d; construct a new "
                           "model to change p", (int)it_X->second.n_elem, (int)p_);
            N_new = it_X->second.n_elem / p_;
        }
        if (it_y != end && it_y->second.n_elem != N_new)
            ai4b::stop("SpikeSlabRJMCMC::set_current: y has length %d, N = %d "
                       "(the row count of X; set X first to change N)",
                       (int)it_y->second.n_elem, (int)N_new);

        // Writes. y, X or beta may change, so step() recomputes "sse" before
        // the next sweep.
        sse_stale_ = true;
        if (it_g != end || it_b != end) {
            arma::vec g_new = impl_->data().get("gamma");
            arma::vec b_new = impl_->data().get("beta");
            if (it_g != end)
                for (std::size_t j = 0; j < p_; ++j)
                    g_new[j] = (it_g->second[j] >= 0.5) ? 1.0 : 0.0;
            if (it_b != end) b_new = it_b->second;
            for (std::size_t j = 0; j < p_; ++j)
                if (g_new[j] == 0.0) b_new[j] = 0.0;
            arma::vec cat(2 * p_);
            for (std::size_t j = 0; j < p_; ++j) {
                cat[j]      = g_new[j];
                cat[p_ + j] = b_new[j];
            }
            rj_blk->set_current(cat);
            impl_->data().set("gamma", g_new);
            impl_->data().set("beta",  b_new);
        }
        if (it_sigma != end) {
            const double sg = it_sigma->second[0];
            sg_blk->set_current(arma::vec{sg});
            impl_->data().set("sigma", arma::vec{sg});
        }
        if (it_tau != end) {
            const double tu = it_tau->second[0];
            tu_blk->set_current(arma::vec{tu});
            impl_->data().set("tau", arma::vec{tu});
        }
        if (it_pi != end) {
            const double pv = it_pi->second[0];
            pi_blk->set_current(arma::vec{pv});
            impl_->data().set("pi", arma::vec{pv});
        }
        // N before this call, and whether the X branch below clears the
        // history; the warning about the clear is the last statement.
        const std::size_t N_old = N_;
        bool history_cleared = false;
        if (it_X != end) {
            impl_->data().set("X", it_X->second);
            if (N_new != N_) {
                impl_->data().set("y_rep",
                                  arma::vec(N_new, arma::fill::zeros));
                impl_->data().set("N",
                                  arma::vec{static_cast<double>(N_new)});
                // Every stored draw is discarded when N changes; the condition
                // is keep_history_ alone, because history_size() returns 1
                // with 0 and with 1 stored draw. The mixin's clear_history()
                // calls impl_->clear_history() and then clear_extra_history_().
                if (keep_history_) {
                    clear_history();
                    history_cleared = true;
                }
            }
            N_ = N_new;
        }
        if (it_y != end) impl_->data().set("y", it_y->second);
        // eta = X * beta of the written X and beta (declared refreshed after
        // set_current); the same refresher as in step(), so an unchanged
        // value is recomputed bit-identically.
        if (it_g != end || it_b != end || it_X != end)
            impl_->data().refresh_key("eta");
        // Raised after every write above: under R, Rcpp::warning calls
        // Rf_warning, which under options(warn = 2) or a
        // tryCatch(warning = ...) handler ends the call by a longjmp, so no
        // statement after it runs.
        if (history_cleared) {
            // Non-fatal warning: Rcpp::warning under R, stderr under
            // pybind/standalone.
#ifdef AI4BAYESCODE_RCPP_MODULE
            Rcpp::warning("set_current: X row count changed from "
                          "%zu to %zu; clearing history (mixed-N "
                          "history is unsupported).", N_old, N_);
#else
            std::fprintf(stderr,
                         "warning: set_current: X row count changed "
                         "from %zu to %zu; clearing history (mixed-N "
                         "history is unsupported).\n", N_old, N_);
#endif
        }
    }

    /// Unchanged one-argument form: predict_at(new_data) means exactly what
    /// it always did. The overload below adds the trailing switch.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    /// last_draw_only = true takes the SINGLE-DRAW path -- the one this
    /// function already takes when keep_history is false -- without giving up
    /// the retained history.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data,
            bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        // A key that is not a declared data input (only "X") is ignored, with
        // one warning that names it and the declared data inputs.
        const auto& inputs = impl_->data().valid_predict_inputs();
        ai4b::warn_ignored_predict_keys("SpikeSlabRJMCMC::predict_at", new_data,
                                        inputs);

        // Backend-neutral I/O. Supports:
        //   predict_at({})              -> eta and posterior-predictive y_rep
        //                                  at the training X
        //   predict_at({"X" = X_new})   -> eta and y_rep at new covariates
        //
        //   * INPUT  : new_data["X"] is a VECTORISED N_new*p arma::vec,
        //              column-major (element (i,j) at index i + j*N_new),
        //              matching how X is stored in data() (arma::vectorise of
        //              the N x p design). R/Python callers pass the N_new x p
        //              matrix (its column count is checked by predict_at_r /
        //              predict_at_py) or X_new flattened column-major.
        //   * OUTPUT : every key is an arma::mat. keep_history = FALSE, or
        //              last_draw_only = TRUE, returns 1-row matrices (the
        //              current draw); keep_history = TRUE returns n_draws-row
        //              matrices, row d from stored draw d.

        // Data input X: the supplied value, else the training X.
        block_context data_in;
        data_in["X"] = impl_->data().get("X");
        for (const auto& kv : new_data)
            if (inputs.count(kv.first)) data_in[kv.first] = kv.second;
        const arma::vec& x_flat = data_in.at("X");
        if (x_flat.n_elem == 0 || x_flat.n_elem % p_ != 0)
            ai4b::stop("SpikeSlabRJMCMC::predict_at: X has %d elements, not a "
                       "positive multiple of p = %d (vectorised N_new*p, "
                       "column-major)", (int)x_flat.n_elem, (int)p_);

        AI4BayesCode::history_map out;

        if (!use_history) {
            // ---- Single-draw path: the current beta and sigma -------------
            // X is installed also when not supplied (the training X), so the
            // predict DAG recomputes eta = X beta and draws y_rep from it.
            block_context replaced = data_in;
            for (const char* k : {"beta", "sigma"})
                replaced[k] = impl_->data().get(k);
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // ---- History path: row d from stored draw d -----------------------
        // beta (a sub-output of the rjmcmc block "gamma_beta_rj") is a
        // declared predict-DAG source and sigma a block name, so
        // composite_block::predict_at accepts both in `replaced` and recomputes
        // eta = X beta_d and y_rep = eta + sigma_d * N(0, 1) for each draw.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& beta_hist  = hist.at("beta");    // n_draws x p
        const arma::mat& sigma_hist = hist.at("sigma");   // n_draws x 1
        const arma::uword n_draws   = beta_hist.n_rows;
        if (sigma_hist.n_rows != n_draws)
            ai4b::stop("SpikeSlabRJMCMC::predict_at: inconsistent history "
                       "sizes (beta n_draws = %d, sigma n_draws = %d)",
                       (int)beta_hist.n_rows, (int)sigma_hist.n_rows);
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced = data_in;
            replaced["beta"]  = beta_hist.row(d).t();
            replaced["sigma"] = sigma_hist.row(d).t();
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_)) {
                auto it = out.find(kv.first);
                if (it == out.end())
                    it = out.emplace(kv.first,
                                     arma::mat(n_draws, kv.second.n_elem)).first;
                it->second.row(d) = kv.second.t();
            }
        }
        return out;
    }
#ifdef AI4BAYESCODE_RCPP_MODULE
    // R-facing predict_at. An R matrix loses its dim crossing into state_map
    // (Rcpp flattens it column-major), so the column count is checked HERE,
    // while the SEXP still has it. See rcpp_predict_guard.hpp.
    AI4BayesCode::history_map predict_at_r(Rcpp::List new_data) const {
        return predict_at(ai4b::predict_input(new_data, "X", p_));
    }

    /// Same trailing switch as predict_at, for the R entry point.
    AI4BayesCode::history_map predict_at_r(Rcpp::List new_data,
                                           bool last_draw_only) const {
        return predict_at(ai4b::predict_input(new_data, "X", p_), last_draw_only);
    }
#endif
#ifdef AI4BAYESCODE_PYBIND_MODULE
    // Python-facing predict_at: the column count of a 2-D new_data["X"] is
    // checked against the training p before it is flattened column-major,
    // as predict_at_r does for an R matrix. See rcpp_predict_guard.hpp.
    AI4BayesCode::history_map predict_at_py(const AI4BayesCode::py_new_data& new_data,
                                            bool last_draw_only) const {
        return predict_at(ai4b::predict_input(new_data, "X", p_), last_draw_only);
    }
#endif


    AI4BayesCode::dag_info get_dag() const { return impl_->get_dag(); }
    AI4BayesCode::history_map get_history() const { return impl_->get_history(); }

private:
    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    bool                             sse_stale_ = true;   // step() recomputes "sse" first
    std::size_t                      N_ = 0;
    std::size_t                      p_ = 0;
};

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(SpikeSlabRJMCMC_module) {
    Rcpp::class_<SpikeSlabRJMCMC>("SpikeSlabRJMCMC")
        .constructor<arma::mat, arma::vec,
                     double, double,
                     int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::mat, arma::vec,
                     double, double,
                     int, bool>(
            "Construct with: X (N x p, centered), y (length N, centered), "
            "a_pi_prior, b_pi_prior (Beta prior for inclusion probability "
            "pi), rng_seed, keep_history. "
            "Priors on scale parameters are Jeffreys "
            "(p(sigma) ∝ 1/sigma, p(tau) ∝ 1/tau); no hyperparameters "
            "needed. Slab variance is sigma^2 * tau^2 (Ishwaran-Rao 2005 "
            "form), making tau dimensionless and the posterior scale-"
            "invariant. gamma_init uses marginal-OLS screening to ensure "
            "k >= 1 active signal at iteration 1, avoiding the improper "
            "conditional on tau at k = 0.")
        .method("step", (void (SpikeSlabRJMCMC::*)())    &SpikeSlabRJMCMC::step, "Run one sweep.")
        .method("step", (void (SpikeSlabRJMCMC::*)(int)) &SpikeSlabRJMCMC::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(SpikeSlabRJMCMC)
        .method("set_current", &SpikeSlabRJMCMC::set_current,
                "set_current(list(...)): any subset, in any order, of the "
                "parameters gamma (length p, 0/1; beta_j is set to 0 where "
                "gamma_j = 0), beta (length p), sigma (> 0), tau (> 0) and pi "
                "(in (0, 1)), and the DATA X (N x p, flattened column-major) "
                "and y (length N). N is dynamic and X leads: X may be written "
                "alone with a new N (which clears the history when "
                "keep_history = TRUE), y afterwards with that N; step() "
                "raises while the two differ. p is fixed at construction. "
                "There are no read-only keys and no STRUCTURE arguments. Any "
                "other key is ignored with one warning; every value is "
                "checked before the first write.")
        .method("predict_at",
                (AI4BayesCode::history_map (SpikeSlabRJMCMC::*)(Rcpp::List) const)
                    &SpikeSlabRJMCMC::predict_at_r,
                "predict_at(list(X = X_new)): eta = X beta and y_rep, one row "
                "per stored draw (keep_history = TRUE) or one row from the "
                "current draw; list() uses the training X. A key other than X "
                "is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (SpikeSlabRJMCMC::*)(Rcpp::List, bool) const)
                    &SpikeSlabRJMCMC::predict_at_r,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",     &SpikeSlabRJMCMC::get_dag)
        .method("get_history", &SpikeSlabRJMCMC::get_history)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(SpikeSlabRJMCMC);
}
#endif

// ============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (pure C++; active only when neither
//  the Rcpp nor the pybind module macro is defined). Simulates a sparse
//  linear-regression spike-and-slab problem from KNOWN truth (only a few
//  predictors active), fits via the four-block sampler, then checks:
//    (1) variable selection: posterior inclusion prob (PIP) high on true
//        actives, low on true nulls;
//    (2) coefficient recovery on actives;
//    (3) sigma recovery;
//    (4) beats a naive OLS baseline at zeroing out true nulls.
//  State is read through the FULL contract get_current() (keys: gamma, beta,
//  sigma, tau, pi). PASS is derived from the computed comparisons.
// ============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
int main() {
    // -------- Known truth: p predictors, only a few active --------------
    const std::size_t N = 300;
    const std::size_t p = 8;
    const double      sigma_true = 1.0;

    // True coefficients: actives {0, 3, 6}, the rest exactly zero.
    arma::vec beta_true(p, arma::fill::zeros);
    beta_true[0] =  2.5;
    beta_true[3] = -1.8;
    beta_true[6] =  1.2;
    std::vector<bool> active_true(p, false);
    active_true[0] = active_true[3] = active_true[6] = true;
    std::size_t k_true = 3;

    // -------- Simulate standardized design + Gaussian noise -------------
    std::mt19937_64 sim_rng(20260621u);
    std::normal_distribution<double> gen_x(0.0, 1.0);          // N(mean 0, SD 1), SD not variance; E[X] = 0
    std::normal_distribution<double> gen_e(0.0, sigma_true);   // N(mean 0, SD sigma_true), SD not variance; E[X] = 0

    arma::mat X(N, p);
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < p; ++j)
            X(i, j) = gen_x(sim_rng);
    // Center each column (model expects centered X; spike-slab has no
    // intercept).
    for (std::size_t j = 0; j < p; ++j)
        X.col(j) -= arma::mean(X.col(j));

    arma::vec y(N);
    for (std::size_t i = 0; i < N; ++i) {
        double xb = 0.0;
        for (std::size_t j = 0; j < p; ++j) xb += X(i, j) * beta_true[j];
        y[i] = xb + gen_e(sim_rng);
    }
    y -= arma::mean(y);   // center y as well

    // -------- Fit: Beta(1, 1) prior on inclusion probability ------------
    SpikeSlabRJMCMC model(X, y, /*a_pi=*/1.0, /*b_pi=*/1.0,
                          /*rng_seed=*/7, /*keep_history=*/false);

    model.step(1500);   // warmup

    const int    M = 4000;
    arma::vec    pip(p, arma::fill::zeros);   // posterior inclusion prob
    arma::vec    beta_sum(p, arma::fill::zeros);
    double       sigma_sum = 0.0;
    for (int s = 0; s < M; ++s) {
        model.step(1);
        const auto gc = model.get_current();          // copy (avoids dangling ref)
        const arma::vec& g = gc.at("gamma");
        const arma::vec& b = gc.at("beta");
        for (std::size_t j = 0; j < p; ++j) {
            if (g[j] > 0.5) pip[j] += 1.0;
            beta_sum[j] += b[j];
        }
        sigma_sum += gc.at("sigma")[0];
    }
    pip      /= static_cast<double>(M);
    beta_sum /= static_cast<double>(M);
    const double sigma_hat = sigma_sum / static_cast<double>(M);

    // -------- Report --------------------------------------------------
    std::printf("SpikeSlabRJMCMC demo  (N=%zu, p=%zu, true actives={0,3,6})\n",
                N, p);
    std::printf("  j  truth_active  beta_true  PIP     beta_postmean\n");
    for (std::size_t j = 0; j < p; ++j) {
        std::printf("  %zu      %d        %+6.2f    %.3f   %+7.3f\n",
                    j, active_true[j] ? 1 : 0, beta_true[j],
                    pip[j], beta_sum[j]);
    }
    std::printf("  sigma_hat=%.3f (truth %.2f)\n", sigma_hat, sigma_true);

    // -------- Derive PASS from computed comparisons -------------------
    // (a) every TRUE active selected with high PIP;
    // (b) every TRUE null mostly excluded (low PIP);
    // (c) coefficient recovery on actives within tolerance;
    // (d) sigma recovered.
    bool sel_ok = true;
    for (std::size_t j = 0; j < p; ++j) {
        if (active_true[j] && pip[j] < 0.80) sel_ok = false;   // miss
        if (!active_true[j] && pip[j] > 0.50) sel_ok = false;  // false sel
    }
    double max_beta_err = 0.0;
    for (std::size_t j = 0; j < p; ++j)
        if (active_true[j])
            max_beta_err = std::max(max_beta_err,
                                    std::abs(beta_sum[j] - beta_true[j]));
    const bool beta_ok  = max_beta_err < 0.35;
    const bool sigma_ok = std::abs(sigma_hat - sigma_true) < 0.25;

    // Compare against a NAIVE baseline (full OLS, no selection): does the
    // spike-and-slab actually zero-out the true nulls that OLS would not?
    arma::vec beta_ols = arma::solve(X.t() * X, X.t() * y);
    double naive_null_mass = 0.0, ss_null_mass = 0.0;
    for (std::size_t j = 0; j < p; ++j)
        if (!active_true[j]) {
            naive_null_mass += std::abs(beta_ols[j]);
            ss_null_mass    += std::abs(beta_sum[j]);
        }
    std::printf("  null-set |coef| mass: OLS=%.3f  spike-slab=%.3f "
                "(spike-slab should be smaller)\n",
                naive_null_mass, ss_null_mass);
    const bool beats_naive = ss_null_mass < naive_null_mass;

    const bool ok = sel_ok && beta_ok && sigma_ok && beats_naive;
    std::printf("  selection_ok=%d  beta_ok=%d (max_err=%.3f)  "
                "sigma_ok=%d  beats_naive=%d\n",
                (int)sel_ok, (int)beta_ok, max_beta_err,
                (int)sigma_ok, (int)beats_naive);
    std::printf("%s\n", ok ? "[demo PASS] spike-and-slab RJMCMC recovers "
                             "the sparse support + coefficients"
                           : "[demo FAIL]");
    (void)k_true;
    return ok ? 0 : 1;
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(SpikeSlabRJMCMC, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<SpikeSlabRJMCMC>(m, "SpikeSlabRJMCMC")
        .def(pybind11::init<arma::mat, arma::vec, double, double, int, bool>(),
             pybind11::arg("X"),
             pybind11::arg("y"),
             pybind11::arg("a_pi_prior") = 1.0,
             pybind11::arg("b_pi_prior") = 1.0,
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (SpikeSlabRJMCMC::*)())    &SpikeSlabRJMCMC::step, "Run one sweep.")
        .def("step", (void (SpikeSlabRJMCMC::*)(int)) &SpikeSlabRJMCMC::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(SpikeSlabRJMCMC)
        .def("set_current",  &SpikeSlabRJMCMC::set_current, pybind11::arg("params"),
             "set_current({...}): any subset, in any order, of the "
             "parameters gamma (length p, 0/1; beta_j is set to 0 where "
             "gamma_j = 0), beta (length p), sigma (> 0), tau (> 0) and pi "
             "(in (0, 1)), and the DATA X (N x p, flattened column-major) "
             "and y (length N). N is dynamic and X leads: X may be written "
             "alone with a new N (which clears the history when "
             "keep_history = TRUE), y afterwards with that N; step() "
             "raises while the two differ. p is fixed at construction. "
             "There are no read-only keys and no STRUCTURE arguments. Any "
             "other key is ignored with one warning; every value is "
             "checked before the first write.")
        .def("predict_at",
             &SpikeSlabRJMCMC::predict_at_py,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",      &SpikeSlabRJMCMC::get_dag)
        .def("get_history",  &SpikeSlabRJMCMC::get_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(SpikeSlabRJMCMC);
}
#endif
