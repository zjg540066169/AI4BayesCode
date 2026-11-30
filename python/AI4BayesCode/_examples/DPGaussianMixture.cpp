// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  DPGaussianMixture.cpp
//
//  REFERENCE TEMPLATE for Bayesian-nonparametric (BNP) Gaussian mixture
//  modelling via the Dirichlet Process. Uses the TRUNCATED STICK-
//  BREAKING REPRESENTATION (Ishwaran & James 2001) at level K_trunc;
//  each component has a diagonal-Gaussian likelihood with
//  conjugate Normal-Gamma cluster prior (Bishop PRML Sec.2.3.6 / Murphy
//  2007 Sec.4).
//
//  Model
//  -----
//      y_i      ~ N(mu_{z_i}, diag(1 / lambda_{z_i}))      i = 1..N
//      z_i      ~ Categorical(pi)
//      pi       ~ truncated stick-breaking (DP)
//        V_k    iid ~ Beta(1, alpha)         k = 0..K_trunc-2
//        V_{K_trunc-1} = 1                   (forced -- Ishwaran-James)
//        pi_k = V_k * prod_{j<k}(1 - V_j)    k = 0..K_trunc-1
//      (mu_k, lambda_k) iid ~ NormalGamma(mu_0, kappa_0,
//                                          a_lambda_0, b_lambda_0)
//      alpha    ~ Gamma(a_alpha, b_alpha)    [shape-rate]
//
//  Block decomposition (Gibbs sweep order, deterministic systematic scan)
//  ---------------------------------------------------------------------
//      child(0) z         categorical_gibbs_block
//                         log_probs[i, k] = log(pi_k)
//                                           + sum_d log N(y_id | mu_kd, 1/lambda_kd)
//                         (z_i conditional independence holds because pi is
//                          sampled SEPARATELY -- this is the truncated SBP
//                          regime, not Neal Alg 2 CRP-marginal.)
//
//      child(1) cluster_params  normal_gamma_cluster_gibbs_block
//                         conjugate Normal-Gamma posterior per (k, dim);
//                         empty clusters draw from the prior. Writes two
//                         shared_data keys: "mu" (K_trunc * d, cluster-major)
//                         and "lambda" (K_trunc * d, cluster-major; precisions).
//
//      child(2) pi        stick_breaking_block
//                         a_fn(k) = 1 + counts[k]
//                         b_fn(k) = alpha + sum_{j>k} counts[j]
//                         Reads cluster_counts (deterministic refresher of z)
//                         and alpha from ctx. Writes "pi" and "stick_V".
//
//      child(3) alpha     univariate_slice_sampling_block on the Antoniak (k, n) marginal
//                         (PRIOR-AGNOSTIC; positive constraint, log scale).
//                         log p(alpha | k, n) = log prior(alpha)
//                              + k*log(alpha) + lgamma(alpha) - lgamma(alpha + n),
//                         k = #occupied clusters, n = #obs. Conditions on the
//                         data-identified (k, n) sufficient statistic, NOT the
//                         empty-tail sticks. Hand-written log-density + analytic
//                         gradient at all; slice keeps the prior swappable too.
//
//  Refreshers
//  ----------
//      cluster_counts   register_refresher (deterministic)
//                       counts_from_z(z, K_trunc) -- declared invalidated by z
//      y_rep            register_stochastic_refresher (predict-time only)
//                       For each i: z_rep_i ~ Categorical(pi); then
//                       y_rep_i ~ N(mu_{z_rep_i}, diag(1/lambda_{z_rep_i})).
//                       Marginal-over-z form is the standard posterior
//                       predictive used by Bayesian-p / LOO diagnostics.
//
//  LABEL SWITCHING
//  ---------------
//  DEFAULT / RECOMMENDED: resolve label switching POST-MCMC on the recorded
//  draws. Per `skills/label_switching.md` Sec.3, post-MCMC relabeling is the
//  standard route for per-component posterior summaries:
//
//      - Audit / cross-implementation R-hat: apply Stephens 2000 with
//        per-draw allocation probabilities pulled from the chain.
//      - Quick visualization: simple sort by mu_first_dim of OCCUPIED
//        clusters (ignore tail K_active+1..K_trunc whose params are
//        prior draws).
//
//  THIS SAMPLER STAYS RAW (no in-sampler canonicalizer). The K_trunc slots are
//  exchangeable, so the raw per-slot pi[slot]/mu[slot] are NOT identified and
//  their raw R-hat will look high -- that is benign label switching, not a mixing
//  failure. The label-INVARIANT summaries (cluster proportions count/N, sorted
//  occupied centres, occupied-cluster count) converge as-is (2-chain rank-R-hat
//  ~1.001). Resolve labelling POST-MCMC: ai4bayescode_run_chains(...) then
//  ai4bayescode_diagnose(..., order_components = TRUE) reports order-statistic
//  R-hat on the sorted components. An in-sampler ordering / canonicalizer is a
//  discouraged fallback (skills/label_switching.md) and is deliberately NOT used
//  here.
//
//  Truncation choice
//  -----------------
//  Default K_trunc = max(20, ceil(N / 5)). Ishwaran & James 2001 Sec.2
//  show truncation error decays exponentially in K_trunc for moderate
//  alpha. For data whose true cluster count >> 20 you must supply a
//  larger K_trunc explicitly.
//
//  Sampling note:
//      - z is DISCRETE; categorical_gibbs_block is the only valid path
//        (Exception 1 from `skills/codegen_priors.md Sec.2b`). Conditional
//        independence holds in the truncated SBP regime.
//      - cluster_params: NEW Tier-B block normal_gamma_cluster_gibbs_block
//        (this PR). Conjugate Normal-Gamma posterior is the
//        Bishop-PRML / Murphy-2007 textbook update.
//      - pi: NEW Tier-B block stick_breaking_block. Per-stick Beta
//        gamma-trick is the standard mechanism.
//      - alpha: univariate_slice_sampling_block per Q9 lean (slice preferred
//        over Escobar-West 1995 auxiliary trick to keep the example free of
//        new block types).
//
// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("DPGaussianMixture")
//   set.seed(42); n_per <- 150L; d <- 2L                  # well-identified DGP
//   mu_true <- rbind(c(-3, -3), c(3, 3))                  # 2 well-separated clusters, sd 0.7
//   y <- rbind(matrix(rnorm(n_per * d, 0, 0.7), n_per, d) + rep(mu_true[1, ], each = n_per),
//              matrix(rnorm(n_per * d, 0, 0.7), n_per, d) + rep(mu_true[2, ], each = n_per))
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(DPGaussianMixture, y = y, K_trunc = 60L,
//                          rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run, keys = c("alpha", "pi", "stick_V", "mu", "lambda"), order_components = TRUE))  # label-invariant (sorted per draw)
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(DPGaussianMixture, y = y, K_trunc = 60L, rng_seed = 42L,
//            keep_history = TRUE)                         # y is N x d
//   m$step(2000L); cur <- m$get_current()                # $z $pi $mu $lambda $alpha $K_trunc
//   K <- as.integer(cur$K_trunc); d <- ncol(y)
//   mu_mat <- matrix(cur$mu, nrow = K, ncol = d)          # mu flat (col-major) -> K x d
//   occ <- which(tabulate(cur$z, K) > 0)                  # occupied slots (~2)
//   mu_mat[occ, , drop = FALSE]                           # recovered centres ~ (-3,-3),(3,3)
//   cur$alpha                                             # DP concentration alpha (slice, (k,n) marginal)
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(42); n_per, d = 150, 2     # well-identified DGP
//   mu_true = np.array([[-3.0, -3.0], [3.0, 3.0]])         # 2 well-separated clusters, sd 0.7
//   y = np.vstack([rng.normal(0.0, 0.7, (n_per, d)) + mu_true[0],
//                  rng.normal(0.0, 0.7, (n_per, d)) + mu_true[1]])
//   Mod = AI4BayesCode.example("DPGaussianMixture")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.DPGaussianMixture(y, K_trunc=60, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains, keys=["alpha", "pi", "stick_V", "mu", "lambda"], order_components=True))  # label-invariant (sorted per draw)
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.DPGaussianMixture(y, K_trunc=60, rng_seed=42, keep_history=True)  # y is N x d
//   m.step(2000); cur = m.get_current()                   # 'z' 'pi' 'mu' 'lambda' 'alpha' 'K_trunc'
//   K = int(np.asarray(cur["K_trunc"]).ravel()[0])
//   mu_mat = np.asarray(cur["mu"]).reshape(K, d, order="F")  # mu flat (col-major) -> K x d
//   z = np.asarray(cur["z"]).astype(int)
//   occ = np.flatnonzero(np.bincount(z, minlength=K + 1)[1:] > 0)  # occupied slots (~2)
//   print(mu_mat[occ])                                     # recovered centres ~ (-3,-3),(3,3)
//   print(np.asarray(cur["alpha"]).ravel()[0])            # DP concentration alpha
// @example:end
// ============================================================================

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
#include "AI4BayesCode/shared_data.hpp"
#include "AI4BayesCode/composite_block.hpp"
#include "AI4BayesCode/constraints.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"

#include "AI4BayesCode/categorical_gibbs_block.hpp"
#include "AI4BayesCode/nuts_block.hpp"
#include "AI4BayesCode/univariate_slice_sampling_block.hpp"
#include "AI4BayesCode/stick_breaking_block.hpp"
#include "AI4BayesCode/stick_label_swap_block.hpp"
#include "AI4BayesCode/normal_gamma_cluster_gibbs_block.hpp"
#include "AI4BayesCode/bnp_utils.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"
#include "AI4BayesCode/backend_neutral.hpp"   // ai4b::digamma

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <vector>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::categorical_gibbs_block;
using AI4BayesCode::categorical_gibbs_block_config;
using AI4BayesCode::nuts_block;
using AI4BayesCode::nuts_block_config;
using AI4BayesCode::univariate_slice_sampling_block;
using AI4BayesCode::univariate_slice_sampling_block_config;
using AI4BayesCode::stick_breaking_block;
using AI4BayesCode::stick_label_swap_block;
using AI4BayesCode::stick_label_swap_block_config;
using AI4BayesCode::stick_breaking_block_config;
using AI4BayesCode::normal_gamma_cluster_gibbs_block;
using AI4BayesCode::normal_gamma_cluster_gibbs_block_config;
namespace constraints = AI4BayesCode::constraints;
namespace bnp = AI4BayesCode::bnp;

// ============================================================================
//  Free functions used by block functors / log-density lambdas
// ============================================================================

namespace {

/// log N(y | mu, 1/lambda) for diagonal precision lambda.
inline double diag_normal_log_density(const double* y, const double* mu,
                                       const double* lambda,
                                       std::size_t d) {
    double lp = 0.0;
    constexpr double kLog2Pi = 1.83787706640934548356065947281;
    for (std::size_t j = 0; j < d; ++j) {
        const double dev = y[j] - mu[j];
        lp += 0.5 * std::log(lambda[j])
            - 0.5 * kLog2Pi
            - 0.5 * lambda[j] * dev * dev;
    }
    return lp;
}

/// log p(alpha | k, n) on the NATURAL scale (no Jacobian) -- the Antoniak
/// (1974) (k, n) marginal. PRIOR-AGNOSTIC slice update; NOT conjugate Gibbs.
///
///   log p(alpha) [Gamma(a_alpha, rate=b_alpha)]
///       = (a_alpha - 1) * log(alpha) - b_alpha * alpha + const
///   Antoniak (k, n) marginal (k = #occupied clusters, n = #obs):
///       + k * log(alpha) + lgamma(alpha) - lgamma(alpha + n)
///   Conditions on the data-identified sufficient statistic (k, n), reading
///   cluster_counts -- NOT the empty-tail sticks stick_V, whose Beta(1, alpha)
///   prior draws are chain-specific and broke mixing (rank-R-hat ~ 1.42).
///   Staying on slice keeps the prior swappable: the Gamma(a_alpha, b_alpha)
///   line is the ONLY prior-specific term (conjugate Gibbs would lock Gamma).
///
/// Gradient (per-natural-alpha):
///   d log p / d alpha
///     = (a_alpha - 1 + k) / alpha - b_alpha + psi(alpha) - psi(alpha + n)
double alpha_natural_log_density(const arma::vec& alpha_nat,
                                  const block_context& ctx,
                                  arma::vec* grad_nat) {
    const double a = alpha_nat[0];
    if (!(a > 0.0) || !std::isfinite(a)) {
        if (grad_nat) { grad_nat->set_size(1); (*grad_nat)[0] = 0.0; }
        return -std::numeric_limits<double>::infinity();
    }
    const double a_prior = ctx.at("a_alpha")[0];
    const double b_prior = ctx.at("b_alpha")[0];
    const arma::vec& counts = ctx.at("cluster_counts");

    std::size_t k = 0;
    double n = 0.0;
    for (std::size_t j = 0; j < counts.n_elem; ++j) {
        if (counts[j] > 0.0) ++k;
        n += counts[j];
    }
    const double kd = static_cast<double>(k);

    const double lp =
        (a_prior - 1.0) * std::log(a) - b_prior * a            // Gamma prior
      +  kd * std::log(a)
      +  std::lgamma(a) - std::lgamma(a + n);                  // Antoniak (k,n)

    if (grad_nat) {
        grad_nat->set_size(1);
        (*grad_nat)[0] = (a_prior - 1.0 + kd) / a - b_prior
                       + ai4b::digamma(a) - ai4b::digamma(a + n);
    }
    return lp;
}

}  // anonymous namespace

// ============================================================================
//  Wrapper class
// ============================================================================

class DPGaussianMixture : public AI4BayesCode::kernel_control_mixin<DPGaussianMixture> {
    friend class AI4BayesCode::kernel_control_mixin<DPGaussianMixture>;
public:
    // ---- Data-driven weakly-informative hyperparameters ---------------
    //  Computed from y so the conjugate Normal-Gamma cluster prior is
    //  correctly SCALED to the data regardless of its location/spread.
    //  This is the convergence-robust path (mis-scaled fixed hypers --
    //  e.g. b_lambda_0 = 1 on non-unit-variance data -- make the
    //  single-site categorical Gibbs mix poorly). Matches the
    //  user-blessed generated DP reference, generalised to d dims:
    //      mu_0_j   = mean(y[, j])
    //      kappa_0  = 0.01            (Var[mu_kj] = 100 * E[1/lambda])
    //      a_lambda = 2.0             (heavy-tailed, weakly informative)
    //      b_lambda = mean_j var(y[, j])  (E[sigma^2] ~ data scale)
    //  alpha ~ Gamma(1, 1).
    static arma::vec dd_mu0_(const arma::mat& y) {
        const std::size_t n = y.n_rows, d = y.n_cols;
        arma::vec m(d);
        for (std::size_t j = 0; j < d; ++j) {
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i) s += y(i, j);
            m[j] = (n > 0) ? s / static_cast<double>(n) : 0.0;
        }
        return m;
    }
    static double dd_blambda_(const arma::mat& y) {
        const std::size_t n = y.n_rows, d = y.n_cols;
        double acc = 0.0; int used = 0;
        for (std::size_t j = 0; j < d; ++j) {
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i) s += y(i, j);
            const double mean = (n > 0) ? s / static_cast<double>(n) : 0.0;
            double ss = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double dv = y(i, j) - mean; ss += dv * dv;
            }
            const double v = (n > 1) ? ss / static_cast<double>(n - 1) : 1.0;  // unbiased
            if (std::isfinite(v) && v > 0.0) { acc += v; ++used; }
        }
        const double b = (used > 0) ? acc / used : 1.0;
        return (std::isfinite(b) && b > 0.0) ? b : 1.0;
    }

    DPGaussianMixture(const arma::mat& y,
                      int K_trunc = 20,
                      int rng_seed = 1,
                      bool keep_history = false)
        : DPGaussianMixture(y, K_trunc,
                            dd_mu0_(y),   // mu_0   = column means
                            0.01,         // kappa_0
                            2.0,          // a_lambda_0
                            dd_blambda_(y),  // b_lambda_0 = mean colVar
                            1.0, 1.0,     // alpha ~ Gamma(1, 1)
                            rng_seed, keep_history) {}

    DPGaussianMixture(const arma::mat& y,
                      int K_trunc,
                      const arma::vec& mu_0,
                      double kappa_0,
                      double a_lambda_0,
                      double b_lambda_0,
                      double a_alpha,
                      double b_alpha,
                      int rng_seed = 1,
                      bool keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>("DPGaussianMixture")),
          keep_history_(keep_history)
    {
        if (y.n_rows < 2)
            ai4b::stop("DPGaussianMixture: N must be >= 2");
        if (y.n_cols < 1)
            ai4b::stop("DPGaussianMixture: d must be >= 1");
        if (K_trunc < 2)
            ai4b::stop("DPGaussianMixture: K_trunc must be >= 2");
        if (mu_0.n_elem != y.n_cols)
            ai4b::stop("DPGaussianMixture: mu_0 length must equal d");
        if (!(kappa_0 > 0.0))      ai4b::stop("kappa_0 must be > 0");
        if (!(a_lambda_0 > 0.0))   ai4b::stop("a_lambda_0 must be > 0");
        if (!(b_lambda_0 > 0.0))   ai4b::stop("b_lambda_0 must be > 0");
        if (!(a_alpha > 0.0))      ai4b::stop("a_alpha must be > 0");
        if (!(b_alpha > 0.0))      ai4b::stop("b_alpha must be > 0");

        N_ = static_cast<std::size_t>(y.n_rows);
        d_ = static_cast<std::size_t>(y.n_cols);
        K_ = static_cast<std::size_t>(K_trunc);

        // ---- Data + priors -----------------------------------------
        // y stored row-major: y_flat[i * d + j] = y(i, j).
        arma::vec y_flat(N_ * d_);
        for (std::size_t i = 0; i < N_; ++i) {
            for (std::size_t j = 0; j < d_; ++j) {
                y_flat[i * d_ + j] = y(i, j);
            }
        }
        impl_->data().set("y", y_flat);

        arma::vec mu0_arma(d_);
        for (std::size_t j = 0; j < d_; ++j) mu0_arma[j] = mu_0[j];
        impl_->data().set("mu_0", mu0_arma);
        impl_->data().set("kappa_0",     arma::vec{kappa_0});
        impl_->data().set("a_lambda_0",  arma::vec{a_lambda_0});
        impl_->data().set("b_lambda_0",  arma::vec{b_lambda_0});
        impl_->data().set("a_alpha",     arma::vec{a_alpha});
        impl_->data().set("b_alpha",     arma::vec{b_alpha});

        // ---- Initial sampler state ---------------------------------
        // z: spread (i mod K_trunc) + 1.
        arma::vec z_init(N_);
        for (std::size_t i = 0; i < N_; ++i) {
            z_init[i] = static_cast<double>((i % K_) + 1);
        }
        impl_->data().set("z", z_init);

        // pi: uniform on K_trunc-simplex.
        arma::vec pi_init(K_, arma::fill::value(1.0 / static_cast<double>(K_)));
        impl_->data().set("pi", pi_init);
        // stick_V: derived initial (V_k = pi_k / remainder_{<k}).
        arma::vec V_init(K_, arma::fill::zeros);
        {
            double rem = 1.0;
            for (std::size_t k = 0; k + 1 < K_; ++k) {
                V_init[k] = pi_init[k] / rem;
                if (V_init[k] > 1.0) V_init[k] = 1.0;
                if (V_init[k] < 0.0) V_init[k] = 0.0;
                rem *= (1.0 - V_init[k]);
            }
            V_init[K_ - 1] = 1.0;
        }
        impl_->data().set("stick_V", V_init);

        // mu, lambda: data-driven init for mu (kmeans-like spread of
        // observed y-rows over the K_trunc clusters); lambda at prior mean.
        arma::vec mu_init(K_ * d_, arma::fill::zeros);
        arma::vec lambda_init(K_ * d_,
                              arma::fill::value(a_lambda_0 / b_lambda_0));
        for (std::size_t k = 0; k < K_; ++k) {
            const std::size_t i_anchor = (k * N_) / K_;  // spread anchors
            for (std::size_t j = 0; j < d_; ++j) {
                mu_init[k * d_ + j] = y(i_anchor, j);
            }
        }
        impl_->data().set("mu", mu_init);
        impl_->data().set("lambda", lambda_init);

        // alpha: prior mean.
        const double alpha_init = a_alpha / b_alpha;
        impl_->data().set("alpha", arma::vec{alpha_init});

        // cluster_counts: derived (refresher).
        impl_->data().set("cluster_counts",
                          arma::vec(K_, arma::fill::zeros));
        impl_->data().register_refresher("cluster_counts",
            [K = K_](const AI4BayesCode::shared_data_t& d)
                -> arma::vec {
                const arma::vec& z = d.get("z");
                return bnp::counts_from_z(z, K);
            });

        // ---- Gibbs DAG dependencies / invalidations ----------------
        // (Block names match child name() values used in declare_*.)
        impl_->data().declare_dependencies("z",
            {"y", "pi", "mu", "lambda"});
        impl_->data().declare_dependencies("cluster_params",
            {"z", "y"});
        impl_->data().declare_dependencies("pi",
            {"cluster_counts", "alpha"});
        impl_->data().declare_dependencies("alpha",
            {"cluster_counts", "a_alpha", "b_alpha"});

        // z's update INVALIDATES cluster_counts (its derived child).
        impl_->data().declare_invalidates("z", {"cluster_counts"});
        impl_->data().declare_dependencies("label_swap", {"z", "mu", "lambda", "pi", "stick_V", "alpha"});
        impl_->data().declare_invalidates("label_swap", {"cluster_counts"});
        // set_current(z) recomputes cluster_counts (sync_child(0)), also
        // while z is frozen.
        impl_->data().declare_refreshed_after_set_current({"cluster_counts"});
        // cluster_params writes mu and lambda; no derived keys.
        // pi writes pi and stick_V; no derived keys.
        // alpha writes alpha; no derived keys.

        // ---- Predict DAG + y_rep stochastic refresher --------------
        // (No declare_data_input here -- y is an observed terminal,
        // not a replaceable covariate. The y_rep refresher reads
        // pi/mu/lambda, NOT y; N/d/K are captured at construction.)
        impl_->data().declare_predict_edges("pi",     {"y_rep"});
        impl_->data().declare_predict_edges("mu",     {"y_rep"});
        impl_->data().declare_predict_edges("lambda", {"y_rep"});

        // ---- Generative-DAG context (VIZ-ONLY; predict_at BFS never
        //      reads context_edges_). DP truncated stick-breaking +
        //      Normal-Gamma cluster prior:
        //        alpha ~ Gamma(a_alpha, b_alpha);
        //        V_k ~ Beta(1, alpha) -> stick_V -> pi;
        //        (mu_k, lambda_k) ~ NormalGamma(mu_0, kappa_0,
        //                                       a_lambda_0, b_lambda_0).
        //      Drawn faded by ai4bayescode_plot_dag.
        impl_->data().declare_context_edges("a_alpha",     {"alpha"});
        impl_->data().declare_context_edges("b_alpha",     {"alpha"});
        impl_->data().declare_context_edges("alpha",       {"stick_V"});
        impl_->data().declare_context_edges("stick_V",     {"pi"});
        impl_->data().declare_context_edges("mu_0",        {"mu"});
        impl_->data().declare_context_edges("kappa_0",     {"mu"});
        impl_->data().declare_context_edges("a_lambda_0",  {"lambda"});
        impl_->data().declare_context_edges("b_lambda_0",  {"lambda"});

        impl_->data().set("y_rep", arma::vec(N_ * d_, arma::fill::zeros));
        impl_->data().register_stochastic_refresher("y_rep",
            [N = N_, d = d_, K = K_](
                const AI4BayesCode::shared_data_t& dat,
                std::mt19937_64& rng) -> arma::vec {
                // Marginal posterior predictive: z_rep_i ~ Cat(pi),
                // y_rep_i ~ N(mu_{z_rep_i}, diag(1/lambda_{z_rep_i})).
                const arma::vec& pi  = dat.get("pi");
                const arma::vec& mu  = dat.get("mu");
                const arma::vec& lam = dat.get("lambda");
                std::uniform_real_distribution<double> uniform(0.0, 1.0);  // U(0, 1); E[X] = 0.5
                std::normal_distribution<double> stdnorm(0.0, 1.0);        // N(mean 0, SD 1), SD not variance; E[X] = 0
                arma::vec out(N * d);
                for (std::size_t i = 0; i < N; ++i) {
                    // sample z_rep_i ~ Categorical(pi)
                    const double u = uniform(rng);
                    double cumul = 0.0;
                    std::size_t z_i = K - 1;
                    for (std::size_t k = 0; k < K; ++k) {
                        cumul += pi[k];
                        if (u < cumul) { z_i = k; break; }
                    }
                    // sample y_rep_i ~ N(mu_{z_i}, diag(1/lambda_{z_i}))
                    for (std::size_t j = 0; j < d; ++j) {
                        const double mu_kj  = mu[z_i * d + j];
                        const double lam_kj = lam[z_i * d + j];
                        const double sd = 1.0 / std::sqrt(lam_kj);
                        out[i * d + j] = mu_kj + sd * stdnorm(rng);
                    }
                }
                return out;
            });

        impl_->data().refresh_all();

        // ---- Children in Gibbs sweep order -------------------------
        // child(0) z (categorical_gibbs_block)
        {
            categorical_gibbs_block_config cfg;
            cfg.name           = "z";
            cfg.n_obs          = N_;
            cfg.n_categories   = K_;
            cfg.initial_labels = z_init;
            const std::size_t d_capture = d_;
            const std::size_t N_capture = N_;
            const std::size_t K_capture = K_;
            cfg.log_probs_fn = [d_capture, N_capture, K_capture]
                (const block_context& ctx) -> arma::mat {
                const arma::vec& y_flat = ctx.at("y");
                const arma::vec& pi     = ctx.at("pi");
                const arma::vec& mu     = ctx.at("mu");
                const arma::vec& lam    = ctx.at("lambda");
                arma::mat lp(N_capture, K_capture);
                for (std::size_t i = 0; i < N_capture; ++i) {
                    for (std::size_t k = 0; k < K_capture; ++k) {
                        const double log_pi_k = std::log(pi[k] + 1e-300);
                        lp(i, k) = log_pi_k
                                 + diag_normal_log_density(
                                     y_flat.memptr() + i * d_capture,
                                     mu.memptr()     + k * d_capture,
                                     lam.memptr()    + k * d_capture,
                                     d_capture);
                    }
                }
                return lp;
            };
            impl_->add_child(
                std::make_unique<categorical_gibbs_block>(std::move(cfg)));
        }

        // child(1) cluster_params (normal_gamma_cluster_gibbs_block)
        {
            normal_gamma_cluster_gibbs_block_config cfg;
            cfg.name        = "cluster_params";
            cfg.K_trunc     = K_;
            cfg.d           = d_;
            cfg.N           = N_;
            cfg.z_key       = "z";
            cfg.y_key       = "y";
            cfg.mu_name     = "mu";
            cfg.lambda_name = "lambda";
            cfg.mu_0        = mu0_arma;
            cfg.kappa_0     = kappa_0;
            cfg.a_lambda_0  = a_lambda_0;
            cfg.b_lambda_0  = b_lambda_0;
            cfg.initial_mu      = mu_init;
            cfg.initial_lambda  = lambda_init;
            impl_->add_child(
                std::make_unique<normal_gamma_cluster_gibbs_block>(
                    std::move(cfg)));
        }

        // child(2) pi (stick_breaking_block, DP weights)
        {
            stick_breaking_block_config cfg;
            cfg.name        = "pi";
            cfg.K_trunc     = K_;
            cfg.counts_key  = "cluster_counts";
            cfg.v_name      = "stick_V";
            cfg.a_fn = [](std::size_t k, const arma::vec& counts,
                          const block_context& /*ctx*/) -> double {
                return 1.0 + counts[k];
            };
            cfg.b_fn = [](std::size_t k, const arma::vec& counts,
                          const block_context& ctx) -> double {
                const double a = ctx.at("alpha")[0];
                double tail = 0.0;
                for (std::size_t j = k + 1; j < counts.n_elem; ++j) {
                    tail += counts[j];
                }
                return a + tail;
            };
            cfg.initial_pi = pi_init;
            impl_->add_child(
                std::make_unique<stick_breaking_block>(std::move(cfg)));
        }

        // child(3) alpha (univariate_slice_sampling_block, log scale, positive)
        {
            univariate_slice_sampling_block_config cfg;
            cfg.name        = "alpha";
            cfg.initial_unc = arma::vec{std::log(alpha_init)};
            cfg.constrain   = constraints::positive::constrain;
            cfg.unconstrain = constraints::positive::unconstrain;
            cfg.log_density =
                [](const arma::vec& t_unc, const block_context& ctx) -> double {
                    return constraints::positive::wrap(t_unc, nullptr,
                        [&](const arma::vec& t_nat, arma::vec* g_nat) {
                            return alpha_natural_log_density(t_nat, ctx, g_nat);
                        });
                };
            impl_->add_child(std::make_unique<univariate_slice_sampling_block>(std::move(cfg)));
        }
        // ---- child(4) label_swap: relabel whole clusters so the slot weights mix
        //      (stick_label_swap_block; does not change the posterior)
        {
            stick_label_swap_block_config cfg;
            cfg.name      = "label_swap";
            cfg.K_trunc   = K_;
            cfg.atom_keys = {{"mu", d_}, {"lambda", d_}};
            impl_->add_child(std::make_unique<stick_label_swap_block>(std::move(cfg)));
        }

        if (keep_history_) impl_->set_keep_history(true);
    }

    // ---- Six-method R interface --------------------------------------------

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        if (n_steps < 0) ai4b::stop("DPGaussianMixture::step: n_steps must be >= 0");
        // label_swap (child 4) relabels z, mu, lambda, pi and stick_V
        // together. While freeze() holds z, cluster_params (whole or a
        // sub-key) or pi, these sweeps run with label_swap frozen as well,
        // so step() leaves the held values unchanged.
        struct release_t {
            AI4BayesCode::block_sampler* b;
            ~release_t() { if (b) b->unfreeze(); }
        } release{hold_label_swap_()};
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        // Backend-neutral: mu and lambda are returned as FLAT column-major
        // arma::vec of length K_trunc*d (slot-major along columns: element
        // (k, j) of the K x d matrix lives at j*K + k). Internal storage is
        // cluster-major mu_flat[k*d + j]; build a K x d arma::mat then
        // vectorise() to emit the canonical column-major flat vector. The
        // @example:R / @example:python headers reshape with nrow = K_trunc
        // (R matrix() / numpy order="F") to recover the K x d centres.
        const arma::vec& mu_flat  = impl_->data().get("mu");
        const arma::vec& lam_flat = impl_->data().get("lambda");
        arma::mat mu_mat(K_, d_);
        arma::mat lam_mat(K_, d_);
        for (std::size_t k = 0; k < K_; ++k) {
            for (std::size_t j = 0; j < d_; ++j) {
                mu_mat(k, j)  = mu_flat[k * d_ + j];
                lam_mat(k, j) = lam_flat[k * d_ + j];
            }
        }
        AI4BayesCode::state_map out;
        out["z"]       = impl_->data().get("z");
        out["pi"]      = impl_->data().get("pi");
        out["mu"]      = arma::vectorise(mu_mat);    // flat, column-major
        out["lambda"]  = arma::vectorise(lam_mat);   // flat, column-major
        out["alpha"]   = impl_->data().get("alpha");
        out["K_trunc"] = arma::vec{static_cast<double>(K_)};
        return out;
    }

    /// include_data = true adds the DATA key y (N x d), flattened
    /// column-major as set_current takes it: y(i, j) at j*N + i (the shared
    /// copy is row-major, y(i, j) at i*d + j).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            const arma::vec& y_flat = impl_->data().get("y");
            arma::vec y_col(N_ * d_);
            for (std::size_t i = 0; i < N_; ++i)
                for (std::size_t j = 0; j < d_; ++j)
                    y_col[j * N_ + i] = y_flat[i * d_ + j];
            out["y"] = y_col;
        }
        return out;
    }

    void set_current(const AI4BayesCode::state_map& params) {
        // Keys outside this list are ignored, with one warning.
        ai4b::warn_ignored_set_current_keys("DPGaussianMixture::set_current", params,
            {"z", "pi", "mu", "lambda", "alpha",   // parameters
             "K_trunc",                            // read-only key of get_current()
             "y"});                                // DATA
        // Any subset of the accepted keys; K_trunc is fixed at construction
        // and changes nothing. Matrix-valued keys (y is N x d; mu, lambda
        // are K_trunc x d) arrive as a VECTORISED column-major arma::vec
        // under their key -- element (row, col) lives at col*nrow + row. We
        // convert back to the internal ROW/cluster-major storage
        // (flat[row*ncol + col]).
        // Every supplied key is checked before anything is written, so a
        // call that throws leaves the model unchanged.
        const bool has_y = params.count("y") > 0, has_z = params.count("z") > 0,
                   has_pi = params.count("pi") > 0, has_mu = params.count("mu") > 0,
                   has_lam = params.count("lambda") > 0,
                   has_alpha = params.count("alpha") > 0;
        arma::vec yflat;
        if (has_y) {
            const arma::vec& y_new = params.at("y");
            // STRICT-N: DPGaussianMixture's categorical_gibbs_block holds the
            // allocation vector z of length N, and the cluster_gibbs_block
            // holds per-cluster sufficient stats sized for N observations.
            // To change N, reconstruct the wrapper. (y arrives flat col-major;
            // we can only validate total length here.)
            if (y_new.n_elem != N_ * d_)
                ai4b::stop("DPGaussianMixture::set_current: y has %zu elements; "
                           "N*d = %zu is fixed at construction (z allocation "
                           "+ cluster suffstats are length-N). Construct a new "
                           "model to change N or d.",
                           static_cast<std::size_t>(y_new.n_elem), N_ * d_);
            yflat.set_size(N_ * d_);
            for (std::size_t i = 0; i < N_; ++i)
                for (std::size_t j = 0; j < d_; ++j)
                    yflat[i * d_ + j] = y_new[j * N_ + i];  // col-major -> row-major
        }
        if (has_z) {
            const arma::vec& znew = params.at("z");
            if (znew.n_elem != N_)
                ai4b::stop("DPGaussianMixture::set_current: z has length %zu, "
                           "expected N = %zu",
                           static_cast<std::size_t>(znew.n_elem), N_);
            for (std::size_t i = 0; i < N_; ++i) {
                const long lab = static_cast<long>(std::llround(znew[i]));
                if (lab < 1 || static_cast<std::size_t>(lab) > K_) {
                    ai4b::stop("DPGaussianMixture::set_current: z[%zu] = %g is "
                               "not in {1, ..., K_trunc = %zu}", i, znew[i], K_);
                }
            }
        }
        if (has_pi) {
            // The conditions of stick_breaking_block::set_current.
            const arma::vec& pinew = params.at("pi");
            if (pinew.n_elem != K_)
                ai4b::stop("DPGaussianMixture::set_current: pi has length %zu, "
                           "expected K_trunc = %zu",
                           static_cast<std::size_t>(pinew.n_elem), K_);
            if (std::abs(arma::sum(pinew) - 1.0) > 1e-8)
                ai4b::stop("DPGaussianMixture::set_current: pi must sum to 1 "
                           "(sum = %.17g)", arma::sum(pinew));
            for (std::size_t k = 0; k < K_; ++k)
                if (!(pinew[k] > 0.0))
                    ai4b::stop("DPGaussianMixture::set_current: pi entries must "
                               "be > 0 (pi[%zu] = %g)", k, pinew[k]);
        }
        // mu and lambda: the current values with the supplied ones in place.
        arma::vec mu_flat = impl_->data().get("mu");
        arma::vec lam_flat = impl_->data().get("lambda");
        if (has_mu) {
            // Accept K_trunc x d matrix as a vectorised column-major arma::vec.
            const arma::vec& mu_new = params.at("mu");
            if (mu_new.n_elem != K_ * d_) {
                ai4b::stop("DPGaussianMixture::set_current: mu has length %zu, "
                           "expected K_trunc*d = %zu",
                           static_cast<std::size_t>(mu_new.n_elem), K_ * d_);
            }
            for (std::size_t k = 0; k < K_; ++k)
                for (std::size_t j = 0; j < d_; ++j)
                    mu_flat[k * d_ + j] = mu_new[j * K_ + k];  // col-major -> row-major
        }
        if (has_lam) {
            const arma::vec& lam_new = params.at("lambda");
            if (lam_new.n_elem != K_ * d_) {
                ai4b::stop("DPGaussianMixture::set_current: lambda has length "
                           "%zu, expected K_trunc*d = %zu",
                           static_cast<std::size_t>(lam_new.n_elem), K_ * d_);
            }
            for (std::size_t k = 0; k < K_; ++k) {
                for (std::size_t j = 0; j < d_; ++j) {
                    const double v = lam_new[j * K_ + k];  // col-major -> row-major
                    if (!(v > 0.0)) {
                        ai4b::stop("DPGaussianMixture::set_current: lambda "
                                   "entries must be > 0 (got %g)", v);
                    }
                    lam_flat[k * d_ + j] = v;
                }
            }
        }
        if (has_alpha && params.at("alpha").n_elem != 1)
            ai4b::stop("DPGaussianMixture::set_current: alpha has length %zu, "
                       "expected 1",
                       static_cast<std::size_t>(params.at("alpha").n_elem));
        const double a_new = has_alpha ? params.at("alpha")[0] : 0.0;
        if (has_alpha && !(a_new > 0.0))
            ai4b::stop("DPGaussianMixture::set_current: alpha must be > 0 "
                       "(got %g)", a_new);

        if (has_y) impl_->data().set("y", yflat);
        if (has_z) {
            dynamic_cast<categorical_gibbs_block&>(
                impl_->child(0)).set_current(params.at("z"));
            // The shared z is the block's labels (the input rounded), and
            // cluster_counts their counts.
            impl_->sync_child(0);
        }
        if (has_pi) {
            dynamic_cast<stick_breaking_block&>(
                impl_->child(2)).set_current(params.at("pi"));
            // pi and the sticks stick_V the block computes from it
            // (label_swap uses stick_V).
            impl_->sync_child(2);
        }
        if (has_mu || has_lam) {
            // Also push to the cluster block's internal state.
            arma::vec cluster_concat(2 * K_ * d_);
            for (std::size_t i = 0; i < K_ * d_; ++i) {
                cluster_concat[i]            = mu_flat[i];
                cluster_concat[K_ * d_ + i]  = lam_flat[i];
            }
            dynamic_cast<normal_gamma_cluster_gibbs_block&>(
                impl_->child(1)).set_current(cluster_concat);
            impl_->data().set("mu", mu_flat);
            impl_->data().set("lambda", lam_flat);
        }
        if (has_alpha) {
            dynamic_cast<univariate_slice_sampling_block&>(impl_->child(3))
                .set_current(arma::vec{a_new});
            impl_->data().set("alpha", arma::vec{a_new});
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
        // The model declares no data input (y is the observed response, not
        // a covariate), so every key of new_data is ignored, with one warning.
        ai4b::warn_ignored_predict_keys("DPGaussianMixture::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());

        // The parents of y_rep, installed per draw (cluster-major layout, as
        // the shared data and the history store them).
        static const char* const kParents[] = {"pi", "mu", "lambda"};
        AI4BayesCode::history_map out;

        if (!use_history) {
            // No-history mode: one posterior-predictive draw from the current
            // state. y_rep arrives as a flat N*d vec (row-major over
            // observations); emit it as a 1 x (N*d) arma::mat row.
            block_context replaced;
            for (const char* k : kParents) replaced[k] = impl_->data().get(k);
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History mode: one row per retained draw, the predict DAG evaluated
        // at that draw's pi, mu and lambda. y_rep is n_draws x (N*d)
        // (row-major over observations per draw).
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::uword n_draws = hist.at("pi").n_rows;
        for (arma::uword r = 0; r < n_draws; ++r) {
            block_context replaced;
            for (const char* k : kParents) replaced[k] = hist.at(k).row(r).t();
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_)) {
                auto it = out.find(kv.first);
                if (it == out.end())
                    it = out.emplace(kv.first,
                                     arma::mat(n_draws, kv.second.n_elem)).first;
                it->second.row(r) = kv.second.t();
            }
        }
        return out;
    }

    AI4BayesCode::dag_info     get_dag()     const { return impl_->get_dag(); }
    AI4BayesCode::history_map  get_history() const { return impl_->get_history(); }

private:
    // When freeze() holds z, cluster_params (whole or a sub-key) or pi, each
    // held block first loads its shared value (label_swap may have relabelled
    // it after the block's last step), so the block holds, and its history
    // records, the value get_current() reports. Then label_swap, unless
    // already frozen, is frozen with zero accepted moves; the return value
    // is label_swap in that case (step() unfreezes it), else nullptr.
    AI4BayesCode::block_sampler* hold_label_swap_() {
        bool z_held = false, cp_held = false, pi_held = false;
        for (const std::string& nm : impl_->get_frozen()) {
            const std::string top = nm.substr(0, nm.find('.'));
            z_held  = z_held  || top == "z";
            cp_held = cp_held || top == "cluster_params";
            pi_held = pi_held || top == "pi";
        }
        if (!(z_held || cp_held || pi_held)) return nullptr;
        const auto& dat = impl_->data();
        if (z_held) impl_->child(0).set_current(dat.get("z"));
        if (cp_held)
            impl_->child(1).set_current(arma::join_cols(dat.get("mu"), dat.get("lambda")));
        const arma::vec& pi = dat.get("pi");
        if (pi_held && std::abs(arma::sum(pi) - 1.0) <= 1e-8 && pi.min() > 0.0)
            impl_->child(2).set_current(pi);
        AI4BayesCode::block_sampler& swap = impl_->child(4);
        if (swap.is_frozen()) return nullptr;
        swap.set_current(arma::vec(2, arma::fill::zeros));
        swap.freeze();
        return &swap;
    }

    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    std::size_t                      N_ = 0;
    std::size_t                      d_ = 0;
    std::size_t                      K_ = 0;
};

// ============================================================================
//  Rcpp module
// ============================================================================

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(DPGaussianMixture_module) {
    Rcpp::class_<DPGaussianMixture>("DPGaussianMixture")
        .constructor<arma::mat, int, int>(
            "DEFAULT (data-driven) constructor; keep_history = FALSE. "
            "DPGaussianMixture(y, K_trunc, seed).")
        .constructor<arma::mat, int, int, bool>(
            "DEFAULT constructor: DPGaussianMixture(y, K_trunc, seed, "
            "keep_history). y is N x d. The conjugate Normal-Gamma "
            "cluster-prior hyperparameters are computed data-driven from "
            "y (mu_0 = column means, kappa_0 = 0.01, a_lambda = 2, "
            "b_lambda = mean column variance, alpha ~ Gamma(1,1)) so the "
            "sampler is correctly scaled to the data and mixes/converges "
            "robustly with no tuning. Use the explicit-hyperparameter "
            "constructor below ONLY for advanced manual control.")
        .constructor<arma::mat, int, arma::vec,
                     double, double, double, double, double, int>(
            "Advanced/explicit-hyperparameter constructor; keep_history "
            "defaults to FALSE. Prefer the data-driven constructor above "
            "unless you specifically need to set the Normal-Gamma hypers.")
        .constructor<arma::mat, int, arma::vec,
                     double, double, double, double, double, int, bool>(
            "Advanced explicit-hyperparameter constructor: "
            "DPGaussianMixture(y, K_trunc, mu_0, kappa_0, "
            "a_lambda_0, b_lambda_0, a_alpha, b_alpha, seed, keep_history). "
            "y is N x d. Truncated stick-breaking at level K_trunc; "
            "diagonal-Gaussian likelihood with conjugate Normal-Gamma "
            "cluster prior; DP concentration alpha sampled by slice. "
            "WARNING: mis-scaled fixed hypers (e.g. b_lambda_0 = 1 on "
            "non-unit-variance data) mix poorly -- prefer the data-driven "
            "constructor.")
        .method("step", (void (DPGaussianMixture::*)())    &DPGaussianMixture::step, "Run one sweep.")
        .method("step", (void (DPGaussianMixture::*)(int)) &DPGaussianMixture::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(DPGaussianMixture)
        .method("set_current", &DPGaussianMixture::set_current,
                "set_current(params): any subset of the keys below; another "
                "key is ignored with one warning. Parameters: z (length N, "
                "labels 1..K_trunc), pi (length K_trunc, > 0, sums to 1), mu "
                "and lambda (K_trunc x d, flattened column-major; lambda > 0), "
                "alpha (one value > 0). Read-only: K_trunc (fixed at "
                "construction; any value changes nothing). DATA: y (N x d, "
                "flattened column-major); N and d are fixed at construction "
                "(a y of another length raises; construct a new model to "
                "change N), and mu_0 and b_lambda_0 keep the values computed "
                "from the construction y. No STRUCTURE arguments.")
        .method("predict_at",
                (AI4BayesCode::history_map (DPGaussianMixture::*)(const AI4BayesCode::state_map&) const)
                    &DPGaussianMixture::predict_at,
                "predict_at(new_data): posterior predictive y_rep at the "
                "training data, one row per retained draw (N*d columns, "
                "row-major over observations). The model has no data input: "
                "every key of new_data is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (DPGaussianMixture::*)(const AI4BayesCode::state_map&, bool) const)
                    &DPGaussianMixture::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path (current state) without discarding the "
                "history.")
        .method("get_dag",     &DPGaussianMixture::get_dag)
        .method("get_history", &DPGaussianMixture::get_history)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(DPGaussianMixture);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(DPGaussianMixture, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<DPGaussianMixture>(m, "DPGaussianMixture")
        // DEFAULT data-driven constructor: (y N x d, K_trunc, seed, keep_history).
        .def(pybind11::init<arma::mat, int, int, bool>(),
             pybind11::arg("y"),
             pybind11::arg("K_trunc") = 20,
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        // Advanced explicit-hyperparameter constructor.
        .def(pybind11::init<arma::mat, int, arma::vec,
                            double, double, double, double, double, int, bool>(),
             pybind11::arg("y"),
             pybind11::arg("K_trunc"),
             pybind11::arg("mu_0"),
             pybind11::arg("kappa_0"),
             pybind11::arg("a_lambda_0"),
             pybind11::arg("b_lambda_0"),
             pybind11::arg("a_alpha"),
             pybind11::arg("b_alpha"),
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (DPGaussianMixture::*)())    &DPGaussianMixture::step, "Run one sweep.")
        .def("step", (void (DPGaussianMixture::*)(int)) &DPGaussianMixture::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(DPGaussianMixture)
        .def("set_current",  &DPGaussianMixture::set_current, pybind11::arg("params"),
             "set_current(params): any subset of z, pi, mu, lambda, alpha "
             "(parameters), K_trunc (read-only; changes nothing) and y (DATA, "
             "N x d, flattened column-major; N and d fixed at construction). "
             "Another key is ignored with one warning.")
        .def("predict_at",
             (AI4BayesCode::history_map (DPGaussianMixture::*)(const AI4BayesCode::state_map&, bool) const)
                 &DPGaussianMixture::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false,
             "Posterior predictive y_rep at the training data; the model has "
             "no data input, so every key of new_data is ignored with one "
             "warning.")
        .def("get_dag",      &DPGaussianMixture::get_dag)
        .def("get_history",  &DPGaussianMixture::get_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(DPGaussianMixture);
}
#endif

// ============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (compiled ONLY when NEITHER binding
//  module macro is defined). Simulates a well-separated 2-component diagonal-
//  Gaussian mixture in d = 2 from a KNOWN truth, drives the FULL Tier-A
//  DPGaussianMixture wrapper (data-driven constructor), and recovers the two
//  cluster means. State is read exclusively through the full 6-method contract
//  (get_current()); mu arrives as a column-major-vectorised K_trunc x d flat
//  vector -- element (k, j) lives at j*K_trunc + k. Label-switching-safe: we
//  average each observation's ASSIGNED cluster mean over draws (per-point,
//  permutation-invariant). PASS is derived from the actual computed errors.
// ============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
#include <cmath>
#include <vector>
int main() {
    // ---- Known truth: 2 components in d = 2 ------------------------------
    const std::size_t d     = 2;
    const std::size_t n_per = 150;
    const std::size_t N     = 2 * n_per;
    const double mu_true[2][2] = { { -3.0, -3.0 }, { 3.0, 3.0 } };
    const double sd_true       = 0.7;          // per-dim std (precision 1/sd^2)

    std::mt19937_64 sim_rng(20260621);
    std::normal_distribution<double> noise(0.0, sd_true);  // N(mean 0, SD sd_true), SD not variance; E[X] = 0

    // y as an N x d arma::mat (Tier-A constructor takes a matrix).
    arma::mat y(N, d);
    std::size_t idx = 0;
    for (int comp = 0; comp < 2; ++comp) {
        for (std::size_t r = 0; r < n_per; ++r) {
            for (std::size_t j = 0; j < d; ++j) {
                y(idx, j) = mu_true[comp][j] + noise(sim_rng);
            }
            ++idx;
        }
    }

    // Column means (naive-baseline target, matches the data-driven mu_0).
    double mu0[2] = { 0.0, 0.0 };
    for (std::size_t j = 0; j < d; ++j) {
        double s = 0.0;
        for (std::size_t i = 0; i < N; ++i) s += y(i, j);
        mu0[j] = s / static_cast<double>(N);
    }

    // K_trunc = max(20, ceil(N/5)); plenty of slack above the true 2.
    const std::size_t K_trunc = std::max<std::size_t>(20, (N + 4) / 5);

    // Full Tier-A wrapper via the data-driven constructor
    // (y, K_trunc, seed, keep_history).
    DPGaussianMixture model(y, static_cast<int>(K_trunc), 7, false);

    // ---- Warmup ----------------------------------------------------------
    const int n_warmup = 400;
    model.step(n_warmup);

    // ---- Sampling: accumulate per-observation posterior-mean cluster mean.
    //  Label switching makes per-cluster mu averages meaningless, so we
    //  average each observation's ASSIGNED cluster mean over draws (a
    //  label-switching-invariant per-point quantity).
    const int M = 1200;
    std::vector<double> point_mu_acc(N * d, 0.0);
    for (int s = 0; s < M; ++s) {
        model.step(1);
        const auto gc = model.get_current();
        const arma::vec& z  = gc.at("z");
        const arma::vec& mu = gc.at("mu");   // column-major flat K x d
        for (std::size_t i = 0; i < N; ++i) {
            const long lab = static_cast<long>(std::llround(z[i])) - 1;  // 0-idx
            const std::size_t k = static_cast<std::size_t>(
                std::min<long>(std::max<long>(lab, 0),
                               static_cast<long>(K_trunc) - 1));
            for (std::size_t j = 0; j < d; ++j) {
                // column-major: element (k, j) at j*K_trunc + k.
                point_mu_acc[i * d + j] += mu[j * K_trunc + k];
            }
        }
    }
    for (std::size_t t = 0; t < point_mu_acc.size(); ++t)
        point_mu_acc[t] /= static_cast<double>(M);

    // ---- Recover per-component mean = average of point-means whose TRUE
    //      component is c. Compare to truth; compare to naive global mean.
    double rec_mu[2][2] = { { 0, 0 }, { 0, 0 } };
    for (int comp = 0; comp < 2; ++comp) {
        for (std::size_t j = 0; j < d; ++j) {
            double s = 0.0;
            for (std::size_t r = 0; r < n_per; ++r) {
                const std::size_t i = static_cast<std::size_t>(comp) * n_per + r;
                s += point_mu_acc[i * d + j];
            }
            rec_mu[comp][j] = s / static_cast<double>(n_per);
        }
    }

    // Recovery error (RMS over the two centres x d dims).
    double err_sq = 0.0, base_sq = 0.0;
    for (int comp = 0; comp < 2; ++comp) {
        for (std::size_t j = 0; j < d; ++j) {
            const double e = rec_mu[comp][j] - mu_true[comp][j];
            err_sq += e * e;
            const double bdev = mu0[j] - mu_true[comp][j];  // naive baseline
            base_sq += bdev * bdev;
        }
    }
    const double rmse_model    = std::sqrt(err_sq  / 4.0);
    const double rmse_baseline = std::sqrt(base_sq / 4.0);

    // Count occupied clusters in the final draw (sanity: DP should use ~2).
    const auto gc_final = model.get_current();
    const arma::vec& z_final = gc_final.at("z");
    std::vector<int> occ_flag(K_trunc, 0);
    for (std::size_t i = 0; i < N; ++i) {
        long lab = static_cast<long>(std::llround(z_final[i])) - 1;
        if (lab < 0) lab = 0;
        if (static_cast<std::size_t>(lab) >= K_trunc) lab = static_cast<long>(K_trunc) - 1;
        occ_flag[static_cast<std::size_t>(lab)] = 1;
    }
    std::size_t n_occ = 0;
    for (std::size_t k = 0; k < K_trunc; ++k) n_occ += occ_flag[k];

    const double alpha_final = gc_final.at("alpha")[0];

    std::printf("DPGaussianMixture demo (truncated-DP Gaussian mixture)\n");
    std::printf("  N=%zu d=%zu K_trunc=%zu  occupied clusters (final)=%zu  alpha=%.3f\n",
                N, d, K_trunc, n_occ, alpha_final);
    std::printf("  truth centres : (% .2f,% .2f) (% .2f,% .2f)\n",
                mu_true[0][0], mu_true[0][1], mu_true[1][0], mu_true[1][1]);
    std::printf("  recovered     : (% .2f,% .2f) (% .2f,% .2f)\n",
                rec_mu[0][0], rec_mu[0][1], rec_mu[1][0], rec_mu[1][1]);
    std::printf("  RMSE model=%.3f   RMSE naive-global-mean baseline=%.3f\n",
                rmse_model, rmse_baseline);

    const bool ok = (rmse_model < 0.4) &&
                    (rmse_model < 0.25 * rmse_baseline);
    std::printf("%s\n", ok
        ? "[demo PASS] DP mixture recovers both component centres"
        : "[demo FAIL] cluster-mean recovery did not meet tolerance");
    return ok ? 0 : 1;
}
#endif
