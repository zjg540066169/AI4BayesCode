// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  HierarchicalLM_MultivariateRE.cpp
//
//  REFERENCE TEMPLATE for hierarchical linear regression with *multivariate*
//  random effects (random intercept + random slope per group) under an
//  LKJ(eta=2) prior on the correlation matrix of the random-effect vector.
//
//  PRIMARY SHOWCASE: the CHOLESKY_CORR sub-param of joint_nuts_block, which
//  dispatches to constraints::cholesky_corr::wrap (no other shipped example
//  exercises this constraint).
//
//  MODEL (d = 2 random-effect dimensions)
//  --------------------------------------
//      y_i     ~ Normal(mu_i, sigma^2),                    i = 1..N
//      mu_i    = X_i' beta + Z_i' u_{g(i)}
//      u_j     = diag(tau) . L . z_j                        (non-centered)
//      z_j     ~ Normal_d(0, I_d),                          j = 1..J
//      beta    ~ Normal(0, 10^2 . I_p)
//      tau_k   ~ half-Normal(0, 2.5),                        k = 1..d
//      L       ~ Cholesky factor, R = L L', R ~ LKJ(eta=2)
//      sigma   ~ Jeffreys,  p(sigma) ~ 1/sigma
//
//  KEY DESIGN DECISIONS
//  ------------------------------------------------------------------------
//  (a) NON-CENTERED on (tau, L, z): u_j = diag(tau) L z_j avoids the
//      funnel geometry.
//
//  (b) ONE JOINT NUTS BLOCK on (beta, z, tau, sigma, L) via
//      joint_nuts_block with dense-metric adaptation.
//      Rationale: the data identify u_j = diag(tau) L z_j, the PRODUCT.
//      Given z the conditional of L is tight, and given L the conditional
//      of z is tight, so a Gibbs sweep that alternates an L block with a
//      (beta, z, tau, sigma) block moves each of them a small accepted
//      distance per sweep: measured on the @example:R data (4 chains x
//      2000 kept), L's off-diagonal changed on 85% of sweeps with lag-1
//      autocorrelation 0.94, rank R-hat 1.94, ESS 5.6, and z inherited
//      the same slow mode (R-hat 1.74, ESS 6.1). The same coupling holds
//      between tau and (beta, z). Joint NUTS with a dense metric over all
//      five groups samples the coupled directions directly; persistent
//      (between-call) adaptation reuses the tuning across calls with
//      n_warmup_per_step = 0.
//
//  (c) tau and sigma are POSITIVE slices: the block samples log(tau) and
//      log(sigma) and adds log|J| = sum_k log(tau_k) + log(sigma); the
//      log-density lambda is on the natural scale and adds no Jacobian
//      term.
//
//  (d) L is a CHOLESKY_CORR sub-param of the joint block (natural width
//      d*d, unconstrained width d*(d-1)/2). The block owns the
//      partial-correlation transform and its log|J|; the oracle returns
//      the natural-scale lp and d lp / d L, including the LKJ prior on the
//      diagonal of L. This is the PRIMARY SHOWCASE for that constraint.
//
//  (e) n_warmup_per_step = 0.
//      Ongoing per-step dual-averaging recomputes the step size against
//      the kept draws, which both violates detailed balance AND can
//      progressively collapse the step size, locking a chain into one
//      neighborhood. Persistent between-call adaptation reuses the
//      tuning across calls.
//
//  BLOCK COMPOSITION (1 block)
//  ---------------------------
//    1. joint (beta, z, tau, sigma, L) : joint_nuts_block
//         natural dim = p + J*d + d + 1 + d*d
//         unconstrained dim = p + J*d + d + 1 + d*(d-1)/2
//         DENSE METRIC adaptation (pilot max(2000, 100 * natural dim) +
//         adapt 2000 iters)
//
//  NATURAL-SCALE LOG-DENSITY MATH (what the oracle returns)
//  ---------------------------------------------------------
//  Let theta_cat = [beta; z; tau; sigma; L_flat] with L_flat the
//  column-major d x d Cholesky factor (L_{0,0} = 1, L_{0,1} = 0).
//
//  Priors (the log|J| of the POSITIVE and CHOLESKY_CORR slices is added by
//  the block, NOT here):
//    beta      : -||beta||^2 / (2 * 100)                 (Normal prior on natural; identity transform)
//    z         : -||z||^2 / 2                             (N(0, I); identity)
//    tau_k     : -tau_k^2 / (2 * 2.5^2)                   (half-Normal)
//    sigma     : -log sigma                               (Jeffreys, p(sigma) oc 1/sigma)
//    L         : sum_k (d - k + 2*eta - 2) log L_{kk}, k = 1..d, eta = 2
//                (LKJ(eta) on the Cholesky factor; for d = 2 this is
//                 3 log L_{0,0} + 2 log L_{1,1} = 2 log L_{1,1})
//
//  Likelihood:
//    lik = -N log sigma - SSE / (2 sigma^2)
//
//  Gradients:
//    d / d beta_k      : -beta_k/100 + sum_i r_i X_{i,k} / sigma^2
//    d / d z_{j,k}     : -z_{j,k} + sum_{i:g(i)=j} r_i * sum_m Z_{i,m} tau_m L_{m,k} / sigma^2
//    d / d tau_l       : -tau_l/6.25 + (1/sigma^2) * sum_i r_i Z_{i,l} (Lz_{g(i)})_l
//    d / d sigma       : -(N + 1)/sigma + SSE / sigma^3
//    d / d L_{k,l}     : (d - k + 2*eta - 2) / L_{kk} [k = l]
//                        + (tau_k/sigma^2) * sum_i r_i Z_{i,k} z_{l,g(i)}
//                        (entries above the diagonal are ignored by the
//                         block's chain rule)
//
//  PREDICTION (predict_at)
//  -----------------------
//    y_rep_i = X_i' beta + Z_i' u_{g(i)} + sigma * e_i,   e_i ~ N(0, 1),
//  per stored draw (history mode) or at the current state, returned with
//  the predict-DAG nodes mu_fixed = X beta, Z (the first D columns of X) and
//  u (D x J, column-major, u_g = diag(tau) L z_g). The data inputs are X
//  and group (the constructor names). group is 1-BASED: an integer >= 1
//  per row of X (per training row when X is absent). A label > J is a group
//  with no training rows; its
//  u_g = diag(tau) L z_g, z_g ~ N(0, I_d) from predict_rng_, i.e.
//  u_g ~ N(0, diag(tau) L L' diag(tau)), is drawn at the first row of that
//  group and used for every row of that group in the same draw (with that
//  draw's tau and L).
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("HierarchicalLM_MultivariateRE")
//   set.seed(2024)
//   J <- 30L; per_group <- 20L; N <- J * per_group   # 30 groups x 20 obs = 600 (replicated)
//   p <- 3L                                           # fixed-effect dim (incl. intercept)
//   beta_true <- c(1.5, -2.0, 0.8); sigma_true <- 0.6
//   tau_true  <- c(0.9, 0.7); rho <- 0.5              # RE scales + correlation
//   X <- cbind(1, matrix(rnorm(N * (p - 1)), N, p - 1))  # col1 intercept, N(mean 0, SD 1) covariates, E = 0; Z = X[,1:2] (rand int+slope)
//   group <- rep(1:J, each = per_group)                  # 1-indexed group label
//   Lt <- chol(matrix(c(1, rho, rho, 1), 2, 2))          # upper; t(Lt) is lower chol
//   u <- t(Lt) %*% matrix(rnorm(2 * J), 2, J)            # 2 x J latent RE draws, from N(mean 0, SD 1), E = 0
//   u <- diag(tau_true) %*% u; u <- u - rowMeans(u)      # scale + center RE (identifiability)
//   mu <- as.numeric(X %*% beta_true) + u[1, group] + X[, 2] * u[2, group]
//   y  <- mu + sigma_true * rnorm(N)                     # N(mean 0, SD 1) noise, E = 0
//   X_test <- cbind(1, matrix(rnorm(5 * (p - 1)), 5, p - 1))  # 5 held-out rows, N(mean 0, SD 1), E = 0
//   group_idx_test <- sample.int(J, 5, TRUE)                  # 1-indexed group of each row, uniform on 1..J, E = (J + 1) / 2
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(HierarchicalLM_MultivariateRE, y, X, group, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, list(X = X_test, group = group_idx_test), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                                                       # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(HierarchicalLM_MultivariateRE, y, X, group, rng_seed = 7L, keep_history = TRUE)  # group 1-indexed
//   m$step(2500); str(m$get_current())
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(2024)
//   J, per_group = 30, 20; N = J * per_group   # 30 groups x 20 obs = 600
//   p = 3                                       # fixed-effect dim (incl. intercept)
//   beta_true = np.array([1.5, -2.0, 0.8]); sigma_true = 0.6
//   tau_true  = np.array([0.9, 0.7]); rho = 0.5 # RE scales + correlation
//   X = np.column_stack([np.ones(N), rng.normal(size=(N, p - 1))])  # col0 intercept, N(mean 0, SD 1) covariates, E = 0; Z = X[:,0:2]
//   group = np.repeat(np.arange(1, J + 1), per_group).astype(float)  # 1-indexed group label
//   Lt = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))      # lower chol
//   u = Lt @ rng.normal(size=(2, J))                                 # 2 x J latent RE draws, from N(mean 0, SD 1), E = 0
//   u = np.diag(tau_true) @ u; u = u - u.mean(axis=1, keepdims=True) # scale + center RE
//   gidx = group.astype(int) - 1
//   mu = X @ beta_true + u[0, gidx] + X[:, 1] * u[1, gidx]
//   y  = mu + sigma_true * rng.normal(size=N)                        # N(mean 0, SD 1) noise, E = 0
//   X_test = np.column_stack([np.ones(5), rng.normal(size=(5, p - 1))])  # 5 held-out rows, N(mean 0, SD 1), E = 0
//   group_idx_test = rng.integers(1, J + 1, 5).astype(float)             # 1-indexed group of each row, uniform on 1..J, E = (J + 1) / 2
//   Mod = AI4BayesCode.example("HierarchicalLM_MultivariateRE")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.HierarchicalLM_MultivariateRE(y, X, group, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, {"X": X_test, "group": group_idx_test}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                                                     # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.HierarchicalLM_MultivariateRE(y, X, group, rng_seed=7, keep_history=True)  # group 1-indexed (float)
//   m.step(2500); print(m.get_current())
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
#include "AI4BayesCode/joint_nuts_block.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <vector>
#include <array>
#include <unordered_map>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::joint_nuts_block;
using AI4BayesCode::joint_nuts_block_config;
using AI4BayesCode::joint_nuts_sub_param;
using AI4BayesCode::joint_constraint;

namespace {

constexpr std::size_t D = 2;

inline arma::mat L_view_from_flat(const arma::vec& L_flat, std::size_t d) {
    return arma::mat(const_cast<double*>(L_flat.memptr()), d, d,
                     /*copy_aux_mem=*/false, /*strict=*/true);
}

// ============================================================================
// Joint log-density on theta_cat = [beta; z_flat; tau; sigma; L_flat]
//   Length: p + J*d + d + 1 + d*d   (NATURAL scale, as the joint block
//   presents it). beta / z are REAL slices, tau / sigma POSITIVE slices and
//   L_flat the CHOLESKY_CORR slice: the block applies the log and
//   partial-correlation transforms and adds their log|J|; this oracle
//   returns lp and d lp / d(natural value) and adds no Jacobian term.
// ============================================================================
double joint_log_density(const arma::vec& theta_cat,
                         const block_context& ctx,
                         arma::vec* grad_out) {
    const arma::vec& y      = ctx.at("y");
    const arma::vec& X_flat = ctx.at("X");
    const arma::vec& Z_flat = ctx.at("Z");
    const arma::vec& group  = ctx.at("group");

    const std::size_t N = y.n_elem;
    const std::size_t d = D;
    const std::size_t p = static_cast<std::size_t>(
        ctx.at("beta_dim")[0] + 0.5);
    const std::size_t J = static_cast<std::size_t>(
        ctx.at("J_dim")[0] + 0.5);
    if (theta_cat.n_elem != p + J * d + d + 1 + d * d || X_flat.n_elem != N * p ||
        Z_flat.n_elem != N * d || group.n_elem != N)
        ai4b::stop("HierarchicalLM_MultivariateRE: log-density input has %d values "
                   "(expected p + J*d + d + 1 + d*d = %d); X %d, Z %d and group %d "
                   "values for N = %d", (int)theta_cat.n_elem,
                   (int)(p + J * d + d + 1 + d * d), (int)X_flat.n_elem,
                   (int)Z_flat.n_elem, (int)group.n_elem, (int)N);

    // Slice theta_cat
    const std::size_t off_z     = p;
    const std::size_t off_tau   = p + J * d;
    const std::size_t off_sigma = p + J * d + d;
    const std::size_t off_L     = p + J * d + d + 1;

    const arma::vec beta    = theta_cat.subvec(0,           p - 1);
    const arma::vec z_flat  = theta_cat.subvec(off_z,       off_z + J * d - 1);
    const arma::vec tau     = theta_cat.subvec(off_tau,     off_tau + d - 1);
    const double sigma      = theta_cat[off_sigma];
    const arma::vec L_flat  = theta_cat.subvec(off_L,       off_L + d * d - 1);

    if (!(sigma > 0.0 && std::isfinite(sigma) && arma::all(tau > 0.0) && tau.is_finite()))
        return -std::numeric_limits<double>::infinity();
    const double log_sigma = std::log(sigma);
    const double sigma2 = sigma * sigma;

    // Build matrices
    arma::mat X(const_cast<double*>(X_flat.memptr()), N, p, false, true);
    arma::mat Z(const_cast<double*>(Z_flat.memptr()), N, d, false, true);
    arma::mat L = L_view_from_flat(L_flat, d);
    arma::mat z_mat(const_cast<double*>(z_flat.memptr()), d, J, false, true);
    arma::mat Lz = L * z_mat;                   // d x J
    arma::mat u_mat = Lz;
    for (std::size_t k = 0; k < d; ++k) u_mat.row(k) *= tau[k];  // u = diag(tau) L z

    // Compute mu_i
    arma::vec mu(N);
    for (std::size_t i = 0; i < N; ++i) {
        double mu_i = 0.0;
        for (std::size_t k = 0; k < p; ++k) mu_i += X(i, k) * beta[k];
        const std::size_t g_i = static_cast<std::size_t>(
            std::llround(group[i])) - 1u;
        for (std::size_t k = 0; k < d; ++k) mu_i += Z(i, k) * u_mat(k, g_i);
        mu[i] = mu_i;
    }

    // SSE
    double sse = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        const double r = y[i] - mu[i];
        sse += r * r;
    }

    // Log-density (natural scale)
    const double tau_prior_var = 2.5 * 2.5;       // half-Normal variance
    double lp = 0.0;

    // beta: -||beta||^2 / (2*100)
    lp -= 0.5 * arma::dot(beta, beta) / 100.0;

    // z: -||z||^2 / 2
    lp -= 0.5 * arma::dot(z_flat, z_flat);

    // tau: -tau^2/(2*6.25)  (half-Normal)
    for (std::size_t k = 0; k < d; ++k) {
        lp -= 0.5 * tau[k] * tau[k] / tau_prior_var;
    }

    // sigma: Jeffreys, p(sigma) oc 1/sigma, log p = -log(sigma)
    lp -= log_sigma;
    // Likelihood: -N * log(sigma) - SSE/(2*sigma^2)
    lp -= static_cast<double>(N) * log_sigma;
    lp -= 0.5 * sse / sigma2;

    // L: LKJ(eta = 2) on the Cholesky factor, log p(L | eta) =
    // sum_k (d - k + 2*eta - 2) log L_{kk} with k = 1..d. The transform's
    // own log|J| is the block's business (CHOLESKY_CORR slice), not this
    // oracle's.
    const double eta = 2.0;
    for (std::size_t k = 0; k < d; ++k) {
        const double weight = static_cast<double>(d) -
                              (static_cast<double>(k) + 1.0) +
                              2.0 * eta - 2.0;
        lp += weight * std::log(L(k, k));
    }

    if (grad_out) {
        grad_out->set_size(theta_cat.n_elem);
        grad_out->zeros();

        const double inv_s2 = 1.0 / sigma2;

        // ---- d / d beta
        for (std::size_t k = 0; k < p; ++k) {
            double g = -beta[k] / 100.0;
            for (std::size_t i = 0; i < N; ++i) {
                g += (y[i] - mu[i]) * X(i, k) * inv_s2;
            }
            (*grad_out)[k] = g;
        }

        // ---- d / d z_{j,k}
        for (std::size_t idx = 0; idx < J * d; ++idx)
            (*grad_out)[off_z + idx] = -z_flat[idx];
        for (std::size_t i = 0; i < N; ++i) {
            const double r_i = y[i] - mu[i];
            const std::size_t g_i = static_cast<std::size_t>(
                std::llround(group[i])) - 1u;
            for (std::size_t k = 0; k < d; ++k) {
                double coef = 0.0;
                for (std::size_t m = 0; m < d; ++m) {
                    coef += Z(i, m) * tau[m] * L(m, k);
                }
                (*grad_out)[off_z + g_i * d + k] += r_i * coef * inv_s2;
            }
        }

        // ---- d / d tau_l = -tau_l/6.25 + (1/sigma^2) * sum_i r_i Z_{i,l} (Lz_{g(i)})_l
        for (std::size_t l = 0; l < d; ++l) {
            double g = -tau[l] / tau_prior_var;
            for (std::size_t i = 0; i < N; ++i) {
                const double r_i = y[i] - mu[i];
                const std::size_t g_i = static_cast<std::size_t>(
                    std::llround(group[i])) - 1u;
                g += r_i * Z(i, l) * Lz(l, g_i) * inv_s2;
            }
            (*grad_out)[off_tau + l] = g;
        }

        // ---- d / d sigma = -(N + 1)/sigma + SSE / sigma^3 (likelihood and
        //      Jeffreys prior)
        (*grad_out)[off_sigma] = -(static_cast<double>(N) + 1.0) / sigma
                                 + sse * inv_s2 / sigma;

        // ---- d / d L_{k,l} (natural scale, column-major at off_L + l*d + k)
        //   diagonal : (d - k + 2*eta - 2) / L_{kk}            (LKJ prior)
        //   all k,l  : (tau_k / sigma^2) * sum_i r_i Z_{i,k} z_{l,g(i)}
        // Entries above the diagonal receive a value too; the block's
        // chain rule reads only the lower triangle.
        for (std::size_t k = 0; k < d; ++k) {
            const double weight = static_cast<double>(d) -
                                  (static_cast<double>(k) + 1.0) +
                                  2.0 * eta - 2.0;
            (*grad_out)[off_L + k * d + k] += weight / L(k, k);
        }
        for (std::size_t i = 0; i < N; ++i) {
            const double r_i = y[i] - mu[i];
            const std::size_t g_i = static_cast<std::size_t>(
                std::llround(group[i])) - 1u;
            for (std::size_t k = 0; k < d; ++k) {
                for (std::size_t l = 0; l < d; ++l) {
                    const double coef = Z(i, k) * tau[k] * z_mat(l, g_i);
                    (*grad_out)[off_L + l * d + k] += r_i * coef * inv_s2;
                }
            }
        }
    }
    return lp;
}

}  // anonymous namespace

class HierarchicalLM_MultivariateRE : public AI4BayesCode::kernel_control_mixin<HierarchicalLM_MultivariateRE> {
    friend class AI4BayesCode::kernel_control_mixin<HierarchicalLM_MultivariateRE>;
public:
    HierarchicalLM_MultivariateRE(const arma::vec& y,
                                  const arma::mat& X,
                                  const arma::vec& group,
                                  int rng_seed = 1,
                                  bool keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          readapt_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0xBF58476D1CE4E5B9ULL}),
          impl_(std::make_unique<composite_block>("HierarchicalLM_MultivariateRE")),
          keep_history_(keep_history)
    {
        if (y.n_elem < 2) ai4b::stop("N must be >= 2");
        if (X.n_rows != y.n_elem)
            ai4b::stop("X rows must equal y length");
        if (X.n_cols < static_cast<arma::uword>(D))
            ai4b::stop("X must have at least d=%d columns", (int)D);
        if (group.n_elem != y.n_elem)
            ai4b::stop("group length must equal y length");

        N_ = y.n_elem;
        p_ = X.n_cols;
        d_ = D;

        // group arrives as a numeric vector (1-indexed integer labels
        // stored as doubles, so the SAME arma::vec caster serves both the R
        // and Python backends). Round to the nearest integer per entry.
        long J_raw = 0;
        for (arma::uword i = 0; i < group.n_elem; ++i) {
            const long g = std::llround(group[i]);
            if (g < 1) ai4b::stop("group must be 1-indexed");
            if (g > J_raw) J_raw = g;
        }
        J_ = static_cast<std::size_t>(J_raw);

        // Install fixed data + dimension metadata the joint lambda needs.
        impl_->data().set("y", y);
        impl_->data().set("X", arma::vectorise(X));
        // Z (the random-effect design) is the first D columns of X, so it is
        // DERIVED, not an independent input: a prediction at new X must use
        // that X's own first D columns. Declaring it replaceable, as this
        // model used to, let the two disagree.
        arma::mat Z_fixed = X.cols(0, D - 1);
        impl_->data().set("Z", arma::vectorise(Z_fixed));
        impl_->data().register_refresher(
            "Z", [pl = p_](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& X_flat = d.get("X");
                if (pl == 0 || X_flat.n_elem % pl != 0)
                    ai4b::stop("HierarchicalLM_MultivariateRE: X length %zu "
                               "is not a multiple of p = %zu",
                               static_cast<std::size_t>(X_flat.n_elem), pl);
                const std::size_t Nl = X_flat.n_elem / pl;
                arma::mat Xm(const_cast<double*>(X_flat.memptr()),
                             Nl, pl, false, true);
                return arma::vectorise(Xm.cols(0, D - 1));
            });
        arma::vec group_dbl(N_);
        for (std::size_t i = 0; i < N_; ++i)
            group_dbl[i] = static_cast<double>(
                std::llround(group[i]));
        impl_->data().set("group", group_dbl);
        impl_->data().set("beta_dim", arma::vec{static_cast<double>(p_)});
        impl_->data().set("J_dim",    arma::vec{static_cast<double>(J_)});

        // Initial values (natural scale)
        arma::vec beta_init;
        if (N_ > p_)
            beta_init = arma::solve(X, y);
        else
            beta_init = arma::vec(p_, arma::fill::zeros);
        impl_->data().set("beta", beta_init);
        impl_->data().set("z", arma::vec(J_ * d_, arma::fill::zeros));
        impl_->data().set("tau", arma::vec(d_, arma::fill::ones));

        arma::mat L_init = arma::eye<arma::mat>(d_, d_);
        impl_->data().set("L", arma::vectorise(L_init));

        arma::vec r_init = y - X * beta_init;
        const double sigma_init = std::max(arma::stddev(r_init), 1e-2);
        impl_->data().set("sigma", arma::vec{sigma_init});
        impl_->data().set("y_rep", arma::vec(N_, arma::fill::zeros));

        // Dependencies
        impl_->data().declare_dependencies(
            "joint_block", {"y", "X", "Z", "group", "beta_dim", "J_dim"});

        // ---- Q7=A full predict-DAG reconstruction --------------------
        // Deterministic chain reconstructed as first-class nodes (so
        // ai4bayescode_plot_dag shows the generative story, not 8 sources collapsed
        // into y_rep):
        //   mu_fixed = X*beta                      (fixed effects, len N)
        //   u        = diag(tau) @ L @ z           (realized RE, D x J,
        //                                           flat col-major)
        //   y_rep ~ N(mu_fixed_i + Z_i' u[:,g_i], sigma^2)
        // RE rule (Q1/Q7=A): a KNOWN group uses sampled u[:,g]
        // (deterministic; in-sample bit-identical to the old collapsed
        // path -- same value, same per-i obs-noise RNG order, no extra
        // draws). An UNSEEN group draws z_g ~ N(0, I_D) ONCE then
        // u_g = diag(tau) L z_g (the intrinsically-stochastic part,
        // confined to y_rep).
        impl_->data().set("mu_fixed", arma::vec(N_, arma::fill::zeros));
        impl_->data().set("u", arma::vec(D * J_, arma::fill::zeros));
        {
            const std::size_t Nl = N_, pl = p_, Jl = J_;
            impl_->data().register_refresher(
                "mu_fixed",
                [pl](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                    const arma::vec& X_flat = d.get("X");
                    const arma::vec& beta   = d.get("beta");
                    // N is DERIVED from X, not captured: predict_at may
                    // replace X with a different number of rows, and a
                    // captured training N would read it with the old stride.
                    if (pl == 0 || X_flat.n_elem % pl != 0)
                        ai4b::stop("HierarchicalLM_MultivariateRE: X length "
                                   "%zu is not a multiple of p = %zu",
                                   static_cast<std::size_t>(X_flat.n_elem), pl);
                    const std::size_t Nl = X_flat.n_elem / pl;
                    arma::mat X(const_cast<double*>(X_flat.memptr()),
                                Nl, pl, false, true);
                    arma::vec mf(Nl);
                    for (std::size_t i = 0; i < Nl; ++i) {
                        double xb = 0.0;
                        for (std::size_t k = 0; k < pl; ++k)
                            xb += X(i, k) * beta[k];
                        mf[i] = xb;
                    }
                    return mf;
                });
            impl_->data().register_refresher(
                "u",
                [Jl](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                    const arma::vec& z_flat = d.get("z");
                    const arma::vec& tau    = d.get("tau");
                    const arma::vec& L_flat = d.get("L");
                    arma::mat L(const_cast<double*>(L_flat.memptr()),
                                D, D, false, true);
                    arma::mat zm(const_cast<double*>(z_flat.memptr()),
                                 D, Jl, false, true);
                    arma::mat um = L * zm;                 // D x J
                    for (std::size_t k = 0; k < D; ++k) um.row(k) *= tau[k];
                    return arma::vectorise(um);            // col-major D*J
                });
        }

        // Predict DAG: X,beta -> mu_fixed ; z,tau,L -> u ;
        // mu_fixed,Z,group,u,tau,L,sigma -> y_rep.
        // X, Z and group index the SAME observations: y_rep combines
        // the fixed-effect row of X with the random-effect row of Z for that
        // row's group. Supplying only X therefore leaves y_rep not
        // predictable, while mu_fixed = X*beta still is. group is a
        // LABEL of the rows: supplied alone (one label per training row) it
        // relabels the training rows, so Z, mu_fixed and y_rep are computed
        // at the training X.
        impl_->data().declare_data_input_group({"X", "group"});
        impl_->data().declare_data_input_labels({"group"});
        impl_->data().declare_predict_edges("X", {"Z"});
        impl_->data().declare_predict_edges("X",         {"mu_fixed"});
        impl_->data().declare_predict_edges("beta",      {"mu_fixed"});
        impl_->data().declare_predict_edges("z",         {"u"});
        impl_->data().declare_predict_edges("tau",       {"u"});
        impl_->data().declare_predict_edges("L",         {"u"});
        impl_->data().declare_predict_edges("mu_fixed",  {"y_rep"});
        impl_->data().declare_predict_edges("Z",         {"y_rep"});
        impl_->data().declare_predict_edges("group",     {"y_rep"});
        impl_->data().declare_predict_edges("u",         {"y_rep"});
        impl_->data().declare_predict_edges("tau",       {"y_rep"});
        impl_->data().declare_predict_edges("L",         {"y_rep"});
        impl_->data().declare_predict_edges("sigma",     {"y_rep"});

        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d,
               std::mt19937_64& rng) {
                // Reads the reconstructed deterministic nodes mu_fixed
                // (=X*beta) and u (=diag(tau) L z, flat col-major D*J)
                // plus Z, group, tau, L, sigma. KNOWN group g (0-
                // based < J): RE = Z_i' u[:,g] (no RNG -> in-sample
                // bit-identical to old). UNSEEN group: draw z_g ~
                // N(0,I_D) ONCE then u_g = diag(tau) L z_g (Q7=A).
                const arma::vec& mf     = d.get("mu_fixed");
                const arma::vec& Z_flat = d.get("Z");
                const arma::vec& group  = d.get("group");
                const arma::vec& u_flat = d.get("u");        // D*J col-major
                const arma::vec& tau    = d.get("tau");
                const arma::vec& L_flat = d.get("L");
                const double sigma      = d.get("sigma")[0];
                const std::size_t Nc    = group.n_elem;
                const std::size_t J_cur = u_flat.n_elem / D;
                if (mf.n_elem != Nc || Z_flat.n_elem != Nc * D)
                    ai4b::stop("HierarchicalLM_MultivariateRE: group must hold one "
                               "label per row of X (group %d, mu_fixed %d, "
                               "Z %d values)", (int)Nc, (int)mf.n_elem,
                               (int)Z_flat.n_elem);
                arma::mat L(const_cast<double*>(L_flat.memptr()),
                            D, D, false, true);
                std::normal_distribution<double> norm(0.0, 1.0);  // N(mean 0, SD 1), SD not variance; E[X] = 0
                std::unordered_map<std::size_t, std::array<double, D>> unseen;
                arma::vec y_rep_out(Nc);
                for (std::size_t i = 0; i < Nc; ++i) {
                    const std::size_t g = static_cast<std::size_t>(
                        std::llround(group[i])) - 1u;
                    double re = 0.0;
                    if (g < J_cur) {
                        for (std::size_t k = 0; k < D; ++k)
                            re += Z_flat[i + k * Nc] * u_flat[k + g * D];
                    } else {
                        auto it = unseen.find(g);
                        if (it == unseen.end()) {
                            arma::vec zg(D);
                            for (std::size_t k = 0; k < D; ++k)
                                zg[k] = norm(rng);
                            arma::vec ug = L * zg;            // D
                            std::array<double, D> ua;
                            for (std::size_t k = 0; k < D; ++k)
                                ua[k] = tau[k] * ug[k];
                            it = unseen.emplace(g, ua).first;
                        }
                        for (std::size_t k = 0; k < D; ++k)
                            re += Z_flat[i + k * Nc] * it->second[k];
                    }
                    y_rep_out[i] = mf[i] + re + sigma * norm(rng);
                }
                return y_rep_out;
            });

        // -------- Joint block (beta, z, tau, sigma, L), dense metric
        {
            joint_nuts_block_config cfg;
            cfg.name = "joint_block";
            cfg.sub_params.push_back({"beta",  p_,      joint_constraint::REAL});
            cfg.sub_params.push_back({"z",     J_ * d_, joint_constraint::REAL});
            cfg.sub_params.push_back({"tau",   d_,      joint_constraint::POSITIVE});
            cfg.sub_params.push_back({"sigma", 1,       joint_constraint::POSITIVE});
            // L: the d x d Cholesky factor of the RE correlation matrix
            // (PRIMARY SHOWCASE for CHOLESKY_CORR). sub_param.dim is the
            // NATURAL width d*d; the block samples the d*(d-1)/2
            // unconstrained partial correlations and owns the transform.
            {
                joint_nuts_sub_param sp;
                sp.name       = "L";
                sp.dim        = d_ * d_;
                sp.constraint = joint_constraint::CHOLESKY_CORR;
                cfg.sub_params.push_back(sp);
            }
            // Concatenate initial values on the NATURAL scale (tau = 1,
            // sigma = sigma_init; L_init = I).
            const std::size_t off_L = p_ + J_ * d_ + d_ + 1;
            arma::vec init_cat(off_L + d_ * d_);
            init_cat.subvec(0, p_ - 1) = beta_init;
            init_cat.subvec(p_, p_ + J_ * d_ - 1).zeros();       // z init = 0
            init_cat.subvec(p_ + J_ * d_, p_ + J_ * d_ + d_ - 1).ones();   // tau init = 1
            init_cat[p_ + J_ * d_ + d_] = sigma_init;
            init_cat.subvec(off_L, off_L + d_ * d_ - 1) = arma::vectorise(L_init);
            cfg.initial_cat = init_cat;
            cfg.log_density_grad = &joint_log_density;

            std::size_t d_sum = 0;                    // sum of the sub_param dims
            for (const auto& sp : cfg.sub_params) d_sum += sp.dim;
            // Sampling note: (tau, L, z) are coupled through u = diag(tau) L z
            // and (beta, z) through the mean structure, so the sampler uses a
            // full covariance metric.
            cfg.use_dense_metric         = true;
            cfg.dense_metric_pilot_iters = std::max<std::size_t>(2000, 100 * d_sum);
            cfg.dense_metric_adapt_iters = 2000;
            cfg.n_warmup_first_call      = cfg.dense_metric_pilot_iters + 1000;
            // n_warmup_per_step MUST stay 0. Non-zero
            // ongoing per-step dual-averaging recomputes the step size against
            // the kept draws, which both violates detailed balance AND
            // progressively collapses the step size, locking the chain into
            // one neighborhood (see nuts_block.hpp doc on n_warmup_per_step).
            // Persistent adaptation (incl. the dense metric below) carries the
            // tuning forward, so no per-step re-warmup is needed.
            cfg.n_warmup_per_step        = 0;

            impl_->add_child(std::make_unique<joint_nuts_block>(std::move(cfg)));
        }

        // After each step the joint block writes beta, z, tau, sigma and L to
        // shared_data (sub-param keys); mu_fixed is computed from X and beta,
        // u from z, tau and L -- all written by the one block.
        impl_->data().declare_invalidates("joint_block", {"mu_fixed", "u"});
        // set_current recomputes mu_fixed and u after every write that
        // changes their inputs, also while joint_block is frozen.
        impl_->data().declare_refreshed_after_set_current({"mu_fixed", "u"});
        // Prime the derived keys (Z, mu_fixed, u) from the initial state, so
        // get_current and predict_at before the first sweep use the values
        // of that state.
        impl_->data().refresh_all();

        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        if (n_steps < 0) ai4b::stop("n_steps must be >= 0");
        // X written alone with a new N: y and group must follow with that N.
        const std::size_t N_X = impl_->data().get("X").n_elem / p_;
        const std::size_t N_y = impl_->data().get("y").n_elem;
        const std::size_t N_g = impl_->data().get("group").n_elem;
        if (N_X != N_y || N_X != N_g)
            ai4b::stop("HierarchicalLM_MultivariateRE::step: X has %d rows, y has "
                       "length %d and group has length %d; write the other keys "
                       "with the same N first", (int)N_X, (int)N_y, (int)N_g);
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    // Backend-neutral state_map (map<string, arma::vec>). Matrices are
    // flattened COLUMN-MAJOR: z is d x J, L and R are d x d, all stored as
    // flat arma::vec under their key (the same convention the joint block /
    // shared_data uses internally).
    AI4BayesCode::state_map get_current() const {
        const arma::vec& beta   = impl_->data().get("beta");
        const arma::vec& z_flat = impl_->data().get("z");
        const arma::vec& tau    = impl_->data().get("tau");
        const arma::vec& L_flat = impl_->data().get("L");
        const double sigma      = impl_->data().get("sigma")[0];

        arma::mat L(const_cast<double*>(L_flat.memptr()), d_, d_, false, true);
        arma::mat R = L * L.t();

        AI4BayesCode::state_map out;
        out["beta"]  = beta;
        out["z"]     = z_flat;                 // d*J, col-major (z_mat(k,j))
        out["tau"]   = tau;
        out["L"]     = L_flat;                 // d*d, col-major (L(k,j))
        out["R"]     = arma::vectorise(R);     // d*d, col-major (read-only)
        out["sigma"] = arma::vec{sigma};
        return out;
    }

    // get_current(true): get_current() plus the DATA keys y (length N), X
    // (N x p, flattened column-major) and group (length N, 1-based labels),
    // the values last passed to the constructor or set_current.
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["y"]     = impl_->data().get("y");
            out["X"]     = impl_->data().get("X");
            out["group"] = impl_->data().get("group");
        }
        return out;
    }

    // set_current: any subset of the parameters beta (p), z (d*J,
    // col-major), tau (d, > 0), sigma (> 0) and L (d*d, col-major), in the
    // layout get_current() reports, and of the DATA keys y (N), X (N x p,
    // flattened column-major) and group (N, 1-based labels in 1..J). Each
    // supplied parameter replaces its slice of the joint block's current
    // value; the block is loaded and the shared sub-parameters, mu_fixed
    // and u are written from it. L must be lower-triangular with a positive
    // diagonal and rows of unit length (|row norm^2 - 1| <= 1e-8); the block
    // stores it through its below-diagonal entries. R = L L' is read-only:
    // accepted, and computed from L. An X write recomputes Z and mu_fixed.
    // N is dynamic and X leads: X may be written alone with a new N (y_rep is
    // resized and the stored draws are discarded), then y and group with
    // that N; step() raises while the three lengths differ. p and J are
    // fixed at construction. Any other key is ignored with one warning.
    // Every supplied key is checked before anything is written, so a call
    // that raises leaves the state unchanged; no history row is appended.
    void set_current(const AI4BayesCode::state_map& params) {
        // 1. Keys outside this list are ignored, with one warning.
        ai4b::warn_ignored_set_current_keys("HierarchicalLM_MultivariateRE::set_current",
            params, {"beta", "z", "tau", "sigma", "L",   // parameters
                     "R",                                // read-only
                     "y", "X", "group"});                // DATA, constructor names
        auto& jblk = dynamic_cast<joint_nuts_block&>(impl_->child(0));
        arma::vec cat = jblk.current();   // [beta, z, tau, sigma, L], natural scale
        const std::size_t off_z  = p_;
        const std::size_t off_lt = p_ + J_ * d_;
        const std::size_t off_ls = off_lt + d_;
        const std::size_t off_L  = off_ls + 1;
        bool touched = false;
        const auto end = params.end();

        // 2. Validate every key; nothing is written before this block ends.
        auto it_beta = params.find("beta");
        if (it_beta != end) {
            if (it_beta->second.n_elem != p_ || !it_beta->second.is_finite())
                ai4b::stop("set_current: beta must hold p = %d finite values (got %d)",
                           (int)p_, (int)it_beta->second.n_elem);
            cat.subvec(0, p_ - 1) = it_beta->second;
            touched = true;
        }
        auto it_z = params.find("z");
        if (it_z != end) {
            if (it_z->second.n_elem != J_ * d_ || !it_z->second.is_finite())
                ai4b::stop("set_current: z must hold d * J = %d finite values (got %d)",
                           (int)(J_ * d_), (int)it_z->second.n_elem);
            cat.subvec(off_z, off_z + J_ * d_ - 1) = it_z->second;
            touched = true;
        }
        auto it_tau = params.find("tau");
        if (it_tau != end) {
            const arma::vec& tau = it_tau->second;
            if (tau.n_elem != d_)
                ai4b::stop("set_current: tau length must equal d");
            for (std::size_t k = 0; k < d_; ++k) {
                if (!(std::isfinite(tau[k]) && tau[k] > 0.0))
                    ai4b::stop("set_current: tau must be finite and > 0");
                cat[off_lt + k] = tau[k];
            }
            touched = true;
        }
        auto it_sigma = params.find("sigma");
        if (it_sigma != end) {
            const arma::vec& sg = it_sigma->second;
            if (sg.n_elem != 1 || !(std::isfinite(sg[0]) && sg[0] > 0.0))
                ai4b::stop("set_current: sigma must be a finite value > 0");
            cat[off_ls] = sg[0];
            touched = true;
        }
        auto it_L = params.find("L");
        if (it_L != end) {
            const arma::vec& L = it_L->second;   // L(i, j) = L[i + j * d]
            if (L.n_elem != d_ * d_)
                ai4b::stop("set_current: L length must equal d * d");
            for (std::size_t i = 0; i < d_; ++i) {
                double norm2 = 0.0;
                for (std::size_t j = 0; j < d_; ++j) {
                    const double v = L[i + j * d_];
                    if (!std::isfinite(v))
                        ai4b::stop("set_current: L must be finite");
                    if (j > i && v != 0.0)
                        ai4b::stop("set_current: L must be lower-triangular");
                    if (j <= i) norm2 += v * v;
                }
                if (!(L[i + i * d_] > 0.0))
                    ai4b::stop("set_current: L must have a positive diagonal");
                if (std::abs(norm2 - 1.0) > 1e-8)
                    ai4b::stop("set_current: the rows of L must have unit "
                               "length (L L' is a correlation matrix)");
            }
            cat.subvec(off_L, off_L + d_ * d_ - 1) = L;
            touched = true;
        }

        // DATA: X fixes N (p is fixed); y and group must have that N.
        const auto it_X = params.find("X"), it_y = params.find("y"),
                   it_g = params.find("group");
        std::size_t N_new = N_;
        if (it_X != end) {
            const arma::vec& Xn = it_X->second;
            if (Xn.n_elem == 0 || Xn.n_elem % p_ != 0)
                ai4b::stop("set_current: X has %d values, not a positive multiple "
                           "of p = %d; construct a new model to change p",
                           (int)Xn.n_elem, (int)p_);
            if (!Xn.is_finite()) ai4b::stop("set_current: X must be finite");
            N_new = Xn.n_elem / p_;
        }
        if (it_y != end && (it_y->second.n_elem != N_new || !it_y->second.is_finite()))
            ai4b::stop("set_current: y has length %d, N = %d (X %s); y must have "
                       "length N, all values finite", (int)it_y->second.n_elem,
                       (int)N_new, it_X != end ? "in this call" : "currently stored");
        if (it_g != end) {
            const arma::vec& g = it_g->second;
            if (g.n_elem != N_new)
                ai4b::stop("set_current: group has length %d, N = %d (X %s)",
                           (int)g.n_elem, (int)N_new,
                           it_X != end ? "in this call" : "currently stored");
            // Every label indexes one of the J random effects (z has d * J
            // values); J is fixed at construction.
            for (std::size_t i = 0; i < g.n_elem; ++i)
                if (!(g[i] >= 1.0 && g[i] <= static_cast<double>(J_) &&
                      g[i] == std::floor(g[i])))
                    ai4b::stop("set_current: group[%d] = %g is not an integer in "
                               "[1, J = %d] (group is 1-BASED; construct a new model "
                               "to change J)", (int)i, g[i], (int)J_);
        }
        // A POSITIVE or CHOLESKY_CORR slice passes through its transform in
        // joint_nuts_block::set_current, so values equal bit for bit to the
        // block's current ones are not loaded again.
        const bool load_block = touched && !same_bits_(cat, jblk.current());

        // 3. Write every copy step() uses, then refresh the derived keys.
        if (it_X != end) {
            impl_->data().set("X", it_X->second);
            impl_->data().refresh_key("Z");
            if (N_new != N_) {
                impl_->data().set("y_rep", arma::vec(N_new, arma::fill::zeros));
                N_ = N_new;
                // Draws of another N are discarded: the mixin's clear_history().
                if (keep_history_) clear_history();
            }
        }
        if (it_y != end) impl_->data().set("y", it_y->second);
        if (it_g != end) impl_->data().set("group", it_g->second);
        if (load_block) {
            jblk.set_current(cat);
            // Writes the block's sub-parameters to the shared data and
            // recomputes mu_fixed and u from them and X.
            impl_->sync_child(0);
        } else if (it_X != end) {
            impl_->data().refresh_key("mu_fixed");   // X beta at the new X
        }
    }

    /// One-argument form: predict_at(new_data) equals
    /// predict_at(new_data, false). The overload below adds the switch.
    /// Formula and the rule for labels > J: PREDICTION in the file header.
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
        const auto& inputs = impl_->data().valid_predict_inputs();
        ai4b::warn_ignored_predict_keys("HierarchicalLM_MultivariateRE::predict_at",
                                        new_data, inputs);

        // X arrives vectorised column-major (N_new*p); Z is its first D
        // columns. group is 1-BASED: one integer >= 1 per row of X, or per
        // training row when X is absent; a label > J is a group with no
        // training rows. Either may be supplied on its own -- with only X,
        // group is withheld (X and group form one co-indexed group) and the
        // predict DAG computes Z, mu_fixed and u and leaves y_rep out,
        // because the group of each NEW observation is unknown; with only
        // group (a label of the rows), Z, mu_fixed, u and y_rep at the
        // training X. Any other key, also "group_idx" (the label key of
        // earlier versions) and "Z" (computed from X), is ignored with one
        // warning.
        const auto it_X = new_data.find("X");
        const auto it_g = new_data.find("group");
        const bool has_X = it_X != new_data.end(), has_g = it_g != new_data.end();
        block_context data_in;
        data_in["X"] = has_X ? it_X->second : impl_->data().get("X");
        if (has_g)       data_in["group"] = it_g->second;
        else if (!has_X) data_in["group"] = impl_->data().get("group");

        const arma::vec& X_in = data_in.at("X");
        if (p_ == 0 || X_in.n_elem == 0 || X_in.n_elem % p_ != 0)
            ai4b::stop("HierarchicalLM_MultivariateRE::predict_at: X has %d values, "
                       "not a positive multiple of p = %d (pass vectorise(X_new), "
                       "N_new*p column-major)", (int)X_in.n_elem, (int)p_);
        const std::size_t N_rows = X_in.n_elem / p_;
        const auto it_gin = data_in.find("group");
        if (it_gin != data_in.end()) {
            const arma::vec& g = it_gin->second;
            if (g.n_elem != N_rows)
                ai4b::stop("HierarchicalLM_MultivariateRE::predict_at: "
                           "group has %d entries but %s has %d rows",
                           (int)g.n_elem, has_X ? "X" : "the training X",
                           (int)N_rows);
            // An integer-valued double in [1, 2^53]: every such value is
            // exact, and its 0-based index converts to std::size_t.
            for (std::size_t i = 0; i < g.n_elem; ++i)
                if (!(g[i] >= 1.0 && g[i] <= 9007199254740992.0 &&
                      g[i] == std::floor(g[i])))
                    ai4b::stop("HierarchicalLM_MultivariateRE::predict_at: "
                               "group[%d] = %g is not an integer in "
                               "[1, 2^53] (group is 1-BASED)", (int)i, g[i]);
        }

        // The sampled keys a refresher uses, installed per draw.
        static const char* const kParams[] = {"beta", "z", "tau", "sigma", "L"};
        AI4BayesCode::history_map out;

        if (!use_history) {                            // one row, current state
            block_context replaced = data_in;
            for (const char* k : kParams) replaced[k] = impl_->data().get(k);
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History mode: beta, z, tau, sigma and L of each stored draw are
        // sub-parameters of the joint block and declared sources of the
        // predict DAG, so impl_->predict_at accepts them as replaced values
        // and recomputes Z, mu_fixed, u and (when group is not withheld)
        // y_rep from them; a label > J draws its random effect in that call
        // (the rule of the y_rep refresher, with draw d's tau and L).
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::uword n_draws = hist.at("beta").n_rows;
        for (const char* k : kParams)
            if (hist.at(k).n_rows != n_draws)
                ai4b::stop("HierarchicalLM_MultivariateRE::predict_at: the stored "
                           "draws of beta, z, tau, sigma and L differ in number");
        for (arma::uword d = 0; d < n_draws; ++d) {    // one row per stored draw
            block_context replaced = data_in;
            for (const char* k : kParams) replaced[k] = hist.at(k).row(d).t();
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_)) {
                auto it = out.find(kv.first);
                if (it == out.end())
                    it = out.emplace(kv.first, arma::mat(n_draws, kv.second.n_elem)).first;
                it->second.row(d) = kv.second.t();
            }
        }
        return out;
    }

    AI4BayesCode::dag_info get_dag() const { return impl_->get_dag(); }
    AI4BayesCode::history_map get_history() const { return impl_->get_history(); }

    /// 7th R-level method: re-tune the NUTS step size (dual averaging; the
    /// mass matrix is kept) without advancing chain state. Available because
    /// the composite contains NUTS-family children. See system_design.md
    /// Sec.13 NUTS-family + validator.md Sec.23.
    // FORK MARKER (2026-07-26 restore) [target_accept API expose, default=0.55]
    // 4-arg CORE + 3-arg backward-compat forwarder. Rcpp modules ignore
    // C++ default args so both arities are also exposed as separate
    // bindings below; from C++, this forwarder keeps pre-existing
    // readapt_NUTS(n, reset, mtd) call sites working.
    void readapt_NUTS(int n, bool reset, int max_tree_depth, double target_accept) {
        if (n < 0) {
            ai4b::stop("readapt_NUTS: n must be non-negative");
        }
        impl_->readapt_NUTS(static_cast<std::size_t>(n), reset, readapt_rng_,
                                max_tree_depth < 0 ? std::size_t(0) : static_cast<std::size_t>(max_tree_depth),
                                target_accept);
    }

    /// 3-arg backward-compat overload; target_accept defaults to -1.0
    /// (sentinel = leave the block's target unchanged).
    void readapt_NUTS(int n, bool reset = false, int max_tree_depth = -1) {
        readapt_NUTS(n, reset, max_tree_depth, -1.0);
    }


private:
    // Equal length and equal bits (memcmp), so -0.0 differs from 0.0.
    static bool same_bits_(const arma::vec& a, const arma::vec& b) {
        return a.n_elem == b.n_elem &&
               (a.n_elem == 0 ||
                std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0);
    }

    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    mutable std::mt19937_64          readapt_rng_; // readapt_NUTS() advances it (7th method)
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    std::size_t                      N_ = 0;
    std::size_t                      p_ = 0;
    std::size_t                      d_ = D;
    std::size_t                      J_ = 0;
};

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(HierarchicalLM_MultivariateRE_module) {
    Rcpp::class_<HierarchicalLM_MultivariateRE>("HierarchicalLM_MultivariateRE")
        .constructor<arma::vec, arma::mat, arma::vec, int, bool>(
            "Hierarchical linear model with multivariate (d=2) random "
            "effects and LKJ(eta=2) correlation prior. One joint_nuts_block "
            "with a DENSE METRIC on (beta, z, tau, sigma, L): tau and sigma "
            "as POSITIVE sub-params, and L as a CHOLESKY_CORR sub-param "
            "(PRIMARY SHOWCASE for that constraint). group is a 1-indexed "
            "numeric vector (integer labels stored as doubles).")
        .method("step", (void (HierarchicalLM_MultivariateRE::*)())    &HierarchicalLM_MultivariateRE::step, "Run one sweep.")
        .method("step", (void (HierarchicalLM_MultivariateRE::*)(int)) &HierarchicalLM_MultivariateRE::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(HierarchicalLM_MultivariateRE)
        .method("set_current", &HierarchicalLM_MultivariateRE::set_current,
                "set_current(params): any subset of these keys. Parameters (loaded "
                "into the joint block, natural scale): beta (p), z (d*J, column-major "
                "d x J), tau (d, > 0), sigma (> 0), L (d*d, column-major lower-"
                "triangular Cholesky factor of a correlation matrix). Read-only: R "
                "(= L L', accepted, computed from L; set L to change it). DATA "
                "(constructor names): y (N), X (N x p, a matrix or its column-major "
                "vectorisation; Z and mu_fixed are recomputed from it) and group (N "
                "1-based labels in 1..J). N is dynamic and X leads: X may be written "
                "alone with a new N (y_rep is resized and the stored draws are "
                "discarded), then y and group with that N; step() raises while the "
                "three lengths differ. p and J are fixed at construction. Any other "
                "key is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (HierarchicalLM_MultivariateRE::*)(const AI4BayesCode::state_map&) const)
                    &HierarchicalLM_MultivariateRE::predict_at,
                "predict_at(new_data): new_data = list(X = <N_new x p>, "
                "group = <1-based group of each row>), either one alone, "
                "or list() for the training data: Z, mu_fixed, u and y_rep (y_rep "
                "not with X alone). group: integers >= 1, one per row of X (per "
                "training row without X); for a label > J the group's random "
                "effect is drawn from N(0, diag(tau) L L' diag(tau)), once per "
                "group and draw. Any other key, also group_idx (the key of "
                "earlier versions), is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (HierarchicalLM_MultivariateRE::*)(const AI4BayesCode::state_map&, bool) const)
                    &HierarchicalLM_MultivariateRE::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",     &HierarchicalLM_MultivariateRE::get_dag)
        .method("get_history", &HierarchicalLM_MultivariateRE::get_history)
        AI4BAYESCODE_BIND_READAPT_NUTS(HierarchicalLM_MultivariateRE)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(HierarchicalLM_MultivariateRE);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(HierarchicalLM_MultivariateRE, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<HierarchicalLM_MultivariateRE>(
            m, "HierarchicalLM_MultivariateRE")
        .def(pybind11::init<arma::vec, arma::mat, arma::vec, int, bool>(),
             pybind11::arg("y"),
             pybind11::arg("X"),
             pybind11::arg("group"),
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (HierarchicalLM_MultivariateRE::*)())    &HierarchicalLM_MultivariateRE::step, "Run one sweep.")
        .def("step", (void (HierarchicalLM_MultivariateRE::*)(int)) &HierarchicalLM_MultivariateRE::step,
             pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(HierarchicalLM_MultivariateRE)
        .def("set_current",  &HierarchicalLM_MultivariateRE::set_current,
             pybind11::arg("params"),
             "set_current(params): any subset of these keys. Parameters (loaded "
             "into the joint block, natural scale): beta (p), z (d*J, column-major "
             "d x J), tau (d, > 0), sigma (> 0), L (d*d, column-major lower-"
             "triangular Cholesky factor of a correlation matrix). Read-only: R "
             "(= L L', accepted, computed from L; set L to change it). DATA "
             "(constructor names): y (N), X (N x p, 2-D or its column-major "
             "vectorisation; Z and mu_fixed are recomputed from it) and group (N "
             "1-based labels in 1..J). N is dynamic and X leads: X may be written "
             "alone with a new N (y_rep is resized and the stored draws are "
             "discarded), then y and group with that N; step() raises while the "
             "three lengths differ. p and J are fixed at construction. Any other "
             "key is ignored with one warning.")
        .def("predict_at",
             (AI4BayesCode::history_map (HierarchicalLM_MultivariateRE::*)(const AI4BayesCode::state_map&, bool) const)
                 &HierarchicalLM_MultivariateRE::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false,
             "predict_at(new_data, last_draw_only=False): new_data = "
             "{'X': <N_new x p, flattened column-major>, 'group': "
             "<1-based group of each row>}, either one alone, or {} for the "
             "training data: Z, mu_fixed, u and y_rep (y_rep not with X alone). "
             "group: integers >= 1, one per row of X (per training row without "
             "X); for a label > J the group's random effect is drawn from "
             "N(0, diag(tau) L L' diag(tau)), once per group and draw. Any "
             "other key, also 'group_idx' (the key of earlier versions), is "
             "ignored with one warning.")
        .def("get_dag",      &HierarchicalLM_MultivariateRE::get_dag)
        .def("get_history",  &HierarchicalLM_MultivariateRE::get_history)
        AI4BAYESCODE_PYBIND_READAPT_NUTS(HierarchicalLM_MultivariateRE)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(HierarchicalLM_MultivariateRE);
}
#endif

//==============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (pure C++; no Rcpp, no pybind).
//
//  Simulates hierarchical linear data with multivariate (d=2) random effects
//  from a KNOWN truth:
//      y_i = X_i' beta + Z_i' u_{g(i)} + sigma * eps_i,
//      u_j = diag(tau) . chol(R) . z_j,   z_j ~ N(0, I_2),
//  with X_{i,0} = 1 (intercept) and Z_i = [X_{i,0}, X_{i,1}] (random
//  intercept + random slope). Fits via one joint-NUTS block on (beta, z,
//  tau, sigma, L), then checks:
//    (1) posterior-mean fixed effects beta recover the truth, and
//    (2) the model BEATS a naive pooled OLS-residual sigma (i.e. accounting
//        for the random effects reduces residual scale toward sigma_true).
//
//  State is read through the full-contract get_current() (keys: beta, z, tau,
//  L, R, sigma) -- R is the 2x2 implied correlation, col-major flat, so R[1] is
//  the off-diagonal rho.
//==============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
int main() {
    const std::size_t J = 30;          // number of groups
    const std::size_t per_group = 20;  // observations per group
    const std::size_t N = J * per_group;
    const std::size_t p = 3;           // fixed-effect dimension (incl. intercept)

    const arma::vec beta_true = {1.5, -2.0, 0.8};
    const double    sigma_true = 0.6;
    const arma::vec tau_true   = {0.9, 0.7};   // RE scales (intercept, slope)
    // True RE correlation matrix R_true (rho = 0.5) and its Cholesky factor.
    const double rho = 0.5;
    arma::mat R_true = {{1.0, rho}, {rho, 1.0}};
    arma::mat L_true = arma::chol(R_true, "lower");

    std::mt19937_64 sim_rng(2024);
    std::normal_distribution<double> snorm(0.0, 1.0);   // N(mean 0, SD 1), SD not variance; E[X] = 0

    // Design matrix: column 0 = intercept, columns 1..2 = covariates.
    arma::mat X(N, p, arma::fill::ones);
    for (std::size_t i = 0; i < N; ++i) {
        X(i, 1) = snorm(sim_rng);
        X(i, 2) = snorm(sim_rng);
    }
    // group is a 1-indexed numeric vector (integer labels stored as doubles),
    // matching the constructor's arma::vec signature (shared R/Python caster).
    arma::vec group(N);
    for (std::size_t i = 0; i < N; ++i)
        group[i] = static_cast<double>(i / per_group) + 1.0;  // 1-indexed

    // Random effects per group: u_j = diag(tau) L z_j. The model assumes
    // E[u] = 0; we center the simulated RE columns to exactly zero mean so
    // the fixed intercept stays identifiable (a non-zero RE sample mean is
    // otherwise indistinguishable from a shift in the fixed intercept).
    arma::mat u_true(2, J);
    for (std::size_t j = 0; j < J; ++j) {
        arma::vec z(2);
        z[0] = snorm(sim_rng);
        z[1] = snorm(sim_rng);
        arma::vec u = L_true * z;
        u_true(0, j) = tau_true[0] * u[0];
        u_true(1, j) = tau_true[1] * u[1];
    }
    u_true.row(0) -= arma::mean(u_true.row(0));
    u_true.row(1) -= arma::mean(u_true.row(1));

    // Response. Z_i = [X_{i,0}=1, X_{i,1}] -> random intercept + random slope.
    arma::vec y(N);
    for (std::size_t i = 0; i < N; ++i) {
        const std::size_t g = static_cast<std::size_t>(
            std::llround(group[i])) - 1u;
        double mu = arma::dot(X.row(i), beta_true);
        mu += X(i, 0) * u_true(0, g) + X(i, 1) * u_true(1, g);
        y[i] = mu + sigma_true * snorm(sim_rng);
    }

    // Naive baseline: pooled OLS ignoring random effects -> residual std.
    arma::vec beta_ols = arma::solve(X, y);
    arma::vec r_ols = y - X * beta_ols;
    const double sigma_naive = arma::stddev(r_ols);

    // Fit the hierarchical model.
    HierarchicalLM_MultivariateRE model(y, X, group, /*rng_seed=*/7,
                                        /*keep_history=*/false);
    model.step(500);   // warmup

    arma::vec beta_bar(p, arma::fill::zeros);
    double    sigma_bar = 0.0;
    double    rho_bar = 0.0;
    const int M = 1500;
    for (int s = 0; s < M; ++s) {
        model.step(1);
        // Read state via the full contract get_current() (copy to avoid a
        // dangling reference into the internal map).
        const auto gc = model.get_current();
        const arma::vec& beta_cur  = gc.at("beta");
        const arma::vec& sigma_cur = gc.at("sigma");
        const arma::vec& R_cur     = gc.at("R");   // 2x2 col-major flat
        beta_bar  += beta_cur;
        sigma_bar += sigma_cur[0];
        rho_bar   += R_cur[1];                     // off-diagonal correlation
    }
    beta_bar  /= static_cast<double>(M);
    sigma_bar /= static_cast<double>(M);
    rho_bar   /= static_cast<double>(M);

    std::printf("HierarchicalLM_MultivariateRE demo (N=%zu, J=%zu groups)\n",
                N, J);
    std::printf("  beta_hat  = [% .3f % .3f % .3f]  (truth [% .3f % .3f % .3f])\n",
                beta_bar[0], beta_bar[1], beta_bar[2],
                beta_true[0], beta_true[1], beta_true[2]);
    std::printf("  sigma_hat = %.3f  (truth %.3f)   sigma_naive(pooled OLS) = %.3f\n",
                sigma_bar, sigma_true, sigma_naive);
    std::printf("  rho_hat   = %.3f  (truth %.3f)\n", rho_bar, rho);

    const double beta_err = arma::norm(beta_bar - beta_true, "inf");
    const bool beta_ok  = beta_err < 0.20;
    const bool sigma_ok = std::abs(sigma_bar - sigma_true) < 0.15;
    // Accounting for the random effects must beat the naive pooled sigma.
    const bool beats_naive = sigma_bar < sigma_naive - 0.10;
    const bool ok = beta_ok && sigma_ok && beats_naive;

    std::printf("  |beta_hat - beta_true|_inf = %.3f (< 0.20 ? %s)\n",
                beta_err, beta_ok ? "yes" : "no");
    std::printf("  beats naive sigma by %.3f (> 0.10 ? %s)\n",
                sigma_naive - sigma_bar, beats_naive ? "yes" : "no");
    std::printf("%s\n",
                ok ? "[demo PASS] joint-NUTS + cholesky_corr recovers "
                     "(beta, sigma) and beats pooled OLS"
                   : "[demo FAIL]");
    return ok ? 0 : 1;
}
#endif
