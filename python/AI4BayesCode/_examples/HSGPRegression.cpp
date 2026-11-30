// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  HSGPRegression.cpp
//
//  REFERENCE TEMPLATE for 1-D Hilbert-space Gaussian Process (HSGP)
//  regression. This is the canonical reduced-rank GP basis approximation
//  (Solin & Sarkka 2020; Riutort-Mayol, Burkner, Andersen, Solin, Vehtari
//  2023) used by brms and Stan generated code. THIS IS THE PATTERN ANY
//  HSGP-FLAVORED MODEL SHOULD FOLLOW.
//
//  Why an example
//  --------------
//  A naive HSGP has THREE entangled hyperparameters (amp, ell, zs[M]) +
//  Intercept that NUTS cannot navigate with the diagonal mass matrix:
//  (1) (amp, ell) form a banana ridge through the spectral-density
//      formula; (2) (amp, zs) form a Neal funnel because f scales as
//      amp * zs; (3) (Intercept, sum(zs * phi)) is a marginal ridge.
//  Without these three guards an HSGP sampler gets rhat = 2+ and ESS = 1-3
//  on amp/ell.
//
//  Architectural choices DEMONSTRATED here (must transfer)
//  -------------------------------------------------------
//   1. EVERY positive scalar (amp, ell, sigma) is a POSITIVE slice of the
//      `joint_nuts_block`: the block samples log(amp), log(ell), log(sigma)
//      and the dense-metric pilot runs on that unconstrained vector.
//   2. Put ALL parameters into ONE `joint_nuts_block` and set
//      `cfg.use_dense_metric = true`. The Welford pilot covariance learns
//      the (amp, ell) banana, the (amp, zs) funnel, and the (Intercept,
//      f-row-sum) ridge in the pilot phase of the first step() call;
//      with `cfg.target_accept_rate = 0.95` the dual averaging adapts a
//      smaller step size for that ridge.
//   3. The log-density is written on the natural scale and contains no
//      log|Jacobian| term: the block adds log|J| = log(amp) + log(ell) +
//      log(sigma) for the POSITIVE slices.
//
//  Model
//  -----
//      y_n            ~ Normal(Intercept + f(x_n), sigma)        n=1..N
//      f(x)           = sum_m sqrt(spd_m(amp, ell)) * z_m * phi_m(x)
//      spd_m(amp,ell) = amp^2 * sqrt(2 pi) * ell * exp(-0.5 ell^2 lambda_m)
//      lambda_m       = (m * pi / (2 L))^2          m = 1..M
//      phi_m(x)       = sqrt(1/L) * sin(sqrt(lambda_m) * (x + L))
//
//      L      = 1.5 * max(|x|)        domain-half-width with edge margin
//      M      = number of basis functions (passed in; typically 20-50)
//
//      Intercept ~ Normal(0, 10)
//      amp       ~ Half-Normal(0, sd(y))            (weakly informative)
//      ell       ~ Inverse-Gamma(5, x_range / 4)    (weakly informative)
//      sigma     ~ Jeffreys: p(sigma) oc 1/sigma      (improper)
//      z_m       ~ Normal(0, 1)                     non-centered
//
//  Block decomposition
//  -------------------
//   ONE block, dense metric. Sub-param order (natural scale):
//      (Intercept_c REAL, amp POSITIVE, ell POSITIVE, sigma POSITIVE, z[M] REAL),
//   Intercept_c = Intercept + mean_n f(x_n) (Jacobian 1; Intercept is derived)
//   total dim = 4 + M.
//
//  Data and prediction
//  -------------------
//   DATA: y and x (constructor names; set_current and get_current(TRUE)
//   use the same keys). The basis phi (N x M, column-major) is a refreshed
//   node of x in the predict DAG, computed with the L and lambda fixed at
//   construction; predict_at takes x (new inputs) and returns phi,
//   sqrt_spd, Intercept, f, mu and y_rep. set_current and predict_at raise for an x
//   outside the basis domain (-L, L).
//
//  Synthetic test fixture (1-D, generic)
//  -------------------------------------
//   x in [-3, 3]; y = 1.5*sin(2*x) + 0.3*x + N(0, 0.4); N=80, M=25.
//   This is intentionally GENERIC -- not accelerometer / time-series /
//   any specific applied domain -- to teach the HSGP pattern without
//   leaking the solution to applied test cases.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("HSGPRegression")
//   set.seed(601); N <- 80L; M <- 25L                 # sample size, basis count
//   x <- runif(N, -3, 3)                              # 1-D inputs, U(-3, 3), E[x] = 0
//   y <- 1.5 * sin(2 * x) + 0.3 * x + rnorm(N, 0, 0.4) # smooth truth + N(mean 0, SD 0.4) noise, E = 0
//   x_test <- runif(5, -3, 3)                         # 5 new inputs, U(-3, 3), E[x] = 0
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(HSGPRegression, y, x, M = M, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, list(x = x_test), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                               # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(HSGPRegression, y, x, M = M, rng_seed = 7L, keep_history = TRUE)
//   m$step(2500); str(m$get_current())
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(601); N = 80; M = 25       # sample size, basis count
//   x = rng.uniform(-3, 3, N)                              # 1-D inputs, U(-3, 3), E[x] = 0
//   y = 1.5*np.sin(2*x) + 0.3*x + rng.normal(0, 0.4, N)    # smooth truth + N(mean 0, SD 0.4) noise, E = 0
//   x_test = rng.uniform(-3, 3, 5)                         # 5 new inputs, U(-3, 3), E[x] = 0
//   Mod = AI4BayesCode.example("HSGPRegression")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.HSGPRegression(y, x, M=M, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, {"x": x_test}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                            # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.HSGPRegression(y, x, M=M, rng_seed=7, keep_history=True); m.step(2500); print(m.get_current())
// @example:end

// [[Rcpp::depends(RcppArmadillo)]]

#ifndef MCMC_ENABLE_ARMA_WRAPPERS
# define MCMC_ENABLE_ARMA_WRAPPERS
#endif
#ifndef ARMA_DONT_USE_WRAPPER
# define ARMA_DONT_USE_WRAPPER
#endif

#ifdef AI4BAYESCODE_RCPP_MODULE
#include <RcppArmadillo.h>
#else
#include <armadillo>
#endif

#include "AI4BayesCode/block_sampler.hpp"
#include "AI4BayesCode/backend_neutral.hpp"
#include "AI4BayesCode/shared_data.hpp"
#include "AI4BayesCode/joint_nuts_block.hpp"
#include "AI4BayesCode/composite_block.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#ifdef AI4BAYESCODE_RCPP_MODULE
#include <Rcpp.h>
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#endif

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::joint_nuts_block;
using AI4BayesCode::joint_nuts_block_config;
using AI4BayesCode::joint_nuts_sub_param;
using AI4BayesCode::joint_constraint;

// ============================================================================
// HSGP basis (computed from x with the L and lambda of construction)
// ============================================================================

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kSqrt2Pi = 2.5066282746310002;

// Basis matrix phi (N x M, col-major flattened) at the inputs x:
// phi[n + m*N] = sqrt(1/L) sin(sqrt(lambda_m) (x_n + L)). The constructor and
// the "phi" refresher of the predict DAG both call it.
arma::vec hsgp_basis(const arma::vec& x, double L, const arma::vec& lambda) {
    const std::size_t N = x.n_elem, M = lambda.n_elem;
    arma::vec phi_flat(N * M);
    const double sqrt_inv_L = std::sqrt(1.0 / L);
    for (std::size_t m = 0; m < M; ++m) {
        const double w = std::sqrt(lambda[m]);
        for (std::size_t n = 0; n < N; ++n) {
            phi_flat[n + m * N] = sqrt_inv_L * std::sin(w * (x[n] + L));
        }
    }
    return phi_flat;
}

// Column means of phi (N x M, col-major): phi_bar' (sqrt_spd % z) is the mean
// of f over the rows of phi.
arma::vec hsgp_phi_bar(const arma::vec& phi_flat, std::size_t M) {
    const std::size_t N = phi_flat.n_elem / M;
    arma::vec out(M, arma::fill::zeros);
    for (std::size_t m = 0; m < M; ++m) {
        double s = 0.0;
        for (std::size_t n = 0; n < N; ++n) s += phi_flat[n + m * N];
        out[m] = s / static_cast<double>(N);
    }
    return out;
}

// sqrt of the spectral density per basis function, as the "sqrt_spd" refresher.
arma::vec hsgp_sqrt_spd(double amp, double ell, const arma::vec& lambda) {
    arma::vec ss(lambda.n_elem);
    for (std::size_t m = 0; m < lambda.n_elem; ++m)
        ss[m] = std::sqrt(amp * amp * std::sqrt(2.0 * M_PI) * ell
                          * std::exp(-0.5 * ell * ell * lambda[m]));
    return ss;
}

// Joint log-density on the NATURAL scale.
//
// theta_cat layout: (Intercept_c, amp, ell, sigma, z[M]); amp, ell and sigma
// are POSITIVE slices. The block samples (Intercept_c, log amp, log ell,
// log sigma, z), adds log|J| = log(amp) + log(ell) + log(sigma) and applies
// the chain rule to the gradient; this function adds no Jacobian term and
// returns d lp / d(natural value).
//   amp:   Half-Normal(0, amp_prior_sd) prior, -amp^2 / (2 amp_prior_sd^2).
//   ell:   InvGamma(a, b) prior, -(a + 1) log(ell) - b / ell.
//   sigma: Jeffreys prior p(sigma) oc 1/sigma, the prior term -log(sigma).
double joint_log_density(const arma::vec& theta_cat,
                         const block_context& ctx,
                         arma::vec* grad) {
    const arma::vec& y           = ctx.at("y");
    const arma::vec& phi_flat    = ctx.at("phi");      // (N*M) col-major
    const arma::vec& lambda      = ctx.at("lambda");        // (M)
    const double     amp_prior_sd = ctx.at("amp_prior_sd")[0];
    const double     ell_invG_a   = ctx.at("ell_invG_a")[0];
    const double     ell_invG_b   = ctx.at("ell_invG_b")[0];

    const std::size_t N = y.n_elem;
    const std::size_t M = lambda.n_elem;

    if (theta_cat.n_elem != 4 + M || phi_flat.n_elem != N * M) {
        ai4b::stop("HSGPRegression: log-density input has %d values (expected "
                   "4 + M = %d) and phi %d values (expected N * M = %d)",
                   (int)theta_cat.n_elem, (int)(4 + M), (int)phi_flat.n_elem,
                   (int)(N * M));
    }

    const double Intercept_c = theta_cat[0];   // Intercept + mean_n f(x_n)
    const double amp       = theta_cat[1];
    const double ell       = theta_cat[2];
    const double sigma     = theta_cat[3];
    if (!(amp > 0.0 && ell > 0.0 && sigma > 0.0 &&
          std::isfinite(amp) && std::isfinite(ell) && std::isfinite(sigma))) {
        return -std::numeric_limits<double>::infinity();
    }
    const double log_sigma = std::log(sigma);
    const arma::vec z      = theta_cat.subvec(4, 4 + M - 1);  // (M)

    // Spectral density per basis: spd_m = amp^2 * sqrt(2*pi) * ell *
    // exp(-0.5 * ell^2 * lambda_m). Square root used for the additive form.
    arma::vec sqrt_spd(M);
    for (std::size_t m = 0; m < M; ++m) {
        const double sd_m = amp * amp * kSqrt2Pi * ell
                            * std::exp(-0.5 * ell * ell * lambda[m]);
        sqrt_spd[m] = std::sqrt(sd_m);  // amp * (...)^(1/2)
    }

    // f_n = sum_m sqrt_spd_m * z_m * phi_{n,m}.
    // phi is col-major (N rows, M cols) flattened: phi[n + m*N].
    arma::vec coeffs = sqrt_spd % z;  // length-M
    arma::vec f(N, arma::fill::zeros);
    for (std::size_t m = 0; m < M; ++m) {
        const double c = coeffs[m];
        for (std::size_t n = 0; n < N; ++n) {
            f[n] += c * phi_flat[n + m * N];
        }
    }

    // Intercept = Intercept_c - f_bar, f_bar = mean_n f(x_n) = coeffs' phi_bar
    // at the training x (Jacobian 1). Sampling Intercept_c removes the ridge
    // between Intercept and the near-constant first basis function.
    const arma::vec phi_bar  = hsgp_phi_bar(phi_flat, M);
    const double    f_bar    = arma::dot(coeffs, phi_bar);
    const double    Intercept = Intercept_c - f_bar;

    // -- Gaussian log-likelihood ---------------------------------------------
    arma::vec resid = y - Intercept - f;
    const double sigma2 = sigma * sigma;
    double lp = -0.5 * static_cast<double>(N) * std::log(kTwoPi)
                - static_cast<double>(N) * log_sigma
                - 0.5 * arma::dot(resid, resid) / sigma2;

    // -- Priors --------------------------------------------------------------
    // Intercept ~ Normal(0, 10)
    constexpr double intercept_var = 100.0;
    lp -= 0.5 * Intercept * Intercept / intercept_var;

    // amp ~ Half-Normal(0, amp_prior_sd)
    const double amp_var = amp_prior_sd * amp_prior_sd;
    lp += -0.5 * amp * amp / amp_var;

    // ell ~ InvGamma(a, b): p(ell) ∝ ell^(-a-1) * exp(-b/ell).
    lp += -(ell_invG_a + 1.0) * std::log(ell) - ell_invG_b / ell;

    // sigma ~ Jeffreys: p(sigma) oc 1/sigma (improper), log p = -log(sigma).
    lp -= log_sigma;

    // z_m ~ Normal(0, 1)
    lp -= 0.5 * arma::dot(z, z);

    if (!std::isfinite(lp)) {
        return -std::numeric_limits<double>::infinity();
    }

    if (grad) {
        grad->set_size(4 + M);
        // dlp / dIntercept:
        const double sum_resid_over_sigma2 = arma::sum(resid) / sigma2;
        (*grad)[0] = sum_resid_over_sigma2 - Intercept / intercept_var;

        // sqrt_spd_m is proportional to amp, so d f / d amp = f / amp.
        // resid = y - Intercept - f, so d log_lik / d amp
        // = sum(resid * d f / d amp) / sigma^2 = sum(resid * f) / (amp sigma^2).
        // Each of amp, ell, z also enters through Intercept = Intercept_c -
        // f_bar: add -(dlp/dIntercept) * d f_bar / d(.) (f_bar oc amp).
        (*grad)[1] = arma::dot(resid, f) / (sigma2 * amp)
                     - amp / amp_var         // d/d amp of -0.5 amp^2/var
                     - (*grad)[0] * f_bar / amp;

        // d sqrt_spd_m / d ell = sqrt_spd_m * (0.5 - 0.5 ell^2 lambda_m) / ell
        arma::vec d_sqrt_spd_d_ell(M);
        for (std::size_t m = 0; m < M; ++m) {
            d_sqrt_spd_d_ell[m] = sqrt_spd[m]
                * (0.5 - 0.5 * ell * ell * lambda[m]) / ell;
        }
        arma::vec d_f_d_ell(N, arma::fill::zeros);
        for (std::size_t m = 0; m < M; ++m) {
            const double c = z[m] * d_sqrt_spd_d_ell[m];
            for (std::size_t n = 0; n < N; ++n) {
                d_f_d_ell[n] += c * phi_flat[n + m * N];
            }
        }
        // d log_lik / d ell = sum(resid * d_f_d_ell) / sigma2; InvGamma
        // prior: d/d ell of -(a+1) log(ell) - b/ell = -(a+1)/ell + b/ell^2.
        (*grad)[2] = arma::dot(resid, d_f_d_ell) / sigma2
                     - (ell_invG_a + 1.0) / ell + ell_invG_b / (ell * ell)
                     - (*grad)[0] * arma::dot(z % d_sqrt_spd_d_ell, phi_bar);

        // d/d sigma: likelihood -N/sigma + sum(resid^2)/sigma^3, Jeffreys
        // prior -1/sigma.
        (*grad)[3] = -static_cast<double>(N) / sigma
                     + arma::dot(resid, resid) / (sigma2 * sigma)
                     - 1.0 / sigma;

        // d/d z_m: lik part = sqrt_spd_m * sum_n resid_n * phi_{n,m} / sigma^2
        for (std::size_t m = 0; m < M; ++m) {
            double phi_resid = 0.0;
            for (std::size_t n = 0; n < N; ++n) {
                phi_resid += resid[n] * phi_flat[n + m * N];
            }
            (*grad)[4 + m] = sqrt_spd[m] * phi_resid / sigma2 - z[m]
                             - (*grad)[0] * sqrt_spd[m] * phi_bar[m];
        }
    }

    return lp;
}

}  // anonymous namespace

// ============================================================================
// Class
// ============================================================================

class HSGPRegression : public AI4BayesCode::kernel_control_mixin<HSGPRegression> {
    friend class AI4BayesCode::kernel_control_mixin<HSGPRegression>;
public:
    HSGPRegression(const arma::vec& y,
                   const arma::vec& x,
                   int M = 30,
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
          impl_(std::make_unique<composite_block>("HSGPRegression")),
          keep_history_(keep_history)
    {
        const std::size_t N = y.n_elem;
        if (x.n_elem != N) {
            ai4b::stop("HSGPRegression: x has length %d and y has length %d; "
                       "they must have the same length", (int)x.n_elem, (int)N);
        }
        if (M < 1) ai4b::stop("HSGPRegression: M must be >= 1 (got %d)", M);

        const std::size_t M_sz = static_cast<std::size_t>(M);

        // Domain half-width L = 1.5 * max(|x|) (edge margin guards basis at boundary).
        double L = 1.5 * arma::max(arma::abs(x));
        if (!(L > 0.0)) L = 1.0;

        // Eigenvalues lambda_m = (m * pi / (2 L))^2.
        arma::vec lambda(M_sz);
        for (std::size_t m = 0; m < M_sz; ++m) {
            const double w = (static_cast<double>(m + 1) * M_PI) / (2.0 * L);
            lambda[m] = w * w;
        }

        // Prior hyperparameters set from data scale.
        const double y_sd      = arma::stddev(y);
        const double amp_prior_sd = (y_sd > 0.0) ? y_sd : 1.0;
        const double x_range   = arma::max(x) - arma::min(x);
        const double ell_invG_a = 5.0;
        const double ell_invG_b = (x_range > 0.0) ? 0.25 * x_range : 1.0;

        // shared_data. L and lambda are fixed at construction; the basis
        // phi (N x M, col-major) is the "phi" refresher's value at x, L and
        // lambda (hsgp_basis).
        impl_->data().set("y",            y);
        impl_->data().set("x",            x);
        impl_->data().set("phi",          hsgp_basis(x, L, lambda));
        impl_->data().set("phi_bar",      hsgp_phi_bar(impl_->data().get("phi"), lambda.n_elem));
        impl_->data().set("lambda",       lambda);
        impl_->data().set("L",            arma::vec{L});
        impl_->data().set("M",            arma::vec{static_cast<double>(M_sz)});
        impl_->data().set("N",            arma::vec{static_cast<double>(N)});
        impl_->data().set("amp_prior_sd", arma::vec{amp_prior_sd});
        impl_->data().set("ell_invG_a",   arma::vec{ell_invG_a});
        impl_->data().set("ell_invG_b",   arma::vec{ell_invG_b});

        // Initial values (data-driven where possible, prior-mean otherwise),
        // on the natural scale:
        const double Intercept_init = arma::mean(y);
        const double amp_init       = 0.5 * amp_prior_sd;
        const double ell_init       = ell_invG_b / (ell_invG_a - 1.0);
        const double sigma_init     = 0.5 * amp_prior_sd;
        arma::vec z_init(M_sz, arma::fill::zeros);

        // Cache initial scalars in shared_data so get_history records them
        // with the right names. The joint block writes back the full
        // theta_cat under each sub-param name.
        impl_->data().set("Intercept", arma::vec{Intercept_init});
        impl_->data().set("Intercept_c", arma::vec{Intercept_init});   // f = 0 at z = 0
        impl_->data().set("amp",       arma::vec{amp_init});
        impl_->data().set("ell",       arma::vec{ell_init});
        impl_->data().set("sigma",     arma::vec{sigma_init});
        impl_->data().set("z",         z_init);

        // ====================================================================
        // ONE joint block: (Intercept, amp, ell, sigma, z[M]); amp, ell and
        // sigma are POSITIVE slices. Dense metric: Welford-pilot adapts the
        // (amp, ell, z, Intercept) covariance during the FIRST step() call.
        // ====================================================================
        joint_nuts_block_config cfg;
        cfg.name = "hsgp_joint";
        // Sampling note: the block samples Intercept_c = Intercept + mean_n f(x_n)
        // (Jacobian 1, the same posterior); Intercept and the near-constant first
        // basis function form a ridge that Intercept_c removes.
        cfg.sub_params.push_back({"Intercept_c", 1,  joint_constraint::REAL});
        cfg.sub_params.push_back({"amp",       1,    joint_constraint::POSITIVE});
        cfg.sub_params.push_back({"ell",       1,    joint_constraint::POSITIVE});
        cfg.sub_params.push_back({"sigma",     1,    joint_constraint::POSITIVE});
        cfg.sub_params.push_back({"z",         M_sz, joint_constraint::REAL});

        cfg.initial_cat = arma::vec(4 + M_sz);
        cfg.initial_cat[0] = Intercept_init;
        cfg.initial_cat[1] = amp_init;
        cfg.initial_cat[2] = ell_init;
        cfg.initial_cat[3] = sigma_init;
        for (std::size_t m = 0; m < M_sz; ++m) cfg.initial_cat[4 + m] = 0.0;

        cfg.log_density_grad      = &joint_log_density;
        const std::size_t d = 4 + M_sz;   // sum of the sub_param dims
        // Sampling note: reduced-rank basis smoother -- amp and ell are
        // correlated through the spectral density and amp with z through
        // f = sqrt_spd(amp, ell) * z, so the sampler uses a full covariance
        // metric from the first call.
        cfg.use_dense_metric         = true;
        cfg.dense_metric_pilot_iters = std::max<std::size_t>(2000, 100 * d);
        cfg.dense_metric_adapt_iters = 2000;
        cfg.n_warmup_first_call      = cfg.dense_metric_pilot_iters + 1000;
        // Sampling note: the step-size adaptation targets acceptance 0.95
        // instead of the default 0.55 (smaller steps, longer trajectories).
        // On the @example data (16 seed sets, 4 chains, 1000 + 2000), max rank
        // R-hat was >= 1.05 in 4 sets at 0.55 and 1 set at 0.95 when the block
        // sampled Intercept, and in 0 sets at 0.95 with Intercept_c.
        cfg.target_accept_rate       = 0.95;

        impl_->add_child(std::make_unique<joint_nuts_block>(std::move(cfg)));

        // Dependency DAG: the joint block reads fixed data + hyper-prior
        // scalars from shared_data. Sub-param keys are auto-included.
        impl_->data().declare_dependencies(
            "hsgp_joint", {"y", "phi", "lambda",
                           "amp_prior_sd", "ell_invG_a", "ell_invG_b"});

        // ---- Full predict-DAG: real posterior predictive ---------------
        // (Replaces the old stub predict_at that echoed the training y.)
        // Parameterization read verbatim from joint_log_density:
        //   phi[n + m*N] = sqrt(1/L) sin(sqrt(lambda_m) (x_n + L)) (len N*M)
        //   sqrt_spd_m = sqrt( amp^2 * sqrt(2pi) * ell *
        //                      exp(-0.5 * ell^2 * lambda_m) )   (len M)
        //   f_n  = sum_m (sqrt_spd_m * z_m) * phi[n + m*N]       (len N)
        //   mu   = Intercept + f                                (len N)
        //   y_rep ~ N(mu, sigma^2)                              (stoch)
        // sqrt_spd/f/mu kept current during sampling via
        // declare_invalidates (order sqrt_spd -> f -> mu); set_current
        // recomputes phi after an x write and sqrt_spd, f and mu after every
        // write that changes their inputs. predict_at installs x and the
        // values of Intercept, amp, ell, sigma and z (the current state, or
        // each stored draw), and Pass 1 recomputes phi, sqrt_spd, f and mu
        // from them.
        impl_->data().set("sqrt_spd", arma::vec(M_sz, arma::fill::zeros));
        impl_->data().set("f",        arma::vec(N,    arma::fill::zeros));
        impl_->data().set("mu",       arma::vec(N,    arma::fill::zeros));
        impl_->data().set("y_rep",    arma::vec(N,    arma::fill::zeros));

        impl_->data().register_refresher(
            "phi",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                return hsgp_basis(d.get("x"), d.get("L")[0], d.get("lambda"));
            });
        impl_->data().register_refresher(
            "sqrt_spd",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const double amp = d.get("amp")[0];
                const double ell = d.get("ell")[0];
                const arma::vec& lam = d.get("lambda");
                const double kSqrt2Pi = std::sqrt(2.0 * M_PI);
                arma::vec ss(lam.n_elem);
                for (std::size_t m = 0; m < lam.n_elem; ++m) {
                    const double sd_m = amp * amp * kSqrt2Pi * ell
                        * std::exp(-0.5 * ell * ell * lam[m]);
                    ss[m] = std::sqrt(sd_m);
                }
                return ss;
            });
        impl_->data().register_refresher(
            "Intercept",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                return arma::vec{d.get("Intercept_c")[0] -
                                 arma::dot(d.get("sqrt_spd") % d.get("z"), d.get("phi_bar"))};
            });
        impl_->data().register_refresher(
            "f",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& ss  = d.get("sqrt_spd");
                const arma::vec& z   = d.get("z");
                const arma::vec& phi = d.get("phi");   // (N*M) col-major
                const std::size_t M = ss.n_elem;
                const std::size_t Nn = phi.n_elem / M;
                arma::vec f(Nn, arma::fill::zeros);
                for (std::size_t m = 0; m < M; ++m) {
                    const double c = ss[m] * z[m];
                    for (std::size_t n = 0; n < Nn; ++n)
                        f[n] += c * phi[n + m * Nn];
                }
                return f;
            });
        impl_->data().register_refresher(
            "mu",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                return d.get("Intercept")[0] + d.get("f");
            });
        impl_->data().declare_invalidates("hsgp_joint",
                                          {"sqrt_spd", "Intercept", "f", "mu"});
        // set_current recomputes sqrt_spd, Intercept, f and mu after every write
        // that changes their inputs, also while hsgp_joint is frozen.
        impl_->data().declare_refreshed_after_set_current({"sqrt_spd", "Intercept", "f", "mu"});

        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d,
               std::mt19937_64& rng) {
                const arma::vec& mu = d.get("mu");
                const double sigma  = d.get("sigma")[0];
                std::normal_distribution<double> nd(0.0, 1.0);  // N(mean 0, SD 1), SD not variance; E[X] = 0
                arma::vec yr(mu.n_elem);
                for (std::size_t n = 0; n < mu.n_elem; ++n)
                    yr[n] = mu[n] + sigma * nd(rng);
                return yr;
            });

        // Predict DAG (full generative chain). The data input is x; phi is
        // its basis, recomputed by the "phi" refresher from x, L and lambda.
        impl_->data().declare_data_input("x");
        impl_->data().declare_predict_edges("x",        {"phi"});
        impl_->data().declare_predict_edges("L",        {"phi"});
        impl_->data().declare_predict_edges("lambda",   {"phi", "sqrt_spd"});
        impl_->data().declare_predict_edges("amp",      {"sqrt_spd"});
        impl_->data().declare_predict_edges("ell",      {"sqrt_spd"});
        impl_->data().declare_predict_edges("sqrt_spd", {"f", "Intercept"});
        impl_->data().declare_predict_edges("z",        {"f", "Intercept"});
        impl_->data().declare_predict_edges("Intercept_c", {"Intercept"});
        impl_->data().declare_predict_edges("phi_bar",  {"Intercept"});
        impl_->data().declare_predict_edges("phi",      {"f"});
        impl_->data().declare_predict_edges("f",        {"mu"});
        impl_->data().declare_predict_edges("Intercept",{"mu"});
        impl_->data().declare_predict_edges("mu",       {"y_rep"});
        impl_->data().declare_predict_edges("sigma",    {"y_rep"});

        // Generative-DAG context: amp ~ Half-Normal(0, amp_prior_sd);
        // ell ~ InverseGamma(ell_invG_a, ell_invG_b). Intercept ~ N(0,10)
        // and Jeffreys sigma are hardcoded (no slot).
        impl_->data().declare_context_edges("amp_prior_sd", {"amp"});
        impl_->data().declare_context_edges("ell_invG_a",   {"ell"});
        impl_->data().declare_context_edges("ell_invG_b",   {"ell"});

        // phi, sqrt_spd, f and mu of the initial state, so predict_at before
        // the first sweep draws y_rep around mu.
        impl_->data().refresh_all();

        N_ = N;
        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        if (n_steps < 0)
            ai4b::stop("HSGPRegression::step: n_steps must be >= 0 (got %d)", n_steps);
        // x written alone with a new N: y must follow with the same N.
        const std::size_t N_x = impl_->data().get("x").n_elem;
        const std::size_t N_y = impl_->data().get("y").n_elem;
        if (N_x != N_y)
            ai4b::stop("HSGPRegression::step: x has length %d and y has length "
                       "%d; write the other key with the same N first",
                       (int)N_x, (int)N_y);
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["Intercept"] = impl_->data().get("Intercept");     // derived
        out["Intercept_c"] = impl_->data().get("Intercept_c");
        out["amp"]       = impl_->data().get("amp");
        out["ell"]       = impl_->data().get("ell");
        out["sigma"]     = impl_->data().get("sigma");
        out["z"]         = impl_->data().get("z");
        return out;
    }

    // get_current(true): get_current() plus the DATA keys y and x (length N
    // each), the values last passed to the constructor or set_current.
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["y"] = impl_->data().get("y");
            out["x"] = impl_->data().get("x");
        }
        return out;
    }

    // set_current(params): the parameters Intercept, amp, ell, sigma (> 0)
    // and z (length M) are the state of the joint block; they are loaded into
    // the block, and the next sweep starts from them. The DATA keys are y and
    // x (length N each; |x| < L, the basis domain fixed at construction); an
    // x write recomputes phi, then f and mu. N is
    // dynamic: x may be written alone with a new N (y_rep is resized and the
    // stored draws are discarded), and y afterwards with that N; step()
    // raises while their lengths differ. Any other key is ignored with one
    // warning. Every key is checked before anything is written, so a call
    // that raises changes nothing; no history row is appended.
    void set_current(const AI4BayesCode::state_map& params) {
        // 1. Keys outside this list are ignored, with one warning.
        ai4b::warn_ignored_set_current_keys("HSGPRegression::set_current", params,
            {"Intercept_c", "amp", "ell", "sigma", "z",  // parameters
             "Intercept",                                // derived, written via Intercept_c
             "y", "x"});                                // DATA, constructor names
        auto& jblk = dynamic_cast<joint_nuts_block&>(impl_->child(0));
        const std::size_t M = impl_->data().get("lambda").n_elem;
        const auto end  = params.end();
        const auto it_y = params.find("y"), it_x = params.find("x");

        // 2. Validate every key; nothing is written before this block ends.
        arma::vec cat = jblk.current();   // [Intercept_c, amp, ell, sigma, z], natural scale
        bool touched = false;
        auto load = [&](const char* k, std::size_t off, std::size_t len, bool positive) {
            auto it = params.find(k);
            if (it == end) return;
            if (it->second.n_elem != len)
                ai4b::stop("HSGPRegression::set_current: %s has length %d, expected %d",
                           k, (int)it->second.n_elem, (int)len);
            for (std::size_t j = 0; j < len; ++j) {
                const double v = it->second[j];
                if (!std::isfinite(v) || (positive && !(v > 0.0)))
                    ai4b::stop("HSGPRegression::set_current: %s[%d] = %g; %s must be "
                               "finite%s", k, (int)j, v, k, positive ? " and > 0" : "");
            }
            cat.subvec(off, off + len - 1) = it->second;
            touched = true;
        };
        load("Intercept_c", 0, 1, false);
        load("amp",       1, 1, true);
        load("ell",       2, 1, true);
        load("sigma",     3, 1, true);
        load("z",         4, M, false);
        std::size_t N_new = N_;
        if (it_x != end) {
            if (it_x->second.n_elem == 0 || !it_x->second.is_finite())
                ai4b::stop("HSGPRegression::set_current: x has %d values; x must "
                           "hold at least one value, all finite",
                           (int)it_x->second.n_elem);
            const double L = impl_->data().get("L")[0];
            const double x_max = arma::max(arma::abs(it_x->second));
            if (x_max >= L)
                ai4b::stop("HSGPRegression::set_current: max |x| = %g is not inside "
                           "the basis domain (-L, L), L = %g fixed at construction; "
                           "construct a new model for these inputs", x_max, L);
            N_new = it_x->second.n_elem;
        }
        if (it_y != end && (it_y->second.n_elem != N_new || !it_y->second.is_finite()))
            ai4b::stop("HSGPRegression::set_current: y has length %d, N = %d (x %s); "
                       "y must have length N, all values finite",
                       (int)it_y->second.n_elem, (int)N_new,
                       it_x != end ? "in this call" : "currently stored");
        // A POSITIVE slice passes through log and exp in
        // joint_nuts_block::set_current, so values equal bit for bit to the
        // block's current ones are not loaded again.
        // Intercept = Intercept_c - mean_n f(x_n) is written through Intercept_c
        // when Intercept_c is not given in the same call.
        const auto it_I = params.find("Intercept");
        if (it_I != end && params.find("Intercept_c") == end) {
            if (it_I->second.n_elem != 1 || !std::isfinite(it_I->second[0]))
                ai4b::stop("HSGPRegression::set_current: Intercept must be one finite value");
            const arma::vec& lam = impl_->data().get("lambda");
            const arma::vec phi_bar = (it_x != end)
                ? hsgp_phi_bar(hsgp_basis(it_x->second, impl_->data().get("L")[0], lam), M)
                : arma::vec(impl_->data().get("phi_bar"));
            cat[0] = it_I->second[0] +
                     arma::dot(hsgp_sqrt_spd(cat[1], cat[2], lam) % cat.subvec(4, 4 + M - 1), phi_bar);
            touched = true;
        }
        const bool load_block = touched && !same_bits_(cat, jblk.current());

        // 3. Write every copy step() uses, then refresh the derived keys.
        if (it_x != end) {
            impl_->data().set("x", it_x->second);
            impl_->data().refresh_key("phi");
            impl_->data().set("phi_bar", hsgp_phi_bar(impl_->data().get("phi"), M));
            if (N_new != N_) {
                impl_->data().set("y_rep", arma::vec(N_new, arma::fill::zeros));
                impl_->data().set("N", arma::vec{static_cast<double>(N_new)});
                N_ = N_new;
                // Draws of another N are discarded: the mixin's clear_history().
                if (keep_history_) clear_history();
            }
        }
        if (it_y != end) impl_->data().set("y", it_y->second);
        if (load_block) {
            jblk.set_current(cat);
            // Writes the block's sub-parameters to the shared data and
            // recomputes sqrt_spd, f and mu from them, phi and lambda.
            impl_->sync_child(0);
        } else if (it_x != end) {
            impl_->data().refresh_derived_for("hsgp_joint");   // f, mu at the new phi
        }
    }

    // Posterior predictive through the predict DAG declared in the
    // constructor. new_data is empty or holds "x", the new inputs (N_new
    // finite values, |x| < L, the basis domain fixed at construction); every
    // other key -- also "phi", the data input of earlier
    // versions -- is ignored with one warning. phi is the basis at x with
    // the training L and lambda. Every output key is a matrix with one row
    // per draw.
    //
    //   History mode (keep_history TRUE, last_draw_only FALSE): for each
    //   stored draw d, x (new_data's, else the training x) and the values of
    //   Intercept, amp, ell, sigma and z in row d of get_history() are passed
    //   to impl_->predict_at, which computes
    //       phi = basis(x),
    //       sqrt_spd_m = sqrt(amp_d^2 sqrt(2 pi) ell_d exp(-ell_d^2 lambda_m / 2)),
    //       f = phi (sqrt_spd % z_d),  mu = Intercept_d + f,
    //       y_rep ~ N(mu, sigma_d^2)   (one draw from predict_rng_).
    //   Returns phi (n_draws x N*M), sqrt_spd (n_draws x M) and f, mu and
    //   y_rep, each n_draws x N.
    //
    //   Single-draw path (last_draw_only TRUE, or keep_history FALSE): the
    //   same impl_->predict_at call with the values of the current state;
    //   each key one row.
    /// predict_at(new_data) = predict_at(new_data, last_draw_only = false).
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    /// last_draw_only = true takes the single-draw path (the path taken when
    /// keep_history is false) and leaves the stored draws in place.
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data,
            bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        const auto& inputs = impl_->data().valid_predict_inputs();
        ai4b::warn_ignored_predict_keys("HSGPRegression::predict_at", new_data, inputs);

        // Data input x: the supplied value, else the training value. An
        // ignored key is not copied into data_in.
        block_context data_in;
        data_in["x"] = impl_->data().get("x");
        for (const auto& kv : new_data)
            if (inputs.count(kv.first)) data_in[kv.first] = kv.second;
        if (data_in["x"].n_elem == 0 || !data_in["x"].is_finite())
            ai4b::stop("HSGPRegression::predict_at: x has %d values; x must "
                       "hold at least one value, all finite",
                       (int)data_in["x"].n_elem);
        const double L = impl_->data().get("L")[0];
        const double x_max = arma::max(arma::abs(data_in["x"]));
        if (x_max >= L)
            ai4b::stop("HSGPRegression::predict_at: max |x| = %g is not inside "
                       "the basis domain (-L, L), L = %g fixed at construction",
                       x_max, L);

        // The sampled keys a refresher uses, installed per draw.
        static const char* const kParams[] = {"Intercept_c", "amp", "ell", "sigma", "z"};
        AI4BayesCode::history_map out;

        if (!use_history) {                            // one row, current state
            block_context replaced = data_in;
            for (const char* k : kParams) replaced[k] = impl_->data().get(k);
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History mode. Intercept, amp, ell, sigma and z are sub-parameters
        // of the joint block and declared sources of the predict DAG, so
        // impl_->predict_at accepts them as replaced values; x is passed for
        // every draw, so phi, f and mu are recomputed at it.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::uword n_draws = hist.at("Intercept_c").n_rows;
        for (const char* k : kParams)
            if (hist.at(k).n_rows != n_draws)
                ai4b::stop("HSGPRegression::predict_at: the stored draws of "
                           "Intercept_c, amp, ell, sigma and z differ in number");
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
    // get_history(): the block's draws (Intercept_c, amp, ell, sigma, z) plus
    // Intercept = Intercept_c - mean_n f(x_n) per draw, at the training x.
    AI4BayesCode::history_map get_history() const {
        AI4BayesCode::history_map h = impl_->get_history();
        const auto ic = h.find("Intercept_c");
        if (ic != h.end()) {
            const arma::mat& amp = h.at("amp");
            const arma::mat& ell = h.at("ell");
            const arma::mat& z   = h.at("z");
            const arma::vec& lam = impl_->data().get("lambda");
            const arma::vec& phi_bar = impl_->data().get("phi_bar");
            arma::mat I(ic->second.n_rows, 1);
            for (arma::uword d = 0; d < I.n_rows; ++d)
                I(d, 0) = ic->second(d, 0) - arma::dot(
                    hsgp_sqrt_spd(amp(d, 0), ell(d, 0), lam) % arma::vec(z.row(d).t()), phi_bar);
            h["Intercept"] = I;
        }
        return h;
    }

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

    std::mt19937_64 rng_;
    mutable std::mt19937_64 predict_rng_;   // predict_at() const advances it
    mutable std::mt19937_64 readapt_rng_; // readapt_NUTS() advances it (7th method)
    std::unique_ptr<composite_block> impl_;
    bool keep_history_ = false;
    std::size_t N_ = 0;                   // current N = length of x (and y)
};

// ============================================================================
// Bindings
// ============================================================================

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(HSGPRegression_module) {
    Rcpp::class_<HSGPRegression>("HSGPRegression")
        .constructor<arma::vec, arma::vec, int, int, bool>(
            "1-D Hilbert-space GP regression (canonical reduced-rank GP).\n"
            "Args: y (N), x (N), M (basis count, default 30), rng_seed, keep_history.")
        .method("step", (void (HSGPRegression::*)())    &HSGPRegression::step, "Run one sweep.")
        .method("step", (void (HSGPRegression::*)(int)) &HSGPRegression::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(HSGPRegression)
        .method("set_current", &HSGPRegression::set_current,
                "set_current(params): any subset of these keys. Parameters (loaded "
                "into the joint block, natural scale): Intercept_c (Intercept + mean f at the training x), amp (> 0), ell (> 0), "
                "sigma (> 0), z (length M). DATA (constructor names): y and x, plain "
                "vectors of length N, with |x| < L (the basis domain, L = 1.5 max |x| "
                "of the constructor's x, or 1 if that is 0; else an error); an x write "
                "recomputes phi, f and mu with the L and lambda fixed at construction. "
                "N is dynamic and x leads: x may be "
                "written alone with a new N (y_rep is resized and the stored draws are "
                "discarded), then y with that N; step() raises while their lengths "
                "differ. No read-only keys; M and the prior hyperparameters are fixed "
                "at construction. Any other key is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (HSGPRegression::*)(const AI4BayesCode::state_map&) const)
                    &HSGPRegression::predict_at,
                "predict_at(new_data), new_data = list() or list(x = <N_new inputs>): "
                "phi (the basis at x, N_new*M values), sqrt_spd, Intercept, f, mu and y_rep, one row "
                "per stored draw (keep_history = TRUE) or one row from the current state "
                "(keep_history = FALSE); list() predicts at the training x. x must be "
                "finite with |x| < L (the basis domain fixed at construction), else an "
                "error. Any other key, also phi (the data input of earlier versions), "
                "is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (HSGPRegression::*)(const AI4BayesCode::state_map&, bool) const)
                    &HSGPRegression::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",     &HSGPRegression::get_dag)
        .method("get_history", &HSGPRegression::get_history)
        AI4BAYESCODE_BIND_READAPT_NUTS(HSGPRegression)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(HSGPRegression);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"

PYBIND11_MODULE(HSGPRegression, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<HSGPRegression>(m, "HSGPRegression")
        .def(pybind11::init<arma::vec, arma::vec, int, int, bool>(),
             pybind11::arg("y"), pybind11::arg("x"), pybind11::arg("M") = 30,
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false,
             "1-D HSGP regression (reduced-rank GP).")
        .def("step", (void (HSGPRegression::*)())    &HSGPRegression::step, "Run one sweep.")
        .def("step", (void (HSGPRegression::*)(int)) &HSGPRegression::step,
             pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(HSGPRegression)
        .def("set_current", &HSGPRegression::set_current,
             pybind11::arg("params"),
             "set_current(params): any subset of these keys. Parameters (loaded "
             "into the joint block, natural scale): Intercept_c (Intercept + mean f at the training x), amp (> 0), ell (> 0), "
             "sigma (> 0), z (length M). DATA (constructor names): y and x, 1-D "
             "arrays of length N, with |x| < L (the basis domain, L = 1.5 max |x| of "
             "the constructor's x, or 1 if that is 0; else an error); an x write "
             "recomputes phi, f and mu with the L and lambda fixed at construction. "
             "N is dynamic and x leads: x may be "
             "written alone with a new N (y_rep is resized and the stored draws are "
             "discarded), then y with that N; step() raises while their lengths "
             "differ. No read-only keys; M and the prior hyperparameters are fixed "
             "at construction. Any other key is ignored with one warning.")
        .def("predict_at",
             (AI4BayesCode::history_map (HSGPRegression::*)(const AI4BayesCode::state_map&, bool) const)
                 &HSGPRegression::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false,
             "predict_at(new_data, last_draw_only=False), new_data = {} or "
             "{'x': <N_new inputs>}: phi (the basis at x, N_new*M values), sqrt_spd, "
             "f, mu and y_rep, one row per stored draw (keep_history=True and "
             "last_draw_only=False), else one row from the current state; {} "
             "predicts at the training x. x must be finite with |x| < L (the basis "
             "domain fixed at construction), else an error. Any other key, also "
             "'phi' (the data input of earlier versions), is ignored with one warning.")
        .def("get_dag",     &HSGPRegression::get_dag)
        .def("get_history", &HSGPRegression::get_history)
        AI4BAYESCODE_PYBIND_READAPT_NUTS(HSGPRegression)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(HSGPRegression);
}
#endif

#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
// ============================================================================
// Standalone demo
// ============================================================================
//
//  Simulate 1-D data from a KNOWN smooth function g(x) = 1.5*sin(2x) + 0.3*x
//  plus Gaussian noise. Fit the HSGP block, then compute the posterior-mean
//  fit mu_hat(x_n) by averaging the (Intercept + f) curve over posterior
//  draws. The in-sample fit is reconstructed in-place from each draw's
//  parameters using the SAME HSGP basis/spectral-density formulas the model
//  uses (L = 1.5*max|x|, lambda_m = (m*pi/2L)^2, phi_m, spd_m). Compare
//  against a NAIVE intercept-only baseline (predict mean(y) everywhere). The
//  HSGP must explain a large share of the signal variance to PASS.
// ============================================================================

int main() {
    const std::size_t N = 80;
    const int         M = 25;
    const std::size_t M_sz = static_cast<std::size_t>(M);
    const double      sigma_true = 0.4;

    // ---- simulate from a known smooth truth ----
    auto g_true = [](double x) { return 1.5 * std::sin(2.0 * x) + 0.3 * x; };

    std::mt19937_64 sim_rng(20240601ULL);
    std::uniform_real_distribution<double> x_gen(-3.0, 3.0);       // U(-3, 3); E[X] = 0
    std::normal_distribution<double>       noise(0.0, sigma_true); // N(mean 0, SD sigma_true), SD not variance; E[X] = 0

    arma::vec x(N), y(N), g(N);
    for (std::size_t n = 0; n < N; ++n) {
        x[n] = x_gen(sim_rng);
        g[n] = g_true(x[n]);
        y[n] = g[n] + noise(sim_rng);
    }

    // ---- precompute the HSGP basis EXACTLY as the model does (so the
    //      reconstructed in-sample fit matches the block's internal f). ----
    double L = 1.5 * arma::max(arma::abs(x));
    if (!(L > 0.0)) L = 1.0;
    arma::vec lambda(M_sz);
    for (std::size_t m = 0; m < M_sz; ++m) {
        const double w = (static_cast<double>(m + 1) * M_PI) / (2.0 * L);
        lambda[m] = w * w;
    }
    arma::vec phi_flat(N * M_sz);          // col-major: phi[n + m*N]
    const double sqrt_inv_L = std::sqrt(1.0 / L);
    for (std::size_t m = 0; m < M_sz; ++m) {
        const double w = std::sqrt(lambda[m]);
        for (std::size_t n = 0; n < N; ++n)
            phi_flat[n + m * N] = sqrt_inv_L * std::sin(w * (x[n] + L));
    }
    const double kSqrt2Pi = std::sqrt(2.0 * M_PI);

    // ---- fit ----
    HSGPRegression model(y, x, M, /*rng_seed=*/7, /*keep_history=*/false);
    model.step(800);   // warmup (first call runs the dense-metric pilot)

    // Posterior-mean fit: accumulate the in-sample mu(x_n) = Intercept + f(x_n)
    // curve over draws, reconstructing f from each draw's (amp, ell, z).
    const int    n_draws = 1500;
    arma::vec    mu_hat(N, arma::fill::zeros);
    double       sigma_bar = 0.0, amp_bar = 0.0, ell_bar = 0.0;
    for (int s = 0; s < n_draws; ++s) {
        model.step(1);
        const auto cur = model.get_current();
        const double Intercept = cur.at("Intercept")[0];
        const double amp       = cur.at("amp")[0];
        const double ell       = cur.at("ell")[0];
        const arma::vec& z     = cur.at("z");

        // spd_m -> sqrt_spd_m, then f_n = sum_m sqrt_spd_m * z_m * phi_{n,m}.
        for (std::size_t n = 0; n < N; ++n) {
            double f_n = 0.0;
            for (std::size_t m = 0; m < M_sz; ++m) {
                const double sd_m = amp * amp * kSqrt2Pi * ell
                                    * std::exp(-0.5 * ell * ell * lambda[m]);
                f_n += std::sqrt(sd_m) * z[m] * phi_flat[n + m * N];
            }
            mu_hat[n] += Intercept + f_n;
        }
        sigma_bar += cur.at("sigma")[0];
        amp_bar   += amp;
        ell_bar   += ell;
    }
    mu_hat    /= static_cast<double>(n_draws);
    sigma_bar /= static_cast<double>(n_draws);
    amp_bar   /= static_cast<double>(n_draws);
    ell_bar   /= static_cast<double>(n_draws);

    // ---- evaluate recovery against the noise-free truth g(x) ----
    const double y_mean = arma::mean(y);
    double sse_model = 0.0, sse_naive = 0.0, sst = 0.0;
    for (std::size_t n = 0; n < N; ++n) {
        const double d_model = mu_hat[n] - g[n];   // fit vs noise-free truth
        const double d_naive = y_mean   - g[n];    // intercept-only baseline
        sse_model += d_model * d_model;
        sse_naive += d_naive * d_naive;
        sst       += (g[n] - arma::mean(g)) * (g[n] - arma::mean(g));
    }
    const double rmse_model = std::sqrt(sse_model / static_cast<double>(N));
    const double rmse_naive = std::sqrt(sse_naive / static_cast<double>(N));
    // R^2 of the HSGP fit against the true signal.
    const double r2 = 1.0 - sse_model / sst;

    std::printf("HSGPRegression demo (N=%zu, M=%d):\n", N, M);
    std::printf("  posterior-mean hyperparams: amp=%.3f  ell=%.3f  "
                "sigma=%.3f (truth %.2f)\n",
                amp_bar, ell_bar, sigma_bar, sigma_true);
    std::printf("  RMSE vs true signal: HSGP=%.3f  naive(mean-y)=%.3f\n",
                rmse_model, rmse_naive);
    std::printf("  HSGP R^2 vs true signal = %.3f\n", r2);

    // PASS: the HSGP fit must (a) explain most of the signal variance and
    // (b) beat the naive intercept-only baseline by a clear margin, with a
    // recovered noise scale near the truth.
    const bool ok = (r2 > 0.85) &&
                    (rmse_model < 0.5 * rmse_naive) &&
                    (std::abs(sigma_bar - sigma_true) < 0.2);
    std::printf("%s\n",
                ok ? "[demo PASS] HSGP recovers the smooth signal"
                   : "[demo FAIL] HSGP did not recover the signal");
    return ok ? 0 : 1;
}
#endif
