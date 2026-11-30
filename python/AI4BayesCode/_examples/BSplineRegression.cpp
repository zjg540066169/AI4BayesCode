// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  BSplineRegression.cpp
//
//  REFERENCE TEMPLATE for Bayesian penalized B-spline regression with
//  Gaussian observations. This is the canonical "smoothing spline /
//  P-spline" pattern used by brms, mgcv, and Wood 2017 Sec.5.2.
//
//  Why an example
//  --------------
//  Without the joint dense-metric pattern, agents writing penalized
//  splines hit two pathologies:
//   1. (Intercept, b_smooth) RIDGE: the Intercept and the basis-coefficient
//      mean are confounded; identity-metric NUTS step size shrinks to the
//      narrow ridge direction and ESS collapses 100x.
//   2. (sds, zs) FUNNEL: smoothing scale times non-centered z is the
//      classic Neal funnel; identity-metric NUTS misses the wide-zs /
//      small-sds part of posterior mass.
//
//  Architectural choices DEMONSTRATED here (must transfer)
//  -------------------------------------------------------
//   1. EVERY positive scalar (sds, sigma) is a POSITIVE slice of the
//      `joint_nuts_block`: the block samples log(sds), log(sigma) and the
//      dense-metric pilot runs on that unconstrained vector.
//   2. ALL parameters in ONE `joint_nuts_block` with `use_dense_metric
//      = true`. The Welford pilot covariance learns the (Intercept, b_smooth)
//      ridge AND the (sds, zs) funnel in a single warmup phase.
//   3. The log-density is written on the natural scale and contains no
//      log|J| term: the block adds log|J| = log(sds) + log(sigma) for the
//      POSITIVE slices.
//
//  Model
//  -----
//      y_n              ~ Normal(Intercept + Bsp_n . s,  sigma)        n=1..N
//      s_k              = sds * z_k                       (non-centered,
//                                                          k = 1..K_s)
//      z_k              ~ Normal(0, 1)
//      Intercept        ~ Normal(0, 10)
//      sds              ~ Half-Normal(0, sd(y))            (smoothing scale)
//      sigma (residual) ~ Jeffreys: p(sigma) oc 1/sigma
//
//  Bsp is a precomputed basis matrix (N x K_s). Caller supplies it via the
//  constructor. K_s is the smoothing-spline dimension (e.g. 8-20). See
//  the smoke test for a synthetic generator (truncated power basis on an
//  evenly-spaced knot grid).
//
//  Block decomposition
//  -------------------
//   ONE `joint_nuts_block` with sub-params (natural scale):
//      (Intercept REAL, sds POSITIVE, sigma POSITIVE, z[K_s] REAL)
//   total dim = 3 + K_s, dense metric.
//
//  Synthetic test fixture (1-D, generic)
//  -------------------------------------
//   x in [0, 1], N=100, K_s=10, y = smooth(x) + N(0, 0.3) where
//   smooth(x) = 0.4*sin(8*x) + 0.2*x^2. Generic synthetic, no applied
//   domain.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("BSplineRegression")
//   set.seed(123); N <- 100L; K_s <- 10L                       # data + basis dim
//   x <- (0:(N-1))/(N-1); knots <- (1:K_s)/(K_s+1)             # grid + interior knots
//   Bsp <- outer(x, knots, function(a,b) pmax(a-b, 0))         # truncated-power basis (N x K_s)
//   y <- 0.4*sin(8*x) + 0.2*x^2 + rnorm(N, 0, 0.3)             # smooth(x) + N(mean 0, SD 0.3) noise, E = 0
//   x_test <- runif(5); Bsp_test <- outer(x_test, knots, function(a,b) pmax(a-b, 0))  # 5 new x, U(0, 1), E[x] = 0.5; basis there
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(BSplineRegression, y, Bsp, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, list(Bsp = Bsp_test), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                                   # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(BSplineRegression, y, Bsp, rng_seed = 7L, keep_history = TRUE)   # y, basis, seed, keep_history
//   m$step(2500); str(m$get_current())
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(123); N, K_s = 100, 10
//   x = np.arange(N)/(N-1); knots = (np.arange(1,K_s+1))/(K_s+1)
//   Bsp = np.maximum(x[:,None] - knots[None,:], 0.0)           # truncated-power basis (N x K_s)
//   y = 0.4*np.sin(8*x) + 0.2*x**2 + rng.normal(0, 0.3, N)     # smooth(x) + N(mean 0, SD 0.3) noise, E = 0
//   x_test = rng.uniform(size=5); Bsp_test = np.maximum(x_test[:,None] - knots[None,:], 0.0)  # 5 new x, U(0, 1), E[x] = 0.5; basis there
//   Mod = AI4BayesCode.example("BSplineRegression")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.BSplineRegression(y, Bsp, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, {"Bsp": Bsp_test}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                                # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.BSplineRegression(y, Bsp, rng_seed=7, keep_history=True); m.step(2500); print(m.get_current())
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

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

// Joint log-density on the NATURAL scale.
// theta_cat layout: (Intercept, sds, sigma, z[K_s]); sds and sigma are
// POSITIVE slices. The block samples (Intercept, log sds, log sigma, z), adds
// log|J| = log(sds) + log(sigma) and applies the chain rule to the gradient;
// this function adds no Jacobian term and returns d lp / d(natural value).
double joint_log_density(const arma::vec& theta_cat,
                         const block_context& ctx,
                         arma::vec* grad) {
    const arma::vec& y           = ctx.at("y");
    const arma::vec& Bsp_flat    = ctx.at("Bsp");      // (N*K_s) col-major
    const double     sds_prior_sd = ctx.at("sds_prior_sd")[0];

    const std::size_t N   = y.n_elem;
    const std::size_t K_s = (N > 0) ? Bsp_flat.n_elem / N : 0;

    if (N == 0 || Bsp_flat.n_elem != N * K_s || theta_cat.n_elem != 3 + K_s) {
        ai4b::stop("BSplineRegression: log-density input has %d values (expected "
                   "3 + K_s = %d), y %d values and Bsp %d values (expected N * K_s)",
                   (int)theta_cat.n_elem, (int)(3 + K_s), (int)N,
                   (int)Bsp_flat.n_elem);
    }

    const double Intercept = theta_cat[0];
    const double sds       = theta_cat[1];
    const double sigma     = theta_cat[2];
    if (!(sds > 0.0 && sigma > 0.0 && std::isfinite(sds) && std::isfinite(sigma))) {
        return -std::numeric_limits<double>::infinity();
    }
    const double log_sigma = std::log(sigma);
    const arma::vec z      = theta_cat.subvec(3, 3 + K_s - 1);  // (K_s)

    // s = sds * z; f_n = sum_k Bsp_{n,k} * s_k = sds * sum_k Bsp_{n,k} z_k.
    arma::vec f(N, arma::fill::zeros);
    for (std::size_t k = 0; k < K_s; ++k) {
        const double sk = sds * z[k];
        for (std::size_t n = 0; n < N; ++n) {
            f[n] += sk * Bsp_flat[n + k * N];
        }
    }

    arma::vec resid = y - Intercept - f;
    const double sigma2 = sigma * sigma;

    // log lik
    double lp = -0.5 * static_cast<double>(N) * std::log(kTwoPi)
                - static_cast<double>(N) * log_sigma
                - 0.5 * arma::dot(resid, resid) / sigma2;

    // priors
    constexpr double intercept_var = 100.0;  // Normal(0, 10)
    lp -= 0.5 * Intercept * Intercept / intercept_var;

    // sds ~ Half-Normal(0, sds_prior_sd)
    const double sds_var = sds_prior_sd * sds_prior_sd;
    lp += -0.5 * sds * sds / sds_var;

    // sigma ~ Jeffreys: p(sigma) oc 1/sigma (improper), log p = -log(sigma).
    lp -= log_sigma;

    // z ~ Normal(0, 1)
    lp -= 0.5 * arma::dot(z, z);

    if (!std::isfinite(lp)) return -std::numeric_limits<double>::infinity();

    if (grad) {
        grad->set_size(3 + K_s);

        // d log_lik / d Intercept = sum(resid)/sigma^2; prior = -Intercept/var
        (*grad)[0] = arma::sum(resid) / sigma2 - Intercept / intercept_var;

        // d f / d sds = f / sds (since f oc sds). Likelihood:
        //   d log_lik / d sds = sum(resid * f) / (sds sigma^2).
        // Prior: -0.5 sds^2 / sds_var  ->  d/d sds = -sds/var.
        (*grad)[1] = arma::dot(resid, f) / (sigma2 * sds)
                     - sds / sds_var;

        // d log_lik / d sigma = -N/sigma + sum(resid^2) / sigma^3; Jeffreys
        // prior: -1/sigma.
        (*grad)[2] = -static_cast<double>(N) / sigma
                     + arma::dot(resid, resid) / (sigma2 * sigma)
                     - 1.0 / sigma;

        // d f_n / d z_k = sds * Bsp_{n,k}.
        // d log_lik / d z_k = sds * sum_n resid_n * Bsp_{n,k} / sigma^2.
        // Prior: -z_k.
        for (std::size_t k = 0; k < K_s; ++k) {
            double dot_phi_resid = 0.0;
            for (std::size_t n = 0; n < N; ++n) {
                dot_phi_resid += resid[n] * Bsp_flat[n + k * N];
            }
            (*grad)[3 + k] = sds * dot_phi_resid / sigma2 - z[k];
        }
    }

    return lp;
}

}  // anonymous namespace

class BSplineRegression : public AI4BayesCode::kernel_control_mixin<BSplineRegression> {
    friend class AI4BayesCode::kernel_control_mixin<BSplineRegression>;
public:
    BSplineRegression(const arma::vec& y,
                      const arma::mat& Bsp,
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
          impl_(std::make_unique<composite_block>("BSplineRegression")),
          keep_history_(keep_history)
    {
        const std::size_t N   = y.n_elem;
        const std::size_t K_s = Bsp.n_cols;
        if (Bsp.n_rows != N) {
            ai4b::stop("BSplineRegression: Bsp has %d rows and y has length %d; "
                       "they must be equal", (int)Bsp.n_rows, (int)N);
        }
        if (K_s < 1) ai4b::stop("BSplineRegression: Bsp must have >= 1 column (K_s)");

        // Flatten Bsp column-major.
        arma::vec Bsp_flat = arma::vectorise(Bsp);

        const double y_sd        = arma::stddev(y);
        const double sds_prior_sd = (y_sd > 0.0) ? y_sd : 1.0;

        // shared_data
        impl_->data().set("y",            y);
        impl_->data().set("Bsp",     Bsp_flat);
        impl_->data().set("N",            arma::vec{static_cast<double>(N)});
        impl_->data().set("K_s",          arma::vec{static_cast<double>(K_s)});
        impl_->data().set("sds_prior_sd", arma::vec{sds_prior_sd});

        // Initial values on the natural scale.
        const double Intercept_init = arma::mean(y);
        const double sds_init       = 0.5 * sds_prior_sd;
        const double sigma_init     = 0.5 * sds_prior_sd;
        arma::vec z_init(K_s, arma::fill::zeros);

        impl_->data().set("Intercept", arma::vec{Intercept_init});
        impl_->data().set("sds",       arma::vec{sds_init});
        impl_->data().set("sigma",     arma::vec{sigma_init});
        impl_->data().set("z",         z_init);

        // ONE joint block; sds and sigma are POSITIVE slices.
        joint_nuts_block_config cfg;
        cfg.name = "bspline_joint";
        cfg.sub_params.push_back({"Intercept", 1,   joint_constraint::REAL});
        cfg.sub_params.push_back({"sds",       1,   joint_constraint::POSITIVE});
        cfg.sub_params.push_back({"sigma",     1,   joint_constraint::POSITIVE});
        cfg.sub_params.push_back({"z",         K_s, joint_constraint::REAL});

        cfg.initial_cat = arma::vec(3 + K_s);
        cfg.initial_cat[0] = Intercept_init;
        cfg.initial_cat[1] = sds_init;
        cfg.initial_cat[2] = sigma_init;
        for (std::size_t k = 0; k < K_s; ++k) cfg.initial_cat[3 + k] = 0.0;

        cfg.log_density_grad    = &joint_log_density;
        const std::size_t d = 3 + K_s;   // sum of the sub_param dims
        // Sampling note: reduced-rank basis smoother -- the overlapping basis
        // columns correlate the coefficients z with each other and with the
        // Intercept, and sds with z through s = sds * z, so the sampler uses a
        // full covariance metric from the first call.
        cfg.use_dense_metric         = true;
        cfg.dense_metric_pilot_iters = std::max<std::size_t>(2000, 100 * d);
        cfg.dense_metric_adapt_iters = 2000;
        cfg.n_warmup_first_call      = cfg.dense_metric_pilot_iters + 1000;

        impl_->add_child(std::make_unique<joint_nuts_block>(std::move(cfg)));

        impl_->data().declare_dependencies(
            "bspline_joint", {"y", "Bsp", "sds_prior_sd"});

        // ---- Full predict-DAG: real posterior predictive ---------------
        // (Replaces the old stub predict_at that echoed the training y.)
        // Generative chain (parameterization read verbatim from
        // joint_log_density):
        //   s   = sds * z                          (basis coefficients)
        //   f_n = sum_k Bsp[n,k] * s_k             (spline contribution)
        //   mu  = Intercept + f                    (fitted mean)
        //   y_rep ~ N(mu, sigma^2)                 (stochastic)
        // s/f/mu kept current during sampling via declare_invalidates
        // (order: s -> f -> mu); set_current recomputes them after every
        // write that changes their inputs. predict_at installs Bsp and the
        // values of Intercept, sds, sigma and z (the current state, or each
        // stored draw), and Pass 1 recomputes s, f and mu from them.
        impl_->data().set("s",     arma::vec(K_s, arma::fill::zeros));
        impl_->data().set("f",     arma::vec(N,   arma::fill::zeros));
        impl_->data().set("mu",    arma::vec(N,   arma::fill::zeros));
        impl_->data().set("y_rep", arma::vec(N,   arma::fill::zeros));

        impl_->data().register_refresher(
            "s",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const double sds = d.get("sds")[0];
                const arma::vec& z = d.get("z");
                return sds * z;
            });
        impl_->data().register_refresher(
            "f",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& Bsp_flat = d.get("Bsp");
                const arma::vec& s        = d.get("s");
                const std::size_t K = s.n_elem;
                const std::size_t Nn = Bsp_flat.n_elem / K;
                arma::vec f(Nn, arma::fill::zeros);
                for (std::size_t k = 0; k < K; ++k) {
                    const double sk = s[k];
                    for (std::size_t n = 0; n < Nn; ++n)
                        f[n] += sk * Bsp_flat[n + k * Nn];
                }
                return f;
            });
        impl_->data().register_refresher(
            "mu",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                return d.get("Intercept")[0] + d.get("f");
            });
        impl_->data().declare_invalidates("bspline_joint",
                                          {"s", "f", "mu"});
        // set_current recomputes s, f and mu after every write that changes
        // their inputs, also while bspline_joint is frozen.
        impl_->data().declare_refreshed_after_set_current({"s", "f", "mu"});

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

        // Predict DAG (full generative chain). "Bsp" is the
        // PRECOMPUTED basis at (new) x supplied R-side (Q3=A).
        impl_->data().declare_data_input("Bsp");
        impl_->data().declare_predict_edges("sds",      {"s"});
        impl_->data().declare_predict_edges("z",        {"s"});
        impl_->data().declare_predict_edges("s",        {"f"});
        impl_->data().declare_predict_edges("Bsp", {"f"});
        impl_->data().declare_predict_edges("f",        {"mu"});
        impl_->data().declare_predict_edges("Intercept",{"mu"});
        impl_->data().declare_predict_edges("mu",       {"y_rep"});
        impl_->data().declare_predict_edges("sigma",    {"y_rep"});

        // Generative-DAG context: sds ~ Half-Normal(0, sds_prior_sd);
        // Intercept ~ N(0,10) and Jeffreys sigma are hardcoded (no
        // slot).
        impl_->data().declare_context_edges("sds_prior_sd", {"sds"});

        // s, f and mu of the initial state, so predict_at before the first
        // sweep draws y_rep around mu.
        impl_->data().refresh_all();

        N_ = N; K_s_ = K_s;
        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        if (n_steps < 0)
            ai4b::stop("BSplineRegression::step: n_steps must be >= 0 (got %d)", n_steps);
        // Bsp written alone with a new N: y must follow with the same N.
        const std::size_t N_B = impl_->data().get("Bsp").n_elem / K_s_;
        const std::size_t N_y = impl_->data().get("y").n_elem;
        if (N_B != N_y)
            ai4b::stop("BSplineRegression::step: Bsp has %d rows and y has length "
                       "%d; write the other key with the same N first",
                       (int)N_B, (int)N_y);
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["Intercept"] = impl_->data().get("Intercept");
        out["sds"]       = impl_->data().get("sds");
        out["sigma"]     = impl_->data().get("sigma");
        out["z"]         = impl_->data().get("z");
        return out;
    }

    // get_current(true): get_current() plus the DATA keys y (length N) and
    // Bsp (N x K_s, flattened column-major), the values last passed to the
    // constructor or set_current.
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["y"]   = impl_->data().get("y");
            out["Bsp"] = impl_->data().get("Bsp");
        }
        return out;
    }

    // set_current(params): the parameters Intercept, sds (> 0), sigma (> 0)
    // and z (length K_s) are the state of the joint block; they are loaded
    // into the block, and the next sweep starts from them. The DATA keys are
    // y (length N) and Bsp (N x K_s, flattened column-major); a Bsp write
    // recomputes f and mu. N is dynamic: Bsp may be written alone with a new
    // N (y_rep is resized and the stored draws are discarded), and y
    // afterwards with that N; step() raises while their lengths differ. K_s
    // is fixed: a Bsp length that is not a positive multiple of K_s raises.
    // Any other key is ignored with one warning. Every key is checked before
    // anything is written, so a call that raises changes nothing; no history
    // row is appended.
    void set_current(const AI4BayesCode::state_map& params) {
        // 1. Keys outside this list are ignored, with one warning.
        ai4b::warn_ignored_set_current_keys("BSplineRegression::set_current", params,
            {"Intercept", "sds", "sigma", "z",   // parameters
             "y", "Bsp"});                       // DATA, constructor names
        auto& jblk = dynamic_cast<joint_nuts_block&>(impl_->child(0));
        const auto end   = params.end();
        const auto it_y  = params.find("y"), it_B = params.find("Bsp");

        // 2. Validate every key; nothing is written before this block ends.
        arma::vec cat = jblk.current();   // [Intercept, sds, sigma, z], natural scale
        bool touched = false;
        auto load = [&](const char* k, std::size_t off, std::size_t len, bool positive) {
            auto it = params.find(k);
            if (it == end) return;
            if (it->second.n_elem != len)
                ai4b::stop("BSplineRegression::set_current: %s has length %d, expected %d",
                           k, (int)it->second.n_elem, (int)len);
            for (std::size_t j = 0; j < len; ++j) {
                const double v = it->second[j];
                if (!std::isfinite(v) || (positive && !(v > 0.0)))
                    ai4b::stop("BSplineRegression::set_current: %s[%d] = %g; %s must "
                               "be finite%s", k, (int)j, v, k, positive ? " and > 0" : "");
            }
            cat.subvec(off, off + len - 1) = it->second;
            touched = true;
        };
        load("Intercept", 0, 1,    false);
        load("sds",       1, 1,    true);
        load("sigma",     2, 1,    true);
        load("z",         3, K_s_, false);
        std::size_t N_new = N_;
        if (it_B != end) {
            const arma::vec& B = it_B->second;
            if (B.n_elem == 0 || B.n_elem % K_s_ != 0)
                ai4b::stop("BSplineRegression::set_current: Bsp has %d values, not a "
                           "positive multiple of K_s = %d; construct a new model to "
                           "change K_s", (int)B.n_elem, (int)K_s_);
            if (!B.is_finite())
                ai4b::stop("BSplineRegression::set_current: Bsp must be finite");
            N_new = B.n_elem / K_s_;
        }
        if (it_y != end && (it_y->second.n_elem != N_new || !it_y->second.is_finite()))
            ai4b::stop("BSplineRegression::set_current: y has length %d, N = %d (Bsp "
                       "%s); y must have length N, all values finite",
                       (int)it_y->second.n_elem, (int)N_new,
                       it_B != end ? "in this call" : "currently stored");
        // A POSITIVE slice passes through log and exp in
        // joint_nuts_block::set_current, so values equal bit for bit to the
        // block's current ones are not loaded again.
        const bool load_block = touched && !same_bits_(cat, jblk.current());

        // 3. Write every copy step() uses, then refresh the derived keys.
        if (it_B != end) {
            impl_->data().set("Bsp", it_B->second);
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
            // recomputes s, f and mu from them and Bsp.
            impl_->sync_child(0);
        } else if (it_B != end) {
            impl_->data().refresh_derived_for("bspline_joint");   // f, mu at the new Bsp
        }
    }

    // Posterior predictive through the predict DAG declared in the
    // constructor. new_data is empty or holds "Bsp", the basis evaluated at
    // new x as N_new*K_s values: the column-major vectorisation of the
    // N_new x K_s basis (R also accepts the matrix itself); every other key
    // is ignored with one warning. Every output key is a matrix with one row
    // per draw.
    //
    //   History mode (keep_history TRUE, last_draw_only FALSE): for each
    //   stored draw d, Bsp (new_data's, else the training Bsp) and the
    //   values of Intercept, sds, sigma and z in row d of get_history() are
    //   passed to impl_->predict_at, which computes
    //       s = sds_d z_d,  f = Bsp s,  mu = Intercept_d + f,
    //       y_rep ~ N(mu, sigma_d^2)   (one draw from predict_rng_).
    //   Returns s (n_draws x K_s) and f, mu and y_rep, each n_draws x N.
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
        ai4b::warn_ignored_predict_keys("BSplineRegression::predict_at", new_data, inputs);

        // Data input Bsp: the supplied value, else the training value. An
        // ignored key is not copied into data_in.
        block_context data_in;
        data_in["Bsp"] = impl_->data().get("Bsp");
        for (const auto& kv : new_data)
            if (inputs.count(kv.first)) data_in[kv.first] = kv.second;
        if (data_in["Bsp"].n_elem == 0 || data_in["Bsp"].n_elem % K_s_ != 0)
            ai4b::stop("BSplineRegression::predict_at: Bsp has %d values, not a "
                       "positive multiple of K_s = %d (pass vectorise(Bsp_new), "
                       "N_new*K_s col-major)", (int)data_in["Bsp"].n_elem, (int)K_s_);

        // The sampled keys a refresher uses, installed per draw.
        static const char* const kParams[] = {"Intercept", "sds", "sigma", "z"};
        AI4BayesCode::history_map out;

        if (!use_history) {                            // one row, current state
            block_context replaced = data_in;
            for (const char* k : kParams) replaced[k] = impl_->data().get(k);
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History mode. Intercept, sds, sigma and z are sub-parameters of the
        // joint block and declared sources of the predict DAG, so
        // impl_->predict_at accepts them as replaced values; Bsp is passed for
        // every draw, so f and mu are recomputed at it.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::uword n_draws = hist.at("Intercept").n_rows;
        for (const char* k : kParams)
            if (hist.at(k).n_rows != n_draws)
                ai4b::stop("BSplineRegression::predict_at: the stored draws of "
                           "Intercept, sds, sigma and z differ in number");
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

    // sds and sigma are slices of the joint block, so its history holds
    // them on the natural scale.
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

    std::mt19937_64 rng_;
    mutable std::mt19937_64 predict_rng_;   // predict_at() const advances it
    mutable std::mt19937_64 readapt_rng_; // readapt_NUTS() advances it (7th method)
    std::unique_ptr<composite_block> impl_;
    bool keep_history_ = false;
    std::size_t N_   = 0;                 // current N = rows of Bsp (and length of y)
    std::size_t K_s_ = 0;                 // basis dimension, fixed at construction
};

// ============================================================================
// Bindings
// ============================================================================

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(BSplineRegression_module) {
    Rcpp::class_<BSplineRegression>("BSplineRegression")
        .constructor<arma::vec, arma::mat, int, bool>(
            "1-D penalized B-spline regression.\n"
            "Args: y (N), Bsp (N x K_s basis matrix), seed, keep_history.")
        .method("step", (void (BSplineRegression::*)())    &BSplineRegression::step, "Run one sweep.")
        .method("step", (void (BSplineRegression::*)(int)) &BSplineRegression::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(BSplineRegression)
        .method("set_current", &BSplineRegression::set_current,
                "set_current(params): any subset of these keys. Parameters (loaded "
                "into the joint block, natural scale): Intercept, sds (> 0), sigma "
                "(> 0), z (length K_s). DATA (constructor names): y (length N) and Bsp "
                "(the N x K_s basis, a matrix or its column-major vectorisation); a Bsp "
                "write recomputes f and mu. N is dynamic and Bsp leads: Bsp may be "
                "written alone with a new N (y_rep is resized and the stored draws are "
                "discarded), then y with that N; step() raises while they differ. K_s "
                "is fixed by the constructor's Bsp: a Bsp length that is not a "
                "positive multiple of K_s raises. No read-only keys. Any other key is "
                "ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (BSplineRegression::*)(const AI4BayesCode::state_map&) const)
                    &BSplineRegression::predict_at,
                "predict_at(new_data), new_data = list() or list(Bsp = <N_new x K_s basis>): "
                "s, f, mu and y_rep with one row per stored draw (keep_history = TRUE) or "
                "one row from the current state (keep_history = FALSE); list() predicts "
                "at the training Bsp. Any other key is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (BSplineRegression::*)(const AI4BayesCode::state_map&, bool) const)
                    &BSplineRegression::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",     &BSplineRegression::get_dag)
        .method("get_history", &BSplineRegression::get_history)
        AI4BAYESCODE_BIND_READAPT_NUTS(BSplineRegression)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(BSplineRegression);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"

PYBIND11_MODULE(BSplineRegression, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<BSplineRegression>(m, "BSplineRegression")
        .def(pybind11::init<arma::vec, arma::mat, int, bool>(),
             pybind11::arg("y"), pybind11::arg("Bsp"),
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false,
             "1-D penalized B-spline regression.")
        .def("step", (void (BSplineRegression::*)())    &BSplineRegression::step, "Run one sweep.")
        .def("step", (void (BSplineRegression::*)(int)) &BSplineRegression::step,
             pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(BSplineRegression)
        .def("set_current", &BSplineRegression::set_current,
             pybind11::arg("params"),
             "set_current(params): any subset of these keys. Parameters (loaded "
             "into the joint block, natural scale): Intercept, sds (> 0), sigma "
             "(> 0), z (length K_s). DATA (constructor names): y (length N) and Bsp "
             "(the N x K_s basis, 2-D or its column-major vectorisation); a Bsp "
             "write recomputes f and mu. N is dynamic and Bsp leads: Bsp may be "
             "written alone with a new N (y_rep is resized and the stored draws are "
             "discarded), then y with that N; step() raises while they differ. K_s "
             "is fixed by the constructor's Bsp: a Bsp length that is not a "
             "positive multiple of K_s raises. No read-only keys. Any other key is "
             "ignored with one warning.")
        .def("predict_at",
             (AI4BayesCode::history_map (BSplineRegression::*)(const AI4BayesCode::state_map&, bool) const)
                 &BSplineRegression::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false,
             "predict_at(new_data, last_draw_only=False), new_data = {} or "
             "{'Bsp': vectorise(Bsp_new)} (N_new*K_s values, column-major): s, f, mu "
             "and y_rep with one row per stored draw (keep_history=True and "
             "last_draw_only=False), else one row from the current state; {} "
             "predicts at the training Bsp. Any other key is ignored with one "
             "warning.")
        .def("get_dag",     &BSplineRegression::get_dag)
        .def("get_history", &BSplineRegression::get_history)
        AI4BAYESCODE_PYBIND_READAPT_NUTS(BSplineRegression)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(BSplineRegression);
}
#endif

#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
//==============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (pure C++; no Rcpp, no pybind).
//
//  Synthetic fixture exactly per the header comment: x in [0,1], N=100,
//  K_s=10, y = smooth(x) + N(0, 0.3) with smooth(x) = 0.4*sin(8*x) + 0.2*x^2.
//  Basis: truncated power (linear) basis on an evenly-spaced interior-knot
//  grid -- a generic, self-contained B-spline-style penalized smoother.
//
//  Success criterion: the fitted spline (Intercept + Bsp . posterior-mean s)
//  must recover the latent smooth(x) far better than the naive constant
//  baseline mean(y). We compare RMSE-to-truth of the fit vs the baseline.
//==============================================================================
#include <cstdio>
int main() {
    const std::size_t N   = 100;
    const std::size_t K_s = 10;      // interior knots -> basis dimension
    const double      noise_sd = 0.3;

    auto smooth = [](double x) {
        return 0.4 * std::sin(8.0 * x) + 0.2 * x * x;
    };

    // ---- x grid and latent truth -----------------------------------------
    arma::vec x(N), truth(N);
    for (std::size_t n = 0; n < N; ++n) {
        x[n]     = static_cast<double>(n) / static_cast<double>(N - 1); // [0,1]
        truth[n] = smooth(x[n]);
    }

    // ---- truncated power (linear) basis: phi_k(x) = (x - knot_k)_+ -------
    // Evenly-spaced interior knots in (0,1). This is a standard piecewise-
    // linear spline basis; the penalty comes from the z ~ N(0,1) prior.
    arma::vec knots(K_s);
    for (std::size_t k = 0; k < K_s; ++k)
        knots[k] = static_cast<double>(k + 1) / static_cast<double>(K_s + 1);

    arma::mat Bsp(N, K_s, arma::fill::zeros);
    for (std::size_t n = 0; n < N; ++n) {
        for (std::size_t k = 0; k < K_s; ++k) {
            const double d = x[n] - knots[k];
            Bsp(n, k) = (d > 0.0) ? d : 0.0;       // (x - knot)_+
        }
    }

    // ---- simulate observations -------------------------------------------
    std::mt19937_64 sim_rng(123);
    std::normal_distribution<double> eps(0.0, noise_sd);   // N(mean 0, SD noise_sd), SD not variance; E[X] = 0
    arma::vec y(N);
    for (std::size_t n = 0; n < N; ++n) y[n] = truth[n] + eps(sim_rng);

    // ---- fit -------------------------------------------------------------
    BSplineRegression model(y, Bsp, /*rng_seed=*/7, /*keep_history=*/false);
    model.step(800);   // warmup (the first call runs the dense-metric pilot)

    // Posterior mean of (Intercept, s = sds * z) over kept draws.
    const int M = 2000;
    double      Intercept_bar = 0.0;
    arma::vec   s_bar(K_s, arma::fill::zeros);
    for (int it = 0; it < M; ++it) {
        model.step(1);
        const auto cur = model.get_current();
        Intercept_bar += cur.at("Intercept")[0];
        const double sds = cur.at("sds")[0];
        const arma::vec& z = cur.at("z");
        for (std::size_t k = 0; k < K_s; ++k) s_bar[k] += sds * z[k];
    }
    Intercept_bar /= static_cast<double>(M);
    s_bar         /= static_cast<double>(M);

    // ---- fitted mean and RMSE vs latent truth ----------------------------
    arma::vec fit = Intercept_bar + Bsp * s_bar;
    double sse_fit = 0.0, sse_base = 0.0;
    const double y_mean = arma::mean(y);             // naive constant baseline
    for (std::size_t n = 0; n < N; ++n) {
        const double e_fit  = fit[n]  - truth[n];
        const double e_base = y_mean  - truth[n];
        sse_fit  += e_fit  * e_fit;
        sse_base += e_base * e_base;
    }
    const double rmse_fit  = std::sqrt(sse_fit  / static_cast<double>(N));
    const double rmse_base = std::sqrt(sse_base / static_cast<double>(N));

    std::printf("BSplineRegression demo: N=%zu K_s=%zu noise_sd=%.2f\n",
                N, K_s, noise_sd);
    std::printf("  fitted-spline RMSE-to-truth = %.4f\n", rmse_fit);
    std::printf("  naive-mean    RMSE-to-truth = %.4f\n", rmse_base);
    std::printf("  Intercept_hat = %.4f\n", Intercept_bar);

    // The spline must (a) clearly beat the constant baseline and (b) recover
    // the smooth to comfortably within the observation noise level.
    const bool ok = (rmse_fit < 0.5 * rmse_base) && (rmse_fit < noise_sd);
    std::printf("%s\n",
        ok ? "[demo PASS] joint-NUTS B-spline recovers smooth(x)"
           : "[demo FAIL] fitted spline did not recover the truth");
    return ok ? 0 : 1;
}
#endif
