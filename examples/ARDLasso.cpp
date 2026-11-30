// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  ARDLasso.cpp
//
//  Automatic Relevance Determination (ARD) LASSO for D=1.
//
//  Every full conditional is a conjugate closed form and is drawn directly
//  (Park & Casella 2008, Bayesian LASSO): sigma^2 and psi^2 from
//  Inverse-Gamma / Gamma conditionals, alpha and beta from Normal
//  conditionals. No Metropolis step and no gradient is needed anywhere.
//
//  DUAL-MODULE: this example is exposed to BOTH R (RCPP_MODULE) and
//  Python (PYBIND11_MODULE). The class I/O methods use the backend-neutral
//  AI4BayesCode::state_map / history_map / dag_info API (NOT raw Rcpp::List),
//  so the same class binds verbatim in both frontends.
//
//  Model (Park & Casella 2008, Bayesian LASSO, Eq. 2.3-2.4 with D=1)
//  ------------------------------------------------------------------
//      Y | beta, alpha, sigma  ~ Normal(alpha*1 + X*beta, sigma^2 * I)
//      beta_j | sigma, psi2_j  ~ N(0, sigma^2 / psi2_j)      (slab prior)
//      psi2_j                  ~ Gamma(1/2, rate = 1/2), so beta_j / sigma
//                                 is marginally Cauchy(0, 1); full conditional
//                                 Gamma(1, rate = 1/2 + beta_j^2 / (2 sigma^2))
//      alpha                   ~ improper flat prior (full conditional is
//                                 N(ybar_residual, sigma^2/N))
//      sigma^2                 ~ Jeffreys p(sigma^2) ∝ 1/sigma^2 (full
//                                 conditional is InvGamma((N+p)/2,
//                                 (SSE+SSE_beta)/2))
//
//  Gibbs sweep order: alpha -> sigma2 -> psi2 -> beta
//
//  Sampler: a composite_block of four leaf blocks, one per parameter, in the
//  sweep order; the step() of each draws its parameter from the closed-form
//  full conditional given the current values of the others and the
//  sufficient statistics of (X, Y). Legacy example: new samplers sample
//  continuous parameters with joint_nuts_block, not with hand-written
//  conditionals.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("ARDLasso")
//   set.seed(20260621)
//   N <- 200L; p <- 6L                              # N >> p: well-identified
//   beta_true <- c(2.5, 0, -1.5, 0, 0.8, 0)         # 3 active, 3 exactly-zero
//   alpha_true <- 1.0; sigma_true <- 0.5
//   X <- matrix(rnorm(N * p), N, p)                 # NO intercept column (alpha is built in)
//   Y <- as.numeric(alpha_true + X %*% beta_true + sigma_true * rnorm(N))
//   X_test <- matrix(rnorm(5 * p), 5, p)  # 5 held-out rows
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(ARDLasso, X, Y, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, list(X = X_test), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                               # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(ARDLasso, X, Y, rng_seed = 20260621L, keep_history = TRUE)   # X (Nxp), Y (len N)
//   m$step(2500); str(m$get_current())
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(20260621)
//   N, p = 200, 6                                    # N >> p: well-identified
//   beta_true = np.array([2.5, 0.0, -1.5, 0.0, 0.8, 0.0])  # 3 active, 3 zero
//   alpha_true, sigma_true = 1.0, 0.5
//   X = rng.normal(size=(N, p))                      # NO intercept column (alpha is built in)
//   Y = alpha_true + X @ beta_true + sigma_true * rng.normal(size=N)
//   X_test = rng.normal(size=(5, p))  # 5 held-out rows
//   Mod = AI4BayesCode.example("ARDLasso")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.ARDLasso(X, Y, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, {"X": X_test}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                            # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.ARDLasso(X, Y, rng_seed=20260621, keep_history=True)   # X (Nxp), Y (len N)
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
#include "AI4BayesCode/rcpp_predict_guard.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"   // also pulls in types.hpp (state_map, ...)
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;

namespace {

// ===========================================================================
// ard_conditional_block: a leaf block whose step() replaces its value by one
// draw from its closed-form full conditional, draw(rng, ctx), where ctx holds
// the keys declared with declare_dependencies(<name>, ...). One instance per
// parameter: alpha, sigma2, psi2 and beta.
// ===========================================================================
struct ard_conditional_block_config {
    std::string name;
    arma::vec   initial_value;
    std::function<arma::vec(std::mt19937_64&, const block_context&)> draw;
};

class ard_conditional_block : public AI4BayesCode::block_sampler {
public:
    explicit ard_conditional_block(ard_conditional_block_config cfg)
        : cfg_(std::move(cfg)), value_(cfg_.initial_value) {}

    void set_context(const block_context& ctx) override { context_ = ctx; }

    void step(std::mt19937_64& rng) override {
        value_ = cfg_.draw(rng, context_);
        if (keep_history_) history_buf_.push_back(value_);
    }

    const arma::vec& current() const override { return value_; }

    void set_current(const arma::vec& theta) override {
        if (theta.n_elem != value_.n_elem)
            ai4b::stop("ard_conditional_block '%s': set_current got length %d, "
                       "expected %d", cfg_.name.c_str(), (int)theta.n_elem,
                       (int)value_.n_elem);
        value_ = theta;
    }

    // A whole-block-frozen child is not stepped; composite_block calls this
    // instead, so every child's history has one row per sweep.
    void record_held_history() override {
        if (keep_history_) history_buf_.push_back(value_);
    }

    const std::string& name() const noexcept override { return cfg_.name; }
    std::size_t dim() const noexcept override { return value_.n_elem; }

    AI4BayesCode::history_map get_history() const override {
        return AI4BayesCode::detail::make_history_map(cfg_.name, history_buf_, value_);
    }
    std::size_t history_size() const noexcept override {
        return history_buf_.empty() ? 1 : history_buf_.size();
    }
    void clear_history() override { history_buf_.clear(); }

private:
    ard_conditional_block_config cfg_;
    arma::vec                    value_;
    block_context                context_;
    std::vector<arma::vec>       history_buf_;
};

// A p x p matrix stored column-major in a length-p^2 vector, as a read-only
// view (no copy).
arma::mat square_view(const arma::vec& flat, std::size_t p) {
    return arma::mat(const_cast<double*>(flat.memptr()), p, p,
                     /*copy_aux_mem=*/false, /*strict=*/true);
}

} // anonymous namespace

class ARDLasso : public AI4BayesCode::kernel_control_mixin<ARDLasso> {
    friend class AI4BayesCode::kernel_control_mixin<ARDLasso>;
public:
    ARDLasso(const arma::mat& X, const arma::vec& Y, int rng_seed = 1,
             bool keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>("ARDLasso")),
          N_(X.n_rows), p_(X.n_cols),
          keep_history_(keep_history)
    {
        if (Y.n_elem != N_) ai4b::stop("X rows must match Y length");
        if (p_ == 0)        ai4b::stop("X must have at least 1 column");
        const std::size_t p = p_;

        // ---- Data: X (N x p, stored column-major flat) and Y (length N) ----
        impl_->data().set("X", arma::vectorise(X));
        impl_->data().set("Y", Y);

        // ---- Sufficient statistics of (X, Y), the only data the four
        //      conditionals use. Each is recomputed from X and Y by its
        //      refresher here and after a set_current of X or Y (when the
        //      two have the same N); N is derived inside each refresher.
        impl_->data().register_refresher("XtX",
            [p](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& X_flat = d.get("X");
                const arma::mat Xm(const_cast<double*>(X_flat.memptr()),
                                   X_flat.n_elem / p, p, false, true);
                return arma::vectorise(arma::mat(Xm.t() * Xm));
            });
        impl_->data().register_refresher("XtY",
            [p](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& X_flat = d.get("X");
                const arma::mat Xm(const_cast<double*>(X_flat.memptr()),
                                   X_flat.n_elem / p, p, false, true);
                return arma::vec(Xm.t() * d.get("Y"));
            });
        impl_->data().register_refresher("Xt1",          // colSums(X)
            [p](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& X_flat = d.get("X");
                const arma::mat Xm(const_cast<double*>(X_flat.memptr()),
                                   X_flat.n_elem / p, p, false, true);
                return arma::vec(Xm.t() * arma::ones<arma::vec>(Xm.n_rows));
            });
        impl_->data().register_refresher("YtY",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                return arma::vec{arma::dot(d.get("Y"), d.get("Y"))};
            });
        impl_->data().register_refresher("Ysum",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                return arma::vec{arma::sum(d.get("Y"))};
            });
        impl_->data().register_refresher("N",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                return arma::vec{static_cast<double>(d.get("Y").n_elem)};
            });
        refresh_statistics_();

        // ---- OLS initialization ---------------------------------------------
        const arma::mat XtX = arma::reshape(impl_->data().get("XtX"), p, p);
        const arma::vec XtY = impl_->data().get("XtY");
        arma::vec beta0;
        double alpha0, sigma20;
        if (p_ < N_) {
            beta0 = arma::solve(XtX, XtY, arma::solve_opts::likely_sympd);
            arma::vec resid = Y - X * beta0;
            alpha0 = arma::mean(resid);
            double SS = arma::dot(resid - alpha0, resid - alpha0);
            sigma20 = std::max(SS / (N_ - p_), 1e-6);
        } else {
            beta0 = arma::vec(p_, arma::fill::zeros);
            alpha0 = arma::mean(Y);
            sigma20 = arma::var(Y);
        }
        const arma::vec psi20(p_, arma::fill::ones);
        impl_->data().set("alpha",  arma::vec{alpha0});
        impl_->data().set("sigma2", arma::vec{sigma20});
        impl_->data().set("psi2",   psi20);
        impl_->data().set("beta",   beta0);

        // ---- Gibbs DAG: the keys each conditional uses -----------------------
        impl_->data().declare_dependencies("alpha",
            {"Xt1", "Ysum", "N", "beta", "sigma2"});
        impl_->data().declare_dependencies("sigma2",
            {"YtY", "Ysum", "N", "XtY", "Xt1", "XtX", "alpha", "beta", "psi2"});
        impl_->data().declare_dependencies("psi2", {"beta", "sigma2"});
        impl_->data().declare_dependencies("beta",
            {"XtX", "XtY", "Xt1", "alpha", "sigma2", "psi2"});

        // ---- Predict DAG (full generative chain) -----------------------------
        //   X, alpha, beta -> y_hat = alpha + X beta  (deterministic)
        //   y_hat, sigma2  -> y_rep ~ N(y_hat, sigma2) (stochastic)
        // predict_at installs X, alpha, beta and sigma2 in `replaced`, so the
        // walk computes y_hat and y_rep on a scratch copy; their slots in
        // shared_data hold zeros of length N.
        impl_->data().set("y_hat", arma::vec(N_, arma::fill::zeros));
        impl_->data().set("y_rep", arma::vec(N_, arma::fill::zeros));
        impl_->data().register_refresher("y_hat",
            [p](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& X_flat = d.get("X");
                const arma::mat Xm(const_cast<double*>(X_flat.memptr()),
                                   X_flat.n_elem / p, p, false, true);
                return arma::vec(Xm * d.get("beta") + d.get("alpha")[0]);
            });
        impl_->data().register_stochastic_refresher("y_rep",
            [](const AI4BayesCode::shared_data_t& d, std::mt19937_64& rng) {
                const arma::vec& y_hat = d.get("y_hat");
                const double     sd    = std::sqrt(d.get("sigma2")[0]);
                std::normal_distribution<double> norm01(0.0, 1.0);   // N(mean 0, SD 1), SD not variance; E[X] = 0
                arma::vec y_rep(y_hat.n_elem);
                for (std::size_t i = 0; i < y_hat.n_elem; ++i)
                    y_rep[i] = y_hat[i] + sd * norm01(rng);   // N(mean y_hat_i, SD sqrt(sigma2))
                return y_rep;
            });
        impl_->data().declare_predict_edges("X",      {"y_hat"});
        impl_->data().declare_predict_edges("alpha",  {"y_hat"});
        impl_->data().declare_predict_edges("beta",   {"y_hat"});
        impl_->data().declare_predict_edges("y_hat",  {"y_rep"});
        impl_->data().declare_predict_edges("sigma2", {"y_rep"});
        impl_->data().declare_data_input("X");

        // ---- Blocks, in the Gibbs sweep order alpha -> sigma2 -> psi2 -> beta
        // Sampling note: alpha (flat prior) is drawn exactly from its Normal
        // full conditional N(mean (Ysum - Xt1' beta) / N, variance sigma2 / N).
        {
            ard_conditional_block_config cfg;
            cfg.name          = "alpha";
            cfg.initial_value = arma::vec{alpha0};
            cfg.draw = [](std::mt19937_64& rng, const block_context& ctx) -> arma::vec {
                const double N        = ctx.at("N")[0];
                const double sigma2   = ctx.at("sigma2")[0];
                const double mu_alpha = (ctx.at("Ysum")[0]
                                         - arma::dot(ctx.at("Xt1"), ctx.at("beta"))) / N;
                const double sd_alpha = std::sqrt(sigma2 / N);
                std::normal_distribution<double> norm01(0.0, 1.0);   // N(mean 0, SD 1), SD not variance; E[X] = 0
                return arma::vec{mu_alpha + sd_alpha * norm01(rng)};   // N(mean mu_alpha, SD sd_alpha)
            };
            impl_->add_child(std::make_unique<ard_conditional_block>(std::move(cfg)));
        }
        // Sampling note: sigma2 (Jeffreys prior) is drawn exactly from its
        // Inverse-Gamma full conditional InvGamma((N + p) / 2, (SSE + SSE_beta) / 2).
        {
            ard_conditional_block_config cfg;
            cfg.name          = "sigma2";
            cfg.initial_value = arma::vec{sigma20};
            cfg.draw = [p](std::mt19937_64& rng, const block_context& ctx) -> arma::vec {
                const double     N     = ctx.at("N")[0];
                const double     YtY   = ctx.at("YtY")[0];
                const double     Ysum  = ctx.at("Ysum")[0];
                const arma::vec& XtY   = ctx.at("XtY");
                const arma::vec& Xt1   = ctx.at("Xt1");
                const arma::mat  XtXm  = square_view(ctx.at("XtX"), p);
                const double     alpha = ctx.at("alpha")[0];
                const arma::vec& beta  = ctx.at("beta");
                const arma::vec& psi2  = ctx.at("psi2");
                const double SSE = YtY
                    - 2.0 * alpha * Ysum
                    + N * alpha * alpha
                    - 2.0 * arma::dot(beta, XtY)
                    + 2.0 * alpha * arma::dot(Xt1, beta)
                    + arma::dot(beta, XtXm * beta);
                const double SSE_beta = arma::sum(psi2 % beta % beta);
                const double ig_shape = (N + static_cast<double>(p)) / 2.0;
                double ig_scale = (SSE + SSE_beta) / 2.0;
                if (ig_scale < 1e-10) ig_scale = 1e-10;
                // InvGamma: draw g ~ Gamma(shape, rate = scale), return 1/g
                std::gamma_distribution<double> gam_sig(ig_shape, 1.0 / ig_scale);   // Gamma(shape ig_shape, SCALE 1/ig_scale), C++ shape-scale; E[g] = ig_shape / ig_scale
                double g = gam_sig(rng);
                if (g < 1e-300) g = 1e-300;
                return arma::vec{1.0 / g};   // InvGamma(shape ig_shape, scale ig_scale); E = ig_scale / (ig_shape - 1)
            };
            impl_->add_child(std::make_unique<ard_conditional_block>(std::move(cfg)));
        }
        // Sampling note: each psi2_j (prior Gamma(1/2, rate 1/2)) is drawn exactly
        // from its full conditional Gamma(shape 1, rate 1/2 + beta_j^2 / (2 sigma2)).
        {
            ard_conditional_block_config cfg;
            cfg.name          = "psi2";
            cfg.initial_value = psi20;
            cfg.draw = [p](std::mt19937_64& rng, const block_context& ctx) -> arma::vec {
                const arma::vec& beta   = ctx.at("beta");
                const double     sigma2 = ctx.at("sigma2")[0];
                arma::vec psi2(p);
                for (std::size_t j = 0; j < p; ++j) {
                    const double S_j = beta[j] * beta[j];
                    const double scale_j = 1.0 / (0.5 + S_j / (2.0 * sigma2));   // 1 / rate
                    std::gamma_distribution<double> gam_psi(1.0, scale_j);   // Gamma(shape 1, SCALE scale_j), C++ shape-scale; E[X] = scale_j = 2 sigma2 / (sigma2 + S_j)
                    psi2[j] = gam_psi(rng);
                    if (psi2[j] < 1e-300) psi2[j] = 1e-300;
                }
                return psi2;
            };
            impl_->add_child(std::make_unique<ard_conditional_block>(std::move(cfg)));
        }
        // Sampling note: beta is drawn exactly from its multivariate Normal
        // full conditional N(V (XtY - alpha Xt1), sigma2 V), V = (XtX + diag(psi2))^{-1}.
        {
            ard_conditional_block_config cfg;
            cfg.name          = "beta";
            cfg.initial_value = beta0;
            cfg.draw = [p](std::mt19937_64& rng, const block_context& ctx) -> arma::vec {
                const arma::mat  XtXm   = square_view(ctx.at("XtX"), p);
                const arma::vec& XtY    = ctx.at("XtY");
                const arma::vec& Xt1    = ctx.at("Xt1");
                const double     alpha  = ctx.at("alpha")[0];
                const double     sigma2 = ctx.at("sigma2")[0];
                const arma::vec& psi2   = ctx.at("psi2");
                const arma::mat V = arma::inv_sympd(XtXm + arma::diagmat(psi2));
                const arma::vec mu_beta = V * (XtY - alpha * Xt1);
                arma::mat L;
                arma::chol(L, sigma2 * V, "lower");
                std::normal_distribution<double> norm01(0.0, 1.0);   // N(mean 0, SD 1), SD not variance; E[X] = 0
                arma::vec z(p);
                for (std::size_t j = 0; j < p; ++j) z[j] = norm01(rng);
                return arma::vec(mu_beta + L * z);   // N(mean mu_beta, covariance sigma2 * V)
            };
            impl_->add_child(std::make_unique<ard_conditional_block>(std::move(cfg)));
        }

        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        // X may be written alone with a new N and Y afterwards (set_current);
        // while their N differ, no sweep runs.
        if (n_steps > 0) {
            const std::size_t N_X = impl_->data().get("X").n_elem / p_;
            const std::size_t N_Y = impl_->data().get("Y").n_elem;
            if (N_X != N_Y)
                ai4b::stop("ARDLasso::step: X has %d rows and Y has length %d; "
                           "write the other key with the same N first",
                           (int)N_X, (int)N_Y);
        }
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    // Backend-neutral snapshot: keys -> arma::vec (scalars are length-1).
    // Frontend converts state_map -> R named list / Python dict.
    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["beta"]   = impl_->data().get("beta");
        out["alpha"]  = impl_->data().get("alpha");
        out["sigma2"] = impl_->data().get("sigma2");
        out["psi2"]   = impl_->data().get("psi2");
        return out;
    }

    /// include_data = true adds the DATA keys under their constructor names,
    /// in the encoding set_current takes: X (N x p, flattened column-major)
    /// and Y (length N).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["X"] = impl_->data().get("X");   // N * p, column-major
            out["Y"] = impl_->data().get("Y");   // length N
        }
        return out;
    }

    // Backend-neutral overwrite: each value is an arma::vec (frontend already
    // converted the R list / Python dict). Scalars arrive as length-1 vectors.
    // Every supplied key is checked before anything is written, so a call
    // that raises leaves the state unchanged.
    void set_current(const AI4BayesCode::state_map& params) {
        // A key outside this list changes nothing and gives one warning.
        ai4b::warn_ignored_set_current_keys("ARDLasso::set_current", params,
            {"beta", "alpha", "sigma2", "psi2",   // parameters
             "X", "Y"});                          // DATA, constructor names
        const auto end       = params.end();
        const auto it_beta   = params.find("beta");
        const auto it_alpha  = params.find("alpha");
        const auto it_sigma2 = params.find("sigma2");
        const auto it_psi2   = params.find("psi2");
        const auto it_X      = params.find("X");
        const auto it_Y      = params.find("Y");

        if (it_beta != end &&
            !(it_beta->second.n_elem == p_ && it_beta->second.is_finite()))
            ai4b::stop("ARDLasso::set_current: beta must hold p = %d finite "
                       "values (got length %d)", (int)p_,
                       (int)it_beta->second.n_elem);
        if (it_alpha != end &&
            !(it_alpha->second.n_elem == 1 && std::isfinite(it_alpha->second[0])))
            ai4b::stop("ARDLasso::set_current: alpha must be one finite value "
                       "(got length %d)", (int)it_alpha->second.n_elem);
        if (it_sigma2 != end &&
            !(it_sigma2->second.n_elem == 1 && it_sigma2->second[0] > 0.0 &&
              std::isfinite(it_sigma2->second[0])))
            ai4b::stop("ARDLasso::set_current: sigma2 must be one finite value "
                       "> 0 (got length %d)", (int)it_sigma2->second.n_elem);
        if (it_psi2 != end &&
            !(it_psi2->second.n_elem == p_ && it_psi2->second.is_finite() &&
              arma::all(it_psi2->second > 0.0)))
            ai4b::stop("ARDLasso::set_current: psi2 must hold p = %d finite "
                       "values > 0 (got length %d)", (int)p_,
                       (int)it_psi2->second.n_elem);
        // DATA: dynamic N, X leads (codegen_cpp.md Sec.7a). X (vectorised
        // N*p, column-major) sets N, alone or with Y; Y alone has the current
        // N. p is fixed.
        std::size_t N_new = N_;
        if (it_X != end) {
            if (it_X->second.n_elem == 0 || it_X->second.n_elem % p_ != 0)
                ai4b::stop("ARDLasso::set_current: X has %d elements, not a "
                           "positive multiple of p = %d; construct a new model "
                           "to change p", (int)it_X->second.n_elem, (int)p_);
            N_new = it_X->second.n_elem / p_;
        }
        if (it_Y != end && it_Y->second.n_elem != N_new)
            ai4b::stop("ARDLasso::set_current: Y has length %d, N = %d (the row "
                       "count of X; set X first to change N)",
                       (int)it_Y->second.n_elem, (int)N_new);

        // Writes: each block and shared_data.
        const std::pair<const char*, std::size_t> slot[] = {
            {"alpha", 0}, {"sigma2", 1}, {"psi2", 2}, {"beta", 3}};
        for (const auto& s : slot) {
            const auto it = params.find(s.first);
            if (it == end) continue;
            impl_->child(s.second).set_current(it->second);
            impl_->data().set(s.first, it->second);
        }
        if (it_X != end) {
            impl_->data().set("X", it_X->second);
            if (N_new != N_) {
                impl_->data().set("y_hat", arma::vec(N_new, arma::fill::zeros));
                impl_->data().set("y_rep", arma::vec(N_new, arma::fill::zeros));
                // The stored draws are discarded when N changes (the mixin's
                // clear_history()).
                if (keep_history_) clear_history();
                N_ = N_new;
            }
        }
        if (it_Y != end) impl_->data().set("Y", it_Y->second);
        // The sufficient statistics of the written X and Y; with X and Y of
        // different N (X written first) they are recomputed when the other
        // key is written, and step() raises until then.
        if ((it_X != end || it_Y != end) &&
            impl_->data().get("X").n_elem / p_ == impl_->data().get("Y").n_elem)
            refresh_statistics_();
    }

    /// Unchanged one-argument form: predict_at(new_data) means exactly what
    /// it always did. The overload below adds the trailing switch.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    // predict_at (backend-neutral):
    //   INPUT  new_data["X"] : vectorised N_new*p arma::vec, COLUMN-MAJOR
    //          (element (i,j) at index i + j*N_new), matching arma::vectorise
    //          of an N_new x p design. R/Python callers pass the N_new x p
    //          matrix / 2-D array (its column count is checked against p and
    //          it is flattened column-major on the way in) or as.vector(X_new)
    //          / X_new.ravel(order="F"). Empty map -> posterior predictive
    //          at the TRAINING X. A key other than X is ignored, with one
    //          warning.
    //   OUTPUT every key is an arma::mat. keep_history = FALSE, or
    //          last_draw_only = TRUE, returns 1-row matrices (single predict
    //          at the current draw); keep_history = TRUE returns n_draws-row
    //          matrices, row d from stored draw d (beta_d, alpha_d, sigma2_d).
    //            $y_hat                           = X_use * beta + alpha
    //            $y_rep                           = y_hat + sigma * Normal(0,1)
    //
    // Uses predict_rng_ for reproducible posterior-predictive sampling.
    /// last_draw_only = true takes the SINGLE-DRAW path -- the one this
    /// function already takes when keep_history is false -- without giving up
    /// the retained history.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data, bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        const auto& inputs = impl_->data().valid_predict_inputs();
        ai4b::warn_ignored_predict_keys("ARDLasso::predict_at", new_data, inputs);

        // Data input X: the supplied value, else the training X.
        block_context data_in;
        data_in["X"] = impl_->data().get("X");
        for (const auto& kv : new_data)
            if (inputs.count(kv.first)) data_in[kv.first] = kv.second;
        const arma::vec& x_flat = data_in.at("X");
        if (x_flat.n_elem == 0 || x_flat.n_elem % p_ != 0)
            ai4b::stop("ARDLasso::predict_at: X has %d elements, not a positive "
                       "multiple of p = %d (vectorised N_new*p, column-major)",
                       (int)x_flat.n_elem, (int)p_);

        AI4BayesCode::history_map out;
        static const char* const keys[] = {"alpha", "beta", "sigma2"};

        if (!use_history) {
            // Single-draw path: the current alpha, beta and sigma2.
            block_context replaced = data_in;
            for (const char* k : keys) replaced[k] = impl_->data().get(k);
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History path: alpha, beta and sigma2 are block names, so
        // composite_block::predict_at accepts them in `replaced` and
        // recomputes y_hat and y_rep for each stored draw d.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::uword n_draws = hist.at("beta").n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced = data_in;
            for (const char* k : keys) replaced[k] = hist.at(k).row(d).t();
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

    // Full model DAG (gibbs_reads, gibbs_invalidates, predict_edges,
    // context_edges, data_inputs); see composite_block::get_dag().
    AI4BayesCode::dag_info get_dag() const { return impl_->get_dag(); }

    // History as a history_map (name -> arma::mat), from the four blocks:
    //   $beta   : n_draws x p matrix
    //   $alpha  : n_draws x 1 matrix
    //   $sigma2 : n_draws x 1 matrix
    //   $psi2   : n_draws x p matrix
    // If no draws are stored yet, each entry is a 1-row fallback with the
    // current value.
    AI4BayesCode::history_map get_history() const { return impl_->get_history(); }

private:
    // XtX, XtY, Xt1, YtY, Ysum and N from the stored X and Y (same N).
    void refresh_statistics_() {
        for (const char* k : {"XtX", "XtY", "Xt1", "YtY", "Ysum", "N"})
            impl_->data().refresh_key(k);
    }

    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    std::unique_ptr<composite_block> impl_;
    std::size_t                      N_ = 0;
    std::size_t                      p_ = 0;
    bool                             keep_history_ = false;
};

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(ARDLasso_module) {
    Rcpp::class_<ARDLasso>("ARDLasso")
        // Backward-compatible constructor (keep_history defaults to FALSE).
        .constructor<arma::mat, arma::vec, int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::mat, arma::vec, int, bool>(
            "Construct with: X (N x p), Y (length N), rng_seed, "
            "keep_history (record every draw; default FALSE).")
        .method("step", (void (ARDLasso::*)())    &ARDLasso::step, "Run one sweep.")
        .method("step", (void (ARDLasso::*)(int)) &ARDLasso::step,
                "Run n Gibbs sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(ARDLasso)
        .method("set_current", &ARDLasso::set_current,
                "set_current(list(...)): any subset, in any order, of the "
                "parameters beta (length p), alpha (length 1), sigma2 (> 0) "
                "and psi2 (length p, > 0), and the DATA X (N x p, flattened "
                "column-major) and Y (length N). N is dynamic and X leads: X "
                "may be written alone with a new N (which clears the history "
                "when keep_history = TRUE), Y afterwards with that N; step() "
                "raises while the two differ. p is fixed at construction. "
                "There are no read-only keys and no STRUCTURE arguments. Any "
                "other key is ignored with one warning; every value is "
                "checked before the first write.")
        .method("predict_at",
                static_cast<AI4BayesCode::history_map (ARDLasso::*)(Rcpp::List) const>(
                    &ARDLasso::predict_at_r),
                "Predict: list(X = X_new) -> list(y_hat, y_rep). "
                "Returns 1-row matrices in stateful mode, n_draws-row matrices "
                "in history mode. Empty list -> posterior predictive at "
                "training X. A key other than X is ignored with one warning.")
        .method("predict_at",
                static_cast<AI4BayesCode::history_map (ARDLasso::*)(Rcpp::List, bool) const>(
                    &ARDLasso::predict_at_r),
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",     &ARDLasso::get_dag,
                "Full model DAG (gibbs_reads / gibbs_invalidates / "
                "predict_edges / data_inputs).")
        .method("get_history", &ARDLasso::get_history,
                "History as a named list: beta (n_draws x p), alpha "
                "(n_draws x 1), sigma2 (n_draws x 1), psi2 (n_draws x p).")
        AI4BAYESCODE_BIND_KERNEL_CONTROL(ARDLasso);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(ARDLasso, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<ARDLasso>(m, "ARDLasso")
        .def(pybind11::init<arma::mat, arma::vec, int, bool>(),
             pybind11::arg("X"),
             pybind11::arg("Y"),
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (ARDLasso::*)())    &ARDLasso::step, "Run one sweep.")
        .def("step", (void (ARDLasso::*)(int)) &ARDLasso::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(ARDLasso)
        .def("set_current", &ARDLasso::set_current, pybind11::arg("params"),
             "set_current({...}): any subset, in any order, of the "
             "parameters beta (length p), alpha (length 1), sigma2 (> 0) "
             "and psi2 (length p, > 0), and the DATA X (N x p, flattened "
             "column-major) and Y (length N). N is dynamic and X leads: X "
             "may be written alone with a new N (which clears the history "
             "when keep_history = TRUE), Y afterwards with that N; step() "
             "raises while the two differ. p is fixed at construction. "
             "There are no read-only keys and no STRUCTURE arguments. Any "
             "other key is ignored with one warning; every value is "
             "checked before the first write.")
        .def("predict_at",  &ARDLasso::predict_at_py,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",     &ARDLasso::get_dag)
        .def("get_history", &ARDLasso::get_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(ARDLasso);
}
#endif

// ============================================================================
//  Standalone recovery demo (frontend-independent; compiled only when NEITHER
//  binding macro is defined). Reads state via the FULL contract get_history().
//
//  Simulate a sparse linear regression from a KNOWN truth:
//      Y = alpha_true + X * beta_true + N(0, sigma_true^2)
//  with several beta_true coefficients exactly zero (the ARD/LASSO slab
//  prior should shrink those toward 0 while recovering the active ones).
//  Fit with keep_history, discard burn-in, take posterior means, and check:
//    (a) posterior means of active coefficients are close to truth,
//    (b) posterior means of zero coefficients are shrunk small,
//    (c) the ARD fit beats a no-X baseline on training RMSE.
// ============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>

int main() {
    const std::size_t N = 200;     // observations
    const std::size_t p = 6;       // predictors
    const int seed     = 20260621;

    // Known truth: 3 active, 3 exactly-zero coefficients.
    arma::vec beta_true = {2.5, 0.0, -1.5, 0.0, 0.8, 0.0};
    const double alpha_true = 1.0;
    const double sigma_true = 0.5;

    // Simulate design + response.
    std::mt19937_64 data_rng(static_cast<std::uint64_t>(seed));
    std::normal_distribution<double> rnorm(0.0, 1.0);   // N(mean 0, SD 1), SD not variance; E[X] = 0

    arma::mat X(N, p);
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < p; ++j)
            X(i, j) = rnorm(data_rng);

    arma::vec Y(N);
    for (std::size_t i = 0; i < N; ++i) {
        double mu = alpha_true + arma::dot(X.row(i).t(), beta_true);
        Y[i] = mu + sigma_true * rnorm(data_rng);
    }

    // Fit ARD LASSO.
    const int n_burn = 2000;
    const int n_keep = 4000;
    ARDLasso model(X, Y, seed, /*keep_history=*/true);
    model.step(n_burn);
    model.step(n_keep);

    // Read state via the full contract: get_history() -> history_map of mats.
    const AI4BayesCode::history_map hist = model.get_history();
    const arma::mat& beta_mat   = hist.at("beta");    // total x p
    const arma::mat& alpha_mat  = hist.at("alpha");   // total x 1
    const arma::mat& sigma2_mat = hist.at("sigma2");  // total x 1
    const std::size_t total = beta_mat.n_rows;
    const std::size_t start = static_cast<std::size_t>(n_burn);  // discard burn-in

    // Posterior means over kept draws.
    arma::vec beta_pm(p, arma::fill::zeros);
    double alpha_pm = 0.0, sigma2_pm = 0.0;
    std::size_t kept = 0;
    for (std::size_t i = start; i < total; ++i) {
        for (std::size_t j = 0; j < p; ++j) beta_pm[j] += beta_mat(i, j);
        alpha_pm  += alpha_mat(i, 0);
        sigma2_pm += sigma2_mat(i, 0);
        ++kept;
    }
    beta_pm   /= static_cast<double>(kept);
    alpha_pm  /= static_cast<double>(kept);
    sigma2_pm /= static_cast<double>(kept);

    // --- Report recovery ---
    std::printf("ARD LASSO recovery demo (N=%zu, p=%zu, kept draws=%zu)\n",
                N, p, kept);
    std::printf("  alpha:  truth=% .3f   post.mean=% .3f\n",
                alpha_true, alpha_pm);
    std::printf("  sigma:  truth=% .3f   post.mean=% .3f  (from sigma2)\n",
                sigma_true, std::sqrt(sigma2_pm));
    std::printf("  coef     truth    post.mean\n");
    for (std::size_t j = 0; j < p; ++j)
        std::printf("   beta[%zu]  % .3f    % .3f\n", j, beta_true[j], beta_pm[j]);

    // --- Checks ---
    double max_active_err = 0.0;
    double max_zero_mag = 0.0;
    for (std::size_t j = 0; j < p; ++j) {
        if (std::abs(beta_true[j]) > 1e-9)
            max_active_err = std::max(max_active_err,
                                      std::abs(beta_pm[j] - beta_true[j]));
        else
            max_zero_mag = std::max(max_zero_mag, std::abs(beta_pm[j]));
    }

    arma::vec y_hat = X * beta_pm + alpha_pm;
    double sse_model = arma::dot(Y - y_hat, Y - y_hat);
    double rmse_model = std::sqrt(sse_model / static_cast<double>(N));

    double ybar = arma::mean(Y);
    double sse_base = arma::dot(Y - ybar, Y - ybar);
    double rmse_base = std::sqrt(sse_base / static_cast<double>(N));

    std::printf("  active coef max abs error : % .4f  (tol 0.30)\n", max_active_err);
    std::printf("  zero   coef max abs mean  : % .4f  (tol 0.30)\n", max_zero_mag);
    std::printf("  train RMSE  model=% .4f   baseline(intercept)=% .4f\n",
                rmse_model, rmse_base);

    bool ok = (max_active_err < 0.30)
           && (max_zero_mag   < 0.30)
           && (rmse_model     < 0.50 * rmse_base);

    std::printf("%s\n", ok ? "[demo PASS]" : "[demo FAIL]");
    return ok ? 0 : 1;
}
#endif
