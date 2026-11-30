// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  LinearRegJointMixed.cpp
//
//  Linear regression with a joint NUTS block over MIXED REAL + POSITIVE
//  slices: (alpha, beta) are REAL and sigma is POSITIVE, all sampled by ONE
//  unified joint_nuts_block (no separate "_mixed" block class is needed --
//  joint_nuts_block handles per-slice constraints directly).
//
//  Model
//  -----
//      y_n | alpha, beta, sigma  ~ Normal(alpha + X_n' beta, sigma^2)
//      alpha                      ~ Normal(0, 10^2)
//      beta_k                     ~ Normal(0, 10^2)
//      sigma                      ~ Half-Normal(0, 5)
//
//  Layout in theta_cat (natural-scale):
//      [alpha (1); beta (p); sigma (1)]
//      -- alpha: REAL
//      -- beta:  REAL
//      -- sigma: POSITIVE (block adds log|J| = log sigma internally)
//
//  SCALE CONVENTION (mixed): sigma is written on the NATURAL scale
//  (sigma > 0). The block adds log(sigma) Jacobian automatically.
//  The log-density MUST NOT include it.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("LinearRegJointMixed")
//   set.seed(2026)
//   N <- 300L; p <- 3L                                  # N >> p: well-identified
//   alpha <- 1.5; beta <- c(2.0, -1.0, 0.5); sigma <- 0.8
//   X <- matrix(rnorm(N * p), N, p)                     # iid N(mean 0, SD 1) design; E = 0
//   y <- as.numeric(alpha + X %*% beta + rnorm(N, 0, sigma))   # noise N(mean 0, SD sigma); E[y] = alpha + X beta
//   X_test <- matrix(rnorm(5 * p), 5, p)  # 5 held-out rows, iid N(mean 0, SD 1); E = 0
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(LinearRegJointMixed, y, X, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, list(X = X_test), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                               # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(LinearRegJointMixed, y, X, rng_seed = 7L, keep_history = TRUE)
//   m$step(2500); str(m$get_current())                 # -> alpha, beta(p), sigma
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(2026)
//   N, p = 300, 3                                       # N >> p: well-identified
//   alpha, beta, sigma = 1.5, np.array([2.0, -1.0, 0.5]), 0.8
//   X = rng.standard_normal((N, p))                     # iid N(mean 0, SD 1) design; E = 0
//   y = alpha + X @ beta + rng.standard_normal(N) * sigma   # noise N(mean 0, SD sigma); E[y] = alpha + X beta
//   X_test = rng.standard_normal((5, p))  # 5 held-out rows, iid N(mean 0, SD 1); E = 0
//   Mod = AI4BayesCode.example("LinearRegJointMixed")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.LinearRegJointMixed(y, X, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, {"X": X_test}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                            # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.LinearRegJointMixed(y, X, rng_seed=7, keep_history=True)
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
#include "AI4BayesCode/rcpp_wrap.hpp"
#include "AI4BayesCode/joint_nuts_block.hpp"
#include "AI4BayesCode/constraints.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::joint_nuts_block;
using AI4BayesCode::joint_nuts_block_config;
using AI4BayesCode::joint_nuts_sub_param;
using AI4BayesCode::joint_constraint;

namespace constraints = AI4BayesCode::constraints;

namespace {

// Natural-scale joint log-density. Input layout:
//   theta_cat[0]            = alpha
//   theta_cat[1 .. p]       = beta_1 .. beta_p
//   theta_cat[p + 1]        = sigma (natural, > 0)
//
// Output grad_nat:
//   grad_nat[0]         = d lp / d alpha
//   grad_nat[1..p]      = d lp / d beta
//   grad_nat[p+1]       = d lp / d sigma  (NATURAL; the block
//                         chain-rules it back to d/d log(sigma))
//
// The log|Jacobian| for the positive sigma slice is added automatically by
// joint_nuts_block; DO NOT include it here.
double joint_log_density(const arma::vec& cat_nat,
                         const block_context& ctx,
                         arma::vec* grad_nat) {
    const arma::vec& y = ctx.at("y");
    const arma::vec& X = ctx.at("X");  // N x p, column-major flat
    const std::size_t N = static_cast<std::size_t>(y.n_elem);
    const std::size_t p = static_cast<std::size_t>(ctx.at("p")[0]);

    if (cat_nat.n_elem != 1 + p + 1) {   // dimension assert (validator #11.6)
        ai4b::stop("LinearRegJointMixed joint log-density: theta_cat has length %d, "
                   "expected 1 + p + 1 = %d", (int)cat_nat.n_elem, (int)(1 + p + 1));
    }
    const double alpha = cat_nat[0];
    auto beta          = cat_nat.subvec(1, 1 + p - 1);
    const double sigma = cat_nat[1 + p];
    if (sigma <= 0.0) {
        if (grad_nat) grad_nat->set_size(1 + p + 1);
        return -std::numeric_limits<double>::infinity();
    }
    const double sigma2 = sigma * sigma;

    constexpr double prior_sd_ab    = 10.0;
    constexpr double prior_sd_sigma = 5.0;
    const double prior_var_ab       = prior_sd_ab * prior_sd_ab;
    const double prior_var_sigma    = prior_sd_sigma * prior_sd_sigma;

    double lp = 0.0;
    if (grad_nat) { grad_nat->set_size(1 + p + 1); grad_nat->zeros(); }

    // Priors
    //   alpha ~ N(0, 10^2)
    lp += -0.5 * alpha * alpha / prior_var_ab;
    if (grad_nat) (*grad_nat)[0] += -alpha / prior_var_ab;
    //   beta_k ~ N(0, 10^2)
    for (std::size_t k = 0; k < p; ++k) {
        const double bk = beta[k];
        lp += -0.5 * bk * bk / prior_var_ab;
        if (grad_nat) (*grad_nat)[1 + k] += -bk / prior_var_ab;
    }
    //   sigma ~ Half-Normal(0, 5). Natural-scale density:
    //     p(sigma) \propto exp(-sigma^2 / (2 * 5^2))
    //   d/d sigma = -sigma / prior_var_sigma
    //   NOTE: the block will ADD log(sigma) Jacobian automatically when it
    //   transforms the gradient from d/d sigma to d/d log(sigma). We do NOT
    //   add -log(sigma)*J_something here.
    lp += -0.5 * sigma2 / prior_var_sigma;
    if (grad_nat) (*grad_nat)[1 + p] += -sigma / prior_var_sigma;

    // Likelihood: y_n ~ N(alpha + X_n' beta, sigma^2)
    //   log p = -N log(sigma) - 0.5 sum_n (y_n - mu_n)^2 / sigma^2
    //   d/d mu_n    = (y_n - mu_n) / sigma^2
    //   d/d alpha   = sum_n d/d mu_n
    //   d/d beta_k  = sum_n d/d mu_n * X_{n,k}
    //   d/d sigma   = -N/sigma + sum_n (y_n - mu_n)^2 / sigma^3
    double sum_sq = 0.0;
    for (std::size_t n = 0; n < N; ++n) {
        double xb = 0.0;
        for (std::size_t k = 0; k < p; ++k) {
            xb += X[n + k * N] * beta[k];
        }
        const double mu_n = alpha + xb;
        const double r    = y[n] - mu_n;
        sum_sq += r * r;
        if (grad_nat) {
            const double gmu = r / sigma2;
            (*grad_nat)[0]              += gmu;
            for (std::size_t k = 0; k < p; ++k) {
                (*grad_nat)[1 + k]      += gmu * X[n + k * N];
            }
        }
    }
    lp += -static_cast<double>(N) * std::log(sigma) - 0.5 * sum_sq / sigma2;
    if (grad_nat) {
        (*grad_nat)[1 + p] +=
            -static_cast<double>(N) / sigma + sum_sq / (sigma2 * sigma);
    }

    if (!std::isfinite(lp)) return -std::numeric_limits<double>::infinity();
    return lp;
}

} // anonymous namespace

class LinearRegJointMixed : public AI4BayesCode::kernel_control_mixin<LinearRegJointMixed> {
    friend class AI4BayesCode::kernel_control_mixin<LinearRegJointMixed>;
public:
    LinearRegJointMixed(const arma::vec& y,
                          const arma::mat& X,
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
          impl_(std::make_unique<composite_block>("LinearRegJointMixed")),
          keep_history_(keep_history)
    {
        const std::size_t N = y.n_elem;
        const std::size_t p = X.n_cols;
        if (X.n_rows != N)
            ai4b::stop("LinearRegJointMixed: X has %d rows and y has length %d; "
                       "they must be equal", (int)X.n_rows, (int)N);

        impl_->data().set("y", y);
        impl_->data().set("X", arma::vectorise(X));
        impl_->data().set("p", arma::vec{static_cast<double>(p)});

        // Initial values: OLS-like.
        arma::mat XtX = X.t() * X + 1e-6 * arma::eye<arma::mat>(p, p);
        arma::vec Xty = X.t() * y;
        arma::vec beta_init = arma::solve(XtX, Xty);
        const double alpha_init = arma::mean(y - X * beta_init);
        const double resid_sd   = std::max(
            arma::stddev(y - X * beta_init - alpha_init), 1e-3);

        impl_->data().set("alpha", arma::vec{alpha_init});
        impl_->data().set("beta",  beta_init);
        impl_->data().set("sigma", arma::vec{resid_sd});

        // Dependencies and invalidates keyed under the JOINT BLOCK NAME.
        impl_->data().declare_dependencies("abs_joint", {"y", "X", "p"});

        // mu: derived deterministic node, invalidated whenever abs_joint fires.
        impl_->data().set("mu",    arma::vec(N, arma::fill::zeros));
        impl_->data().set("y_rep", arma::vec(N, arma::fill::zeros));
        impl_->data().register_refresher(
            "mu",
            [p](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const double     alpha_cur = d.get("alpha")[0];
                const arma::vec& beta_cur  = d.get("beta");
                const arma::vec& X_flat    = d.get("X");
                const std::size_t N_cur    = X_flat.n_elem / p;
                arma::vec mu(N_cur);
                for (std::size_t i = 0; i < N_cur; ++i) {
                    double xb = 0.0;
                    for (std::size_t j = 0; j < p; ++j)
                        xb += X_flat[i + j * N_cur] * beta_cur[j];
                    mu[i] = alpha_cur + xb;
                }
                return mu;
            });
        impl_->data().declare_invalidates("abs_joint", {"mu"});
        // set_current recomputes mu after every write of alpha, beta or X.
        impl_->data().declare_refreshed_after_set_current({"mu"});

        // Predict DAG (full generative chain):
        //   X,alpha,beta -> mu ;  mu,sigma -> y_rep
        impl_->data().declare_predict_edges("X",     {"mu"});
        impl_->data().declare_predict_edges("alpha", {"mu"});
        impl_->data().declare_predict_edges("beta",  {"mu"});
        impl_->data().declare_predict_edges("mu",    {"y_rep"});
        impl_->data().declare_predict_edges("sigma", {"y_rep"});
        impl_->data().declare_data_input("X");
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d,
               std::mt19937_64& rng) {
                const arma::vec& mu        = d.get("mu");
                const double     sigma_cur = d.get("sigma")[0];
                std::normal_distribution<double> norm(0.0, 1.0);  // N(mean 0, SD 1), SD not variance; E[X] = 0
                arma::vec y_rep(mu.n_elem);
                for (std::size_t i = 0; i < mu.n_elem; ++i)
                    y_rep[i] = mu[i] + sigma_cur * norm(rng);
                return y_rep;
            });

        // ---- ONE joint_nuts_block over (alpha REAL, beta REAL, sigma POSITIVE)
        {
            joint_nuts_block_config cfg;
            cfg.name = "abs_joint";
            cfg.sub_params.push_back(
                joint_nuts_sub_param{"alpha", 1, joint_constraint::REAL});
            cfg.sub_params.push_back(
                joint_nuts_sub_param{"beta",  p, joint_constraint::REAL});
            cfg.sub_params.push_back(
                joint_nuts_sub_param{"sigma", 1, joint_constraint::POSITIVE});

            // initial_cat is NATURAL-scale: [alpha, beta (p), sigma].
            arma::vec init_cat(1 + p + 1);
            init_cat[0] = alpha_init;
            for (std::size_t k = 0; k < p; ++k) init_cat[1 + k] = beta_init[k];
            init_cat[1 + p] = resid_sd;
            cfg.initial_cat = init_cat;

            cfg.log_density_grad    = &joint_log_density;
            cfg.n_warmup_first_call = 800;
            cfg.use_diagonal_metric = true;

            impl_->add_child(std::make_unique<joint_nuts_block>(std::move(cfg)));
        }

        N_ = N; p_ = p;

        // "mu" = alpha + X beta of the initial state, so predict_at before
        // the first sweep draws y_rep around it.
        impl_->data().refresh_all();

        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        check_same_N_("LinearRegJointMixed::step");   // before any sweep
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["alpha"] = impl_->data().get("alpha");
        out["beta"]  = impl_->data().get("beta");
        out["sigma"] = impl_->data().get("sigma");
        return out;
    }

    /// include_data = true adds the DATA keys under their constructor names,
    /// in set_current's encoding: y (length N) and X (N x p, flattened
    /// column-major).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["y"] = impl_->data().get("y");
            out["X"] = impl_->data().get("X");
        }
        return out;
    }

    void set_current(const AI4BayesCode::state_map& params) {
        // 1. Keys outside this list are ignored, with one warning.
        ai4b::warn_ignored_set_current_keys("LinearRegJointMixed::set_current", params,
            {"alpha", "beta", "sigma",   // parameters
             "y", "X"});                 // DATA, constructor names
        const auto end  = params.end();
        const auto it_a = params.find("alpha"), it_b = params.find("beta"),
                   it_s = params.find("sigma"), it_X = params.find("X"),
                   it_y = params.find("y");

        // 2. Validate every key; nothing is written before this block ends,
        //    so a call that raises leaves the state unchanged.
        std::size_t N_new = N_;
        if (it_X != end) {
            if (it_X->second.n_elem == 0 || it_X->second.n_elem % p_ != 0)
                ai4b::stop("LinearRegJointMixed::set_current: X has %d elements, not a "
                           "positive multiple of p = %d; construct a new model to change p",
                           (int)it_X->second.n_elem, (int)p_);
            N_new = it_X->second.n_elem / p_;
        }
        if (it_y != end && it_y->second.n_elem != N_new)
            ai4b::stop("LinearRegJointMixed::set_current: y has length %d, expected "
                       "N = %d, the row count of %s", (int)it_y->second.n_elem,
                       (int)N_new, it_X != end ? "the X of this call" : "the current X");
        if (it_a != end && it_a->second.n_elem != 1)
            ai4b::stop("LinearRegJointMixed::set_current: alpha has length %d, expected 1",
                       (int)it_a->second.n_elem);
        if (it_b != end && it_b->second.n_elem != p_)
            ai4b::stop("LinearRegJointMixed::set_current: beta has length %d, expected p = %d",
                       (int)it_b->second.n_elem, (int)p_);
        if (it_s != end && it_s->second.n_elem != 1)
            ai4b::stop("LinearRegJointMixed::set_current: sigma has length %d, expected 1",
                       (int)it_s->second.n_elem);
        if (it_s != end && !(it_s->second[0] > 0.0))
            ai4b::stop("LinearRegJointMixed::set_current: sigma must be strictly "
                       "positive; received %g", it_s->second[0]);

        // 3. Write every copy step() uses: the joint block (concatenated
        //    natural-scale vector, the offset map of joint_log_density) and
        //    the shared keys.
        if (it_a != end || it_b != end || it_s != end) {
            arma::vec cat(1 + p_ + 1);
            cat[0]            = (it_a != end ? it_a->second : impl_->data().get("alpha"))[0];
            cat.subvec(1, p_) = (it_b != end ? it_b->second : impl_->data().get("beta"));
            cat[1 + p_]       = (it_s != end ? it_s->second : impl_->data().get("sigma"))[0];
            auto& jb = dynamic_cast<joint_nuts_block&>(impl_->child(0));
            jb.set_current(cat);
            // shared keys = the values the block publishes: a constrained slot round-trips
            // through its transform (exp(log v) can differ from v in the last bit)
            for (const auto& kv : jb.current_named_outputs()) impl_->data().set(kv.first, kv.second);
        }
        // Dynamic N (codegen_cpp.md Sec.7a): X may be written alone with a new
        // N, and y afterwards with that N; step() raises while they differ.
        if (it_X != end) {
            impl_->data().set("X", it_X->second);
            if (N_new != N_) {
                impl_->data().set("y_rep",
                                  arma::vec(N_new, arma::fill::zeros));
                // Every stored draw is discarded when N changes; the condition
                // is keep_history_ alone, because history_size() returns 1
                // with 0 and with 1 stored draw. The mixin's clear_history()
                // calls impl_->clear_history() and then clear_extra_history_().
                if (keep_history_)
                    clear_history();
                N_ = N_new;
            }
        }
        if (it_y != end) impl_->data().set("y", it_y->second);

        // 4. "mu" = alpha + X beta of the loaded state (declared refreshed
        //    after set_current; predict_at({}) uses it).
        if (it_a != end || it_b != end || it_X != end)
            impl_->data().refresh_derived_for("abs_joint");
    }

    AI4BayesCode::history_map get_history() const { return impl_->get_history(); }

    /// Unchanged one-argument form: predict_at(new_data) means exactly what
    /// it always did. The overload below adds the trailing switch.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    /// last_draw_only = true takes the SINGLE-DRAW path -- the one this
    /// function already takes when keep_history is false -- without giving up
    /// the retained history.
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data,
            bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        // A key that is not a declared data input (X) is ignored, with one
        // warning that names it and the declared data inputs.
        const auto& inputs = impl_->data().valid_predict_inputs();
        ai4b::warn_ignored_predict_keys("LinearRegJointMixed::predict_at", new_data, inputs);

        // Data inputs: the supplied value, else the training value. X is
        // installed also when not supplied, so the predict DAG recomputes
        // mu = alpha + X beta and returns it with y_rep.
        block_context data_in;
        data_in["X"] = impl_->data().get("X");
        for (const auto& kv : new_data)
            if (inputs.count(kv.first)) data_in[kv.first] = kv.second;
        if (data_in["X"].n_elem == 0 || data_in["X"].n_elem % p_ != 0)
            ai4b::stop("LinearRegJointMixed::predict_at: X has %d elements, not a positive "
                       "multiple of p = %d (X is N_new x p, flattened column-major)",
                       (int)data_in["X"].n_elem, (int)p_);

        AI4BayesCode::history_map out;
        if (!use_history) {                            // one row, current state
            block_context replaced = data_in;
            for (const char* k : {"alpha", "beta", "sigma"})   // the keys of the history loop
                replaced[k] = impl_->data().get(k);
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History mode: alpha / beta / sigma are sub-outputs of the
        // "abs_joint" joint_nuts_block and sources of the predict DAG; draw d
        // is installed in `replaced`, and impl_->predict_at computes row d of
        // mu and y_rep.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::uword n_draws = hist.at("sigma").n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {    // one row per retained draw
            block_context replaced = data_in;
            for (const char* k : {"alpha", "beta", "sigma"})   // every sampled key a refresher uses
                replaced[k] = hist.at(k).row(d).t();
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_)) {
                auto it = out.find(kv.first);
                if (it == out.end())
                    it = out.emplace(kv.first, arma::mat(n_draws, kv.second.n_elem)).first;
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

    // FORK MARKER (2026-07-26 restore) [target_accept API expose, default=0.55]
    // 4-arg CORE + 3-arg backward-compat forwarder. Rcpp modules ignore
    // C++ default args so both arities are also exposed as separate
    // bindings below; from C++, this forwarder keeps pre-existing
    // readapt_NUTS(n, reset, mtd) call sites working.
    void readapt_NUTS(int n, bool reset, int max_tree_depth, double target_accept) {
        if (n < 0) {
            ai4b::stop("readapt_NUTS: n must be non-negative");
        }
        // The re-adaptation evaluates joint_log_density, which indexes X
        // with the length of y: the same check as step().
        check_same_N_("LinearRegJointMixed::readapt_NUTS");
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
    // X written alone with a new N leaves y at the old length until y is
    // written with that N; joint_log_density indexes X with the length of y,
    // so the two lengths must agree.
    void check_same_N_(const char* where) const {
        const std::size_t N_X = impl_->data().get("X").n_elem / p_;
        const std::size_t N_y = impl_->data().get("y").n_elem;
        if (N_X != N_y)
            ai4b::stop("%s: X has %d rows and y has length %d; write the other key "
                       "with the same N first", where, (int)N_X, (int)N_y);
    }

    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    mutable std::mt19937_64          readapt_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    std::size_t                      N_ = 0;
    std::size_t                      p_ = 0;
};

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(LinearRegJointMixed_module) {
    Rcpp::class_<LinearRegJointMixed>("LinearRegJointMixed")
        .constructor<arma::vec, arma::mat, int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::vec, arma::mat, int, bool>(
            "Unified-class migration of LinearRegJointMixed. "
            "Construct with y, X, rng_seed, keep_history.")
        .method("step", (void (LinearRegJointMixed::*)())    &LinearRegJointMixed::step, "Run one sweep.")
        .method("step", (void (LinearRegJointMixed::*)(int)) &LinearRegJointMixed::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(LinearRegJointMixed)
        .method("set_current",  &LinearRegJointMixed::set_current,
                "set_current(params): any subset, in any order, of the parameter "
                "keys alpha (length 1), beta (length p) and sigma (length 1, > 0), "
                "and the DATA keys y (length N) and X (N x p, flattened "
                "column-major). Dynamic N led by X: X may be written alone with a "
                "new N (y_rep is resized and, with keep_history, the history is "
                "cleared), then y with that N; step() and readapt_NUTS raise while "
                "their N differ; p is fixed. No read-only keys and no STRUCTURE "
                "arguments. Any other key is ignored with one warning; a call that "
                "raises changes nothing.")
        .method("predict_at",
                (AI4BayesCode::history_map (LinearRegJointMixed::*)(Rcpp::List) const)
                    &LinearRegJointMixed::predict_at_r,
                "predict_at(list(X = X_new)), X_new N_new x p (an R matrix "
                "or flattened column-major): mu and y_rep, one row per stored "
                "draw (keep_history = TRUE) or one row from the current draw; "
                "list() uses the training X. A key other than X is ignored "
                "with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (LinearRegJointMixed::*)(Rcpp::List, bool) const)
                    &LinearRegJointMixed::predict_at_r,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",      &LinearRegJointMixed::get_dag)
        .method("get_history",  &LinearRegJointMixed::get_history)
        AI4BAYESCODE_BIND_READAPT_NUTS(LinearRegJointMixed)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(LinearRegJointMixed);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(LinearRegJointMixed, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<LinearRegJointMixed>(m, "LinearRegJointMixed")
        .def(pybind11::init<arma::vec, arma::mat, int, bool>(),
             pybind11::arg("y"), pybind11::arg("X"),
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false,
             "Linear regression with (alpha, beta, sigma) sampled jointly "
             "via unified joint_nuts_block (REAL + POSITIVE per-slice). "
             "Migration of LinearRegJointMixed off the legacy mixed shim.")
        .def("step", (void (LinearRegJointMixed::*)())    &LinearRegJointMixed::step, "Run one sweep.")
        .def("step", (void (LinearRegJointMixed::*)(int)) &LinearRegJointMixed::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(LinearRegJointMixed)
        .def("set_current", &LinearRegJointMixed::set_current, pybind11::arg("params"),
             "set_current(params): any subset, in any order, of the parameter "
             "keys alpha (length 1), beta (length p) and sigma (length 1, > 0), "
             "and the DATA keys y (length N) and X (N x p, flattened "
             "column-major). Dynamic N led by X: X may be written alone with a "
             "new N (y_rep is resized and, with keep_history, the history is "
             "cleared), then y with that N; step() and readapt_NUTS raise while "
             "their N differ; p is fixed. No read-only keys and no STRUCTURE "
             "arguments. Any other key is ignored with one warning; a call that "
             "raises changes nothing.")
        .def("predict_at",
             &LinearRegJointMixed::predict_at_py,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",     &LinearRegJointMixed::get_dag)
        .def("get_history", &LinearRegJointMixed::get_history)
        AI4BAYESCODE_PYBIND_READAPT_NUTS(LinearRegJointMixed)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(LinearRegJointMixed);
}
#endif

#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
#include <vector>
// ============================================================================
//  Standalone demo: simulate from a KNOWN truth, fit, recover (alpha, beta,
//  sigma) posterior means, and check against the truth. No R / Python binding
//  required. State is read via the FULL contract get_current() (keys: alpha,
//  beta, sigma).
// ============================================================================
int main() {
    const std::size_t N = 300;
    const std::size_t p = 3;

    const double      alpha_true = 1.5;
    const arma::vec   beta_true  = {2.0, -1.0, 0.5};
    const double      sigma_true = 0.8;

    // ---- Simulate data from the known truth ---------------------------------
    std::mt19937_64 sim_rng(123);
    std::normal_distribution<double> xgen(0.0, 1.0);         // N(mean 0, SD 1), SD not variance; E[X] = 0
    std::normal_distribution<double> egen(0.0, sigma_true);  // N(mean 0, SD sigma_true), SD not variance; E[X] = 0

    arma::mat X(N, p);
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < p; ++j)
            X(i, j) = xgen(sim_rng);

    arma::vec y(N);
    for (std::size_t i = 0; i < N; ++i) {
        double mu = alpha_true;
        for (std::size_t j = 0; j < p; ++j) mu += X(i, j) * beta_true[j];
        y[i] = mu + egen(sim_rng);
    }

    // ---- Fit ----------------------------------------------------------------
    LinearRegJointMixed model(y, X, /*rng_seed=*/7, /*keep_history=*/false);
    model.step(800);   // warmup beyond the block's internal first-call warmup

    arma::vec beta_bar(p, arma::fill::zeros);
    double alpha_bar = 0.0, sigma_bar = 0.0;
    const int M = 2000;
    for (int s = 0; s < M; ++s) {
        model.step(1);
        const auto gc = model.get_current();
        const arma::vec& alpha_v = gc.at("alpha");
        const arma::vec& beta_v  = gc.at("beta");
        const arma::vec& sigma_v = gc.at("sigma");
        alpha_bar += alpha_v[0];
        sigma_bar += sigma_v[0];
        beta_bar  += beta_v;
    }
    alpha_bar /= static_cast<double>(M);
    sigma_bar /= static_cast<double>(M);
    beta_bar  /= static_cast<double>(M);

    // ---- Report -------------------------------------------------------------
    std::printf("LinearRegJointMixed demo (N=%zu, p=%zu)\n", N, p);
    std::printf("  alpha_hat = %+.3f  (truth %+.3f)\n", alpha_bar, alpha_true);
    for (std::size_t j = 0; j < p; ++j)
        std::printf("  beta[%zu]_hat = %+.3f  (truth %+.3f)\n",
                    j, beta_bar[j], beta_true[j]);
    std::printf("  sigma_hat = %+.3f  (truth %+.3f)\n", sigma_bar, sigma_true);

    bool ok = std::abs(alpha_bar - alpha_true) < 0.15 &&
              std::abs(sigma_bar - sigma_true) < 0.15;
    for (std::size_t j = 0; j < p; ++j)
        ok = ok && std::abs(beta_bar[j] - beta_true[j]) < 0.15;

    std::printf("%s\n", ok
        ? "[demo PASS] joint-NUTS recovers (alpha, beta, sigma)"
        : "[demo FAIL] posterior mean off from truth");
    return ok ? 0 : 1;
}
#endif
