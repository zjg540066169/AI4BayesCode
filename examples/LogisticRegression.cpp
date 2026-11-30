// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  LogisticRegression.cpp
//
//  Bayesian logistic regression via Polya-Gamma augmentation
//  (Polson-Scott-Windle 2013 JASA).
//
//  Model
//  -----
//      y_i  ~ Bernoulli(sigmoid(X_i' beta))     i = 1..N
//      beta ~ N(0, sigma_prior^2 I)             (weakly informative)
//
//  Why pg_logistic_block?
//  ---------------------
//  Logistic regression with NUTS on beta (via `nuts_block` + interval
//  constraints on sigmoid) is feasible but slow -- the gradient
//  sigmoid'(X beta) X is expensive, and NUTS needs many leapfrogs per
//  step to navigate correlated beta posterior.
//
//  Hard scope: LINEAR LOGISTIC ONLY -- NOT LOGISTIC BART
//  ----------------------------------------------------
//  This example (and the underlying `pg_logistic_block`) is for
//  parametric linear logistic regression: y_i ~ Bernoulli(sigmoid(
//  X_i' beta)) with a FIXED design matrix X. DO NOT attempt to plug a
//  BART mean function f(X_i) in place of X_i' beta -- PG augmentation
//  has a non-identifiability issue with BART tree kernels (the
//  PG-augmented pseudo-response κ = y - 0.5 breaks BART's
//  Gaussian-observation assumption that anchors its tree location).
//  For logistic BART, use `genbart_block` with `logistic_lik`
//  (see `examples/GBartLogistic.cpp`).
//  See `include/AI4BayesCode/pg_logistic_block.hpp` header for details.
//
//  Polson-Scott-Windle 2013 showed that introducing Polya-Gamma auxiliary
//  variables omega_i ~ PG(1, X_i' beta) gives an EXACT Gibbs sampler:
//      beta | omega, y, X  ~  Normal (closed-form Gaussian conditional)
//      omega_i | beta, X   ~  PG(1, X_i' beta)
//
//  This is 10-100x faster than NUTS for moderate p (< 1000). Scaling is
//  dominated by O(p^3) from the beta-block Cholesky; for very large p,
//  further tricks (diagonal approximations, variational) are needed.
//
//  BLOCK DECOMPOSITION
//  -------------------
//      beta : pg_logistic_block  (single block, owns ω internally)
//
//  Sampling note: Exception 1 from codegen.md Sec.2b -- PG
//  augmentation introduces a discrete-measure component (ω) that is
//  sampled via library-blessed pg_logistic_block (the block owns the
//  PG sampler and the Gaussian beta update internally). The user does
//  NOT hand-write any sampling; the block is fully library-provided.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("LogisticRegression")
//   set.seed(2026); N <- 800; p <- 3; beta_true <- c(-0.5, 1.2, -0.8)
//   X <- cbind(1, matrix(rnorm(N * (p - 1)), N, p - 1))   # col1 intercept, rest iid N(mean 0, SD 1); E = 0
//   prob <- 1 / (1 + exp(-(X %*% beta_true)))             # sigmoid(X beta)
//   y <- as.numeric(runif(N) < prob)                      # U(0, 1) < prob: Bernoulli(prob) 0/1; E[y] = prob
//   X_test <- cbind(1, matrix(rnorm(5 * (p - 1)), 5, p - 1))  # 5 held-out rows, iid N(mean 0, SD 1); E = 0
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(LogisticRegression, X, y, prior_sd = 10.0, rng_seed = seed,
//                          keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, list(X = X_test), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                               # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(LogisticRegression, X, y, prior_sd = 10.0, rng_seed = 7L, keep_history = TRUE)
//   m$step(2500); str(m$get_current())
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(2026); N, p = 800, 3; beta_true = np.array([-0.5, 1.2, -0.8])
//   X = np.column_stack([np.ones(N), rng.standard_normal((N, p - 1))])  # intercept + iid N(mean 0, SD 1); E = 0
//   prob = 1.0 / (1.0 + np.exp(-(X @ beta_true)))                       # sigmoid(X beta)
//   y = (rng.random(N) < prob).astype(float)                           # U(0, 1) < prob: Bernoulli(prob) 0/1; E[y] = prob
//   X_test = np.column_stack([np.ones(5), rng.standard_normal((5, p - 1))])  # 5 held-out rows, iid N(mean 0, SD 1); E = 0
//   Mod = AI4BayesCode.example("LogisticRegression")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.LogisticRegression(X, y, prior_sd=10.0, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, {"X": X_test}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                            # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.LogisticRegression(X, y, prior_sd=10.0, rng_seed=7, keep_history=True)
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
#include "AI4BayesCode/pg_logistic_block.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <random>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::pg_logistic_block;
using AI4BayesCode::pg_logistic_block_config;

class LogisticRegression : public AI4BayesCode::kernel_control_mixin<LogisticRegression> {
    friend class AI4BayesCode::kernel_control_mixin<LogisticRegression>;
public:
    LogisticRegression(const arma::mat& X,
                       const arma::vec& y,
                       double           prior_sd = 10.0,
                       int              rng_seed = 1,
                       bool             keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>("LogisticRegression")),
          keep_history_(keep_history)
    {
        const std::size_t N = X.n_rows;
        const std::size_t p = X.n_cols;
        if (N == 0)       ai4b::stop("LogisticRegression: X must have at least 1 row");
        if (p == 0)       ai4b::stop("LogisticRegression: X must have at least 1 column");
        if (y.n_elem != N)
            ai4b::stop("LogisticRegression: y has length %d, expected the row count "
                       "of X, %d", (int)y.n_elem, (int)N);
        if (!(prior_sd > 0.0)) ai4b::stop("LogisticRegression: prior_sd must be > 0");
        // Validate y ∈ {0, 1}.
        for (std::size_t i = 0; i < N; ++i) {
            if (y[i] != 0.0 && y[i] != 1.0)
                ai4b::stop("LogisticRegression: y must be 0/1 (Bernoulli)");
        }
        N_ = N; p_ = p;

        impl_->data().set("y", y);
        impl_->data().set("X", arma::vectorise(X));

        // Initial beta = 0.
        impl_->data().set("beta", arma::vec(p, arma::fill::zeros));

        impl_->data().declare_dependencies(
            "beta", {"y", "X"});

        // ---- Full predict-DAG reconstruction (no collapsed intermediates).
        //   eta  = X * beta          (deterministic intermediate)
        //   prob = sigmoid(eta)      (deterministic intermediate)
        //   y_rep ~ Bernoulli(prob)  (stochastic; reads ONLY prob)
        // eta/prob are kept CURRENT during sampling via
        // declare_invalidates("beta", {eta, prob}) (order matters: eta
        // before prob). This is required because stateful
        // predict_at(list()) has an empty changed-set, so Pass-1 does NOT
        // recompute deterministic nodes -- y_rep's Pass-2 must read an
        // already-current prob. Behaviour-preserving vs the old collapsed
        // y_rep (same lin = X*beta, same per-i uniform draw order, so
        // y_rep is bit-identical under a fixed predict RNG).
        impl_->data().set("eta",   arma::vec(N, arma::fill::zeros));
        impl_->data().set("prob",  arma::vec(N, arma::fill::value(0.5)));
        impl_->data().set("y_rep", arma::vec(N, arma::fill::zeros));

        impl_->data().register_refresher(
            "eta",
            [p](const AI4BayesCode::shared_data_t& d) {
                const arma::vec& beta_cur = d.get("beta");
                const arma::vec& X_flat   = d.get("X");
                const std::size_t N_cur   = X_flat.n_elem / p;
                arma::vec eta(N_cur);
                for (std::size_t i = 0; i < N_cur; ++i) {
                    double lin = 0.0;
                    for (std::size_t j = 0; j < p; ++j)
                        lin += X_flat[i + j * N_cur] * beta_cur[j];
                    eta[i] = lin;
                }
                return eta;
            });
        impl_->data().register_refresher(
            "prob",
            [](const AI4BayesCode::shared_data_t& d) {
                const arma::vec& eta = d.get("eta");
                arma::vec prob(eta.n_elem);
                for (std::size_t i = 0; i < eta.n_elem; ++i)
                    prob[i] = 1.0 / (1.0 + std::exp(-eta[i]));
                return prob;
            });
        impl_->data().declare_invalidates("beta", {"eta", "prob"});
        // set_current recomputes eta and prob after every write of beta or X.
        impl_->data().declare_refreshed_after_set_current({"eta", "prob"});

        // Predict DAG: full generative chain X,beta -> eta -> prob -> y_rep.
        impl_->data().declare_predict_edges("X",    {"eta"});
        impl_->data().declare_predict_edges("beta", {"eta"});
        impl_->data().declare_predict_edges("eta",  {"prob"});
        impl_->data().declare_predict_edges("prob", {"y_rep"});
        impl_->data().declare_data_input("X");
        // beta ~ N(0, prior_sd^2): prior_sd is a ctor scalar, no
        // shared_data slot -> no context edge (const-prior rule).

        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d,
               std::mt19937_64& rng) {
                const arma::vec& prob = d.get("prob");
                std::uniform_real_distribution<double> ud(0.0, 1.0);  // U(min 0, max 1); E[X] = 0.5
                arma::vec y_rep(prob.n_elem);
                for (std::size_t i = 0; i < prob.n_elem; ++i)
                    y_rep[i] = (ud(rng) < prob[i]) ? 1.0 : 0.0;
                return y_rep;
            });

        // Single block: pg_logistic_block owns beta AND internally draws
        // ω each sweep.
        pg_logistic_block_config cfg;
        cfg.name = "beta";
        cfg.p    = p;
        cfg.y_key = "y";
        cfg.X_key = "X";
        cfg.prior_mean = arma::vec(p, arma::fill::zeros);
        cfg.prior_cov  = (prior_sd * prior_sd) *
            arma::eye<arma::mat>(p, p);
        cfg.initial_beta = arma::vec(p, arma::fill::zeros);
        cfg.n_pg_terms   = 128;
        impl_->add_child(std::make_unique<pg_logistic_block>(std::move(cfg)));

        if (keep_history_) impl_->set_keep_history(true);
    }

    // ---- Canonical 6-method R interface ----

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        if (n_steps < 0) ai4b::stop("LogisticRegression::step: n_steps must be >= 0");
        // X written alone with a new N leaves y at the old length until y is
        // written with that N: raise before any sweep.
        const std::size_t N_X = impl_->data().get("X").n_elem / p_;
        const std::size_t N_y = impl_->data().get("y").n_elem;
        if (N_X != N_y)
            ai4b::stop("LogisticRegression::step: X has %d rows and y has length %d; "
                       "write the other key with the same N first", (int)N_X, (int)N_y);
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["beta"] = impl_->data().get("beta");
        return out;
    }

    /// include_data = true adds the DATA keys under their constructor names,
    /// in set_current's encoding: X (N x p, flattened column-major) and y
    /// (length N, 0/1).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["X"] = impl_->data().get("X");
            out["y"] = impl_->data().get("y");
        }
        return out;
    }

    // X is supplied as a flat arma::vec (vectorised column-major) of length
    // N*p; Python users build it via e.g. np.asfortranarray(X).ravel().
    void set_current(const AI4BayesCode::state_map& params) {
        // 1. Keys outside this list are ignored, with one warning.
        ai4b::warn_ignored_set_current_keys("LogisticRegression::set_current", params,
            {"beta",                     // parameter
             "X", "y"});                 // DATA, constructor names
        auto* beta_blk = dynamic_cast<pg_logistic_block*>(&impl_->child(0));
        auto it_b = params.find("beta");
        // X / y: canonical dynamic-N pattern (codegen_cpp.md Sec.7a).
        // p is strict (beta length); N is dynamic, derived from
        // X.n_elem / p when X is supplied.
        auto it_X = params.find("X");
        auto it_y = params.find("y");
        // 2. Every input is checked before anything is written, so a call
        //    that raises leaves the state unchanged.
        if (it_b != params.end() && it_b->second.n_elem != p_)
            ai4b::stop("LogisticRegression::set_current: beta has length %d, expected "
                       "p = %d", (int)it_b->second.n_elem, (int)p_);
        std::size_t N_new = N_;
        if (it_X != params.end()) {
            const arma::vec& X_new = it_X->second;
            if (X_new.n_elem == 0 || X_new.n_elem % p_ != 0)
                ai4b::stop("LogisticRegression::set_current: X has %d elements, not a "
                           "positive multiple of p = %d; construct a new model to "
                           "change p", (int)X_new.n_elem, (int)p_);
            N_new = X_new.n_elem / p_;
        }
        if (it_y != params.end()) {
            const arma::vec& y_new = it_y->second;
            if (y_new.n_elem != N_new)
                ai4b::stop("LogisticRegression::set_current: y has length %d, expected "
                           "N = %d, the row count of %s", (int)y_new.n_elem, (int)N_new,
                           it_X != params.end() ? "the X of this call" : "the current X");
            for (std::size_t i = 0; i < N_new; ++i)
                if (y_new[i] != 0.0 && y_new[i] != 1.0)
                    ai4b::stop("LogisticRegression::set_current: y[%d] = %g; y must be 0/1",
                               (int)i, y_new[i]);
        }
        // 3. Writes. N before this call, and whether the X branch below
        //    clears the history; the warning about the clear is the last
        //    statement.
        const std::size_t N_old = N_;
        bool history_cleared = false;
        if (it_b != params.end()) {
            const arma::vec& bnew = it_b->second;
            beta_blk->set_current(bnew);
            impl_->data().set("beta", bnew);
        }
        if (it_X != params.end()) {
            const arma::vec& X_new = it_X->second;
            impl_->data().set("X", X_new);
            if (N_new != N_) {
                impl_->data().set("y_rep",
                                  arma::vec(N_new, arma::fill::zeros));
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
        if (it_y != params.end()) {
            impl_->data().set("y", it_y->second);
        }
        // 4. "eta" = X beta and "prob" of the loaded state (declared
        //    refreshed after set_current; predict_at({}) uses "prob").
        if (it_b != params.end() || it_X != params.end())
            impl_->data().refresh_derived_for("beta");
#ifdef AI4BAYESCODE_RCPP_MODULE
        // Raised after every write above: Rcpp::warning calls Rf_warning,
        // which under options(warn = 2) or a tryCatch(warning = ...) handler
        // ends the call by a longjmp, so no statement after it runs.
        if (history_cleared)
            Rcpp::warning("set_current: N changed from %zu to %zu; "
                          "clearing history (mixed-N is unsupported).",
                          N_old, N_);
#else
        (void)N_old; (void)history_cleared;   // no warning outside R
#endif
    }

    // predict_at: optional X = arma::vec (vectorised N_test*p, column-major).
    //   * keep_history = FALSE: single predict at current draw -- refreshed
    //     key returned as 1 x N matrix.
    //   * keep_history = TRUE:  loops over ALL posterior draws of beta --
    //     refreshed key returned as n_draws x N matrix (posterior predictive).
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
        ai4b::warn_ignored_predict_keys("LogisticRegression::predict_at", new_data, inputs);

        // Data inputs: the supplied value, else the training value. X is
        // installed EVERY call (new X, or the training X) so predict_at Pass-1
        // recomputes the deterministic chain eta -> prob; without an explicit
        // X in `replaced`, Pass-1's strict availability rule treats the
        // data_input X as unavailable and would leave eta stale.
        block_context data_in;
        data_in["X"] = impl_->data().get("X");
        for (const auto& kv : new_data)
            if (inputs.count(kv.first)) data_in[kv.first] = kv.second;
        if (data_in["X"].n_elem == 0 || data_in["X"].n_elem % p_ != 0)
            ai4b::stop("LogisticRegression::predict_at: X has %d elements, not a positive "
                       "multiple of p = %d (X is N_new x p, flattened column-major)",
                       (int)data_in["X"].n_elem, (int)p_);

        AI4BayesCode::history_map out;
        if (!use_history) {
            // ---- Stateful mode: single predict at current draw ------------
            block_context replaced = data_in;
            replaced["beta"] = impl_->data().get("beta");   // the key of the history loop
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // ---- History mode: loop over all posterior draws of beta ----------
        // beta IS the block name of pg_logistic_block, so framework accepts
        // replaced["beta"]; the refreshers recompute eta, prob and y_rep.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& beta_hist = hist.at("beta");   // n_draws x p
        const arma::uword n_draws  = beta_hist.n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {    // one row per retained draw
            block_context replaced = data_in;
            replaced["beta"] = beta_hist.row(d).t();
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
    AI4BayesCode::history_map get_history() const { return impl_->get_history(); }

private:
    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    std::size_t                      N_ = 0;
    std::size_t                      p_ = 0;
};

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(LogisticRegression_module) {
    Rcpp::class_<LogisticRegression>("LogisticRegression")
        .constructor<arma::mat, arma::vec, double, int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::mat, arma::vec, double, int, bool>(
            "Construct with X (N x p), y (length N, 0/1), prior_sd, rng_seed, keep_history.")
        .method("step", (void (LogisticRegression::*)())    &LogisticRegression::step, "Run one sweep.")
        .method("step", (void (LogisticRegression::*)(int)) &LogisticRegression::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(LogisticRegression)
        .method("set_current", &LogisticRegression::set_current,
                "set_current(params): any subset, in any order, of the parameter "
                "key beta (length p) and the DATA keys X (N x p, flattened "
                "column-major) and y (length N, 0/1). Dynamic N led by X: X may be "
                "written alone with a new N (y_rep is resized and, with "
                "keep_history, the history is cleared with a warning), then y with "
                "that N; step() raises while their N differ; p is fixed. No "
                "read-only keys and no STRUCTURE arguments. Any other key is "
                "ignored with one warning; a call that raises changes nothing.")
        .method("predict_at",
                (AI4BayesCode::history_map (LogisticRegression::*)(Rcpp::List) const)
                    &LogisticRegression::predict_at_r,
                "predict_at(list(X = X_new)), X_new N_new x p (an R matrix "
                "or flattened column-major): eta, prob and y_rep, one row per "
                "stored draw (keep_history = TRUE) or one row from the current "
                "draw; list() uses the training X. A key other than X is "
                "ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (LogisticRegression::*)(Rcpp::List, bool) const)
                    &LogisticRegression::predict_at_r,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",     &LogisticRegression::get_dag)
        .method("get_history", &LogisticRegression::get_history)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(LogisticRegression);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(LogisticRegression, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<LogisticRegression>(m, "LogisticRegression")
        .def(pybind11::init<arma::mat, arma::vec, double, int, bool>(),
             pybind11::arg("X"), pybind11::arg("y"),
             pybind11::arg("prior_sd") = 10.0,
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false,
             "Bayesian logistic regression via Polya-Gamma augmentation "
             "(Polson-Scott-Windle 2013). 10-100x faster than NUTS on "
             "logistic for moderate p.")
        .def("step", (void (LogisticRegression::*)())    &LogisticRegression::step, "Run one sweep.")
        .def("step", (void (LogisticRegression::*)(int)) &LogisticRegression::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(LogisticRegression)
        .def("set_current", &LogisticRegression::set_current, pybind11::arg("params"),
             "set_current(params): any subset, in any order, of the parameter "
             "key beta (length p) and the DATA keys X (N x p, flattened "
             "column-major) and y (length N, 0/1). Dynamic N led by X: X may be "
             "written alone with a new N (y_rep is resized and, with "
             "keep_history, the history is cleared), then y with that N; step() "
             "raises while their N differ; p is fixed. No read-only keys and no "
             "STRUCTURE arguments. Any other key is ignored with one warning; a "
             "call that raises changes nothing.")
        .def("predict_at",
             &LogisticRegression::predict_at_py,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",     &LogisticRegression::get_dag)
        .def("get_history", &LogisticRegression::get_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(LogisticRegression);
}
#endif

#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
// ============================================================================
//  Standalone demo: simulate Bernoulli data from a KNOWN beta, fit via
//  Polya-Gamma Gibbs, recover the posterior mean of beta, and check it
//  recovers truth AND beats the naive zero-beta baseline on log-likelihood.
// ============================================================================
namespace {

double sigmoid(double z) { return 1.0 / (1.0 + std::exp(-z)); }

// Bernoulli log-likelihood sum_i [ y_i log p_i + (1-y_i) log(1-p_i) ]
// at linear predictor X * beta.
double bernoulli_loglik(const arma::mat& X, const arma::vec& y,
                        const arma::vec& beta) {
    const arma::vec eta = X * beta;
    double ll = 0.0;
    for (std::size_t i = 0; i < y.n_elem; ++i) {
        const double p = sigmoid(eta[i]);
        const double pc = std::min(std::max(p, 1e-12), 1.0 - 1e-12);
        ll += y[i] * std::log(pc) + (1.0 - y[i]) * std::log(1.0 - pc);
    }
    return ll;
}

}  // namespace

int main() {
    // ---- Known truth -------------------------------------------------------
    const std::size_t N = 800;
    const std::size_t p = 3;
    const arma::vec beta_true = {-0.5, 1.2, -0.8};

    // ---- Simulate design + Bernoulli responses -----------------------------
    std::mt19937_64 sim_rng(2026);
    std::normal_distribution<double>      gen(0.0, 1.0);   // N(mean 0, SD 1), SD not variance; E[X] = 0
    std::uniform_real_distribution<double> uni(0.0, 1.0);  // U(min 0, max 1); E[X] = 0.5

    arma::mat X(N, p);
    for (std::size_t i = 0; i < N; ++i) {
        X(i, 0) = 1.0;                       // intercept column
        for (std::size_t j = 1; j < p; ++j)
            X(i, j) = gen(sim_rng);
    }
    arma::vec y(N);
    for (std::size_t i = 0; i < N; ++i) {
        const double prob = sigmoid(arma::dot(X.row(i).t(), beta_true));
        y[i] = (uni(sim_rng) < prob) ? 1.0 : 0.0;
    }

    // ---- Fit: PG-augmented Gibbs -------------------------------------------
    LogisticRegression model(X, y, /*prior_sd=*/10.0, /*rng_seed=*/7,
                             /*keep_history=*/false);
    model.step(500);   // warmup

    arma::vec beta_bar(p, arma::fill::zeros);
    const int M = 2000;
    for (int s = 0; s < M; ++s) {
        model.step(1);
        const auto cur = model.get_current();
        beta_bar += cur.at("beta");
    }
    beta_bar /= static_cast<double>(M);

    // ---- Report ------------------------------------------------------------
    std::printf("LogisticRegression demo (N=%zu, p=%zu):\n", N, p);
    double max_abs_err = 0.0;
    for (std::size_t j = 0; j < p; ++j) {
        const double err = std::abs(beta_bar[j] - beta_true[j]);
        max_abs_err = std::max(max_abs_err, err);
        std::printf("  beta[%zu]  hat=%+.3f  truth=%+.3f  |err|=%.3f\n",
                    j, beta_bar[j], beta_true[j], err);
    }

    // Posterior mean must (a) be close to truth and (b) beat the naive
    // zero-beta baseline on held-in Bernoulli log-likelihood.
    const arma::vec beta_zero(p, arma::fill::zeros);
    const double ll_fit  = bernoulli_loglik(X, y, beta_bar);
    const double ll_null = bernoulli_loglik(X, y, beta_zero);
    std::printf("  loglik: fit=%.2f  null(beta=0)=%.2f  (higher is better)\n",
                ll_fit, ll_null);

    const bool ok = (max_abs_err < 0.25) && (ll_fit > ll_null);
    std::printf("%s\n",
                ok ? "[demo PASS] PG-Gibbs recovers beta and beats null"
                   : "[demo FAIL]");
    return ok ? 0 : 1;
}
#endif
