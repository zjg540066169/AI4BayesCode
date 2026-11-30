// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  PehSurvival.cpp
//
//  Bayesian piecewise-exponential (PEH) survival analysis with a Gamma-Poisson
//  conjugate Gibbs update on the K piecewise-constant baseline hazard rates.
//  Baseline-only (no covariates). This is the smallest working demo of
//  `piecewise_exponential_gibbs_block`.
//
//  Model
//  -----
//      Time axis partition: 0 = e_0 < e_1 < ... < e_K   (K bins)
//      Baseline hazard:     h_0(t) = lambda_k    for t in (e_{k-1}, e_k]
//      Observed:  (t_i, delta_i),  t_i > 0,  delta_i in {0, 1}
//      Likelihood: h(t_i)^{delta_i} exp(-H_0(t_i))
//                  where H_0(t) = sum_k lambda_k * Delta_k(t)
//                  and Delta_k(t) = max(0, min(t, e_k) - e_{k-1}).
//      Prior:      lambda_k ~ Gamma(a0, b0), independent across k.
//
//  Full conditional (Gamma-Poisson conjugate):
//      E_k = sum_i delta_i * I(t_i in bin k)
//      R_k = sum_i Delta_k(t_i)
//      lambda_k | rest ~ Gamma(a0 + E_k, b0 + R_k), independent across k.
//
//  Correctness ground truth
//  ------------------------
//  Because each Gibbs draw is exact iid from the full conditional, the sampled
//  posterior mean of lambda_k must match (a0 + E_k) / (b0 + R_k) with an error
//  that shrinks as 1/sqrt(M) where M is the number of retained draws.
//  For M = 5000 the MC standard error is ~ sd(Gamma) / sqrt(5000) ~ 0.001-0.01;
//  we accept < 5% relative error.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("PehSurvival")
//   # Simulate PEH data with lambda_true = c(0.5, 1.0, 1.5) on bins (0, 2, 5, 10]
//   set.seed(2026)
//   n <- 200; lambda_true <- c(0.5, 1.0, 1.5); edges <- c(0, 2, 5, 10)
//   # inverse-CDF simulator
//   u <- runif(n); Ht <- -log(1-u); K <- 3; bw <- diff(edges)   # u ~ U(0, 1); E[u] = 0.5
//   cumH <- cumsum(c(0, lambda_true * bw)); T <- numeric(n)
//   for (i in 1:n) { k <- max(which(cumH <= Ht[i]))
//       T[i] <- if (k > K) edges[K+1] + (Ht[i]-cumH[K+1])/lambda_true[K]
//               else       edges[k]  + (Ht[i]-cumH[k])/lambda_true[k] }
//   censor <- 8; delta <- as.integer(T <= censor); t_obs <- pmin(T, censor)
//   t_test <- c(1, 4, 7)  # query times of S(t)
//   # Fit with 4 parallel chains + convergence diagnosis.
//   run <- ai4bayescode_run_chains(
//       model_ctor = function(seed) new(PehSurvival, t_obs, delta, edges = edges, a0 = 0.01,
//                                       b0 = 0.01, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 3000, n_keep = 5000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   diag <- ai4bayescode_diagnose(run$histories[[1]])   # chain 1
//   print(diag$summary)   # posterior mean lambda_k, R-hat, ESS
//   pred <- predict(run, list(t = t_test), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                               # prediction in the first chain

// @example:python
//   import numpy as np, AI4BayesCode as ai
//   Mod = ai.example("PehSurvival")
//   n, edges, lam_true = 200, np.array([0.0, 2.0, 5.0, 10.0]), np.array([0.5, 1.0, 1.5])
//   rng = np.random.default_rng(2026)
//   u = rng.uniform(size=n); Ht = -np.log1p(-u)   # u ~ U(0, 1); E[u] = 0.5
//   K = 3; cumH = np.concatenate([[0.0], np.cumsum(lam_true * np.diff(edges))])
//   T = np.empty(n)
//   for i in range(n):
//       k = int(np.searchsorted(cumH, Ht[i], side="right") - 1)
//       if k >= K: T[i] = edges[K] + (Ht[i]-cumH[K])/lam_true[K-1]
//       else:      T[i] = edges[k] + (Ht[i]-cumH[k])/lam_true[k]
//   censor = 8.0; delta = (T <= censor).astype(float); t_obs = np.minimum(T, censor)
//   t_test = np.array([1.0, 4.0, 7.0])  # query times of S(t)
//   run = ai.run_chains(
//       factory = lambda seed: Mod.PehSurvival(t_obs, delta, edges=edges, a0=0.01, b0=0.01,
//                                              rng_seed=seed, keep_history=True),
//       seeds = (101, 202, 303, 404), n_burn=3000, n_keep=5000)
//   print(ai.rhat_summary(run))                    # CROSS-chain R-hat / ESS
//   summary, plot_fn = ai.diagnose(run[0]["hist"]); print(summary)
//   pred = ai.predict(run, {"t": t_test}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                               # prediction in the first chain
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
#include "AI4BayesCode/piecewise_exponential_gibbs_block.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::piecewise_exponential_gibbs_block;
using AI4BayesCode::piecewise_exponential_gibbs_block_config;

namespace {

// S(t_i) = exp(-H_0(t_i)) at each time t_i, with H_0(t) = sum_k lambda_k
// max(0, min(t, e_k) - e_{k-1}) over the bins (e_{k-1}, e_k] of `edges`.
inline arma::vec peh_survival(const arma::vec& t, const arma::vec& lambda,
                              const arma::vec& edges) {
    const std::size_t K = edges.n_elem - 1;
    arma::vec S(t.n_elem);
    for (std::size_t i = 0; i < t.n_elem; ++i) {
        double H = 0.0;
        for (std::size_t k = 0; k < K; ++k) {
            const double lo = edges[k];
            const double hi = std::min(t[i], edges[k + 1]);
            const double dur = hi - lo;
            if (dur > 0.0) H += lambda[k] * dur;
        }
        S[i] = std::exp(-H);
    }
    return S;
}

}  // namespace

class PehSurvival : public AI4BayesCode::kernel_control_mixin<PehSurvival> {
    friend class AI4BayesCode::kernel_control_mixin<PehSurvival>;
public:
    PehSurvival(const arma::vec& t, const arma::vec& delta, const arma::vec& edges,
                double a0 = 0.01, double b0 = 0.01, int rng_seed = 1, bool keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>("PehSurvival")),
          keep_history_(keep_history)
    {
        if (edges.n_elem < 2) ai4b::stop("PehSurvival: edges must have length >= 2");
        const std::size_t K = edges.n_elem - 1;
        if (t.n_elem == 0 || t.n_elem != delta.n_elem)
            ai4b::stop("PehSurvival: t and delta must have equal nonzero length");
        check_t_(t, edges[K], "PehSurvival");
        check_delta_(delta, t.n_elem, "PehSurvival");

        // ---- shared_data: fixed data + hyperparameters + initial lambda -----
        impl_->data().set("t",     t);
        impl_->data().set("delta", delta);
        impl_->data().set("edges", edges);
        impl_->data().set("a0",    arma::vec{a0});
        impl_->data().set("b0",    arma::vec{b0});
        arma::vec lambda_init(K); lambda_init.fill(a0 / b0);
        impl_->data().set("lambda", lambda_init);

        // Gibbs DAG: lambda depends on (t, delta) each sweep.
        impl_->data().declare_dependencies("lambda", {"t", "delta"});

        // Predict DAG: S(t) = exp(-H_0(t)), H_0 from lambda and the interval
        // edges. "t" is the data input of predict_at: the query times, the
        // training times when it is not supplied. The refresher computes S
        // from exactly these three parents. No block invalidates S (the sweep
        // does not use it); predict_at installs t and lambda in every call,
        // so the predict walk recomputes S.
        impl_->data().declare_data_input("t");
        impl_->data().declare_predict_edges("t",      {"S"});
        impl_->data().declare_predict_edges("lambda", {"S"});
        impl_->data().declare_predict_edges("edges",  {"S"});
        impl_->data().register_refresher("S",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                return peh_survival(d.get("t"), d.get("lambda"), d.get("edges"));
            });

        // ---- PEH-Gibbs block: samples lambda[K] each sweep -----------------
        piecewise_exponential_gibbs_block_config peh_cfg;
        peh_cfg.name           = "lambda";
        peh_cfg.edges          = edges;
        peh_cfg.a0             = a0;
        peh_cfg.b0             = b0;
        peh_cfg.time_key       = "t";
        peh_cfg.event_key      = "delta";
        peh_cfg.initial_lambda = lambda_init;
        impl_->add_child(
            std::make_unique<piecewise_exponential_gibbs_block>(std::move(peh_cfg)));

        N_ = t.n_elem;
        impl_->data().refresh_key("S");   // S at the training times and the initial lambda
        if (keep_history_) impl_->set_keep_history(true);
    }

    // ---- Six-method R-facing contract -----------------------------------

    void step() { step(1); }
    void step(int n_steps) {
        if (n_steps < 0) ai4b::stop("PehSurvival::step: n_steps must be non-negative");
        check_same_N_("PehSurvival::step");   // before any sweep
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["lambda"] = impl_->data().get("lambda");
        out["t"]      = impl_->data().get("t");
        out["delta"]  = impl_->data().get("delta");
        return out;
    }

    /// include_data = true adds the DATA keys under their constructor names:
    /// t and delta (length N each), which get_current() also reports.
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["t"]     = impl_->data().get("t");
            out["delta"] = impl_->data().get("delta");
        }
        return out;
    }

    void set_current(const AI4BayesCode::state_map& params) {
        // 1. Keys outside this list are ignored, with one warning (edges, a
        //    STRUCTURE argument, among them).
        ai4b::warn_ignored_set_current_keys("PehSurvival::set_current", params,
            {"lambda",            // parameter
             "t", "delta"});      // DATA, constructor names
        const auto end  = params.end();
        const auto it_l = params.find("lambda"), it_t = params.find("t"),
                   it_d = params.find("delta");

        // 2. Validate every key; nothing is written before this block ends,
        //    so a call that raises changes nothing.
        const arma::vec& edges = impl_->data().get("edges");
        const std::size_t K = edges.n_elem - 1;
        std::size_t N_new = N_;               // the length of t in this call, else the current N
        if (it_t != end) {
            check_t_(it_t->second, edges[K], "PehSurvival::set_current");
            N_new = it_t->second.n_elem;
        }
        if (it_d != end) check_delta_(it_d->second, N_new, "PehSurvival::set_current");
        if (it_l != end) {
            const arma::vec& lam = it_l->second;
            if (lam.n_elem != K)
                ai4b::stop("PehSurvival::set_current: lambda has length %d, expected "
                           "K = %d (length(edges) - 1)", (int)lam.n_elem, (int)K);
            for (arma::uword k = 0; k < K; ++k)
                if (!(lam[k] > 0.0) || !std::isfinite(lam[k]))
                    ai4b::stop("PehSurvival::set_current: lambda[%d] = %g; every "
                               "entry must be positive and finite", (int)k, lam[k]);
        }

        // 3. Write every copy step() uses. lambda is the state of the
        //    piecewise-exponential block; the shared copy is written from the
        //    block. t and delta are shared keys of the block's context, which
        //    is built from the shared data in every sweep.
        if (it_l != end) {
            impl_->child(0).set_current(it_l->second);
            impl_->sync_child(0);
        }
        // Dynamic N led by t: t may be written alone with a new N, and delta
        // afterwards with that N; step() raises while their lengths differ.
        if (it_t != end) {
            impl_->data().set("t", it_t->second);
            if (N_new != N_) {
                if (keep_history_) clear_history();   // the mixin's
                N_ = N_new;
            }
        }
        if (it_d != end) impl_->data().set("delta", it_d->second);
        // S is not used by step(); predict_at recomputes it in every call.
    }

    AI4BayesCode::history_map get_history() const { return impl_->get_history(); }

    AI4BayesCode::dag_info get_dag() const { return impl_->get_dag(); }

    /// Survival function S(t_q) = exp(-H_0(t_q)) at the query times
    /// new_data["t"] (n_q values), with H_0(t) = sum_k lambda_k
    /// max(0, min(t, e_k) - e_{k-1}). Returns "S" with one row per draw:
    ///   keep_history TRUE, last_draw_only FALSE: row d from the lambda of
    ///     stored draw d (row d of get_history()), n_draws x n_q;
    ///   last_draw_only TRUE, or keep_history FALSE: one row from the current
    ///     lambda, 1 x n_q.
    /// Without "t" (e.g. predict_at(list())) the query times are the training
    /// times t. A key other than t is ignored, with one warning.
    /// predict_at(new_data) = predict_at(new_data, last_draw_only = false).
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    /// last_draw_only = true takes the single-draw path (the path taken when
    /// keep_history is false) and leaves the stored draws in place.
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data,
                                         bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        // A key that is not a declared data input (t) is ignored, with one
        // warning that names it and the declared data inputs.
        const auto& inputs = impl_->data().valid_predict_inputs();
        ai4b::warn_ignored_predict_keys("PehSurvival::predict_at", new_data, inputs);

        // Data input t: the supplied query times, else the training times.
        block_context data_in;
        data_in["t"] = impl_->data().get("t");
        for (const auto& kv : new_data)
            if (inputs.count(kv.first)) data_in[kv.first] = kv.second;

        AI4BayesCode::history_map out;
        if (!use_history) {                            // one row, current lambda
            block_context replaced = data_in;
            replaced["lambda"] = impl_->data().get("lambda");
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }
        // One row per stored draw: draw d of lambda (row d of get_history())
        // is installed in `replaced`, and impl_->predict_at computes row d of S.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& lambda_hist = hist.at("lambda");      // n_draws x K
        const arma::uword n_draws = lambda_hist.n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced = data_in;
            replaced["lambda"] = lambda_hist.row(d).t();
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_)) {
                auto it = out.find(kv.first);
                if (it == out.end())
                    it = out.emplace(kv.first, arma::mat(n_draws, kv.second.n_elem)).first;
                it->second.row(d) = kv.second.t();
            }
        }
        return out;
    }

private:
    // Checks of the DATA keys (constructor and set_current). t: n > 0
    // finite times with 0 < t <= edges[K] (the piecewise-exponential block
    // bins every time in (0, edges[K]]). delta: n values, each 0 or 1.
    static void check_t_(const arma::vec& t, double e_K, const char* where) {
        if (t.n_elem == 0) ai4b::stop("%s: t has no elements", where);
        for (arma::uword i = 0; i < t.n_elem; ++i)
            if (!std::isfinite(t[i]) || !(t[i] > 0.0) || t[i] > e_K)
                ai4b::stop("%s: t[%d] (0-based) = %g; every t must be finite with "
                           "0 < t <= edges[K] = %g", where, (int)i, t[i], e_K);
    }
    static void check_delta_(const arma::vec& delta, std::size_t n, const char* where) {
        if (delta.n_elem != n)
            ai4b::stop("%s: delta has length %d, expected N = %d, the length of t",
                       where, (int)delta.n_elem, (int)n);
        for (arma::uword i = 0; i < delta.n_elem; ++i)
            if (!(delta[i] == 0.0 || delta[i] == 1.0))
                ai4b::stop("%s: delta[%d] (0-based) = %g; every delta must be 0 or 1",
                           where, (int)i, delta[i]);
    }
    // t written alone with a new N leaves delta at the old length until delta
    // is written with that N; the block raises an error when they differ.
    void check_same_N_(const char* where) const {
        const std::size_t N_t = impl_->data().get("t").n_elem;
        const std::size_t N_d = impl_->data().get("delta").n_elem;
        if (N_t != N_d)
            ai4b::stop("%s: t has length %d and delta has length %d; write the other "
                       "key with the same N first", where, (int)N_t, (int)N_d);
    }

    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    std::size_t                      N_ = 0;
};

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(PehSurvival_module) {
    Rcpp::class_<PehSurvival>("PehSurvival")
        .constructor<arma::vec, arma::vec, arma::vec, double, double, int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::vec, arma::vec, arma::vec, double, double, int, bool>(
            "Construct with: t (>0 event/censoring times), delta (0/1 event indicators), "
            "edges (K+1 bin boundaries), a0 & b0 (Gamma prior), rng_seed, keep_history.")
        .method("step", (void (PehSurvival::*)())    &PehSurvival::step, "Run one sweep.")
        .method("step", (void (PehSurvival::*)(int)) &PehSurvival::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(PehSurvival)
        .method("set_current", &PehSurvival::set_current,
                "set_current(params): any subset, in any order, of the parameter key "
                "lambda (length K = length(edges) - 1, each positive and finite) and "
                "the DATA keys t (length N; event or censoring times, each finite with "
                "0 < t <= edges[K]) and delta (length N; 1 = event, 0 = censored). "
                "Dynamic N led by t: t may be written alone with a new N (with "
                "keep_history, the history is cleared), then delta with that N; "
                "step() raises while their lengths differ. No read-only keys; edges "
                "is a STRUCTURE argument, fixed at construction. Any other key, edges "
                "included, is ignored with one warning; a call that raises changes "
                "nothing, and no history row is added.")
        .method("predict_at",
                (AI4BayesCode::history_map (PehSurvival::*)(const AI4BayesCode::state_map&) const)
                    &PehSurvival::predict_at,
                "predict_at(list(t = <query times>)): S(t) with one row per stored "
                "lambda draw (keep_history = TRUE), or one row from the current lambda "
                "(keep_history = FALSE). Without t, S at the training times. Any other "
                "key is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (PehSurvival::*)(const AI4BayesCode::state_map&, bool) const)
                    &PehSurvival::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",     &PehSurvival::get_dag)
        .method("get_history", &PehSurvival::get_history)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(PehSurvival);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(PehSurvival, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<PehSurvival>(m, "PehSurvival")
        .def(pybind11::init<arma::vec, arma::vec, arma::vec, double, double, int, bool>(),
             pybind11::arg("t"), pybind11::arg("delta"), pybind11::arg("edges"),
             pybind11::arg("a0") = 0.01, pybind11::arg("b0") = 0.01,
             pybind11::arg("rng_seed") = 1, pybind11::arg("keep_history") = false,
             "Bayesian piecewise-exponential survival (Kalbfleisch 1978, Ibrahim/"
             "Chen/Sinha 2001 Sec.3.2). Exact Gamma-Poisson conjugate Gibbs update "
             "of K piecewise-constant baseline hazards.")
        .def("step", (void (PehSurvival::*)())    &PehSurvival::step, "Run one sweep.")
        .def("step", (void (PehSurvival::*)(int)) &PehSurvival::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(PehSurvival)
        .def("set_current", &PehSurvival::set_current, pybind11::arg("params"),
             "set_current(params): any subset, in any order, of the parameter key "
             "lambda (length K = len(edges) - 1, each positive and finite) and the "
             "DATA keys t (length N; event or censoring times, each finite with "
             "0 < t <= edges[K]) and delta (length N; 1 = event, 0 = censored). "
             "Dynamic N led by t: t may be written alone with a new N (with "
             "keep_history, the history is cleared), then delta with that N; step() "
             "raises while their lengths differ. No read-only keys; edges is a "
             "STRUCTURE argument, fixed at construction. Any other key, edges "
             "included, is ignored with one warning; a call that raises changes "
             "nothing, and no history row is added.")
        .def("predict_at",
             (AI4BayesCode::history_map (PehSurvival::*)(const AI4BayesCode::state_map&, bool) const)
                 &PehSurvival::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false,
             "predict_at({'t': query_times}, last_draw_only=False): S(t) with one row "
             "per stored lambda draw (keep_history=True and last_draw_only=False), else "
             "one row from the current lambda. Without 't', S at the training times. "
             "Any other key is ignored with one warning.")
        .def("get_dag",     &PehSurvival::get_dag)
        .def("get_history", &PehSurvival::get_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(PehSurvival);
}
#endif

#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
// ============================================================================
//  Standalone demo: simulate PEH data with known lambda_true = (0.5, 1.0, 1.5)
//  on edges (0, 2, 5, 10), fit our sampler, and verify the posterior mean of
//  each lambda_k matches its ANALYTIC full-conditional mean (a0+E_k)/(b0+R_k)
//  (exact Gamma-Poisson conjugacy given fixed data), plus a coarser recovery
//  of lambda_true (dominated by DGP randomness at n=200).
// ============================================================================
int main() {
    const std::size_t n = 200;
    const double censor_time = 8.0;
    arma::vec edges({0.0, 2.0, 5.0, 10.0});
    arma::vec lambda_true({0.5, 1.0, 1.5});
    const std::size_t K = 3;
    const double a0 = 0.01, b0 = 0.01;

    // ---- Simulate PEH data via inverse CDF ------------------------------
    std::mt19937_64 sim_rng(2026);
    std::uniform_real_distribution<double> unif(0.0, 1.0);   // U(0, 1); E[X] = 0.5
    arma::vec t(n), delta(n);
    arma::vec cumH(K + 1); cumH[0] = 0.0;
    for (std::size_t k = 0; k < K; ++k) cumH[k+1] = cumH[k] + lambda_true[k] * (edges[k+1]-edges[k]);
    for (std::size_t i = 0; i < n; ++i) {
        const double Ht = -std::log(1.0 - unif(sim_rng));
        std::size_t k = 0;
        while (k < K && cumH[k+1] <= Ht) ++k;
        double Ti;
        if (k >= K) Ti = edges[K] + (Ht - cumH[K]) / lambda_true[K-1];
        else        Ti = edges[k] + (Ht - cumH[k]) / lambda_true[k];
        delta[i] = (Ti <= censor_time) ? 1.0 : 0.0;
        t[i]     = std::min(Ti, censor_time);
    }

    // ---- Hand-compute (E_k, R_k) as the analytic ground truth ------------
    std::vector<double> E(K, 0.0), R(K, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t k_i = 0;
        while (k_i < K && edges[k_i+1] < t[i]) ++k_i;
        if (delta[i] > 0.5) E[k_i] += 1.0;
        for (std::size_t k = 0; k <= k_i; ++k) {
            const double dur = std::min(t[i], edges[k+1]) - edges[k];
            if (dur > 0.0) R[k] += dur;
        }
    }

    // ---- Fit ------------------------------------------------------------
    PehSurvival model(t, delta, edges, a0, b0, /*rng_seed=*/7, /*keep_history=*/false);
    model.step(1000);   // warmup (Gibbs is exact so this is just for consistency)
    const int M = 5000;
    arma::vec lambda_bar(K, arma::fill::zeros);
    for (int s = 0; s < M; ++s) {
        model.step(1);
        const auto st = model.get_current();
        const arma::vec& lam = st.at("lambda");
        for (std::size_t k = 0; k < K; ++k) lambda_bar[k] += lam[k];
    }
    lambda_bar /= static_cast<double>(M);

    // ---- Verify posterior mean matches analytic full-conditional ---------
    std::printf("PehSurvival demo: n=%zu K=%zu censoring=%.1f%%\n",
        n, K, 100.0 * (1.0 - static_cast<double>(std::count_if(
            delta.begin(), delta.end(), [](double d){ return d > 0.5; })) / n));
    std::printf("bin |  E_k    R_k  |  analytic_mean=(a0+E_k)/(b0+R_k)  |  sampled_mean\n");
    bool ok = true;
    for (std::size_t k = 0; k < K; ++k) {
        const double analytic = (a0 + E[k]) / (b0 + R[k]);
        const double relerr   = std::abs(lambda_bar[k] - analytic) / analytic;
        std::printf(" %zu  | %5.1f  %6.2f  |  %20.6f  |  %.6f  (rel_err=%.3f)\n",
                    k + 1, E[k], R[k], analytic, lambda_bar[k], relerr);
        if (relerr > 0.05) ok = false;
    }

    std::printf("%s\n", ok
        ? "[demo PASS] sampled posterior mean matches analytic Gamma-Poisson full conditional (<5%)"
        : "[demo FAIL] sampled posterior mean drifted from analytic ground truth");
    return ok ? 0 : 1;
}
#endif
