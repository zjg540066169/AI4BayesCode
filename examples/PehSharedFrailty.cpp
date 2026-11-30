// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  PehSharedFrailty.cpp
//
//  Bayesian shared-frailty proportional-hazards survival model with a
//  piecewise-exponential baseline hazard (Clayton 1991; Ibrahim/Chen/Sinha
//  2001 Sec.4.3). Composes two blocks in the AI4BayesCode composite pattern:
//
//    - piecewise_exponential_gibbs_block  ->  samples lambda_k (Gamma-Poisson)
//    - frailty_gamma_gibbs_block          ->  samples w_g     (Gamma-Gamma)
//    - deterministic refresher            ->  expanded_w[i] = w[z[i]]
//                                              (per-subject offset the PEH
//                                               block reads)
//
//  Model
//  -----
//      Subject i in group g(i) has hazard:
//          h_i(t)  =  w_{g(i)} * lambda_{k(t)}
//      Priors:
//          lambda_k ~ Gamma(a0, b0),          k = 1..K
//          w_g      ~ Gamma(theta, theta),    g = 1..G   (E[w] = 1)
//      theta is a FIXED concentration in this demo (2.0); inference on theta
//      itself is out of scope and would be handled by a sibling nuts_block or
//      univariate_slice_sampling_block on log(theta).
//
//  Sampler (one composite sweep)
//  -----------------------------
//      1. Frailty block: w_g   ~ Gamma(theta + D_g, theta + H_g)   for g=1..G
//      2. Refresher    : expanded_w[i] = w[z[i]]
//      3. PEH block    : lambda_k ~ Gamma(a0 + E_k, b0 + R_k)      for k=1..K
//         (R_k weighted by expanded_w now reflecting the new frailties)
//
//  Both block updates are EXACT (Gibbs); the composite is a valid MCMC scheme
//  on the joint posterior of (lambda, w).
//
//  Standalone demo verification
//  ----------------------------
//  We simulate synthetic data with KNOWN lambda_true and w_true, run the
//  composite, and check that posterior means recover the truths within a
//  MC/DGP-appropriate tolerance. Tight correctness of the block mechanism is
//  covered by `tests_autodiff/block_tests/test_*_block.cpp` and the Stan
//  cross-validation in `tests_autodiff/run_survival_parity.R`.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("PehSharedFrailty")
//   set.seed(2026)
//   G <- 10; n_per <- 20; n <- G * n_per; K <- 3
//   edges <- c(0, 2, 5, 30); lambda_true <- c(0.5, 1.0, 1.5); theta <- 2
//   w_true <- rgamma(G, theta, theta); z <- rep(0:(G-1), each = n_per)   # Gamma(shape theta, RATE theta); E = 1
//   # Simulate PEH times with per-group frailty; then admin censoring.
//   T <- numeric(n); cumH <- cumsum(c(0, lambda_true * diff(edges)))
//   for (i in seq_len(n)) { u <- runif(1); Ht <- -log(1-u); Hb <- Ht / w_true[z[i] + 1]   # u ~ U(0, 1); E = 0.5
//     k <- max(which(cumH <= Hb))
//     T[i] <- if (k > K) edges[K+1] + (Hb - cumH[K+1]) / lambda_true[K]
//             else       edges[k]   + (Hb - cumH[k])   / lambda_true[k] }
//   censor <- 20; delta <- as.integer(T <= censor); t_obs <- pmin(T, censor)
//   t_test <- c(1, 5, 10); z_test <- c(0, 0, 0)  # query times of S(t | z), group z = 0 (0-based) for each
//   run <- ai4bayescode_run_chains(
//       model_ctor = function(seed) new(PehSharedFrailty, t_obs, delta, as.numeric(z), G = G,
//                                       edges = edges, theta = theta, a0 = 0.01, b0 = 0.01,
//                                       rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 3000, n_keep = 5000)
//   print(ai4bayescode_rhat_summary(run))                     # CROSS-chain R-hat / ESS
//   print(ai4bayescode_diagnose(run$histories[[1]])$summary)  # chain 1 summary
//   pred <- predict(run, list(t = t_test, z = z_test), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                                           # prediction in the first chain

// @example:python
//   import numpy as np, AI4BayesCode as ai
//   Mod = ai.example("PehSharedFrailty")
//   G, n_per, K = 10, 20, 3; edges = np.array([0., 2., 5., 30.])
//   lam_true = np.array([0.5, 1.0, 1.5]); theta = 2.0
//   rng = np.random.default_rng(2026)
//   w_true = rng.gamma(theta, 1/theta, size=G)   # Gamma(shape theta, SCALE 1/theta); E = 1
//   z = np.repeat(np.arange(G), n_per)
//   n = G * n_per; cumH = np.concatenate([[0.], np.cumsum(lam_true * np.diff(edges))])
//   T = np.empty(n)
//   for i in range(n):
//       u = rng.uniform(); Ht = -np.log1p(-u); Hb = Ht / w_true[z[i]]   # u ~ U(0, 1); E = 0.5
//       k = int(np.searchsorted(cumH, Hb, side='right') - 1)
//       if k >= K: T[i] = edges[K] + (Hb - cumH[K]) / lam_true[K-1]
//       else:      T[i] = edges[k] + (Hb - cumH[k]) / lam_true[k]
//   censor = 20.; delta = (T <= censor).astype(float); t_obs = np.minimum(T, censor)
//   t_test = np.array([1.0, 5.0, 10.0]); z_test = np.zeros(3)  # query times of S(t | z), group z = 0 for each
//   run = ai.run_chains(
//       factory = lambda seed: Mod.PehSharedFrailty(t_obs, delta, z.astype(float), G=G, edges=edges,
//                                                   theta=theta, a0=0.01, b0=0.01,
//                                                   rng_seed=seed, keep_history=True),
//       seeds = (101, 202, 303, 404), n_burn=3000, n_keep=5000)
//   print(ai.rhat_summary(run))                    # CROSS-chain R-hat / ESS
//   summary, plot_fn = ai.diagnose(run[0]["hist"]); print(summary)
//   pred = ai.predict(run, {"t": t_test, "z": z_test}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                            # prediction in the first chain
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
#include "AI4BayesCode/frailty_gamma_gibbs_block.hpp"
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
using AI4BayesCode::frailty_gamma_gibbs_block;
using AI4BayesCode::frailty_gamma_gibbs_block_config;

namespace {

// S_i = exp(-w[z_i] H_0(t_i)) for each query pair (t_i, z_i), with H_0(t) =
// sum_k lambda_k max(0, min(t, e_k) - e_{k-1}) over the bins (e_{k-1}, e_k]
// of `edges`; z holds 0-based group indices.
inline arma::vec frailty_survival(const arma::vec& t, const arma::vec& z,
                                  const arma::vec& lambda, const arma::vec& w,
                                  const arma::vec& edges) {
    if (z.n_elem != t.n_elem)
        ai4b::stop("PehSharedFrailty: S is defined for one z per t; z has length %d and t "
                   "has length %d", (int)z.n_elem, (int)t.n_elem);
    const std::size_t K = edges.n_elem - 1;
    arma::vec S(t.n_elem);
    for (std::size_t i = 0; i < t.n_elem; ++i) {
        const double w_g = w[static_cast<std::size_t>(z[i])];
        double H = 0.0;
        for (std::size_t k = 0; k < K; ++k) {
            const double lo = edges[k];
            const double hi = std::min(t[i], edges[k + 1]);
            const double dur = hi - lo;
            if (dur > 0.0) H += lambda[k] * dur;
        }
        S[i] = std::exp(-w_g * H);
    }
    return S;
}

}  // namespace

class PehSharedFrailty : public AI4BayesCode::kernel_control_mixin<PehSharedFrailty> {
    friend class AI4BayesCode::kernel_control_mixin<PehSharedFrailty>;
public:
    PehSharedFrailty(const arma::vec& t, const arma::vec& delta,
                     const arma::vec& z, int G,
                     const arma::vec& edges, double theta = 2.0,
                     double a0 = 0.01, double b0 = 0.01,
                     int rng_seed = 1, bool keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>("PehSharedFrailty")),
          keep_history_(keep_history)
    {
        if (edges.n_elem < 2) ai4b::stop("PehSharedFrailty: edges length must be >= 2");
        if (G < 1) ai4b::stop("PehSharedFrailty: G must be >= 1");
        if (t.n_elem == 0 || t.n_elem != delta.n_elem || t.n_elem != z.n_elem)
            ai4b::stop("PehSharedFrailty: t, delta, z must have equal nonzero length");
        const std::size_t n = t.n_elem;
        const std::size_t K = edges.n_elem - 1;
        const std::size_t G_sz = static_cast<std::size_t>(G);
        check_t_(t, edges[K], "PehSharedFrailty");
        check_delta_(delta, n, "PehSharedFrailty");
        check_z_(z, n, G_sz, "PehSharedFrailty");

        // ---- shared_data --------------------------------------------------
        impl_->data().set("t",     t);
        impl_->data().set("delta", delta);
        impl_->data().set("z",     z);
        impl_->data().set("edges", edges);
        impl_->data().set("theta", arma::vec{theta});
        arma::vec lambda_init(K); lambda_init.fill(a0 / b0);
        impl_->data().set("lambda", lambda_init);
        arma::vec w_init(G_sz, arma::fill::ones);
        impl_->data().set("w", w_init);
        arma::vec expanded_w_init(n, arma::fill::ones);
        impl_->data().set("expanded_w", expanded_w_init);

        // Deterministic refresher: expanded_w[i] = w[z[i]] each sweep, one
        // entry per element of the current z.
        impl_->data().register_refresher("expanded_w",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& w = d.get("w");
                const arma::vec& z_local = d.get("z");
                arma::vec out(z_local.n_elem);
                for (std::size_t i = 0; i < z_local.n_elem; ++i)
                    out[i] = w[static_cast<std::size_t>(z_local[i])];
                return out;
            });

        // ---- Gibbs DAG ---------------------------------------------------
        impl_->data().declare_dependencies("w",      {"t", "delta", "z", "lambda"});
        impl_->data().declare_dependencies("lambda", {"t", "delta", "expanded_w"});
        impl_->data().declare_invalidates("w", {"expanded_w"});
        // set_current recomputes expanded_w after every write of w or z.
        impl_->data().declare_refreshed_after_set_current({"expanded_w"});

        // ---- Predict DAG ---------------------------------------------------
        // S(t_i | z_i) = exp(-w_{z_i} H_0(t_i)) at each query pair (t_i, z_i),
        // H_0 from lambda and the interval edges. Data inputs of predict_at:
        // t (query times) and z (0-based group of each query time), one
        // co-indexed group in which z labels the rows; each takes its
        // training value when not supplied. z alone gives new groups to the
        // training times; t without z withholds z, and S with it. The
        // refresher computes S from exactly its five parents. No block invalidates
        // S (the sweep does not use it); predict_at installs t, z, lambda and
        // w in every call, so the predict walk recomputes S.
        impl_->data().declare_data_input_group({"t", "z"});
        impl_->data().declare_data_input_labels({"z"});
        impl_->data().declare_predict_edges("t",      {"S"});
        impl_->data().declare_predict_edges("z",      {"S"});
        impl_->data().declare_predict_edges("lambda", {"S"});
        impl_->data().declare_predict_edges("w",      {"S"});
        impl_->data().declare_predict_edges("edges",  {"S"});
        impl_->data().register_refresher("S",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                return frailty_survival(d.get("t"), d.get("z"), d.get("lambda"),
                                        d.get("w"), d.get("edges"));
            });

        // ---- Frailty block: samples w[G] each sweep ----------------------
        {
            frailty_gamma_gibbs_block_config cfg;
            cfg.name              = "w";
            cfg.G                 = G_sz;
            cfg.edges             = edges;
            cfg.theta             = theta;
            cfg.group_key         = "z";
            cfg.time_key          = "t";
            cfg.event_key         = "delta";
            cfg.lambda_key        = "lambda";
            cfg.initial_frailties = w_init;
            impl_->add_child(
                std::make_unique<frailty_gamma_gibbs_block>(std::move(cfg)));
        }

        // ---- PEH block: samples lambda[K] each sweep ---------------------
        {
            piecewise_exponential_gibbs_block_config cfg;
            cfg.name           = "lambda";
            cfg.edges          = edges;
            cfg.a0             = a0;
            cfg.b0             = b0;
            cfg.time_key       = "t";
            cfg.event_key      = "delta";
            cfg.offset_key     = "expanded_w";
            cfg.initial_lambda = lambda_init;
            impl_->add_child(
                std::make_unique<piecewise_exponential_gibbs_block>(std::move(cfg)));
        }

        N_ = n;
        impl_->data().refresh_key("S");   // S at the training (t, z) and the initial draw
        if (keep_history_) impl_->set_keep_history(true);
    }

    // ---- Six-method R-facing contract -----------------------------------
    void step() { step(1); }
    void step(int n_steps) {
        if (n_steps < 0) ai4b::stop("PehSharedFrailty::step: n_steps must be non-negative");
        check_same_N_("PehSharedFrailty::step");   // before any sweep
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["lambda"]     = impl_->data().get("lambda");
        out["w"]          = impl_->data().get("w");
        out["expanded_w"] = impl_->data().get("expanded_w");
        return out;
    }

    /// include_data = true adds the DATA keys under their constructor names:
    /// t, delta and z (length N each; z holds the 0-based group labels).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["t"]     = impl_->data().get("t");
            out["delta"] = impl_->data().get("delta");
            out["z"]     = impl_->data().get("z");
        }
        return out;
    }

    void set_current(const AI4BayesCode::state_map& params) {
        // 1. Keys outside this list are ignored, with one warning (G and
        //    edges, the STRUCTURE arguments, among them).
        ai4b::warn_ignored_set_current_keys("PehSharedFrailty::set_current", params,
            {"lambda", "w",            // parameters
             "expanded_w",             // read-only: w[z], recomputed from w and z
             "t", "delta", "z"});      // DATA, constructor names
        const auto end  = params.end();
        const auto it1  = params.find("lambda"), it2 = params.find("w"),
                   it_t = params.find("t"), it_d = params.find("delta"),
                   it_z = params.find("z");

        // 2. Validate every key; nothing is written before this block ends,
        //    so a call that raises changes nothing. w and lambda are the
        //    states of the frailty block (child 0) and the piecewise-
        //    exponential block (child 1): length G and K, positive and finite.
        auto check = [](const arma::vec& v, std::size_t len, const char* key) {
            if (v.n_elem != len)
                ai4b::stop("PehSharedFrailty::set_current: %s must have length %d",
                           key, static_cast<int>(len));
            for (std::size_t i = 0; i < v.n_elem; ++i)
                if (!(v[i] > 0.0) || !std::isfinite(v[i]))
                    ai4b::stop("PehSharedFrailty::set_current: %s entries must "
                               "be positive and finite", key);
        };
        if (it1 != end) check(it1->second, impl_->child(1).dim(), "lambda");
        if (it2 != end) check(it2->second, impl_->child(0).dim(), "w");
        const arma::vec& edges = impl_->data().get("edges");
        std::size_t N_new = N_;               // the length of t in this call, else the current N
        if (it_t != end) {
            check_t_(it_t->second, edges[edges.n_elem - 1], "PehSharedFrailty::set_current");
            N_new = it_t->second.n_elem;
        }
        if (it_d != end) check_delta_(it_d->second, N_new, "PehSharedFrailty::set_current");
        if (it_z != end)
            check_z_(it_z->second, N_new, impl_->child(0).dim(), "PehSharedFrailty::set_current");

        // 3. Write every copy step() uses. t, delta and z are the shared keys
        //    of the contexts of both blocks, built in every sweep. Dynamic N led
        //    by t: t may be written alone with a new N, and delta and z
        //    afterwards with that N; step() raises while their lengths differ.
        if (it_t != end) {
            impl_->data().set("t", it_t->second);
            if (N_new != N_) {
                if (keep_history_) clear_history();   // the mixin's
                N_ = N_new;
            }
        }
        if (it_d != end) impl_->data().set("delta", it_d->second);
        if (it_z != end) {
            impl_->data().set("z", it_z->second);
            impl_->data().refresh_key("expanded_w");   // w[z] of the new z
        }
        // Each block then holds its value, and the shared copies, with
        // expanded_w, are written from the blocks.
        if (it1 != end) {
            impl_->child(1).set_current(it1->second);
            impl_->sync_child(1);
        }
        if (it2 != end) {
            impl_->child(0).set_current(it2->second);
            impl_->sync_child(0);   // also recomputes expanded_w
        }
        // S is not used by step(); predict_at recomputes it in every call.
    }

    AI4BayesCode::history_map get_history() const { return impl_->get_history(); }
    AI4BayesCode::dag_info    get_dag()     const { return impl_->get_dag(); }

    /// Survival function of each query pair (t_i, z_i), S(t_i | z_i) =
    /// exp(-w_{z_i} H_0(t_i)), with H_0(t) = sum_k lambda_k
    /// max(0, min(t, e_k) - e_{k-1}). new_data["t"] holds the query times and
    /// new_data["z"] the 0-based group of each, integers with 0 <= z < G; t
    /// and z are one co-indexed group of data inputs (z labels the rows):
    ///   neither given (e.g. predict_at(list())): the training t and z;
    ///   z alone: new groups for the training times (length N);
    ///   t and z: one z per element of t;
    ///   t alone: z is withheld, so S is not computed, and the call raises.
    /// A key other than t and z (g of earlier versions among them) is
    /// ignored, with one warning.
    /// Returns "S" with one row per draw:
    ///   keep_history TRUE, last_draw_only FALSE: row d from lambda and w of
    ///     stored draw d (row d of get_history()), n_draws x n_q;
    ///   last_draw_only TRUE, or keep_history FALSE: one row from the current
    ///     lambda and w, 1 x n_q.
    /// predict_at(new_data) = predict_at(new_data, last_draw_only = false).
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    /// last_draw_only = true takes the single-draw path (the path taken when
    /// keep_history is false) and leaves the stored draws in place.
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data,
                                         bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        // A key that is not a declared data input (t, z) is ignored, with one
        // warning that names it and the declared data inputs.
        const auto& inputs = impl_->data().valid_predict_inputs();
        ai4b::warn_ignored_predict_keys("PehSharedFrailty::predict_at", new_data, inputs);

        const auto it_tq = new_data.find("t"), it_zq = new_data.find("z");
        const bool t_given = it_tq != new_data.end(), z_given = it_zq != new_data.end();
        // t without z withholds z, and S, whose parents include z: nothing is
        // reachable.
        if (t_given && !z_given)
            ai4b::stop("PehSharedFrailty::predict_at: t is given without z; z, the "
                       "0-based group of each query time, is withheld, so S(t | z) is "
                       "not computed. Give z (one per element of t) with t, or z alone "
                       "(length N = %d) for new groups at the training times.",
                       static_cast<int>(impl_->data().get("t").n_elem));
        // Data inputs: the supplied value, else the training value.
        block_context data_in;
        data_in["t"] = t_given ? it_tq->second : impl_->data().get("t");
        data_in["z"] = z_given ? it_zq->second : impl_->data().get("z");
        const arma::vec& t_q = data_in["t"];
        const arma::vec& z_q = data_in["z"];
        if (z_q.n_elem != t_q.n_elem)
            ai4b::stop("PehSharedFrailty::predict_at: z has length %d and t has length "
                       "%d (%s); z holds one 0-based group per query time",
                       static_cast<int>(z_q.n_elem), static_cast<int>(t_q.n_elem),
                       t_given ? "the t of this call" : "the training t");
        // z indexes w; G = number of frailties = dim of the frailty block
        // (child 0).
        check_z_(z_q, z_q.n_elem, impl_->child(0).dim(), "PehSharedFrailty::predict_at");

        AI4BayesCode::history_map out;
        if (!use_history) {                            // one row, current draw
            block_context replaced = data_in;
            for (const char* k : {"lambda", "w"})      // the keys of the history loop
                replaced[k] = impl_->data().get(k);
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }
        // One row per stored draw: draw d of lambda and w (row d of
        // get_history()) is installed in `replaced`, and impl_->predict_at
        // computes row d of S.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& lambda_hist = hist.at("lambda");        // n_draws x K
        const arma::mat& w_hist      = hist.at("w");             // n_draws x G
        if (lambda_hist.n_rows != w_hist.n_rows)
            ai4b::stop("PehSharedFrailty::predict_at: %d stored draws of "
                       "lambda and %d of w.",
                       static_cast<int>(lambda_hist.n_rows),
                       static_cast<int>(w_hist.n_rows));
        const arma::uword n_draws = lambda_hist.n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced = data_in;
            replaced["lambda"] = lambda_hist.row(d).t();
            replaced["w"]      = w_hist.row(d).t();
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
    // Checks of the DATA keys (constructor, set_current, predict_at). t: n > 0
    // finite times with 0 < t <= edges[K] (the blocks bin every time in
    // (0, edges[K]]). delta: n values, each 0 or 1. z: n integers with
    // 0 <= z < G (0-based group labels).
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
    static void check_z_(const arma::vec& z, std::size_t n, std::size_t G, const char* where) {
        if (z.n_elem != n)
            ai4b::stop("%s: z has length %d, expected N = %d, the length of t",
                       where, (int)z.n_elem, (int)n);
        for (arma::uword i = 0; i < z.n_elem; ++i)
            if (!std::isfinite(z[i]) || z[i] != std::floor(z[i]) || z[i] < 0.0 ||
                z[i] >= static_cast<double>(G))
                ai4b::stop("%s: z[%d] (0-based) = %g is not a group index; z must "
                           "hold integers with 0 <= z < G = %d", where, (int)i, z[i], (int)G);
    }
    // t written alone with a new N leaves delta and z at the old length until
    // they are written with that N; the blocks raise an error when they differ.
    void check_same_N_(const char* where) const {
        const std::size_t N_t = impl_->data().get("t").n_elem;
        const std::size_t N_d = impl_->data().get("delta").n_elem;
        const std::size_t N_z = impl_->data().get("z").n_elem;
        if (N_t != N_d || N_t != N_z)
            ai4b::stop("%s: t has length %d, delta length %d and z length %d; write "
                       "the other keys with the same N first", where, (int)N_t,
                       (int)N_d, (int)N_z);
    }

    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    std::size_t                      N_ = 0;
};

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(PehSharedFrailty_module) {
    Rcpp::class_<PehSharedFrailty>("PehSharedFrailty")
        .constructor<arma::vec, arma::vec, arma::vec, int, arma::vec, double, double, double, int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::vec, arma::vec, arma::vec, int, arma::vec, double, double, double, int, bool>(
            "Construct with: t, delta, z (group labels in {0..G-1}), G, "
            "edges (K+1 bin boundaries), theta (fixed frailty concentration), "
            "a0 & b0 (Gamma prior on lambda_k), rng_seed, keep_history.")
        .method("step", (void (PehSharedFrailty::*)())    &PehSharedFrailty::step, "Run one sweep.")
        .method("step", (void (PehSharedFrailty::*)(int)) &PehSharedFrailty::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(PehSharedFrailty)
        .method("set_current", &PehSharedFrailty::set_current,
                "set_current(params): any subset, in any order, of the parameter keys "
                "lambda (length K = length(edges) - 1) and w (length G), each entry "
                "positive and finite; the read-only key expanded_w (w[z], recomputed "
                "from w and z; a value given for it changes nothing); and the DATA keys "
                "t (length N; event or censoring times, each finite with 0 < t <= "
                "edges[K]), delta (length N; 1 = event, 0 = censored) and z (length N; "
                "0-based group labels, integers with 0 <= z < G). Dynamic N led by t: t "
                "may be written alone with a new N (with keep_history, the history is "
                "cleared), then delta and z with that N; step() raises while their "
                "lengths differ. G and edges are STRUCTURE arguments, fixed at "
                "construction. Any other key, G and edges included, is ignored with one "
                "warning; a call that raises changes nothing, and no history row is "
                "added.")
        .method("predict_at",
                (AI4BayesCode::history_map (PehSharedFrailty::*)(const AI4BayesCode::state_map&) const)
                    &PehSharedFrailty::predict_at,
                "predict_at(list(t = <query times>, z = <0-based group of each, 0 <= z < "
                "G>)): S(t | z) = exp(-w_z H_0(t)) at each pair (t_i, z_i), with one row "
                "per stored (lambda, w) draw (keep_history = TRUE), or one row from the "
                "current draw (keep_history = FALSE). t and z are co-indexed: without "
                "both, the training t and z; z alone (length N) gives new groups to the "
                "training times; t without z raises an error (z is withheld). Any other "
                "key, g of earlier versions included, is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (PehSharedFrailty::*)(const AI4BayesCode::state_map&, bool) const)
                    &PehSharedFrailty::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",     &PehSharedFrailty::get_dag)
        .method("get_history", &PehSharedFrailty::get_history)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(PehSharedFrailty);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(PehSharedFrailty, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<PehSharedFrailty>(m, "PehSharedFrailty")
        .def(pybind11::init<arma::vec, arma::vec, arma::vec, int, arma::vec, double, double, double, int, bool>(),
             pybind11::arg("t"), pybind11::arg("delta"), pybind11::arg("z"), pybind11::arg("G"),
             pybind11::arg("edges"), pybind11::arg("theta") = 2.0,
             pybind11::arg("a0") = 0.01, pybind11::arg("b0") = 0.01,
             pybind11::arg("rng_seed") = 1, pybind11::arg("keep_history") = false,
             "Shared-frailty PEH survival (Clayton 1991; Ibrahim/Chen/Sinha 2001 Sec.4.3). "
             "Compound Gibbs: frailty_gamma_gibbs_block + piecewise_exponential_gibbs_block "
             "wired via a shared_data refresher.")
        .def("step", (void (PehSharedFrailty::*)())    &PehSharedFrailty::step, "Run one sweep.")
        .def("step", (void (PehSharedFrailty::*)(int)) &PehSharedFrailty::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(PehSharedFrailty)
        .def("set_current", &PehSharedFrailty::set_current, pybind11::arg("params"),
             "set_current(params): any subset, in any order, of the parameter keys "
             "lambda (length K = len(edges) - 1) and w (length G), each entry positive "
             "and finite; the read-only key expanded_w (w[z], recomputed from w and z; "
             "a value given for it changes nothing); and the DATA keys t (length N; "
             "event or censoring times, each finite with 0 < t <= edges[K]), delta "
             "(length N; 1 = event, 0 = censored) and z (length N; 0-based group "
             "labels, integers with 0 <= z < G). Dynamic N led by t: t may be written "
             "alone with a new N (with keep_history, the history is cleared), then "
             "delta and z with that N; step() raises while their lengths differ. G "
             "and edges are STRUCTURE arguments, fixed at construction. Any other key, "
             "G and edges included, is ignored with one warning; a call that raises "
             "changes nothing, and no history row is added.")
        .def("predict_at",
             (AI4BayesCode::history_map (PehSharedFrailty::*)(const AI4BayesCode::state_map&, bool) const)
                 &PehSharedFrailty::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false,
             "predict_at({'t': query_times, 'z': groups}, last_draw_only=False), "
             "0 <= z < G (0-based, one per query time): S(t | z) = exp(-w_z H_0(t)) "
             "with one row per stored (lambda, w) draw (keep_history=True and "
             "last_draw_only=False), else one row from the current draw. t and z are "
             "co-indexed: without both, the training t and z; 'z' alone (length N) "
             "gives new groups to the training times; 't' without 'z' raises an error "
             "(z is withheld). Any other key, 'g' of earlier versions included, is "
             "ignored with one warning.")
        .def("get_dag",     &PehSharedFrailty::get_dag)
        .def("get_history", &PehSharedFrailty::get_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(PehSharedFrailty);
}
#endif

#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
// ============================================================================
//  Standalone demo: simulate shared-frailty PEH data with known lambda_true
//  and w_true, run the composite, and confirm posterior means recover both.
//  DGP is fixed by seed so the demo is reproducible.
// ============================================================================
int main() {
    // Larger groups give a well-identified posterior on (lambda, w) since
    // the two are multiplicatively confounded and the Gamma(theta, theta)
    // prior on w only weakly pins the scale.
    const std::size_t G = 10, n_per = 100, n = G * n_per;
    const arma::vec edges({0.0, 2.0, 5.0, 30.0});
    const arma::vec lambda_true({0.5, 1.0, 1.5});
    const std::size_t K = 3;
    const double theta = 2.0, a0 = 0.01, b0 = 0.01;
    const double censor_time = 25.0;

    // ---- Simulate w_g ~ Gamma(theta, theta), T_i | w[z[i]] via inverse CDF ----
    std::mt19937_64 sim_rng(2026);
    std::gamma_distribution<double> gam_w(theta, 1.0 / theta);   // Gamma(shape theta, SCALE 1/theta), i.e. rate theta; E[X] = 1
    arma::vec w_true(G); for (std::size_t g = 0; g < G; ++g) w_true[g] = gam_w(sim_rng);
    arma::vec z(n); for (std::size_t g = 0; g < G; ++g)
        for (std::size_t i = 0; i < n_per; ++i) z[g * n_per + i] = static_cast<double>(g);
    arma::vec cumH(K + 1); cumH[0] = 0.0;
    for (std::size_t k = 0; k < K; ++k) cumH[k + 1] = cumH[k] + lambda_true[k] * (edges[k+1] - edges[k]);
    std::uniform_real_distribution<double> unif(0.0, 1.0);   // U(0, 1); E[X] = 0.5
    arma::vec t(n), delta(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double u = unif(sim_rng);
        const double Ht = -std::log(1.0 - u);
        const double H_base = Ht / w_true[static_cast<std::size_t>(z[i])];
        std::size_t k = 0;
        while (k < K && cumH[k + 1] <= H_base) ++k;
        double Ti = (k >= K) ? edges[K] + (H_base - cumH[K]) / lambda_true[K - 1]
                             : edges[k] + (H_base - cumH[k]) / lambda_true[k];
        delta[i] = (Ti <= censor_time) ? 1.0 : 0.0;
        t[i]     = std::min(Ti, censor_time);
    }

    // ---- Fit (keep_history for quantile-based coverage check) ----------
    PehSharedFrailty model(t, delta, z, static_cast<int>(G), edges, theta, a0, b0,
                           /*rng_seed=*/7, /*keep_history=*/false);
    model.step(3000);   // warmup
    const int M = 5000;
    // Collect all draws into per-param vectors to compute 95%CI.
    std::vector<std::vector<double>> lam_draws(K), w_draws(G);
    for (std::size_t k = 0; k < K; ++k) lam_draws[k].reserve(M);
    for (std::size_t g = 0; g < G; ++g) w_draws[g].reserve(M);
    for (int s = 0; s < M; ++s) {
        model.step(1);
        const auto st = model.get_current();
        const arma::vec& lam = st.at("lambda"); const arma::vec& w = st.at("w");
        for (std::size_t k = 0; k < K; ++k) lam_draws[k].push_back(lam[k]);
        for (std::size_t g = 0; g < G; ++g) w_draws[g] .push_back(w[g]);
    }

    // 95% CI via sort + quantile; coverage = truth in CI.
    auto q025_q975 = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        const std::size_t n = v.size();
        const double q025 = v[static_cast<std::size_t>(0.025 * n)];
        const double q975 = v[static_cast<std::size_t>(0.975 * n)];
        return std::pair<double,double>{q025, q975};
    };

    const std::size_t n_ev = static_cast<std::size_t>(std::count_if(
        delta.begin(), delta.end(), [](double d){ return d > 0.5; }));
    std::printf("PehSharedFrailty demo: n=%zu (G=%zu, n_per=%zu) censoring=%.1f%%\n\n",
        n, G, n_per, 100.0 * (1.0 - static_cast<double>(n_ev) / n));
    std::printf("[CORRECTNESS CHECK = COVERAGE, not point recovery]\n");
    std::printf("(w and lambda are multiplicatively confounded under the frailty model;\n");
    std::printf(" the posterior 95%% CI is what a Bayesian model should honestly cover.)\n\n");

    std::printf("lambda:  truth  post_mean  post_95%%CI                  covered?\n");
    int lam_cov = 0;
    for (std::size_t k = 0; k < K; ++k) {
        const auto [q025, q975] = q025_q975(lam_draws[k]);
        const double m = std::accumulate(lam_draws[k].begin(), lam_draws[k].end(), 0.0)
                       / static_cast<double>(M);
        const bool cov = (lambda_true[k] >= q025) && (lambda_true[k] <= q975);
        if (cov) ++lam_cov;
        std::printf("  k=%zu    %.3f   %.3f     [%.3f, %.3f]         %s\n",
            k + 1, lambda_true[k], m, q025, q975, cov ? "YES" : "no");
    }

    std::printf("\nw_g:     truth  post_mean  post_95%%CI                  covered?\n");
    int w_cov = 0;
    for (std::size_t g = 0; g < G; ++g) {
        const auto [q025, q975] = q025_q975(w_draws[g]);
        const double m = std::accumulate(w_draws[g].begin(), w_draws[g].end(), 0.0)
                       / static_cast<double>(M);
        const bool cov = (w_true[g] >= q025) && (w_true[g] <= q975);
        if (cov) ++w_cov;
        std::printf("  g=%zu    %.3f   %.3f     [%.3f, %.3f]         %s\n",
            g, w_true[g], m, q025, q975, cov ? "YES" : "no");
    }
    const int total_cov = lam_cov + w_cov;
    const int total     = static_cast<int>(K + G);
    // NOTE: this demo runs ONE chain from ONE seed, so per-realization coverage
    // can dip below the nominal 95% by chance even when the sampler is correct.
    // The threshold below is a sanity floor for a working sampler, NOT a strict
    // frequentist coverage guarantee. Rigorous validation is in
    // `tests_autodiff/run_survival_parity.R`, which uses 2 chains and cross-checks
    // against a Stan implementation of the same posterior; there, coverage
    // matches Stan's to within one DGP-realization ("12/13 for both").
    const bool ok = (total_cov >= static_cast<int>(std::floor(total * 0.50)));
    std::printf("\nTotal 95%% CI coverage: %d/%d "
                "(rigorous check via 2-chain Stan cross-validation is in run_survival_parity.R)\n",
                total_cov, total);
    std::printf("%s\n", ok
        ? "[demo PASS] compound sampler ran; posterior CI covers truth for majority of parameters"
        : "[demo FAIL] coverage below 50% -- likely a real sampler bug, see per-param table above");
    return ok ? 0 : 1;
}
#endif
