// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  HMMGaussian2State.cpp
//
//  2-state Hidden Markov Model with Gaussian emissions. Demonstrates the
//  hmm_block (T10) forward-filter backward-sample machinery.
//
//  Model
//  -----
//      z_1         ~ Categorical(pi)                   (initial)
//      z_t | z_{t-1} = k  ~ Categorical(A_{k,:})      (transition)
//      y_t | z_t = k  ~ N(mu_k, sigma^2)               (emission)
//
//  For this example, the transition matrix A, initial pi, emission means
//  (mu_0, mu_1), and emission sigma are DATA: given at construction (and
//  replaced only by set_current), not sampled. Only the latent state
//  sequence z_1:T is sampled by MCMC via hmm_block's FFBS.
//
//  This is the minimal demo for hmm_block. For a full Bayesian HMM where
//  A / pi / mu / sigma are all sampled, add sibling blocks:
//    - A rows  : dirichlet_gibbs_block per row
//    - pi      : dirichlet_gibbs_block
//    - mu_k    : nuts_block each (or a single joint_nuts_block over {mu_0, mu_1})
//    - sigma   : nuts_block with Jeffreys prior
//    - z       : hmm_block (this file)
//
//  Sampling note: Exception 1 from codegen.md Sec.2b -- z is
//  DISCRETE (state sequence over a finite alphabet); NUTS cannot target
//  discrete measures. hmm_block is the library-blessed forward-backward
//  sampler. Its parity test
//  verifies FFBS marginals against analytical Baum-Welch smoothing to
//  max_abs_err < 0.2% (10k draws).
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("HMMGaussian2State")
//   set.seed(2026)
//   T   <- 400                                  # length of the state sequence
//   A   <- c(0.92, 0.08, 0.08, 0.92)            # sticky 2x2 transition (row-major)
//   pi0 <- c(0.5, 0.5)                          # initial distribution over states
//   mu  <- c(-2, 2)                             # well-separated emission means
//   sigma <- 1                                  # common emission sd (|mu|=2 >> sigma)
//   # simulate the latent path z* and Gaussian emissions y
//   z <- integer(T); z[1] <- sample.int(2, 1, prob = pi0) - 1L
//   for (t in 2:T) z[t] <- if (runif(1) < A[z[t-1]*2 + z[t-1] + 1]) z[t-1] else 1L - z[t-1]
//   y <- mu[z + 1L] + sigma * rnorm(T)
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(HMMGaussian2State, y, A, pi0, mu, sigma,
//                          rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(HMMGaussian2State,
//            y,        # length-T observations
//            A,        # length-4 row-major transition matrix
//            pi0,      # length-2 initial distribution
//            mu,       # length-2 emission means (fixed)
//            sigma,    # emission sd (fixed)
//            rng_seed = 7L, keep_history = TRUE)
//   m$step(2500); str(m$get_current())          # only z (latent path) is sampled
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(2026)
//   T   = 400                                     # length of the state sequence
//   A   = np.array([0.92, 0.08, 0.08, 0.92])      # sticky 2x2 transition (row-major)
//   pi0 = np.array([0.5, 0.5])                     # initial distribution over states
//   mu  = np.array([-2.0, 2.0])                    # well-separated emission means
//   sigma = 1.0                                    # common emission sd (|mu|=2 >> sigma)
//   z = np.empty(T, dtype=int)
//   z[0] = 0 if rng.uniform() < pi0[0] else 1
//   for t in range(1, T):
//       z[t] = z[t-1] if rng.uniform() < A[z[t-1]*2 + z[t-1]] else 1 - z[t-1]
//   y = mu[z] + sigma * rng.standard_normal(T)     # Gaussian emissions
//   Mod = AI4BayesCode.example("HMMGaussian2State")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.HMMGaussian2State(y, A, pi0, mu, sigma,
//                                          rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.HMMGaussian2State(y, A, pi0, mu, sigma, rng_seed=7, keep_history=True)
//   m.step(2500); print(m.get_current())           # dict: z (latent path) only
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
#include "AI4BayesCode/rcpp_wrap.hpp"
#include "AI4BayesCode/hmm_block.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::hmm_block;
using AI4BayesCode::hmm_block_config;

class HMMGaussian2State : public AI4BayesCode::kernel_control_mixin<HMMGaussian2State> {
    friend class AI4BayesCode::kernel_control_mixin<HMMGaussian2State>;
public:
    /// @param y      length-T observations (DATA)
    /// @param A      length-4 transition probabilities (DATA):
    ///               A[j*2 + k] = P(z_{t+1} = k | z_t = j), so A[0] + A[1]
    ///               = A[2] + A[3] = 1. This is the column-major flattening
    ///               of the 2x2 matrix whose column j+1 is the distribution
    ///               of z_{t+1} given z_t = j; an R matrix of that form is
    ///               passed as it is.
    /// @param pi     length-2 initial distribution (DATA)
    /// @param mu     length-2 emission means (DATA)
    /// @param sigma  common emission SD, > 0 (DATA)
    /// @param rng_seed  RNG seed (0 = std::random_device)
    /// @param keep_history  store every draw if true
    HMMGaussian2State(const arma::vec& y,
                      const arma::vec& A,  // length 4 (2x2)
                      const arma::vec& pi,           // length 2
                      const arma::vec& mu,                // length 2
                      double sigma,
                      int rng_seed = 1,
                      bool keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>("HMMGaussian2State")),
          keep_history_(keep_history)
    {
        if (y.n_elem < 2) ai4b::stop("y length must be >= 2");
        // The checks set_current applies to the same keys.
        check_data_("HMMGaussian2State", "y", y, y.n_elem);
        check_data_("HMMGaussian2State", "A", A, 0);
        check_data_("HMMGaussian2State", "pi", pi, 0);
        check_data_("HMMGaussian2State", "mu", mu, 0);
        check_data_("HMMGaussian2State", "sigma", arma::vec{sigma}, 0);
        T_ = y.n_elem;

        impl_->data().set("y",  y);
        impl_->data().set("A",  A);
        impl_->data().set("pi", pi);
        impl_->data().set("mu", mu);
        impl_->data().set("sigma", arma::vec{sigma});

        // Initial z: alternate 0/1.
        arma::vec z_init(T_);
        for (std::size_t t = 0; t < T_; ++t) z_init[t] = static_cast<double>(t % 2);
        impl_->data().set("z", z_init);

        impl_->data().declare_dependencies("z", {"y", "A", "pi", "mu", "sigma"});
        // Predict DAG: y_rep[t] = mu[z[t]] + sigma*epsilon
        // All three (z, mu, sigma) are direct generative parents of y_rep.
        impl_->data().declare_predict_edges("z",     {"y_rep"});
        impl_->data().declare_predict_edges("mu",    {"y_rep"});
        impl_->data().declare_predict_edges("sigma", {"y_rep"});

        // ---- Generative-DAG context (VIZ-ONLY; predict_at BFS never
        //      reads context_edges_). z_1 ~ Categorical(pi);
        //      z_t | z_{t-1} ~ Categorical(A_{z_{t-1},:}): the initial
        //      distribution pi and transition matrix A are z's
        //      generative parents. Drawn faded by ai4bayescode_plot_dag.
        impl_->data().declare_context_edges("pi", {"z"});
        impl_->data().declare_context_edges("A",  {"z"});
        impl_->data().set("y_rep", arma::vec(T_, arma::fill::zeros));
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d,
               std::mt19937_64& rng) {
                const arma::vec& z_cur = d.get("z");
                const arma::vec& mu    = d.get("mu");
                const double sigma     = d.get("sigma")[0];
                const std::size_t T    = z_cur.n_elem;
                std::normal_distribution<double> nd(0.0, 1.0);  // N(mean 0, SD 1), SD not variance; E[X] = 0
                arma::vec y_rep(T);
                for (std::size_t t = 0; t < T; ++t) {
                    const std::size_t k =
                        static_cast<std::size_t>(z_cur[t]);
                    y_rep[t] = mu[k] + sigma * nd(rng);
                }
                return y_rep;
            });

        // hmm_block with Gaussian emission.
        hmm_block_config cfg;
        cfg.name = "z";
        cfg.T = T_;
        cfg.K = 2;
        cfg.A_key = "A";
        cfg.pi_key = "pi";
        cfg.emission_logp =
            [](std::size_t t, std::size_t k, const block_context& ctx)
            -> double {
                const arma::vec& y  = ctx.at("y");
                const arma::vec& mu = ctx.at("mu");
                const double sigma  = ctx.at("sigma")[0];
                const double r      = y[t] - mu[k];
                return -0.5 * std::log(2.0 * M_PI)
                       - std::log(sigma)
                       - 0.5 * (r * r) / (sigma * sigma);
            };
        cfg.initial_z = z_init;
        impl_->add_child(std::make_unique<hmm_block>(std::move(cfg)));

        if (keep_history_) impl_->set_keep_history(true);
    }

    // ---- Canonical 6-method R interface ----

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        if (n_steps < 0) ai4b::stop("n_steps must be >= 0");
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    // Backend-neutral state_map: only z (the latent path) is sampled.
    // z is stored as a flat length-T arma::vec (state labels 0/1).
    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["z"] = impl_->data().get("z");      // length T
        return out;
    }

    // include_data = true: also every DATA key under its constructor name,
    // in the encoding set_current takes (A as the length-4 vector of the
    // constructor, sigma as a length-1 vector).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            for (const char* k : {"y", "A", "pi", "mu", "sigma"})
                out[k] = impl_->data().get(k);
        }
        return out;
    }

    // Accepted keys: z (parameter) and the DATA keys y, A, pi, mu, sigma,
    // any subset; any other key is ignored with one warning. Every key is
    // checked before anything is written, so a call that raises changes
    // nothing. T is fixed. No history row is added.
    void set_current(const AI4BayesCode::state_map& params) {
        ai4b::warn_ignored_set_current_keys("HMMGaussian2State::set_current", params,
            {"z",                                    // parameter
             "y", "A", "pi", "mu", "sigma"});        // DATA, constructor names
        const auto end  = params.end();
        const auto it_z = params.find("z");
        if (it_z != end) {
            const arma::vec& znew = it_z->second;
            if (znew.n_elem != T_)
                ai4b::stop("HMMGaussian2State::set_current: z has length %d, "
                           "expected T = %d", static_cast<int>(znew.n_elem),
                           static_cast<int>(T_));
            // hmm_block::set_current rounds each entry to a label and writes
            // it as it checks it, so the labels are checked here first.
            for (std::size_t t = 0; t < T_; ++t) {
                const double lab = std::round(znew[t]);
                if (!(lab == 0.0 || lab == 1.0))
                    ai4b::stop("HMMGaussian2State::set_current: z[%d] = %g "
                               "does not round to a state label in {0, 1}",
                               static_cast<int>(t + 1), znew[t]);
            }
        }
        for (const char* k : {"y", "A", "pi", "mu", "sigma"}) {
            const auto it = params.find(k);
            if (it != end)
                check_data_("HMMGaussian2State::set_current", k, it->second, T_);
        }

        if (it_z != end) {
            dynamic_cast<hmm_block&>(impl_->child(0)).set_current(it_z->second);
            // The block rounds z to state labels; the shared z is written
            // from the block, so predict_at({}) uses the same labels.
            impl_->sync_child(0);
        }
        // The emission density and the forward filter use the shared y, A,
        // pi, mu and sigma (the block context of every sweep); y_rep uses
        // the shared mu and sigma.
        for (const char* k : {"y", "A", "pi", "mu", "sigma"}) {
            const auto it = params.find(k);
            if (it != end) impl_->data().set(k, it->second);
        }
    }

    // Posterior predictive y_rep[t] ~ N(mu[z_t], sigma^2) at the T time
    // points (predict edges z, mu, sigma -> y_rep). The model declares no
    // data input: every key of new_data is ignored with one warning.
    // keep_history = TRUE and last_draw_only = FALSE: one row per stored
    // draw d, from the z of that draw; otherwise one row, from the current
    // z. Every value is drawn with predict_rng_.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data,
            bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        ai4b::warn_ignored_predict_keys("HMMGaussian2State::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());

        AI4BayesCode::history_map out;
        if (!use_history) {
            // The current z, the key the history loop installs per draw.
            block_context replaced;
            replaced["z"] = impl_->data().get("z");
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History mode: z (the block name of hmm_block) of each stored draw;
        // mu and sigma are DATA, at their shared value.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& z_hist   = hist.at("z");      // n_draws x T
        const arma::uword n_draws = z_hist.n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced;
            replaced["z"] = z_hist.row(d).t();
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

    AI4BayesCode::dag_info get_dag() const { return impl_->get_dag(); }
    AI4BayesCode::history_map get_history() const { return impl_->get_history(); }

private:
    // Checks of one DATA key, shared by the constructor and set_current;
    // `who` starts the message. y: length T, finite. A: length 4, entries in
    // [0, 1], A[0] + A[1] = A[2] + A[3] = 1. pi: length 2, entries in [0, 1],
    // sum 1. mu: length 2, finite. sigma: length 1, finite and > 0.
    static void check_data_(const char* who, const char* key,
                            const arma::vec& v, std::size_t T) {
        const std::string k(key);
        const int n = static_cast<int>(v.n_elem);
        const auto in01 = [&v]() {
            for (const double a : v) if (!(a >= 0.0 && a <= 1.0)) return false;
            return true;
        };
        if (k == "y") {
            if (v.n_elem != T)
                ai4b::stop("%s: y has length %d; T = %d is fixed (z, the forward "
                           "filter and y_rep have length T): construct a new "
                           "model to change T", who, n, static_cast<int>(T));
            if (!v.is_finite()) ai4b::stop("%s: y must be finite", who);
        } else if (k == "A") {
            if (v.n_elem != 4)
                ai4b::stop("%s: A has length %d, expected 4 (A[j*2 + k] = "
                           "P(z_{t+1} = k | z_t = j))", who, n);
            if (!in01() || std::abs((v[0] + v[1]) - 1.0) > 1e-8 ||
                std::abs((v[2] + v[3]) - 1.0) > 1e-8)
                ai4b::stop("%s: A entries must lie in [0, 1] with A[0] + A[1] = "
                           "A[2] + A[3] = 1 (got %g + %g and %g + %g)", who,
                           v[0], v[1], v[2], v[3]);
        } else if (k == "pi") {
            if (v.n_elem != 2)
                ai4b::stop("%s: pi has length %d, expected 2", who, n);
            if (!in01() || std::abs((v[0] + v[1]) - 1.0) > 1e-8)
                ai4b::stop("%s: pi entries must lie in [0, 1] and sum to 1 "
                           "(got %g + %g)", who, v[0], v[1]);
        } else if (k == "mu") {
            if (v.n_elem != 2)
                ai4b::stop("%s: mu has length %d, expected 2", who, n);
            if (!v.is_finite()) ai4b::stop("%s: mu must be finite", who);
        } else if (k == "sigma") {
            if (!(v.n_elem == 1 && std::isfinite(v[0]) && v[0] > 0.0))
                ai4b::stop("%s: sigma must be one finite value > 0", who);
        }
    }

    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    std::size_t                      T_ = 0;
};

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(HMMGaussian2State_module) {
    Rcpp::class_<HMMGaussian2State>("HMMGaussian2State")
        .constructor<arma::vec, arma::vec, arma::vec, arma::vec, double,
                     int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::vec, arma::vec, arma::vec, arma::vec, double,
                     int, bool>(
            "Construct with y (length T observations), A (length 4, "
            "A[j*2 + k] = P(z_{t+1} = k | z_t = j): the column-major "
            "flattening of the 2x2 matrix whose column j+1 is the "
            "distribution of z_{t+1} given z_t = j), pi (length 2 initial), "
            "mu (length 2 emission means), sigma (common emission sd), "
            "rng_seed = 1, keep_history = FALSE. y, A, pi, mu and sigma are "
            "DATA (no default). Runs forward-filter backward-sample on z "
            "via hmm_block.")
        .method("step", (void (HMMGaussian2State::*)())    &HMMGaussian2State::step, "Run one sweep.")
        .method("step", (void (HMMGaussian2State::*)(int)) &HMMGaussian2State::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(HMMGaussian2State)
        .method("set_current", &HMMGaussian2State::set_current,
                "set_current(list(...)), any subset of the accepted keys. "
                "Parameter: z (length T, state labels 0 / 1; each entry is "
                "rounded to the nearest label). DATA, under the constructor "
                "names: y (length T observations), A (length 4, A[j*2 + k] = "
                "P(z_{t+1} = k | z_t = j), entries in [0, 1], A[0] + A[1] = "
                "A[2] + A[3] = 1), pi (length 2, sums to 1), mu (length 2 "
                "emission means), sigma (length 1, > 0); each can be written "
                "alone. T is fixed: a y of another length raises an error "
                "(construct a new model to change T). No read-only key and "
                "no STRUCTURE argument. Any other key is ignored with one "
                "warning. Every key is checked before anything is written; "
                "no history row is added.")
        .method("predict_at",
                (AI4BayesCode::history_map (HMMGaussian2State::*)(const AI4BayesCode::state_map&) const)
                    &HMMGaussian2State::predict_at,
                "predict_at(list()) returns y_rep, y_rep[t] ~ N(mu[z_t], "
                "sigma^2) at the T time points: with keep_history = TRUE one "
                "row per stored draw of z, else one row from the current z. "
                "No data input is declared: every key of new_data is ignored "
                "with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (HMMGaussian2State::*)(const AI4BayesCode::state_map&, bool) const)
                    &HMMGaussian2State::predict_at,
                "predict_at(new_data, last_draw_only): TRUE returns one row, "
                "from the current z, without discarding the history.")
        .method("get_dag",     &HMMGaussian2State::get_dag)
        .method("get_history", &HMMGaussian2State::get_history)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(HMMGaussian2State);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(HMMGaussian2State, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<HMMGaussian2State>(m, "HMMGaussian2State")
        .def(pybind11::init<arma::vec, arma::vec, arma::vec, arma::vec,
                            double, int, bool>(),
             pybind11::arg("y"),
             pybind11::arg("A"),
             pybind11::arg("pi"),
             pybind11::arg("mu"),
             pybind11::arg("sigma"),
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (HMMGaussian2State::*)())    &HMMGaussian2State::step, "Run one sweep.")
        .def("step", (void (HMMGaussian2State::*)(int)) &HMMGaussian2State::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(HMMGaussian2State)
        .def("set_current", &HMMGaussian2State::set_current,
             pybind11::arg("params"))
        .def("predict_at",
             (AI4BayesCode::history_map (HMMGaussian2State::*)(const AI4BayesCode::state_map&, bool) const)
                 &HMMGaussian2State::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",     &HMMGaussian2State::get_dag)
        .def("get_history", &HMMGaussian2State::get_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(HMMGaussian2State);
}
#endif

//==============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (pure C++; no Rcpp, no pybind).
//
//  Simulates a 2-state Gaussian HMM from a KNOWN transition matrix, initial
//  distribution, emission means and sd, AND a known latent state path z*.
//  Then fits the hmm_block (A / pi / mu / sigma FIXED at truth, exactly as the
//  model intends -- only z is sampled) and checks that the per-timestep
//  posterior-mode state path recovers z*.
//
//  State is read through the FULL CONTRACT get_current() (key "z").
//==============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
int main() {
    // ---- Known truth -------------------------------------------------------
    const std::size_t T = 400;
    // Sticky transition matrix (row-major 2x2): stay w.p. 0.92, switch 0.08.
    const arma::vec A   = { 0.92, 0.08,
                            0.08, 0.92 };
    const arma::vec pi0 = { 0.5, 0.5 };
    const arma::vec mu  = { -2.0, 2.0 };   // well-separated relative to sigma
    const double    sigma = 1.0;

    // ---- Simulate latent path z* and emissions y --------------------------
    std::mt19937_64 sim_rng(2026);
    std::uniform_real_distribution<double> unif(0.0, 1.0);  // U[0, 1); E[X] = 0.5
    std::normal_distribution<double>       gz(0.0, 1.0);    // N(mean 0, SD 1), SD not variance; E[X] = 0

    arma::vec z_true(T);
    arma::vec y(T);

    // initial state from pi0
    std::size_t z_prev = (unif(sim_rng) < pi0[0]) ? 0u : 1u;
    z_true[0] = static_cast<double>(z_prev);
    y[0]      = mu[z_prev] + sigma * gz(sim_rng);
    for (std::size_t t = 1; t < T; ++t) {
        // transition: A row z_prev
        const double stay = A[z_prev * 2 + z_prev];
        std::size_t z_cur;
        if (unif(sim_rng) < stay) z_cur = z_prev;
        else                      z_cur = 1u - z_prev;
        z_true[t] = static_cast<double>(z_cur);
        y[t]      = mu[z_cur] + sigma * gz(sim_rng);
        z_prev    = z_cur;
    }

    // ---- Fit: only z is sampled (A, pi, mu, sigma fixed at truth) ---------
    HMMGaussian2State model(y, A, pi0, mu, sigma, /*rng_seed=*/7,
                            /*keep_history=*/false);
    model.step(200);   // warmup sweeps (FFBS is exact; just burn label noise)

    // Accumulate per-timestep posterior smoothing marginals P(z_t = 1).
    const int M = 2000;
    arma::vec p1(T, arma::fill::zeros);
    for (int s = 0; s < M; ++s) {
        model.step(1);
        const auto gc = model.get_current();          // copy (avoids dangling ref)
        const arma::vec& z = gc.at("z");              // key from get_current()
        for (std::size_t t = 0; t < T; ++t)
            if (static_cast<int>(z[t]) == 1) p1[t] += 1.0;
    }
    p1 /= static_cast<double>(M);

    // ---- Posterior-mode path + recovery metrics ---------------------------
    std::size_t n_correct = 0;
    double      sum_p_at_truth = 0.0;
    for (std::size_t t = 0; t < T; ++t) {
        const int z_hat   = (p1[t] >= 0.5) ? 1 : 0;
        const int z_star  = static_cast<int>(z_true[t]);
        if (z_hat == z_star) ++n_correct;
        sum_p_at_truth += (z_star == 1) ? p1[t] : (1.0 - p1[t]);
    }
    const double acc        = static_cast<double>(n_correct) / static_cast<double>(T);
    const double mean_p_true = sum_p_at_truth / static_cast<double>(T);
    const double naive_acc   = 0.5;   // coin-flip baseline

    std::printf("HMMGaussian2State demo: T=%zu  sweeps=%d\n", T, M);
    std::printf("  posterior-mode path accuracy = %.3f  (naive baseline %.2f)\n",
                acc, naive_acc);
    std::printf("  mean P(z_t = z*_t)           = %.3f\n", mean_p_true);

    // Well-separated means (|mu|=2, sigma=1) + sticky chain => FFBS should
    // recover the path on the large majority of timesteps and dominate the
    // coin-flip baseline; marginals should concentrate above 0.5 at truth.
    const bool ok = (acc > 0.85) && (acc > naive_acc + 0.30) &&
                    (mean_p_true > 0.80);
    std::printf("%s\n",
                ok ? "[demo PASS] FFBS recovers the latent state path"
                   : "[demo FAIL] FFBS did not recover the latent path");
    return ok ? 0 : 1;
}
#endif
