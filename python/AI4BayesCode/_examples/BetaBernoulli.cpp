// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  BetaBernoulli.cpp
//
//  Test example for sampling a Beta-distributed parameter p in (0, 1)
//  using NUTS with constraints::interval(0, 1).
//
//  A parameter constrained to [0, 1] is sampled on the interval scale via
//  constraints::interval(0, 1), which keeps NUTS on an unconstrained space
//  while respecting both bounds.
//
//  Model
//  -----
//      y_i | p  ~ Bernoulli(p),   i = 1..N
//      p        ~ Beta(a, b)
//
//  Analytic posterior: p | y ~ Beta(a + sum(y), b + N - sum(y))
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("BetaBernoulli")
//   set.seed(2026)
//   N <- 500; p_true <- 0.30            # N Bernoulli trials, true success prob
//   y <- as.numeric(runif(N) < p_true)  # 0/1 data vector
//   # new(BetaBernoulli, y, a = 2, b = 2, rng_seed = seed, keep_history = TRUE):
//   #   y = data, a = 2 / b = 2 Beta prior shapes (default a = b = 1)
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(BetaBernoulli, y, a = 2, b = 2, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(BetaBernoulli, y, a = 2, b = 2, rng_seed = 7L, keep_history = TRUE)
//   m$step(2500); str(m$get_current())  # posterior mean p ~= (a+sum_y)/(a+b+N)
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(2026)
//   N, p_true = 500, 0.30
//   y = (rng.random(N) < p_true).astype(float)        # 0/1 data vector
//   Mod = AI4BayesCode.example("BetaBernoulli")
//   # BetaBernoulli(y, a=2.0, b=2.0, rng_seed=seed, keep_history=True): Beta(2, 2) prior
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.BetaBernoulli(y, a=2.0, b=2.0, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.BetaBernoulli(y, a=2.0, b=2.0, rng_seed=7, keep_history=True)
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
#include "AI4BayesCode/nuts_block.hpp"
#include "AI4BayesCode/composite_block.hpp"
#include "AI4BayesCode/constraints.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::nuts_block;
using AI4BayesCode::nuts_block_config;

namespace constraints = AI4BayesCode::constraints;

namespace {

// --------------------------------------------------------------------------
//  p (scalar, in (0, 1))
//
//  Natural-scale log density:
//      log p(p | y, a, b) = (a + sum_y - 1)*log(p) + (b + N - sum_y - 1)*log(1-p)
//
//  Gradient on natural (p) scale:
//      d/dp = (a + sum_y - 1)/p - (b + N - sum_y - 1)/(1-p)
//
//  The interval constraint Jacobian (logit transform) is added by
//  constraints::interval::wrap. Do NOT include it here.
// --------------------------------------------------------------------------
double p_log_density(const arma::vec& p_nat,
                     const block_context& ctx,
                     arma::vec* grad_nat) {
    const double p     = p_nat[0];
    const double sum_y = ctx.at("sum_y")[0];
    const double N     = ctx.at("N")[0];
    const double a     = ctx.at("a")[0];
    const double b     = ctx.at("b")[0];

    // Boundary check
    if (p <= 0.0 || p >= 1.0) {
        return -std::numeric_limits<double>::infinity();
    }

    const double alpha_post = a + sum_y - 1.0;
    const double beta_post  = b + N - sum_y - 1.0;

    const double lp = alpha_post * std::log(p)
                    + beta_post  * std::log(1.0 - p);

    if (grad_nat) {
        grad_nat->set_size(1);
        (*grad_nat)[0] = alpha_post / p - beta_post / (1.0 - p);
    }
    return lp;
}

} // anonymous namespace

class BetaBernoulli : public AI4BayesCode::kernel_control_mixin<BetaBernoulli> {
    friend class AI4BayesCode::kernel_control_mixin<BetaBernoulli>;
public:
    BetaBernoulli(const arma::vec& y, double a = 1.0, double b = 1.0, int rng_seed = 1,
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
          impl_(std::make_unique<composite_block>("BetaBernoulli")),
          keep_history_(keep_history)
    {
        const double N     = static_cast<double>(y.n_elem);
        const double sum_y = arma::sum(y);

        // Prior mean as initial p
        double p_init = a / (a + b);
        // Clamp away from boundaries
        p_init = std::max(0.01, std::min(0.99, p_init));

        impl_->data().set("y",     y);   // DATA: get_current(TRUE), set_current, y_rep length
        impl_->data().set("sum_y", arma::vec{sum_y});
        impl_->data().set("N",     arma::vec{N});
        impl_->data().set("a",     arma::vec{a});
        impl_->data().set("b",     arma::vec{b});
        impl_->data().set("p",     arma::vec{p_init});

        impl_->data().declare_dependencies("p", {"sum_y", "N", "a", "b"});

        // ---- Predict DAG: p -> y_rep (iid Bernoulli posterior predictive)
        impl_->data().declare_predict_edges("p", {"y_rep"});

        // ---- Generative-DAG context (VIZ-ONLY; predict_at BFS never
        //      reads context_edges_). p ~ Beta(a, b): the Beta
        //      hyperparameters are p's prior parents, drawn faded by
        //      ai4bayescode_plot_dag so the full generative story is visible.
        impl_->data().declare_context_edges("a", {"p"});
        impl_->data().declare_context_edges("b", {"p"});

        impl_->data().set("y_rep", arma::vec(y.n_elem, arma::fill::zeros));

        // N = the length of the current y, computed on every call (never
        // captured): after set_current writes a y of another length, y_rep has
        // that length.
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d,
               std::mt19937_64& rng) {
                const double p = d.get("p")[0];
                const std::size_t N_obs = d.get("y").n_elem;
                std::bernoulli_distribution bern(p);  // Bernoulli(success probability p); E[X] = p
                arma::vec y_rep(N_obs);
                for (std::size_t i = 0; i < N_obs; ++i) {
                    y_rep[i] = bern(rng) ? 1.0 : 0.0;
                }
                return y_rep;
            });

        // p stays on a standalone nuts_block, which is the EXCEPTION under the
        // scalar rule (codegen_priors.md Sec.2b.1): a scalar broken out on its
        // own normally takes univariate_slice_sampling_block. It is kept here
        // because this is the case the exception is written for -- the gradient
        // is two divisions reusing alpha_post / beta_post already formed for the
        // density, so it is nearly free, and the conditional does not move
        // between sweeps (no Gibbs siblings; the data change only through
        // set_current, after which a readapt_NUTS call re-tunes the step
        // size), so the frozen step size stays valid. It is also the example
        // that checks against the ANALYTIC Beta posterior, which makes it the
        // right place to keep NUTS.
        nuts_block_config cfg;
        cfg.name = "p";

        // CRITICAL: use interval(0, 1) constraint, not positive or real.
        // p lives in (0, 1), so the unconstraining transform is logit.
        cfg.initial_unc = constraints::interval::unconstrain(
            arma::vec{p_init}, 0.0, 1.0);
        cfg.constrain = [](const arma::vec& unc) {
            return constraints::interval::constrain(unc, 0.0, 1.0);
        };
        cfg.unconstrain = [](const arma::vec& nat) {
            return constraints::interval::unconstrain(nat, 0.0, 1.0);
        };
        cfg.log_density_grad =
            [](const arma::vec& p_unc, const block_context& ctx,
               arma::vec* grad) {
                return constraints::interval::wrap(
                    p_unc, grad, 0.0, 1.0,
                    [&](const arma::vec& p_nat, arma::vec* grad_nat) {
                        return p_log_density(p_nat, ctx, grad_nat);
                    });
            };

        impl_->add_child(std::make_unique<nuts_block>(std::move(cfg)));

        // ---- Enable history recording if requested ----------------------
        if (keep_history_) {
            impl_->set_keep_history(true);
        }
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["p"] = impl_->data().get("p");
        return out;
    }

    /// get_current(true): get_current() plus the DATA key y (the 0/1 vector
    /// last passed to the constructor or to set_current).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) out["y"] = impl_->data().get("y");   // DATA, constructor name
        return out;
    }

    /// Keys: p (parameter) and y (DATA). A key outside {p, y} is ignored with
    /// one warning. Every key is validated before anything is written.
    void set_current(const AI4BayesCode::state_map& params) {
        ai4b::warn_ignored_set_current_keys("BetaBernoulli::set_current", params,
                                            {"p",     // parameter
                                             "y"});   // DATA, constructor name
        const auto end  = params.end();
        const auto it_p = params.find("p");
        const auto it_y = params.find("y");

        // Validate every key; nothing is written before this block ends.
        if (it_p != end) {
            if (it_p->second.n_elem != 1)
                ai4b::stop("BetaBernoulli::set_current: p has length %d, expected 1",
                           static_cast<int>(it_p->second.n_elem));
            const double pv = it_p->second[0];
            if (!(pv > 0.0 && pv < 1.0))
                ai4b::stop("BetaBernoulli::set_current: p = %g, expected a value in (0, 1)", pv);
        }
        if (it_y != end) {
            const arma::vec& y_new = it_y->second;
            if (y_new.n_elem == 0)
                ai4b::stop("BetaBernoulli::set_current: y has length 0, expected at least one 0/1 value");
            for (arma::uword i = 0; i < y_new.n_elem; ++i)
                if (!(y_new[i] == 0.0 || y_new[i] == 1.0))
                    ai4b::stop("BetaBernoulli::set_current: y[%d] = %g, expected 0 or 1",
                               static_cast<int>(i) + 1, y_new[i]);
        }

        // Write every copy step() uses.
        if (it_p != end) {
            const arma::vec p_new{it_p->second[0]};
            // An unchanged value is not reloaded, so set_current(get_current())
            // leaves the block's unconstrained state bit-identical.
            if (!same_bits_(p_new, impl_->child(0).current()))
                dynamic_cast<nuts_block&>(impl_->child(0)).set_current(p_new);
            impl_->data().set("p", p_new);
        }
        if (it_y != end) {
            // Dynamic N: y may be written with any length. sum_y and N (the
            // context of p) are recomputed from it; y_rep takes the length of
            // y at predict time. A new N discards the stored draws.
            const arma::vec& y_new = it_y->second;
            const bool new_N = y_new.n_elem != impl_->data().get("y").n_elem;
            impl_->data().set("y",     y_new);
            impl_->data().set("sum_y", arma::vec{arma::accu(y_new)});
            impl_->data().set("N",     arma::vec{static_cast<double>(y_new.n_elem)});
            if (new_N) {
                impl_->data().set("y_rep", arma::vec(y_new.n_elem, arma::fill::zeros));
                if (keep_history_) clear_history();   // the mixin's clear_history()
            }
        }
    }

    // predict_at: posterior predictive y_rep (length N iid Bernoulli(p), N =
    // the length of the current y). No data inputs are declared: every key of
    // new_data is ignored, with one warning. History path -> n_draws x N
    // matrix; single-draw path -> 1 x N matrix.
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
        ai4b::warn_ignored_predict_keys("BetaBernoulli::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());

        AI4BayesCode::history_map out;

        if (!use_history) {
            // One row from the current state; p is installed as the history
            // path installs it per draw.
            block_context replaced;
            replaced["p"] = impl_->data().get("p");
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // One row per retained draw: draw d's p in a fresh replaced context.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& p_hist = hist.at("p");
        const arma::uword n_draws = p_hist.n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced;
            replaced["p"] = p_hist.row(d).t();
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_)) {
                auto it = out.find(kv.first);
                if (it == out.end())
                    it = out.emplace(kv.first, arma::mat(n_draws, kv.second.n_elem)).first;
                it->second.row(d) = kv.second.t();
            }
        }
        return out;
    }

    // Full model DAG (gibbs_reads + gibbs_invalidates + predict_edges +
    // data_inputs). See composite_block::get_dag().
    AI4BayesCode::dag_info get_dag() const { return impl_->get_dag(); }

    // ---- History access --------------------------------------------------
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
    // Same length and the same bits in every element.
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
};

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(BetaBernoulli_module) {
    Rcpp::class_<BetaBernoulli>("BetaBernoulli")
        .constructor<arma::vec, double, double, int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::vec, double, double, int, bool>(
            "Construct with: y (0/1 vector), Beta prior a, b, seed, "
            "keep_history (default FALSE).")
        .method("step", (void (BetaBernoulli::*)())    &BetaBernoulli::step, "Run one sweep.")
        .method("step", (void (BetaBernoulli::*)(int)) &BetaBernoulli::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(BetaBernoulli)
        .method("set_current", &BetaBernoulli::set_current,
                "set_current(params), params a named list of any subset of: p (parameter; one value in (0, 1)); y (DATA; the 0/1 observations, any length >= 1: dynamic N, y is the only observation-indexed key; sum_y and N are recomputed from it, and a new length discards the stored draws). A key outside {p, y} is ignored with one warning. No read-only keys; no STRUCTURE arguments (a and b are settings fixed at construction). set_current does not re-tune NUTS; call readapt_NUTS(n, FALSE, -1L) after a y write to re-tune the step size for the new data.")
        .method("predict_at",
                (AI4BayesCode::history_map (BetaBernoulli::*)(const AI4BayesCode::state_map&) const)
                    &BetaBernoulli::predict_at,
                "predict_at(new_data): y_rep, N iid Bernoulli(p) draws with N = length(y), one row per stored draw (keep_history = TRUE) or one row from the current p. No data inputs: every key of new_data is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (BetaBernoulli::*)(const AI4BayesCode::state_map&, bool) const)
                    &BetaBernoulli::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",     &BetaBernoulli::get_dag)
        .method("get_history", &BetaBernoulli::get_history)
        AI4BAYESCODE_BIND_READAPT_NUTS(BetaBernoulli)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(BetaBernoulli);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(BetaBernoulli, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<BetaBernoulli>(m, "BetaBernoulli")
        .def(pybind11::init<arma::vec, double, double, int, bool>(),
             pybind11::arg("y"),
             pybind11::arg("a") = 1.0, pybind11::arg("b") = 1.0,
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false,
             "Bayesian Beta-Bernoulli conjugate. p ~ Beta(a,b); "
             "y ~ Bernoulli(p). p is sampled by a nuts_block under "
             "constraints::interval(0, 1).")
        .def("step", (void (BetaBernoulli::*)())    &BetaBernoulli::step, "Run one sweep.")
        .def("step", (void (BetaBernoulli::*)(int)) &BetaBernoulli::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(BetaBernoulli)
        .def("set_current", &BetaBernoulli::set_current, pybind11::arg("params"))
        .def("predict_at",
             (AI4BayesCode::history_map (BetaBernoulli::*)(const AI4BayesCode::state_map&, bool) const)
                 &BetaBernoulli::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",     &BetaBernoulli::get_dag)
        .def("get_history", &BetaBernoulli::get_history)
        AI4BAYESCODE_PYBIND_READAPT_NUTS(BetaBernoulli)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(BetaBernoulli);
}
#endif

#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
// ============================================================================
//  Standalone demo: simulate Bernoulli(p_true) data, fit p with NUTS under the
//  interval(0, 1) constraint, and confirm the sampled posterior mean recovers
//  both the analytic Beta-posterior mean and the data-generating p_true.
//
//  Analytic check: with prior Beta(a, b),
//      p | y ~ Beta(a + sum_y, b + N - sum_y),  posterior mean = (a+sum_y)/(a+b+N).
//  The NUTS posterior mean must match this closed form (the real correctness
//  test) and also land near p_true.
// ============================================================================
int main() {
    const std::size_t N      = 400;
    const double      p_true  = 0.30;
    const double      a       = 2.0;   // Beta prior shape
    const double      b       = 2.0;   // Beta prior shape

    // ---- Simulate Bernoulli(p_true) data ------------------------------------
    std::mt19937_64 sim_rng(123);
    std::bernoulli_distribution gen(p_true);  // Bernoulli(success probability p_true); E[X] = p_true
    arma::vec y(N);
    double sum_y = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        y[i] = gen(sim_rng) ? 1.0 : 0.0;
        sum_y += y[i];
    }

    // ---- Analytic posterior (the ground truth for the sampler) --------------
    const double post_a    = a + sum_y;
    const double post_b    = b + static_cast<double>(N) - sum_y;
    const double post_mean = post_a / (post_a + post_b);

    // ---- Fit p with constrained NUTS ----------------------------------------
    BetaBernoulli model(y, a, b, /*rng_seed=*/7, /*keep_history=*/false);
    model.step(800);   // warmup + adaptation

    double p_bar = 0.0;
    const int M = 4000;
    for (int s = 0; s < M; ++s) {
        model.step(1);
        p_bar += model.get_current().at("p")[0];
    }
    p_bar /= static_cast<double>(M);

    std::printf("BetaBernoulli demo: N=%zu  sum_y=%.0f  p_true=%.3f\n",
                N, sum_y, p_true);
    std::printf("  NUTS posterior mean p_hat = %.4f\n", p_bar);
    std::printf("  analytic posterior mean   = %.4f\n", post_mean);
    std::printf("  abs err vs analytic       = %.4f\n",
                std::abs(p_bar - post_mean));
    std::printf("  abs err vs p_true         = %.4f\n",
                std::abs(p_bar - p_true));

    // The sampler is correct iff it reproduces the closed-form posterior mean
    // (tight tolerance); recovering p_true is the looser sanity check.
    const bool ok = std::abs(p_bar - post_mean) < 0.01 &&
                    std::abs(p_bar - p_true)    < 0.05;
    std::printf("%s\n",
                ok ? "[demo PASS] constrained NUTS matches analytic Beta posterior"
                   : "[demo FAIL] posterior mean off");
    return ok ? 0 : 1;
}
#endif
