// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  GaussianLocationScale.cpp
//
//  Gaussian location-scale model. mu and sigma are sampled together by a
//  single joint_nuts_block, which mixes their posterior correlation directly.
//
//  Model
//  ---------------------------------------------
//      y_i | mu, sigma  ~ Normal(mu, sigma^2),      i = 1..N
//      mu               ~ Normal(0, 100^2)
//      sigma            ~ Jeffreys, p(sigma) ∝ 1/sigma
//
//  Block decomposition
//  -------------------
//      (mu, sigma) : ONE joint_nuts_block, sub_params
//                    [{ "mu", 1, REAL }, { "sigma", 1, POSITIVE }].
//      The joint log-density is the FULL joint log p(mu, sigma | y) on the
//      NATURAL scale (the sum of every model term, each appearing exactly
//      once); joint_nuts_block adds the POSITIVE-slice Jacobian (+log sigma)
//      internally. In terms of the full conditionals:
//        - mu conditional:    -0.5 sum_sq/sigma^2 - 0.5 mu^2/prior_var
//        - sigma conditional: -(N+1) log sigma   - 0.5 sum_sq/sigma^2
//        joint = likelihood (-N log sigma - sum_sq/(2 sigma^2))
//              + mu prior   (-0.5 mu^2/prior_var)
//              + Jeffreys   (-log sigma)
//              = -(N+1) log sigma - 0.5 sum_sq/sigma^2 - 0.5 mu^2/prior_var.
//
// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("GaussianLocationScale")
//   set.seed(42); N <- 200
//   y <- rnorm(N, mean = 3, sd = 2)                # DGP: N(mean mu = 3, SD sigma = 2); E[y] = 3
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(GaussianLocationScale, y, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(GaussianLocationScale, y, rng_seed = 7L, keep_history = TRUE)
//   m$step(2500); str(m$get_current())             # mu_hat ~ 3, sigma_hat ~ 2
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(42); N = 200
//   y = rng.normal(3.0, 2.0, N)                    # DGP: N(mean mu = 3, SD sigma = 2); E[y] = 3
//   Mod = AI4BayesCode.example("GaussianLocationScale")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.GaussianLocationScale(y, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.GaussianLocationScale(y, rng_seed=7, keep_history=True)
//   m.step(2500); print(m.get_current())
// @example:end
// ============================================================================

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
#include "AI4BayesCode/joint_nuts_block.hpp"
#include "AI4BayesCode/composite_block.hpp"
#include "AI4BayesCode/constraints.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::joint_nuts_block;
using AI4BayesCode::joint_nuts_block_config;
using AI4BayesCode::joint_nuts_sub_param;
using AI4BayesCode::joint_constraint;

namespace constraints = AI4BayesCode::constraints;

namespace {

// ----------------------------------------------------------------------------
//  Joint natural-scale log-density of (mu, sigma) given y.
//
//  theta_cat = [ mu, sigma ]  (NATURAL scale; sigma > 0 guaranteed by the
//  POSITIVE sub-param transform inside joint_nuts_block).
//
//  lp(mu, sigma) = -(N+1) log(sigma) - 0.5 sum_sq/sigma^2 - 0.5 mu^2/prior_var
//  d/d mu        =  sum_resid/sigma^2 - mu/prior_var
//  d/d sigma     = -(N+1)/sigma + sum_sq/sigma^3
//
//  sum_resid = sum(y - mu),  sum_sq = sum((y - mu)^2).
//
//  The POSITIVE Jacobian (+log sigma) for the sigma slice is added by
//  joint_nuts_block; this function must NOT include it (exactly as the
//  single-block version's sigma_natural_log_density omits it).
// ----------------------------------------------------------------------------
double location_scale_joint_log_density(const arma::vec& theta_cat,
                                        const block_context& ctx,
                                        arma::vec* grad_nat) {
    if (theta_cat.n_elem != 2)   // dimension assert (validator #11.6)
        ai4b::stop("GaussianLocationScale joint log-density: theta_cat has length %d, "
                   "expected 2 (mu, sigma)", (int)theta_cat.n_elem);
    const double mu    = theta_cat[0];
    const double sigma = theta_cat[1];
    const arma::vec& y = ctx.at("y");

    const double sigma2    = sigma * sigma;
    const double sigma3    = sigma2 * sigma;
    const double prior_var = 100.0 * 100.0;
    const double N         = static_cast<double>(y.n_elem);

    double sum_resid = 0.0;
    double sum_sq    = 0.0;
    for (std::size_t i = 0; i < y.n_elem; ++i) {
        const double r = y[i] - mu;
        sum_resid += r;
        sum_sq    += r * r;
    }

    const double lp =
        -(N + 1.0) * std::log(sigma)
        - 0.5 * sum_sq / sigma2
        - 0.5 * mu * mu / prior_var;

    if (grad_nat) {
        grad_nat->set_size(2);
        (*grad_nat)[0] = sum_resid / sigma2 - mu / prior_var;        // d/d mu
        (*grad_nat)[1] = -(N + 1.0) / sigma + sum_sq / sigma3;       // d/d sigma
    }
    return lp;
}

} // anonymous namespace

class GaussianLocationScale : public AI4BayesCode::kernel_control_mixin<GaussianLocationScale> {
    friend class AI4BayesCode::kernel_control_mixin<GaussianLocationScale>;
public:
    GaussianLocationScale(const arma::vec& y,
                               int    rng_seed = 1,
                               bool   keep_history = false)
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
          impl_(std::make_unique<composite_block>("GaussianLocationScale")),
          keep_history_(keep_history)
    {
        if (y.n_elem == 0)
            ai4b::stop("GaussianLocationScale: y has length 0; expected at least 1 observation");
        const double mu_init    = arma::mean(y);
        const double sigma_init = std::max(arma::stddev(y), 1e-3);

        impl_->data().set("y",     y);
        impl_->data().set("mu",    arma::vec{mu_init});
        impl_->data().set("sigma", arma::vec{sigma_init});

        // The joint block's dependencies are keyed under the JOINT BLOCK NAME
        // ("mu_sigma_joint"), NOT the sub-param names -- the composite builds the
        // block's context by looking up dependencies under the block name (cf.
        // IRT1PL_joint). It is the union of what mu and sigma each read from
        // data(): just y (mu, sigma come from the block's own concatenated draw).
        impl_->data().declare_dependencies("mu_sigma_joint", {"y"});

        impl_->data().declare_predict_edges("mu",    {"y_rep"});
        impl_->data().declare_predict_edges("sigma", {"y_rep"});
        impl_->data().set("y_rep", arma::vec(y.n_elem, arma::fill::zeros));

        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d,
               std::mt19937_64& rng) {
                const std::size_t N_obs = d.get("y").n_elem;  // per call, never captured
                const double mu = d.get("mu")[0];
                const double s  = d.get("sigma")[0];
                std::normal_distribution<double> norm(0.0, 1.0);  // N(mean 0, SD 1), SD not variance; E[X] = 0
                arma::vec y_rep(N_obs);
                for (std::size_t i = 0; i < N_obs; ++i)
                    y_rep[i] = mu + s * norm(rng);
                return y_rep;
            });

        // ---- ONE joint_nuts_block over (mu, sigma) -----------------------
        {
            joint_nuts_block_config cfg;
            cfg.name = "mu_sigma_joint";
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "mu", 1, joint_constraint::REAL });
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "sigma", 1, joint_constraint::POSITIVE });
            // initial_cat is NATURAL-scale: [mu_init, sigma_init].
            cfg.initial_cat = arma::vec{ mu_init, sigma_init };
            cfg.log_density_grad = &location_scale_joint_log_density;
            impl_->add_child(std::make_unique<joint_nuts_block>(std::move(cfg)));
        }

        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["mu"]    = impl_->data().get("mu");
        out["sigma"] = impl_->data().get("sigma");
        return out;
    }

    /// include_data = true adds the DATA key y (length N) under its
    /// constructor name.
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) out["y"] = impl_->data().get("y");
        return out;
    }

    void set_current(const AI4BayesCode::state_map& params) {
        // 1. Keys outside this list are ignored, with one warning.
        ai4b::warn_ignored_set_current_keys("GaussianLocationScale::set_current", params,
            {"mu", "sigma",              // parameters
             "y"});                      // DATA, constructor name
        const auto end   = params.end();
        const auto it_mu = params.find("mu"), it_sg = params.find("sigma"),
                   it_y  = params.find("y");

        // 2. Validate every key; nothing is written before this block ends,
        //    so a call that raises leaves the state unchanged.
        if (it_mu != end && it_mu->second.n_elem != 1)
            ai4b::stop("GaussianLocationScale::set_current: mu has length %d, expected 1",
                       (int)it_mu->second.n_elem);
        if (it_sg != end && it_sg->second.n_elem != 1)
            ai4b::stop("GaussianLocationScale::set_current: sigma has length %d, expected 1",
                       (int)it_sg->second.n_elem);
        if (it_sg != end && !(it_sg->second[0] > 0.0))
            ai4b::stop("GaussianLocationScale::set_current: sigma must be strictly "
                       "positive; received %g", it_sg->second[0]);
        if (it_y != end && it_y->second.n_elem == 0)
            ai4b::stop("GaussianLocationScale::set_current: y has length 0; expected at "
                       "least 1 observation");

        // 3. Write every copy step() uses: the joint block (natural-scale
        //    [mu, sigma]) and the shared keys.
        if (it_mu != end || it_sg != end) {
            arma::vec cat_new(2);                  // [mu, sigma]
            cat_new[0] = (it_mu != end ? it_mu->second : impl_->data().get("mu"))[0];
            cat_new[1] = (it_sg != end ? it_sg->second : impl_->data().get("sigma"))[0];
            auto& jb = dynamic_cast<joint_nuts_block&>(impl_->child(0));
            jb.set_current(cat_new);
            // shared keys = the values the block publishes: a constrained slot round-trips
            // through its transform (exp(log v) can differ from v in the last bit)
            for (const auto& kv : jb.current_named_outputs()) impl_->data().set(kv.first, kv.second);
        }
        // Dynamic N: y is the only per-observation DATA key, and
        // location_scale_joint_log_density and the y_rep refresher compute N
        // as its length. A new N resizes y_rep and discards the stored draws.
        if (it_y != end) {
            const bool new_N = it_y->second.n_elem != impl_->data().get("y").n_elem;
            impl_->data().set("y", it_y->second);
            if (new_N) {
                impl_->data().set("y_rep", arma::vec(it_y->second.n_elem, arma::fill::zeros));
                if (keep_history_) clear_history();    // the mixin's
            }
        }
    }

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
        // The model declares no data input (no covariates): every key of
        // new_data is ignored, with one warning that names it.
        ai4b::warn_ignored_predict_keys("GaussianLocationScale::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());
        AI4BayesCode::history_map out;

        if (!use_history) {                            // one row, current state
            block_context replaced;
            for (const char* k : {"mu", "sigma"})      // the keys of the history loop
                replaced[k] = impl_->data().get(k);
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History mode: mu and sigma are sub-outputs of the joint block and
        // sources of the predict DAG; draw d is installed in `replaced`, and
        // the y_rep refresher draws row d.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::uword n_draws = hist.at("sigma").n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {    // one row per retained draw
            block_context replaced;
            for (const char* k : {"mu", "sigma"})      // every sampled key a refresher uses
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

    AI4BayesCode::dag_info      get_dag()     const { return impl_->get_dag(); }
    AI4BayesCode::history_map   get_history() const { return impl_->get_history(); }

    // FORK MARKER (2026-07-26 restore) [target_accept API expose, default=0.55]
    // 4-arg CORE + 3-arg backward-compat forwarder. Rcpp modules ignore
    // C++ default args so both arities are also exposed as separate
    // bindings below; from C++, this forwarder keeps pre-existing
    // readapt_NUTS(n, reset, mtd) call sites working.
    void readapt_NUTS(int n, bool reset, int max_tree_depth, double target_accept) {
        if (n < 0) ai4b::stop("readapt_NUTS: n must be non-negative");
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
    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    mutable std::mt19937_64          readapt_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
};

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(GaussianLocationScale_module) {
    Rcpp::class_<GaussianLocationScale>("GaussianLocationScale")
        .constructor<arma::vec, int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::vec, int, bool>(
            "Construct with data vector y, RNG seed (0 = random), and "
            "keep_history (record every draw; default FALSE).")
        .method("step", (void (GaussianLocationScale::*)())    &GaussianLocationScale::step, "Run one sweep.")
        .method("step", (void (GaussianLocationScale::*)(int)) &GaussianLocationScale::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(GaussianLocationScale)
        .method("set_current",  &GaussianLocationScale::set_current,
                "set_current(params): any subset, in any order, of the parameter "
                "keys mu (length 1) and sigma (length 1, > 0), and the DATA key y "
                "(length N >= 1). Dynamic N: y may be written with a new length "
                "(y_rep is resized and, with keep_history, the history is "
                "cleared). No read-only keys and no STRUCTURE arguments. Any other "
                "key is ignored with one warning; a call that raises changes "
                "nothing.")
        .method("predict_at",
                (AI4BayesCode::history_map (GaussianLocationScale::*)(const AI4BayesCode::state_map&) const)
                    &GaussianLocationScale::predict_at,
                "Predict at new_data. The model has no data input: pass list(); "
                "any key is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (GaussianLocationScale::*)(const AI4BayesCode::state_map&, bool) const)
                    &GaussianLocationScale::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",      &GaussianLocationScale::get_dag)
        .method("get_history",  &GaussianLocationScale::get_history)
        AI4BAYESCODE_BIND_READAPT_NUTS(GaussianLocationScale)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(GaussianLocationScale);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(GaussianLocationScale, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<GaussianLocationScale>(m, "GaussianLocationScale")
        .def(pybind11::init<arma::vec, int, bool>(),
             pybind11::arg("y"),
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (GaussianLocationScale::*)())    &GaussianLocationScale::step, "Run one sweep.")
        .def("step", (void (GaussianLocationScale::*)(int)) &GaussianLocationScale::step,  pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(GaussianLocationScale)
        .def("set_current",  &GaussianLocationScale::set_current, pybind11::arg("params"),
             "set_current(params): any subset, in any order, of the parameter "
             "keys mu (length 1) and sigma (length 1, > 0), and the DATA key y "
             "(length N >= 1). Dynamic N: y may be written with a new length "
             "(y_rep is resized and, with keep_history, the history is "
             "cleared). No read-only keys and no STRUCTURE arguments. Any other "
             "key is ignored with one warning; a call that raises changes "
             "nothing.")
        .def("predict_at",
             (AI4BayesCode::history_map (GaussianLocationScale::*)(const AI4BayesCode::state_map&, bool) const)
                 &GaussianLocationScale::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",      &GaussianLocationScale::get_dag)
        .def("get_history",  &GaussianLocationScale::get_history)
        AI4BAYESCODE_PYBIND_READAPT_NUTS(GaussianLocationScale)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(GaussianLocationScale);
}
#endif

// ============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (pure C++; no Rcpp, no pybind).
//  Active ONLY when built as a plain binary (neither module macro defined).
//  Simulates Gaussian data from a known (mu, sigma), fits via the joint-NUTS
//  block, and checks posterior-mean recovery. This is the SAME DGP mirrored
//  into the @example:R / @example:python header blocks above.
// ============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
int main() {
    const std::size_t N          = 200;
    const double      mu_true    = 3.0;
    const double      sigma_true = 2.0;

    std::mt19937_64 sim_rng(42);
    std::normal_distribution<double> gen(mu_true, sigma_true);  // N(mean mu_true, SD sigma_true), SD not variance; E[X] = mu_true
    arma::vec y(N);
    for (std::size_t i = 0; i < N; ++i) y[i] = gen(sim_rng);

    GaussianLocationScale model(y, /*rng_seed=*/7, /*keep_history=*/false);
    model.step(500);   // warmup

    double mu_bar = 0.0, sigma_bar = 0.0;
    const int M = 2000;
    for (int s = 0; s < M; ++s) {
        model.step(1);
        const auto cur = model.get_current();
        mu_bar    += cur.at("mu")[0];
        sigma_bar += cur.at("sigma")[0];
    }
    mu_bar    /= static_cast<double>(M);
    sigma_bar /= static_cast<double>(M);

    std::printf("GaussianLocationScale demo: mu_hat=%.3f (truth %.1f)  "
                "sigma_hat=%.3f (truth %.1f)\n",
                mu_bar, mu_true, sigma_bar, sigma_true);
    const bool ok = std::abs(mu_bar - mu_true)    < 0.3 &&
                    std::abs(sigma_bar - sigma_true) < 0.3;
    std::printf("%s\n", ok ? "[demo PASS] joint-NUTS recovers (mu, sigma)"
                           : "[demo FAIL]");
    return ok ? 0 : 1;
}
#endif
