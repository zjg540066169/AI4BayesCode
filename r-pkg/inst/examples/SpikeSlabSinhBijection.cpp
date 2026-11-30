// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  SpikeSlabSinhBijection.cpp -- minimal RJMCMC demo using a sinh-stretched
//                                heavy-tailed birth proposal.
//
//  Reference template for the rjmcmc_block custom-bijection path
//  (`make_templated_bijection_1d`, runtime AD Jacobian; see validator.md
//
//  WHY THIS EXAMPLE EXISTS
//  =======================
//  rjmcmc_block ships three families of birth proposals:
//
//    (a) Identity-coordinate proposals (no transform): beta_new IS the
//        auxiliary variable.
//    (b) Library-provided 1D transforms (`rjmcmc_transforms.hpp`):
//        identity / linear / affine.
//    (c) Custom user-supplied bijection (`rjmcmc_custom_bijection.hpp`):
//        for non-linear monotone maps the previous two cannot fit. The
//        user supplies one TEMPLATED forward map plus an analytic
//        inverse, and the framework computes |dbeta/du| via runtime
//        autodiff. No Jacobian formula is ever written by user code.
//
//  This example exercises path (c) end-to-end with a non-linear
//  bijection (sinh / asinh) on a small but real Dirac spike-and-slab
//  model.
//
//  Bijection (sinh-stretched proposal)
//  -----------------------------------
//      Forward:  T(u)        = scale * sinh(u)
//      Inverse:  T^{-1}(beta) = asinh(beta / scale)
//      |dT/du|             = scale * cosh(u)            (auto-computed)
//
//  Toy model (single coefficient, fixed hyperparameters)
//  -----------------------------------------------------
//      y_i           ~ N(beta * x_i, sigma^2),   sigma = 1     (fixed)
//      gamma         ~ Bernoulli(pi),            pi    = 0.5   (fixed)
//      beta | gamma=0 = 0                        (Dirac spike)
//      beta | gamma=1 ~ N(0, slab_sd^2),         slab_sd = 5  (fixed)
//
//  Closed-form posterior (used by the audit)
//  -----------------------------------------
//  P(gamma=1 | y) = pi * BF / (pi * BF + (1 - pi))
//  BF = sqrt(sigma^2 / (sigma^2 + slab_sd^2 * X'X))
//          * exp(0.5 * slab_sd^2 * (X'y)^2 /
//                (sigma^2 * (sigma^2 + slab_sd^2 * X'X)))
//  beta | gamma=1, y ~ N(m, v) with
//      v = 1 / (X'X / sigma^2 + 1 / slab_sd^2)
//      m = v * X'y / sigma^2
//  The bijection is cross-checked against this closed form.
// ============================================================================
//
// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("SpikeSlabSinhBijection")
//   set.seed(123)
//   N <- 80; beta_true <- 1.5; sigma <- 1.0; slab_sd <- 5.0; pi_incl <- 0.5
//   x <- rnorm(N)
//   y <- beta_true * x + rnorm(N, 0, sigma)        # known nonzero truth -> inclusion favored
//   x_test <- rnorm(5)                             # 5 held-out inputs
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(SpikeSlabSinhBijection, y, x, sigma, slab_sd = slab_sd,
//                          pi_inclusion = pi_incl, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, list(x = x_test), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                               # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(SpikeSlabSinhBijection,
//            y, x, sigma,                          # data: response y, predictor x, noise SD
//            slab_sd = slab_sd, pi_inclusion = pi_incl,   # fixed hypers
//            rng_seed = 7L,                        # 0 = random
//            keep_history = TRUE)
//   m$step(2000); str(m$get_current())            # gamma (~1 here), beta (~1.5)
//   mean(m$get_history()$gamma)                    # sampled inclusion prob (~1)
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(123); N = 80
//   beta_true, sigma, slab_sd, pi_incl = 1.5, 1.0, 5.0, 0.5
//   x = rng.normal(size=N)
//   y = beta_true * x + rng.normal(0.0, sigma, N)   # known nonzero truth -> inclusion favored
//   x_test = rng.normal(size=5)                     # 5 held-out inputs
//   Mod = AI4BayesCode.example("SpikeSlabSinhBijection")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.SpikeSlabSinhBijection(y, x, sigma, slab_sd=slab_sd, pi_inclusion=pi_incl,
//                                               rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, {"x": x_test}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                            # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.SpikeSlabSinhBijection(y, x, sigma, slab_sd=slab_sd, pi_inclusion=pi_incl,
//                                  rng_seed=7, keep_history=True)
//   m.step(2000); print(m.get_current())            # dict: gamma (~1), beta (~1.5)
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
#include "AI4BayesCode/rjmcmc_block.hpp"
#include "AI4BayesCode/rjmcmc_custom_bijection.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::rjmcmc_block;
using AI4BayesCode::rjmcmc_block_config;
using AI4BayesCode::rjmcmc_transforms::make_templated_bijection_1d;

// ---------------------------------------------------------------------------
// TEMPLATED BIJECTION
//
// Forward must satisfy: T(u) is callable for both T = double (sampling)
// and T = autodiff::var (auto-Jacobian). The cleanest way is a struct
// with a templated operator().
// ---------------------------------------------------------------------------
struct SinhForward {
    double scale;
    template <typename T>
    T operator()(T u) const {
        // Both std::sinh (double) and autodiff::sinh (var) are reachable
        // via ADL: the unqualified `sinh` resolves to whichever overload
        // matches T. autodiff::var overloads for sinh / cosh / etc. are
        // pulled in by the include of <autodiff/reverse/var.hpp>.
        return T(scale) * sinh(u);
    }
};

struct AsinhInverse {
    double scale;
    double operator()(double beta) const {
        return std::asinh(beta / scale);
    }
};

// ============================================================================
//  User-facing class exposed to R / Python.
//
//  Same Dirac spike-and-slab model and the SAME custom sinh-bijection RJMCMC
//  kernel as the original R-only free function `spike_slab_sinh_chain`. The
//  model logic (closed-form Gibbs continuous_update, log_joint, N(0,1) birth
//  proposal, sinh/asinh templated bijection) is UNCHANGED; only the
//  Rcpp::List entry point has been replaced by a stateful class with the
//  standard backend-neutral method surface so it builds in BOTH R and Python.
// ============================================================================
class SpikeSlabSinhBijection : public AI4BayesCode::kernel_control_mixin<SpikeSlabSinhBijection> {
    friend class AI4BayesCode::kernel_control_mixin<SpikeSlabSinhBijection>;
public:
    SpikeSlabSinhBijection(const arma::vec& y,
                           const arma::vec& x,
                           double sigma,
                           double slab_sd = 5.0,
                           double pi_inclusion = 0.5,
                           int    rng_seed = 1,
                           bool   keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>("SpikeSlabSinhBijection")),
          keep_history_(keep_history)
    {
        if (y.n_elem != x.n_elem) {
            ai4b::stop("y and x must have the same length");
        }
        if (!(sigma > 0.0 && slab_sd > 0.0)) {
            ai4b::stop("sigma and slab_sd must be > 0");
        }
        if (!(pi_inclusion > 0.0 && pi_inclusion < 1.0)) {
            ai4b::stop("pi_inclusion must be in (0, 1)");
        }

        N_ = static_cast<std::size_t>(y.n_elem);

        // ---- Install data: y, x (length N) and the known noise SD sigma ----
        // log_joint and continuous_update evaluate ctx.at("y"), ctx.at("x")
        // and ctx.at("sigma"), so a set_current write is in effect at the
        // next step().
        impl_->data().set("y",     y);
        impl_->data().set("x",     x);
        impl_->data().set("sigma", arma::vec{sigma});
        impl_->data().set("gamma", arma::vec{0.0});
        impl_->data().set("beta",  arma::vec{0.0});

        // ---- custom bijection transform ----
        auto bij = make_templated_bijection_1d(
            SinhForward{slab_sd}, AsinhInverse{slab_sd});

        // ---- rjmcmc_block config (IDENTICAL model logic to the original) --
        rjmcmc_block_config cfg;
        cfg.name      = "gamma_beta_rj";
        cfg.gamma_key = "gamma";
        cfg.beta_key  = "beta";
        cfg.p         = 1;
        cfg.transform = bij;

        cfg.gamma_init = arma::vec({0.0});
        cfg.beta_init  = arma::vec({0.0});

        // continuous_update: closed-form Gibbs for beta | gamma=1, y, sigma, slab_sd.
        // Sampling note: beta | gamma = 1 is drawn exactly from its Normal full
        // conditional; the continuous_update hook of rjmcmc_block is a direct
        // conditional draw.
        const double slab2  = slab_sd * slab_sd;
        cfg.continuous_update =
            [slab2]
            (std::mt19937_64& rng, std::size_t /*j*/, const block_context& ctx)
            -> double {
                const arma::vec& x_c    = ctx.at("x");
                const arma::vec& y_c    = ctx.at("y");
                const double     sigma_c = ctx.at("sigma")[0];
                const double sigma2 = sigma_c * sigma_c;
                const double xtx    = arma::dot(x_c, x_c);
                const double xty    = arma::dot(x_c, y_c);
                const double prec = xtx / sigma2 + 1.0 / slab2;
                const double v    = 1.0 / prec;
                const double m    = v * (xty / sigma2);
                std::normal_distribution<double> nrm(m, std::sqrt(v));   // N(mean m, SD sqrt(v)), SD not variance; E[X] = m
                return nrm(rng);
            };

        // log_joint(gamma_1, beta_1).
        const double slab_sd_loc = slab_sd;
        const double pi_loc      = pi_inclusion;
        cfg.log_joint =
            [slab_sd_loc, pi_loc]
            (const arma::vec& gamma, const arma::vec& beta,
             const block_context& ctx) -> double {
                const arma::vec& y_loc     = ctx.at("y");
                const arma::vec& x_loc     = ctx.at("x");
                const double     sigma_loc = ctx.at("sigma")[0];
                const double g = gamma[0];
                const double b = beta[0];
                double lp = 0.0;
                // Prior on gamma
                lp += (g > 0.5) ? std::log(pi_loc) : std::log(1.0 - pi_loc);
                // Prior on beta | gamma
                if (g > 0.5) {
                    lp += -0.5 * b * b / (slab_sd_loc * slab_sd_loc)
                          - 0.5 * std::log(2.0 * M_PI)
                          - std::log(slab_sd_loc);
                } else {
                    if (std::abs(b) > 0.0) {
                        return -std::numeric_limits<double>::infinity();
                    }
                    // Dirac at 0; contribute log 1 = 0.
                }
                // Likelihood: y_i ~ N(b * x_i, sigma^2).
                const double sigma2_loc = sigma_loc * sigma_loc;
                arma::vec    resid      = y_loc - b * x_loc;
                const double rss        = arma::dot(resid, resid);
                lp += -0.5 * rss / sigma2_loc
                      - 0.5 * static_cast<double>(y_loc.n_elem)
                              * std::log(2.0 * M_PI * sigma2_loc);
                return lp;
            };

        // Birth aux: u ~ N(0, 1).
        cfg.propose_sample =
            [](std::mt19937_64& rng, std::size_t /*j*/, const block_context& /*ctx*/)
            -> double {
                std::normal_distribution<double> nrm(0.0, 1.0);   // N(mean 0, SD 1), SD not variance; E[X] = 0
                return nrm(rng);
            };
        cfg.propose_logq =
            [](double u, std::size_t /*j*/, const block_context& /*ctx*/)
            -> double {
                return -0.5 * u * u - 0.5 * std::log(2.0 * M_PI);
            };

        // y, x and sigma are in the context of gamma_beta_rj (log_joint,
        // continuous_update).
        impl_->data().declare_dependencies("gamma_beta_rj", {"y", "x", "sigma"});

        // ---- Predict DAG + y_rep stochastic refresher ---------------------
        // Posterior-predictive: y_rep_i ~ N(beta * x_i, sigma^2) (length N).
        impl_->data().declare_data_input("x");
        impl_->data().declare_predict_edges("beta",  {"y_rep"});
        impl_->data().declare_predict_edges("x",     {"y_rep"});
        impl_->data().declare_predict_edges("sigma", {"y_rep"});
        // Generative-DAG context (VIZ-ONLY; predict_at BFS never reads it).
        impl_->data().declare_context_edges("gamma", {"beta"});

        impl_->data().set("y_rep", arma::vec(N_, arma::fill::zeros));
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d,
               std::mt19937_64& rng) {
                const arma::vec& x  = d.get("x");
                const double     b  = d.get("beta")[0];
                const double     sg = d.get("sigma")[0];
                std::normal_distribution<double> norm01(0.0, 1.0);   // N(mean 0, SD 1), SD not variance; E[X] = 0
                arma::vec out(x.n_elem);
                for (std::size_t i = 0; i < x.n_elem; ++i)
                    out[i] = b * x[i] + sg * norm01(rng);
                return out;
            });

        // ---- composite child ----------------------------------------------
        impl_->add_child(std::make_unique<rjmcmc_block>(std::move(cfg)));

        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        // x may be written alone with a new N and y afterwards (set_current);
        // while their lengths differ, no sweep runs.
        if (n_steps > 0) {
            const std::size_t N_x = impl_->data().get("x").n_elem;
            const std::size_t N_y = impl_->data().get("y").n_elem;
            if (N_x != N_y)
                ai4b::stop("SpikeSlabSinhBijection::step: x has length %d and y "
                           "has length %d; write the other key with the same N "
                           "first", (int)N_x, (int)N_y);
        }
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["gamma"] = impl_->data().get("gamma");   // length-1 (0/1)
        out["beta"]  = impl_->data().get("beta");    // length-1 (0 when gamma=0)
        return out;
    }

    /// include_data = true adds the DATA keys under their constructor names:
    /// y and x (length N) and sigma (length 1).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["y"]     = impl_->data().get("y");
            out["x"]     = impl_->data().get("x");
            out["sigma"] = impl_->data().get("sigma");
        }
        return out;
    }

    void set_current(const AI4BayesCode::state_map& params) {
        // A key outside this list changes nothing and gives one warning.
        ai4b::warn_ignored_set_current_keys("SpikeSlabSinhBijection::set_current",
            params, {"gamma", "beta",          // parameters
                     "y", "x", "sigma"});      // DATA, constructor names
        // rjmcmc_block::set_current takes the concatenated length-2p vector
        // [gamma(0..p-1), beta(0..p-1)] (here p = 1).
        auto& rj_blk = dynamic_cast<rjmcmc_block&>(impl_->child(0));
        const auto end  = params.end();
        const auto it_g = params.find("gamma");
        const auto it_b = params.find("beta");
        const auto it_y = params.find("y");
        const auto it_x = params.find("x");
        const auto it_s = params.find("sigma");

        // Every key is checked before the first write, so a call that raises
        // changes nothing.
        if (it_g != end && it_g->second.n_elem != 1)
            ai4b::stop("SpikeSlabSinhBijection::set_current: gamma has length "
                       "%d, expected 1", (int)it_g->second.n_elem);
        if (it_b != end &&
            !(it_b->second.n_elem == 1 && std::isfinite(it_b->second[0])))
            ai4b::stop("SpikeSlabSinhBijection::set_current: beta must be one "
                       "finite value (got length %d)", (int)it_b->second.n_elem);
        arma::vec cat = rj_blk.current();   // [gamma, beta], length 2
        if (it_g != end) cat[0] = (it_g->second[0] >= 0.5) ? 1.0 : 0.0;
        if (it_b != end) cat[1] = it_b->second[0];
        if (cat[0] == 0.0 && cat[1] != 0.0)
            ai4b::stop("SpikeSlabSinhBijection::set_current: beta must be 0 "
                       "when gamma = 0 (Dirac spike)");
        // DATA: dynamic N, x leads (codegen_cpp.md Sec.7a): x may be written
        // alone with a new N, y afterwards with that N.
        std::size_t N_new = N_;
        if (it_x != end) {
            if (it_x->second.n_elem == 0)
                ai4b::stop("SpikeSlabSinhBijection::set_current: x has length 0");
            N_new = it_x->second.n_elem;
        }
        if (it_y != end && it_y->second.n_elem != N_new)
            ai4b::stop("SpikeSlabSinhBijection::set_current: y has length %d, "
                       "N = %d (the length of x; set x first to change N)",
                       (int)it_y->second.n_elem, (int)N_new);
        if (it_s != end && !(it_s->second.n_elem == 1 && it_s->second[0] > 0.0))
            ai4b::stop("SpikeSlabSinhBijection::set_current: sigma must be one "
                       "value > 0");

        // Writes go to the block and to shared_data; the context of
        // gamma_beta_rj and the y_rep refresher use the shared_data values.
        if (it_g != end || it_b != end) {
            rj_blk.set_current(cat);
            impl_->data().set("gamma", arma::vec{cat[0]});
            impl_->data().set("beta",  arma::vec{cat[1]});
        }
        if (it_x != end) {
            impl_->data().set("x", it_x->second);
            if (N_new != N_) {
                impl_->data().set("y_rep", arma::vec(N_new, arma::fill::zeros));
                // The stored draws are discarded when N changes (the mixin's
                // clear_history()).
                if (keep_history_) clear_history();
                N_ = N_new;
            }
        }
        if (it_y != end) impl_->data().set("y", it_y->second);
        if (it_s != end) impl_->data().set("sigma", it_s->second);
    }

    // Posterior-predictive y_rep_i ~ N(beta * x_i, sigma^2).
    //   * INPUT  : new_data["x"] is a length-N_new arma::vec of predictors
    //              (frontend passes as.vector(x_new) / x_new). Empty map =>
    //              predict at the training x. A key other than x is ignored,
    //              with one warning.
    //   * OUTPUT : every key is an arma::mat. keep_history = FALSE, or
    //              last_draw_only = TRUE, returns a 1-row matrix (the
    //              current draw); keep_history = TRUE returns an n_draws-row
    //              matrix, row d from stored draw d.
    //
    // NOTE: the original R-only free function had no predict_at; this is a
    // minimal posterior-predictive added to give the dual class the standard
    // method surface. The model logic / sampler is untouched.
    /// Unchanged one-argument form: predict_at(new_data) means exactly what
    /// it always did. The overload below adds the trailing switch.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    /// last_draw_only = true takes the SINGLE-DRAW path -- the one this
    /// function already takes when keep_history is false -- without giving up
    /// the retained history.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data,
            bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        const auto& inputs = impl_->data().valid_predict_inputs();
        ai4b::warn_ignored_predict_keys("SpikeSlabSinhBijection::predict_at",
                                        new_data, inputs);

        // Data input x: the supplied value, else the training x.
        block_context data_in;
        data_in["x"] = impl_->data().get("x");
        for (const auto& kv : new_data)
            if (inputs.count(kv.first)) data_in[kv.first] = kv.second;
        if (data_in.at("x").n_elem == 0)
            ai4b::stop("SpikeSlabSinhBijection::predict_at: x has length 0");

        AI4BayesCode::history_map out;

        if (!use_history) {
            // Single-draw path: the current beta.
            block_context replaced = data_in;
            replaced["beta"] = impl_->data().get("beta");
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History path: beta (a sub-output of the rjmcmc block
        // "gamma_beta_rj") is a declared predict-DAG source, so
        // composite_block::predict_at accepts it in `replaced` and draws
        // y_rep = beta_d * x + sigma * N(0, 1) for each stored draw d.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& beta_hist = hist.at("beta");   // n_draws x 1
        const arma::uword n_draws  = beta_hist.n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced = data_in;
            replaced["beta"] = beta_hist.row(d).t();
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

    AI4BayesCode::dag_info    get_dag()     const { return impl_->get_dag(); }
    AI4BayesCode::history_map get_history() const { return impl_->get_history(); }

private:
    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    std::unique_ptr<composite_block> impl_;
    std::size_t                      N_ = 0;
    bool                             keep_history_ = false;
};

// ============================================================================
//  Rcpp module
// ============================================================================
#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(SpikeSlabSinhBijection_module) {
    Rcpp::class_<SpikeSlabSinhBijection>("SpikeSlabSinhBijection")
        .constructor<arma::vec, arma::vec, double, double, double, int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::vec, arma::vec, double, double, double, int, bool>(
            "Dirac spike-and-slab via rjmcmc_block with a custom sinh/asinh "
            "birth bijection (runtime-AD Jacobian). Construct with: y, x "
            "(equal length), sigma (known noise SD, > 0), slab_sd (> 0, "
            "default 5), pi_inclusion in (0,1) (default 0.5), rng_seed "
            "(0 = random), and keep_history (default FALSE).")
        .method("step", (void (SpikeSlabSinhBijection::*)())    &SpikeSlabSinhBijection::step, "Run one sweep.")
        .method("step", (void (SpikeSlabSinhBijection::*)(int)) &SpikeSlabSinhBijection::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(SpikeSlabSinhBijection)
        .method("set_current",  &SpikeSlabSinhBijection::set_current,
                "set_current(list(...)): any subset, in any order, of the "
                "parameters gamma (length 1, 0/1) and beta (length 1; 0 when "
                "gamma = 0), and the DATA y and x (length N) and sigma (the "
                "known noise SD, one value > 0). N is dynamic and x leads: x "
                "may be written alone with a new N (which clears the history "
                "when keep_history = TRUE), y afterwards with that N; step() "
                "raises while the two differ. There are no read-only keys and "
                "no STRUCTURE arguments. Any other key is ignored with one "
                "warning; every value is checked before the first write.")
        .method("predict_at",
                (AI4BayesCode::history_map (SpikeSlabSinhBijection::*)(const AI4BayesCode::state_map&) const)
                    &SpikeSlabSinhBijection::predict_at,
                "predict_at(list(x = x_new)): y_rep, one row per stored draw "
                "(keep_history = TRUE) or one row from the current draw; "
                "list() uses the training x. A key other than x is ignored "
                "with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (SpikeSlabSinhBijection::*)(const AI4BayesCode::state_map&, bool) const)
                    &SpikeSlabSinhBijection::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",      &SpikeSlabSinhBijection::get_dag)
        .method("get_history",  &SpikeSlabSinhBijection::get_history)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(SpikeSlabSinhBijection);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(SpikeSlabSinhBijection, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<SpikeSlabSinhBijection>(m, "SpikeSlabSinhBijection")
        .def(pybind11::init<arma::vec, arma::vec, double, double, double,
                            int, bool>(),
             pybind11::arg("y"),
             pybind11::arg("x"),
             pybind11::arg("sigma"),
             pybind11::arg("slab_sd") = 5.0,
             pybind11::arg("pi_inclusion") = 0.5,
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (SpikeSlabSinhBijection::*)())    &SpikeSlabSinhBijection::step, "Run one sweep.")
        .def("step", (void (SpikeSlabSinhBijection::*)(int)) &SpikeSlabSinhBijection::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(SpikeSlabSinhBijection)
        .def("set_current",  &SpikeSlabSinhBijection::set_current, pybind11::arg("params"),
             "set_current({...}): any subset, in any order, of the "
             "parameters gamma (length 1, 0/1) and beta (length 1; 0 when "
             "gamma = 0), and the DATA y and x (length N) and sigma (the "
             "known noise SD, one value > 0). N is dynamic and x leads: x "
             "may be written alone with a new N (which clears the history "
             "when keep_history = TRUE), y afterwards with that N; step() "
             "raises while the two differ. There are no read-only keys and "
             "no STRUCTURE arguments. Any other key is ignored with one "
             "warning; every value is checked before the first write.")
        .def("predict_at",
             (AI4BayesCode::history_map (SpikeSlabSinhBijection::*)(const AI4BayesCode::state_map&, bool) const)
                 &SpikeSlabSinhBijection::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",      &SpikeSlabSinhBijection::get_dag)
        .def("get_history",  &SpikeSlabSinhBijection::get_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(SpikeSlabSinhBijection);
}
#endif

//==============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (pure C++; no Rcpp, no pybind).
//
//  Simulate from a KNOWN truth (beta_true != 0 so the model should strongly
//  prefer inclusion), drive the SpikeSlabSinhBijection class directly, then
//  compare the Monte-Carlo summaries against the CLOSED-FORM spike-and-slab
//  posterior:
//    - sampled P(gamma=1)              vs  closed-form inclusion prob
//    - sampled E[beta | gamma=1]       vs  closed-form conditional mean m
//  State is read via the FULL contract (get_current() / get_history()).
//==============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
#include <cmath>
#include <vector>
int main() {
    // ---- known truth ----
    const std::size_t N         = 80;
    const double      beta_true = 1.5;     // nonzero -> inclusion favored
    const double      sigma     = 1.0;
    const double      slab_sd    = 5.0;
    const double      pi_incl    = 0.5;

    // ---- simulate data ----
    std::mt19937_64 sim_rng(123);
    std::normal_distribution<double> xgen(0.0, 1.0);     // N(mean 0, SD 1), SD not variance; E[X] = 0
    std::normal_distribution<double> egen(0.0, sigma);   // N(mean 0, SD sigma), SD not variance; E[X] = 0
    arma::vec x(N), y(N);
    for (std::size_t i = 0; i < N; ++i) {
        x[i] = xgen(sim_rng);
        y[i] = beta_true * x[i] + egen(sim_rng);
    }

    // ---- closed-form posterior targets ----
    const double xtx    = arma::dot(x, x);
    const double xty    = arma::dot(x, y);
    const double sigma2 = sigma * sigma;
    const double slab2  = slab_sd * slab_sd;

    const double v_cf = 1.0 / (xtx / sigma2 + 1.0 / slab2);   // posterior var | gamma=1
    const double m_cf = v_cf * (xty / sigma2);                // posterior mean | gamma=1

    // Bayes factor (gamma=1 vs gamma=0) and inclusion probability.
    const double log_bf = 0.5 * std::log(sigma2 / (sigma2 + slab2 * xtx))
                          + 0.5 * slab2 * (xty * xty)
                                / (sigma2 * (sigma2 + slab2 * xtx));
    const double bf       = std::exp(log_bf);
    const double incl_cf  = pi_incl * bf / (pi_incl * bf + (1.0 - pi_incl));

    // ---- run the sampler via the full-contract class ----
    SpikeSlabSinhBijection model(y, x, sigma, slab_sd, pi_incl,
                                 /*rng_seed=*/7, /*keep_history=*/true);

    const int n_burn = 2000;
    const int n_keep = 20000;

    model.step(n_burn);
    // Reset history so only the kept draws are summarised.
    // (get_history accumulates while keep_history = TRUE; drive burn-in then
    //  clear via a fresh keep window by reading only the post-burn tail.)
    const long burn_rows = [&]() -> long {
        AI4BayesCode::history_map hb = model.get_history();
        if (hb.count("gamma")) return static_cast<long>(hb.at("gamma").n_rows);
        return 0;
    }();
    model.step(n_keep);

    AI4BayesCode::history_map h = model.get_history();

    // Sanity: current state is reachable via the full contract.
    const auto gc = model.get_current();
    (void)gc.at("gamma");
    (void)gc.at("beta");

    // ---- Monte-Carlo summaries (post-burn tail only) ----
    double sum_gamma     = 0.0;
    double sum_beta_incl = 0.0;
    long   n_incl        = 0;
    long   T             = 0;
    if (h.count("gamma") && h.count("beta")) {
        const arma::mat& g_hist = h.at("gamma");
        const arma::mat& b_hist = h.at("beta");
        const long total = static_cast<long>(std::min(g_hist.n_rows, b_hist.n_rows));
        for (long t = burn_rows; t < total; ++t) {
            const double g = g_hist(static_cast<arma::uword>(t), 0);
            sum_gamma += (g > 0.5) ? 1.0 : 0.0;
            if (g > 0.5) {
                sum_beta_incl += b_hist(static_cast<arma::uword>(t), 0);
                ++n_incl;
            }
            ++T;
        }
    }

    const double incl_hat = (T > 0) ? sum_gamma / static_cast<double>(T) : 0.0;
    const double beta_hat = (n_incl > 0)
                                ? sum_beta_incl / static_cast<double>(n_incl)
                                : 0.0;

    std::printf("SpikeSlabSinhBijection demo (N=%zu, beta_true=%.2f)\n",
                N, beta_true);
    std::printf("  inclusion prob : sampled=%.4f   closed-form=%.4f\n",
                incl_hat, incl_cf);
    std::printf("  E[beta|gamma=1]: sampled=%.4f   closed-form=%.4f  "
                "(truth=%.2f)\n",
                beta_hat, m_cf, beta_true);

    // ---- pass criteria (derived from real computed comparisons) ----
    const bool ok_incl = std::abs(incl_hat - incl_cf) < 0.03;
    const bool ok_beta = std::abs(beta_hat - m_cf)
                             < 0.05 + 0.05 * std::abs(m_cf);
    const bool ok = (T > 0) && ok_incl && ok_beta;

    std::printf("%s\n",
                ok ? "[demo PASS] rjmcmc custom sinh bijection matches "
                     "closed-form spike-and-slab posterior"
                   : "[demo FAIL]");
    return ok ? 0 : 1;
}
#endif
