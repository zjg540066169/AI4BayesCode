// ============================================================================
//  BartNoise.cpp
//
//  Copyright (C) 2026 AI4BayesCode.
//  Licensed under GPL-3.0-or-later (uses bart_block.hpp, which is GPL-2.0-or-later)
//
//  REFERENCE TEMPLATE for the AI4BayesCode skill -- bart_block variant.
//  Generated samplers that involve a BART mean component should follow the
//  STRUCTURE of this file exactly. Only the model-specific bits change.
//
//  Model
//  -----
//      y_i | mu, sigma  ~ Normal(f_bart(x_i), sigma^2),   i = 1..N
//      f_bart           ~ BART tree-ensemble prior
//      sigma^2          ~ InverseGamma(nu/2, nu*lambda/2)
//                         with lambda = sigest^2 * qchisq(0.1, nu) / nu,
//                         the BART::wbart default (sigquant = 0.9).
//                         This is the default -- the simple
//                         model y ~ N(BART(X), sigma^2) has non-
//                         identifiability issues under a non-informative
//                         prior (a larger tree fit can be compensated
//                         by a smaller sigma), so we use BART's
//                         calibrated conjugate IG. Sampled via slice
//                         (same kernel as every other continuous block).
//
//  Block decomposition
//  -------------------
//      f_bart           : sampled by bart_block (one tree sweep per
//                         composite step)
//      sigma            : sampled by a positive univariate_slice_sampling_block with the
//                         standard Gaussian log-likelihood conditional
//
//  BACKEND-NEUTRAL DUAL MODULE
//  ---------------------------
//  This file compiles under three backends from a single source:
//    * AI4BAYESCODE_RCPP_MODULE   -> RcppArmadillo, RCPP_MODULE (R)
//    * AI4BAYESCODE_PYBIND_MODULE -> pure armadillo, PYBIND11_MODULE (Python)
//    * neither defined            -> standalone int main() demo
//  All shared code names only backend-neutral types (arma::vec/mat,
//  AI4BayesCode::state_map / history_map) and routes errors through
//  ai4b::stop. The BART IG-prior calibration lambda comes from
//  bart_block::prior_lambda(): its qchisq(0.1, nu) is R's under the Rcpp
//  backend and the C++ implementation in bart_pure_cpp/src/r_compat.h
//  under pybind / standalone, so lambda can differ between them in the
//  last bits (1 ulp in qchisq at nu = 3).
//
//  RNG / SEEDING
//  -------------
//  The BART kernel draws from its OWN seedable RNG stream under the pybind /
//  standalone backend (bart_pure_cpp/src/r_compat.h, bart_rng::engine(), a
//  thread-local std::mt19937_64); the std::mt19937_64 passed to step() is
//  used by the sigma slice sampler only. A non-zero construction-time
//  rng_seed therefore also seeds the kernel stream (bart_rng::set_seed)
//  under that backend, so two BartNoise objects built with DIFFERENT seeds
//  produce independent chains. Under the Rcpp backend the kernel uses R's
//  global RNG instead; R runs call set.seed() before construction.
//
//  LICENSE WARNING
//  ---------------
//  This file #includes "AI4BayesCode/bart_block.hpp", which in turn
//  includes the vendored BART tree kernel under bart_pure_cpp/src/,
//  derived from the CRAN BART R package (GPL-2.0-or-later). Any
//  binary or source distribution of this translation unit is therefore
//  subject to GPL-2.0-or-later. Do NOT slap a permissive license
//  header on this file or on any downstream sampler that #includes
//  bart_block.hpp.
// ============================================================================
//
// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("BartNoise")
//   set.seed(42); N <- 600L; p <- 3L                      # well-identified DGP (= int main)
//   X <- matrix(runif(N * p, -1, 1), N, p)                # X ~ Uniform(-1, 1)
//   f <- 2 * pmax(X[, 1], 0) + 0.5 * X[, 2]^2 - X[, 3]    # piecewise-linear + quadratic + linear mean
//   y <- f + rnorm(N, 0, 0.5)                             # y ~ N(f, sigma_true^2), sigma_true = 0.5
//   X_test <- matrix(runif(5 * p, -1, 1), 5, p)           # 5 held-out rows
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(BartNoise, X, y, rng_seed = seed, keep_tree = TRUE, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 6000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, list(X = X_test), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                               # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(BartNoise, X, y, rng_seed = 42L, keep_tree = TRUE)
//   m$step(2000L); str(m$get_current())                  # $f_bart fitted mean, $sigma noise SD
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(42); N, p = 600, 3        # well-identified DGP (= int main)
//   X = rng.uniform(-1, 1, size=(N, p))                   # X ~ Uniform(-1, 1)
//   f = 2 * np.maximum(X[:, 0], 0) + 0.5 * X[:, 1]**2 - X[:, 2]  # piecewise-linear + quadratic + linear mean
//   y = f + rng.normal(0, 0.5, size=N)                    # y ~ N(f, sigma_true^2), sigma_true = 0.5
//   X_test = rng.uniform(-1, 1, size=(5, p))              # 5 held-out rows
//   Mod = AI4BayesCode.example("BartNoise")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.BartNoise(X, y, rng_seed=seed, keep_tree=True, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=6000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, {"X": X_test}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                            # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.BartNoise(X, y, rng_seed=42, keep_tree=True)
//   m.step(2000); print(m.get_current())                 # 'f_bart' fitted mean, 'sigma' noise SD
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

// AI4BayesCode core (pure C++)
#include "AI4BayesCode/block_sampler.hpp"
#include "AI4BayesCode/backend_neutral.hpp"
#include "AI4BayesCode/shared_data.hpp"
#include "AI4BayesCode/nuts_block.hpp"
#include "AI4BayesCode/univariate_slice_sampling_block.hpp"
#include "AI4BayesCode/composite_block.hpp"
#include "AI4BayesCode/rcpp_predict_guard.hpp"
#include "AI4BayesCode/constraints.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"

// BART block (Rcpp-free, transitively pulls in the GPL BART kernel)
#include "AI4BayesCode/bart_block.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::nuts_block;
using AI4BayesCode::nuts_block_config;
using AI4BayesCode::univariate_slice_sampling_block;
using AI4BayesCode::univariate_slice_sampling_block_config;
using AI4BayesCode::bart_block;
using AI4BayesCode::bart_block_config;

namespace constraints = AI4BayesCode::constraints;

// ============================================================================
//  Natural-scale log-density for sigma, given the BART fit.
//
//  Prior (default -- BART::wbart calibration, sigquant = 0.9):
//      sigma^2 ~ InverseGamma(nu/2, nu*lambda/2)
//      lambda  = sigest^2 * qchisq(0.1, nu) / nu
//  The combined log-density of sigma (after the d sigma^2 / d sigma
//  Jacobian embedded in the IG->sigma transform) is:
//
//      log p(sigma | y, f_bart, nu, lambda)
//          = -(N + nu + 1) * log(sigma)
//            - (sum_sq + nu*lambda) / (2 * sigma^2)               (+ const)
//
//      d/dsigma log p = -(N + nu + 1)/sigma + (sum_sq + nu*lambda)/sigma^3
//
//  The positive-constraint Jacobian (+ log(sigma)) is added automatically
//  by constraints::positive::wrap, which transforms to the unconstrained
//  theta_unc = log(sigma) scale that NUTS operates on.
// ============================================================================

namespace {

double sigma_natural_log_density(const arma::vec& sigma_nat,
                                 const block_context& ctx,
                                 arma::vec* grad_nat) {
    const double sigma      = sigma_nat[0];
    const arma::vec& y      = ctx.at("y");
    const arma::vec& f_bart = ctx.at("f_bart");
    const double nu         = ctx.at("sigma_nu")[0];
    const double lambda     = ctx.at("sigma_lambda")[0];

    const double sigma2 = sigma * sigma;
    const double N      = static_cast<double>(y.n_elem);

    double sum_sq = 0.0;
    for (std::size_t i = 0; i < y.n_elem; ++i) {
        const double r = y[i] - f_bart[i];
        sum_sq += r * r;
    }

    const double rate = sum_sq + nu * lambda;
    const double lp   = -(N + nu + 1.0) * std::log(sigma)
                        - 0.5 * rate / sigma2;

    if (grad_nat) {
        grad_nat->set_size(1);
        (*grad_nat)[0] = -(N + nu + 1.0) / sigma + rate / (sigma2 * sigma);
    }
    return lp;
}

} // anonymous namespace

// ============================================================================
//  User-facing class. Backend-neutral signatures: arma containers,
//  state_map / history_map, ai4b::stop.
// ============================================================================

class BartNoise : public AI4BayesCode::kernel_control_mixin<BartNoise> {
    friend class AI4BayesCode::kernel_control_mixin<BartNoise>;
public:
    BartNoise(const arma::mat& X,
              const arma::vec& y,
              int    ntrees = 200,
              double k = 2.0,
              double power = 2.0,
              double base = 0.95,
              double nu = 3.0,
              int    numcut = 100,
              bool   dart = false,
              bool   aug = false,
              int    rng_seed = 1,
              bool   keep_tree    = false,
              bool   keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>("BartNoise")),
          keep_tree_(keep_tree),
          keep_history_(keep_history)
    {
        if (X.n_rows != y.n_elem) {
            ai4b::stop("BartNoise: X and y must have matching row counts");
        }

        // ---- Seed the kernel RNG so a construction seed yields an
        //      independent chain (pybind / standalone backend only; the
        //      Rcpp backend uses R's global RNG instead). ----------------
#if !defined(AI4BAYESCODE_RCPP_MODULE)
        if (rng_seed != 0) {
            bart_rng::set_seed(static_cast<std::uint64_t>(rng_seed));
        }
#endif

        const std::size_t N = static_cast<std::size_t>(X.n_rows);

        // ---- Install fixed data and initial parameter values ------------
        impl_->data().set("y", y);

        // For a pure BART + noise model the BART working response IS y,
        // so we set "bart_target" to y and never refresh it.
        impl_->data().set("bart_target", y);

        // Store X as a flattened (column-major) vector in shared_data so
        // the predict_at DAG knows about it (the actual matrix lives in
        // bart_block_config).
        impl_->data().set("X", arma::vec(arma::vectorise(X)));
        x_ncol_ = static_cast<std::size_t>(X.n_cols);
        N_      = N;

        // Placeholder sigma; after constructing bart_block below, we
        // overwrite with bart_model's OLS-computed sigest.
        impl_->data().set("sigma",  arma::vec{arma::stddev(y)});
        impl_->data().set("f_bart", arma::vec(N, arma::fill::zeros));

        // ---- Declare the dependency DAG ----------------------------------
        impl_->data().declare_dependencies(
            "f_bart", {"bart_target", "sigma"});
        impl_->data().declare_dependencies(
            "sigma",  {"y", "f_bart", "sigma_nu", "sigma_lambda"});

        // ---- Declare predict-at data inputs ------------------------------
        impl_->data().declare_data_input("X");

        // ---- Declare predict DAG (generative direction) -----------------
        // X -> f_bart  (BART tree traversal)
        // f_bart -> y_rep, sigma -> y_rep  (observation layer, y ~ N(f_bart, sigma^2))
        impl_->data().declare_predict_edges("X",      {"f_bart"});
        impl_->data().declare_predict_edges("f_bart", {"y_rep"});
        impl_->data().declare_predict_edges("sigma",  {"y_rep"});

        // ---- Generative-DAG context (VIZ-ONLY; predict_at BFS never
        //      reads context_edges_). sigma^2 ~ IG(nu/2, nu*lambda/2)
        //      (calibrated): sigma_nu / sigma_lambda are sigma's prior
        //      parents. The BART forest is itself a sampled generative
        //      parent of f_bart alongside X (cf. MetaRegBartSpline). All
        //      drawn faded by ai4bayescode_plot_dag.
        impl_->data().declare_context_edges("sigma_nu",     {"sigma"});
        impl_->data().declare_context_edges("sigma_lambda", {"sigma"});
        impl_->data().declare_context_edges("BART",         {"f_bart"});

        // Initialize y_rep slot so downstream refreshers have a slot to
        // write into. Value is overwritten every predict_at call.
        impl_->data().set("y_rep", arma::vec(N, arma::fill::zeros));

        // Stochastic refresher: y_rep ~ N(f_bart, sigma^2), length matches f_bart.
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d, std::mt19937_64& rng) {
                const arma::vec& f = d.get("f_bart");
                const double s     = d.get("sigma")[0];
                std::normal_distribution<double> norm(0.0, 1.0);  // N(mean 0, SD 1), SD not variance; E[X] = 0
                arma::vec y_rep(f.n_elem);
                for (std::size_t i = 0; i < f.n_elem; ++i) {
                    y_rep[i] = f[i] + s * norm(rng);
                }
                return y_rep;
            });

        // ---- Add the BART block -----------------------------------------
        bart_block_config bart_cfg;
        bart_cfg.name                 = "f_bart";
        bart_cfg.x_train              = X;
        bart_cfg.y_init               = y;
        bart_cfg.working_response_key = "bart_target";
        bart_cfg.sigma_key            = "sigma";
        bart_cfg.ntrees               = ntrees;
        bart_cfg.k                    = k;
        bart_cfg.power                = power;
        bart_cfg.base                 = base;
        bart_cfg.nu                   = nu;
        bart_cfg.numcut               = numcut;
        bart_cfg.dart                 = dart;
        bart_cfg.aug                  = aug;
        bart_cfg.sigma_init           = arma::stddev(y);
        impl_->add_child(
            std::make_unique<bart_block>(std::move(bart_cfg)));

        // Sync shared_data sigma with bart_model's OLS-computed sigest,
        // and install BART's default calibrated IG prior:
        //     sigma^2 ~ IG(nu/2, nu*lambda/2)
        //     lambda  = sigest^2 * qchisq(0.1, nu) / nu    (sigquant = 0.9)
        {
            auto& bblk = dynamic_cast<bart_block&>(impl_->child(0));
            const double sigest = bblk.prior_sigest();
            impl_->data().set("sigma", arma::vec{sigest});

            // lambda comes from bart_block::prior_lambda(); its
            // qchisq(0.1, nu) is R's under the Rcpp backend and the C++
            // implementation in bart_pure_cpp/src/r_compat.h under pybind /
            // standalone, so lambda can differ between them in the last
            // bits (1 ulp in qchisq at nu = 3).
            const double lambda = bblk.prior_lambda();
            impl_->data().set("sigma_nu",     arma::vec{nu});
            impl_->data().set("sigma_lambda", arma::vec{lambda});
        }

        // ---- Add the sigma block (positive slice) -----------------------
        // Use bart_model's OLS sigest as initial sigma for the slice
        // sampler, not the user-provided sigma_init (which is typically
        // sd(y) and includes signal).
        const double sigest_for_nuts =
            dynamic_cast<bart_block&>(impl_->child(0)).prior_sigest();
        univariate_slice_sampling_block_config sg_cfg;
        sg_cfg.name        = "sigma";
        sg_cfg.initial_unc = arma::vec{std::log(sigest_for_nuts)};
        sg_cfg.constrain   = constraints::positive::constrain;
        sg_cfg.unconstrain = constraints::positive::unconstrain;
        sg_cfg.log_density =
            [](const arma::vec& theta_unc, const block_context& ctx) {
                return constraints::positive::wrap(
                    theta_unc, nullptr,
                    [&](const arma::vec& sigma_nat,
                        arma::vec* grad_nat) {
                        return sigma_natural_log_density(
                            sigma_nat, ctx, grad_nat);
                    });
            };
        impl_->add_child(
            std::make_unique<univariate_slice_sampling_block>(std::move(sg_cfg)));

        // ---- Enable history recording if requested ----------------------
        // keep_tree (BART forest snapshots, expensive) and keep_history
        // (numeric per-step buffers, cheap) are independent toggles.
        if (keep_tree_)    impl_->set_keep_tree(true);
        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    // While X and y differ in N (X written alone with a new N by
    // set_current), no sweep runs: the BART kernel takes X and y together.
    void step(int n_steps) {
        const std::size_t N_X = impl_->data().get("X").n_elem / x_ncol_;
        const std::size_t N_y = impl_->data().get("y").n_elem;
        if (N_X != N_y)
            ai4b::stop("BartNoise::step: X has %d rows and y has length %d; write "
                       "y with N = %d (or X with N = %d) by set_current first",
                       (int)N_X, (int)N_y, (int)N_X, (int)N_y);
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    // Current draw: f_bart + sigma. (The serialized BART forest snapshot
    // stays reachable via get_tree(); it is not a numeric state vector so
    // it lives outside the state_map.)
    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["f_bart"] = impl_->data().get("f_bart");
        out["sigma"]  = impl_->data().get("sigma");
        return out;
    }

    // include_data = true adds the DATA keys under their constructor names,
    // in set_current's encoding: X (N x p, flattened column-major) and y.
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["X"] = impl_->data().get("X");
            out["y"] = impl_->data().get("y");
        }
        return out;
    }

    // Serialized BART forest snapshot (round-trips through
    // set_tree(...)). Kept as a separate passthrough so the forest state
    // stays reachable from both backends without putting a string into
    // the numeric state_map.
    std::string get_tree() const {
        auto& bart_child = dynamic_cast<bart_block&>(impl_->child(0));
        return bart_child.get_tree();
    }

    // Predict at new data. Takes a state_map with optional key "X", the one
    // declared data input; any other key is ignored with one warning that
    // names it and the declared data inputs.
    //
    // Behavior depends on construction-time keep_history flag and whether
    // X was supplied:
    //   * keep_history = FALSE (or last_draw_only = TRUE), X supplied:
    //       f_bart: length N_new, from current trees.
    //       y_rep:  posterior-predictive at X_new from CURRENT draw.
    //   * keep_history = FALSE (or last_draw_only = TRUE), empty map:
    //       f_bart: length N_train, the current fit at the training X.
    //       y_rep:  posterior-predictive at TRAINING X from current draw.
    //   * keep_history = TRUE,  X supplied:
    //       f_bart: n_draws x N_new from each stored draw's trees.
    //       y_rep:  n_draws x N_new posterior-predictive samples.
    //       With more than one stored draw this requires keep_tree = TRUE
    //       (the forests of the stored draws are stored only then); without
    //       it the call raises an error. With keep_tree = FALSE and at most
    //       one stored draw, the one row comes from the current forest.
    //   * keep_history = TRUE,  empty map:
    //       f_bart: n_draws x N_train, the stored fit of each draw at the
    //               training X.
    //       y_rep:  n_draws x N_train posterior-predictive at training X.
    // While set_current has written X alone with a new N (y not yet), the
    // training X is that X, and f_bart at it comes from the current forest.
    //
    // X is passed as a FLATTENED column-major vector under key "X"
    // (length N_new * p); reshaped here back into an N_new x p matrix.
    // Uses predict_rng_ (const-preserving, persistent, seeded at
    // construction) so posterior-predictive draws are reproducible given
    // the same seed. Does NOT modify MCMC state in any mode.
    /// Unchanged one-argument form: predict_at(new_data) means exactly what
    /// it always did. The overload below adds the trailing switch.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    /// last_draw_only = true returns the single-draw output (the
    /// keep_history = false output) and leaves the stored draws unchanged.
    AI4BayesCode::history_map
    predict_at(const AI4BayesCode::state_map& new_data,
            bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        // A key that is not a declared data input (X) is ignored, with one
        // warning that names it and the declared data inputs.
        ai4b::warn_ignored_predict_keys("BartNoise::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());

        auto& bart_child = dynamic_cast<bart_block&>(impl_->child(0));

        // X: the supplied X, else the training X. f_bart is evaluated from
        // the forests at X_new (N_new x p) when X is supplied, and when the
        // kernel holds another N than the training X (set_current wrote X
        // alone with a new N); otherwise it is the fit at the training X.
        const auto it_X = new_data.find("X");
        const bool has_X = it_X != new_data.end();
        const bool at_new_X = has_X || bart_child.dim() != N_;
        const arma::vec x_flat = has_X ? it_X->second : impl_->data().get("X");
        if (x_ncol_ == 0 || x_flat.n_elem == 0 || (x_flat.n_elem % x_ncol_) != 0) {
            ai4b::stop("BartNoise::predict_at: flattened X length %d "
                       "is not a positive multiple of p = %d",
                       (int)x_flat.n_elem, (int)x_ncol_);
        }
        arma::mat X_new;
        if (at_new_X) X_new = arma::reshape(x_flat, x_flat.n_elem / x_ncol_, x_ncol_);

        if (!use_history) {
            // ---- Single draw: the current state --------------------------
            // replaced holds X, f_bart (the current forest at X_new, or the
            // current fit at the training X) and the current sigma, the keys
            // the history path installs per draw. f_bart is added to the
            // output, since composite_block::predict_at returns no key of
            // `replaced`.
            const arma::vec f_pred = at_new_X ? bart_child.predict(X_new)
                                              : impl_->data().get("f_bart");
            block_context replaced;
            replaced["X"]      = x_flat;
            replaced["f_bart"] = f_pred;
            replaced["sigma"]  = impl_->data().get("sigma");
            block_context result = impl_->predict_at(replaced, predict_rng_);

            AI4BayesCode::history_map out;
            {
                arma::mat fm(1, f_pred.n_elem);
                for (std::size_t i = 0; i < f_pred.n_elem; ++i) fm(0, i) = f_pred[i];
                out.emplace("f_bart", std::move(fm));
            }
            for (const auto& kv : result) {
                arma::mat m(1, kv.second.n_elem);
                for (std::size_t i = 0; i < kv.second.n_elem; ++i)
                    m(0, i) = kv.second[i];
                out.emplace(kv.first, std::move(m));
            }
            return out;
        }

        // ---- History mode ---------------------------------------------
        auto& sigma_child = dynamic_cast<univariate_slice_sampling_block&>(impl_->child(1));
        AI4BayesCode::history_map sigma_list = sigma_child.get_history();
        const arma::mat& sigma_hist = sigma_list.at("sigma");
        const std::size_t n_draws = sigma_hist.n_rows;

        // F_pred[d, :] = f_bart of draw d: the forest of stored draw d at
        // X_new, or the stored fit of draw d at the training X (the block's
        // own get_history(), n_draws x N_train).
        arma::mat F_pred;
        // f_bart (row d from draw d) is returned in both cases: it is a node
        // of the predict DAG (X -> f_bart).
        const bool echo_f_bart = true;
        if (at_new_X) {
            F_pred = bart_child.predict_history(X_new);
        } else {
            AI4BayesCode::history_map bart_hist_list = bart_child.get_history();
            F_pred = bart_hist_list.at("f_bart");
        }

        if (n_draws != F_pred.n_rows) {
            // At new X, row d is computed from the forest of stored draw d.
            // bart_block stores the forests only with keep_tree = TRUE;
            // without them predict_history returns one row (the current
            // forest), which differs from n_draws once more than one draw
            // is stored.
            if (at_new_X && !keep_tree_) {
                ai4b::stop("BartNoise::predict_at: prediction at new X with "
                           "keep_history = TRUE and %d stored draws requires "
                           "keep_tree = TRUE at construction (the forests of "
                           "the stored draws are stored only then). Construct "
                           "with keep_tree = TRUE, or pass "
                           "last_draw_only = TRUE to predict from the current "
                           "forest.", (int)n_draws);
            }
            ai4b::stop("BartNoise::predict_at: inconsistent history sizes "
                       "(bart=%d, sigma=%d)",
                       (int)F_pred.n_rows, (int)n_draws);
        }

        std::unordered_map<std::string, std::vector<arma::vec>> collected;

        for (std::size_t d = 0; d < n_draws; ++d) {
            block_context replaced;
            replaced["X"]      = x_flat;
            replaced["f_bart"] = F_pred.row(d).t();
            replaced["sigma"]  = arma::vec{sigma_hist(d, 0)};

            block_context result = impl_->predict_at(replaced, predict_rng_);

            for (const auto& kv : result) {
                collected[kv.first].push_back(kv.second);
            }
            if (echo_f_bart) {
                collected["f_bart"].push_back(F_pred.row(d).t());
            }
        }

        // Aggregate: each key -> arma::mat (n_draws x dim). Scalars become
        // n_draws x 1.
        AI4BayesCode::history_map out;
        for (const auto& kv : collected) {
            if (kv.second.empty()) continue;
            const std::size_t dim = kv.second[0].n_elem;
            arma::mat m(n_draws, dim);
            for (std::size_t i = 0; i < n_draws; ++i) {
                for (std::size_t j = 0; j < dim; ++j) {
                    m(i, j) = kv.second[i][j];
                }
            }
            out.emplace(kv.first, std::move(m));
        }
        return out;
    }

    // Full model DAG: $gibbs_reads, $gibbs_invalidates, $predict_edges,
    // $data_inputs. See composite_block::get_dag() for the semantics.
#ifdef AI4BAYESCODE_RCPP_MODULE
    // R-facing predict_at. An R matrix loses its dim crossing into state_map
    // (Rcpp flattens it column-major), so the column count is checked HERE,
    // while the SEXP still has it. See rcpp_predict_guard.hpp.
    AI4BayesCode::history_map predict_at_r(Rcpp::List new_data) const {
        return predict_at(ai4b::predict_input(new_data, "X", x_ncol_));
    }

    /// Same trailing switch as predict_at, for the R entry point.
    AI4BayesCode::history_map predict_at_r(Rcpp::List new_data,
                                           bool last_draw_only) const {
        return predict_at(ai4b::predict_input(new_data, "X", x_ncol_), last_draw_only);
    }
#endif
#ifdef AI4BAYESCODE_PYBIND_MODULE
    // Python-facing predict_at: the column count of a 2-D new_data["X"] is
    // checked against the training p before it is flattened column-major,
    // as predict_at_r does for an R matrix. See rcpp_predict_guard.hpp.
    AI4BayesCode::history_map predict_at_py(const AI4BayesCode::py_new_data& new_data,
                                            bool last_draw_only) const {
        return predict_at(ai4b::predict_input(new_data, "X", x_ncol_), last_draw_only);
    }
#endif

    AI4BayesCode::dag_info get_dag() const { return impl_->get_dag(); }

    // Update parameters / data inputs from an outer sampler. Accepted keys
    // (any subset; order independent):
    //   sigma  : scalar > 0 (parameter). Overwrites the current noise SD.
    //   y      : length-N vector (DATA). Pushed into bart_block as the new
    //            working response for subsequent sweeps. Typical use:
    //            outer Gibbs computes y_raw - X_other %*% beta_other
    //            (partial residual) and passes the vector in here.
    //   X      : FLATTENED column-major N x p matrix (DATA, length N*p).
    //            Replaces the design matrix; p is fixed at construction.
    //            Cutpoints are NOT rebuilt; new X must have comparable range
    //            to the original (typical in missing-data / measurement-error
    //            Gibbs where each sweep imputes a slightly different X).
    //   f_bart : read-only (derived from trees + fmean, no unique inverse):
    //            accepted, changes nothing. set_tree() restores the forest.
    // A key outside this list is ignored, with one warning that names it and
    // lists the accepted keys. N rule (dynamic, X leads): X may be written
    // alone with a new N and y afterwards with that N; y written alone has
    // the N of X. The BART kernel takes X and y together, so it is loaded
    // once both have the same N, and step() raises while they differ. A new
    // N clears the stored draws (keep_history). Every key is checked before
    // anything is written; a value equal to the current one is not loaded
    // again; no history row is added.
    //
    // NOTE: tree restoration is exposed via the block-level get_tree() /
    // bart_block::set_tree string API (a std::string, not a numeric
    // state), so it is intentionally NOT part of the numeric state_map
    // round-trip here.
    void set_current(const AI4BayesCode::state_map& params) {
        ai4b::warn_ignored_set_current_keys("BartNoise::set_current", params,
                                            {"sigma", "f_bart", "X", "y"});
        auto* bart_blk =
            dynamic_cast<bart_block*>(&impl_->child(0));
        auto* sg_blk =
            dynamic_cast<univariate_slice_sampling_block*>(&impl_->child(1));

        // f_bart is read-only output: accepted and never accessed, so that
        // set_current(get_current()) round-trips.

        const auto it_X = params.find("X");
        const auto it_y = params.find("y");
        const auto it_s = params.find("sigma");
        const bool has_X = it_X != params.end();
        const bool has_y = it_y != params.end();
        const bool has_s = it_s != params.end();

        // Every key is checked before anything is written, so a call that
        // throws leaves the state unchanged.
        const std::size_t p = x_ncol_;
        std::size_t N_new = N_;                    // the N of X, which leads
        if (has_X) {
            const arma::vec& x = it_X->second;
            if (p == 0 || x.n_elem == 0 || (x.n_elem % p) != 0)
                ai4b::stop("BartNoise::set_current: X has %d elements, not a "
                           "positive multiple of p = %d (X is N x p, flattened "
                           "column-major); construct a new model to change p",
                           (int)x.n_elem, (int)p);
            if (!x.is_finite())
                ai4b::stop("BartNoise::set_current: X must be finite");
            N_new = x.n_elem / p;
        }
        if (has_y) {
            if (it_y->second.n_elem != N_new)
                ai4b::stop("BartNoise::set_current: y has length %d, but X has "
                           "N = %d rows; write X with the new N first, or in "
                           "the same call", (int)it_y->second.n_elem, (int)N_new);
            if (!it_y->second.is_finite())
                ai4b::stop("BartNoise::set_current: y must be finite");
        }
        if (has_s && !(it_s->second.n_elem == 1 && it_s->second[0] > 0.0 &&
                       std::isfinite(it_s->second[0])))
            ai4b::stop("BartNoise::set_current: sigma must be one positive, "
                       "finite value (got %d value(s))", (int)it_s->second.n_elem);

        // sigma: the slice block and the shared key.
        if (has_s && it_s->second[0] != impl_->data().get("sigma")[0]) {
            const double s = it_s->second[0];
            sg_blk->set_current(arma::vec{s});
            impl_->data().set("sigma", arma::vec{s});
        }

        // X and y: the shared keys (sigma's conditional uses "y"; the BART
        // working response "bart_target" is y) and the kernel's copy.
        if (has_X || has_y) {
            const arma::vec X_d = has_X ? it_X->second : impl_->data().get("X");
            const arma::vec y_d = has_y ? it_y->second : impl_->data().get("y");
            const bool X_changed = has_X && !same_values_(X_d, impl_->data().get("X"));
            const bool y_changed = has_y && !same_values_(y_d, impl_->data().get("y"));
            bool loaded = false;
            if (y_d.n_elem == N_new) {             // X and y have one N
                const arma::mat X_m = arma::reshape(X_d, N_new, p);
                no_history_row_ load(*bart_blk);
                if (bart_blk->dim() != N_new || (X_changed && y_changed)) {
                    bart_blk->set_data(X_m, y_d);
                    loaded = true;
                } else if (X_changed) {
                    bart_blk->set_X(X_m);
                    loaded = true;
                } else if (y_changed) {
                    bart_blk->set_Y(y_d);
                    loaded = true;
                }
            }
            if (X_changed) impl_->data().set("X", X_d);
            if (y_changed) {
                impl_->data().set("bart_target", y_d);
                impl_->data().set("y", y_d);
            }
            // f_bart = the forest's fit at the loaded X and y (get_current and
            // predict_at({}) use it).
            if (loaded) impl_->sync_child(0);
        }

        // A new N: y_rep has N_new elements, and the stored draws of the old
        // N are discarded (the mixin's clear_history()).
        if (N_new != N_) {
            impl_->data().set("y_rep", arma::vec(N_new, arma::fill::zeros));
            if (keep_history_) clear_history();
            N_ = N_new;
        }
    }

    // Restore the full BART forest from a serialized snapshot previously
    // obtained from get_tree(). Separate from set_current because a tree
    // is a std::string, not a numeric state vector. Refreshes shared_data
    // f_bart so downstream blocks see the restored forest immediately. A
    // snapshot that bart_model::set_tree rejects changes nothing, and its
    // error is raised with ai4b::stop.
    void set_tree(const std::string& tree_s) {
        auto* bart_blk = dynamic_cast<bart_block*>(&impl_->child(0));
        try {
            no_history_row_ load(*bart_blk);
            bart_blk->set_tree(tree_s);
        } catch (const std::exception& e) {
            ai4b::stop(std::string("BartNoise::set_tree: the snapshot was rejected; "
                                   "the forest is unchanged. ") + e.what());
        }
        const arma::vec& f_new = bart_blk->current();
        impl_->data().set("f_bart", f_new);
    }

    // ---- History access --------------------------------------------------
    // The composite's neutral history_map (numeric matrices keyed by
    // block name: f_bart [n_draws x N], sigma [n_draws x 1]). The
    // per-draw serialized BART forests are reachable separately via
    // get_tree_history() (a vector<string>, outside the numeric map).
    AI4BayesCode::history_map get_history() const { return impl_->get_history(); }

    // Per-draw serialized BART forest snapshots. In stateful mode this is
    // length 1 (the current forest); in history mode (keep_tree=true) it
    // has one entry per stored draw.
    std::vector<std::string> get_tree_history() const {
        auto& bart_child = dynamic_cast<bart_block&>(impl_->child(0));
        return bart_child.get_tree_history();
    }

private:
    // The bart_block loaders (set_X, set_Y, set_data, set_tree) add a row
    // to the block's history when keep_history is on. A load is not a
    // sweep, so they run with keep_history off: the f_bart history has one
    // row per sweep, like the sigma history.
    struct no_history_row_ {
        AI4BayesCode::block_sampler& blk;
        const bool keep;
        explicit no_history_row_(AI4BayesCode::block_sampler& b)
            : blk(b), keep(b.keep_history()) { blk.set_keep_history(false); }
        ~no_history_row_() { blk.set_keep_history(keep); }
        no_history_row_(const no_history_row_&) = delete;
        no_history_row_& operator=(const no_history_row_&) = delete;
    };

    // Same length and same values: set_current does not load such data
    // again, so the derived keys stay bit-identical.
    static bool same_values_(const arma::vec& a, const arma::vec& b) {
        return a.n_elem == b.n_elem && std::equal(a.begin(), a.end(), b.begin());
    }

    std::mt19937_64                  rng_;
    // predict_rng_ is mutable so `predict_at() const` can advance it when
    // sampling y_rep. Seeded once at construction (derived from rng_seed
    // XOR'd with the golden-ratio constant) so posterior predictive draws
    // are reproducible given a stable construction seed without stealing
    // entropy from the main MCMC RNG.
    mutable std::mt19937_64          predict_rng_;
    std::unique_ptr<composite_block> impl_;
    std::size_t                      x_ncol_ = 0;
    std::size_t                      N_      = 0;   // rows of the shared X
    bool                             keep_tree_    = false;
    bool                             keep_history_ = false;
};

// ============================================================================
//  Rcpp module: make the class visible to R.
// ============================================================================

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(BartNoise_module) {
    Rcpp::class_<BartNoise>("BartNoise")
        // Short constructor: defaults keep_tree=FALSE, keep_history=FALSE.
        .constructor<arma::mat, arma::vec,
                     int, double, double, double, double,
                     int, bool, bool, int>(
            "Short constructor; keep_tree and keep_history default FALSE.")
        // Constructor with keep_tree only (keep_history defaults FALSE).
        .constructor<arma::mat, arma::vec,
                     int, double, double, double, double,
                     int, bool, bool, int, bool>(
            "Constructor with keep_tree (BART forest snapshots per step; "
            "EXPENSIVE, required only by predict_at at new X with "
            "keep_history = TRUE and more than one stored draw); "
            "keep_history defaults FALSE.")
        // Full constructor: keep_tree + keep_history.
        .constructor<arma::mat, arma::vec,
                     int, double, double, double, double,
                     int, bool, bool, int, bool, bool>(
            "Construct with: X (N x p matrix), y (length N), ntrees, "
            "k (prior SD scale, default 2), power (tree depth penalty, "
            "default 2), base (tree depth base, default 0.95), "
            "nu (sigma prior df, default 3), numcut (cutpoints per var, "
            "default 100), dart (DART sparsity, default FALSE), "
            "aug (DART augmentation, default FALSE), "
            "rng_seed (RNG seed, 0 = random), "
            "keep_tree (record forest snapshots per step, required by "
            "predict_at at new X with keep_history = TRUE and more than one "
            "stored draw; EXPENSIVE; default FALSE), "
            "keep_history (record numeric per-step buffers for trace "
            "analysis; cheap; default FALSE).")
        .method("step", (void (BartNoise::*)())    &BartNoise::step, "Run one sweep.")
        .method("step", (void (BartNoise::*)(int)) &BartNoise::step,
                "Run n Gibbs sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(BartNoise)
        .method("set_current", &BartNoise::set_current,
                "Overwrite parameters and/or data from a named list (any "
                "subset). Parameter: sigma (noise SD, one value > 0). DATA: "
                "X (N x p, flattened column-major; p fixed at construction) "
                "and y (length N, also the BART working response). N rule: "
                "dynamic, X leads -- X may be written alone with a new N, "
                "then y with that N; step() raises while their N differ; a "
                "new N clears the stored draws (keep_history). Read-only: "
                "f_bart (the forest's fit at the training X; restored by "
                "set_tree()), accepted and unchanged. STRUCTURE arguments: "
                "none. Any other key is ignored with one warning. Every key "
                "is checked before anything is written; no history row is "
                "added.")
        .method("predict_at",
                (AI4BayesCode::history_map (BartNoise::*)(Rcpp::List) const)
                    &BartNoise::predict_at_r,
                "Predict at new data. Pass list(X = X_new) (an N_new x p "
                "matrix, or its column-major vector) or list() for the "
                "training X. Returns a named list with $f_bart and $y_rep; "
                "one row per stored draw with keep_history = TRUE (at new X "
                "this needs keep_tree = TRUE once more than one draw is "
                "stored), else one row. A key other than X is ignored with "
                "one warning. Const, no state mutation. A matrix X_new must "
                "have p columns; a vector is only checked to have a length "
                "that is a multiple of p.")
        .method("predict_at",
                (AI4BayesCode::history_map (BartNoise::*)(Rcpp::List, bool) const)
                    &BartNoise::predict_at_r,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",     &BartNoise::get_dag,
                "Return the predict DAG as a named list of edges.")
        .method("get_history", &BartNoise::get_history,
                "Return the history as a named list of matrices "
                "(f_bart [n_draws x N], sigma [n_draws x 1]).")
        .method("get_tree",    &BartNoise::get_tree,
                "Return the serialized BART forest as a length-1 string "
                "(round-trips through set_tree()).")
        .method("set_tree",    &BartNoise::set_tree,
                "Restore the BART forest from a serialized snapshot "
                "string previously obtained from get_tree().")
        .method("get_tree_history", &BartNoise::get_tree_history,
                "Return per-draw serialized BART forests (one per stored "
                "draw when keep_tree=TRUE; else the current forest).")
        AI4BAYESCODE_BIND_KERNEL_CONTROL(BartNoise);
}
#endif

// ============================================================================
//  pybind11 module: make the class visible to Python.
// ============================================================================

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(BartNoise, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<BartNoise>(m, "BartNoise")
        .def(pybind11::init<arma::mat, arma::vec,
                            int, double, double, double, double,
                            int, bool, bool, int, bool, bool>(),
             pybind11::arg("X"),
             pybind11::arg("y"),
             pybind11::arg("ntrees")       = 200,
             pybind11::arg("k")            = 2.0,
             pybind11::arg("power")        = 2.0,
             pybind11::arg("base")         = 0.95,
             pybind11::arg("nu")           = 3.0,
             pybind11::arg("numcut")       = 100,
             pybind11::arg("dart")         = false,
             pybind11::arg("aug")          = false,
             pybind11::arg("rng_seed")     = 1,
             pybind11::arg("keep_tree")    = false,
             pybind11::arg("keep_history") = false)
        .def("step", (void (BartNoise::*)())    &BartNoise::step, "Run one sweep.")
        .def("step", (void (BartNoise::*)(int)) &BartNoise::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(BartNoise)
        .def("set_current",     &BartNoise::set_current, pybind11::arg("params"))
        .def("predict_at",
             &BartNoise::predict_at_py,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",         &BartNoise::get_dag)
        .def("get_history",     &BartNoise::get_history)
        .def("get_tree",        &BartNoise::get_tree)
        .def("set_tree",        &BartNoise::set_tree, pybind11::arg("tree_s"))
        .def("get_tree_history", &BartNoise::get_tree_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(BartNoise);
}
#endif

// ============================================================================
//  Standalone demo: simulate y = f(x) + noise, fit, print finite recovery.
// ============================================================================

#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>

int main() {
    // ---- Simulate a well-identified DGP ---------------------------------
    //   low-dimensional mean with a kink at x1 = 0: f(x) = 2 max(x1, 0) + 0.5 x2^2 - x3
    //   y = f(x) + N(0, sigma_true^2),  sigma_true = 0.5
    const std::size_t N = 600;
    const std::size_t p = 3;
    const double sigma_true = 0.5;

    std::mt19937_64 gen(20260622ULL);
    std::uniform_real_distribution<double> unif(-1.0, 1.0);          // Uniform(a = -1, b = 1); E[X] = (a + b) / 2 = 0
    std::normal_distribution<double>       noise(0.0, sigma_true);   // N(mean 0, SD sigma_true = 0.5), SD not variance; E[X] = 0

    arma::mat X(N, p);
    arma::vec y(N);
    arma::vec f_true(N);
    for (std::size_t i = 0; i < N; ++i) {
        const double x1 = unif(gen);
        const double x2 = unif(gen);
        const double x3 = unif(gen);
        X(i, 0) = x1; X(i, 1) = x2; X(i, 2) = x3;
        const double f = 2.0 * std::max(x1, 0.0) + 0.5 * x2 * x2 - x3;
        f_true[i] = f;
        y[i]      = f + noise(gen);
    }

    // ---- Fit -------------------------------------------------------------
    BartNoise model(X, y,
                    /*ntrees=*/50, /*k=*/2.0, /*power=*/2.0, /*base=*/0.95,
                    /*nu=*/3.0, /*numcut=*/100, /*dart=*/false, /*aug=*/false,
                    /*rng_seed=*/42, /*keep_tree=*/false, /*keep_history=*/false);

    const int n_burn = 500;
    const int n_keep = 500;
    model.step(n_burn);

    // Accumulate posterior-mean f and sigma over kept draws.
    arma::vec f_sum(N, arma::fill::zeros);
    double    sigma_sum = 0.0;
    for (int it = 0; it < n_keep; ++it) {
        model.step(1);
        AI4BayesCode::state_map cur = model.get_current();
        f_sum    += cur.at("f_bart");
        sigma_sum += cur.at("sigma")[0];
    }
    const arma::vec f_hat = f_sum / static_cast<double>(n_keep);
    const double sigma_hat = sigma_sum / static_cast<double>(n_keep);

    // ---- Report recovery -------------------------------------------------
    const double rmse_f = std::sqrt(arma::mean(arma::square(f_hat - f_true)));
    const double cor_f  = arma::as_scalar(arma::cor(f_hat, f_true));
    bool finite_ok = std::isfinite(sigma_hat)
                     && std::isfinite(rmse_f)
                     && std::isfinite(cor_f)
                     && f_hat.is_finite();

    std::printf("BartNoise standalone demo\n");
    std::printf("  N = %zu, p = %zu, ntrees = 50\n", N, p);
    std::printf("  sigma_true = %.4f   sigma_hat = %.4f\n",
                sigma_true, sigma_hat);
    std::printf("  RMSE(f_hat, f_true)      = %.4f\n", rmse_f);
    std::printf("  cor(f_hat, f_true)       = %.4f\n", cor_f);
    std::printf("  all finite               = %s\n",
                finite_ok ? "YES" : "NO");

    // Finiteness alone would pass a model that returned a constant. Gate on the
    // recovery quantities this demo already computes: cor(f_hat,f_true) > 0.85, RMSE < 1.0, sigma_hat within 2x of truth.
    const bool recovery_ok = cor_f > 0.85 && rmse_f < 1.0 &&
                            sigma_hat > 0.5 * sigma_true &&
                            sigma_hat < 2.0 * sigma_true;

    if (!finite_ok) {
        std::printf("FAIL: non-finite recovery\n");
        return 1;
    }
    if (!recovery_ok) {
        std::printf("FAIL: recovery below tolerance\n");
        return 1;
    }
    std::printf("OK: recovery within tolerance\n");
    return 0;
}
#endif
