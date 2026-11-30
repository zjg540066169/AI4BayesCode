// ============================================================================
//  GBartLogistic.cpp
//
//  Copyright (C) 2026 AI4BayesCode.
//  Licensed under GPL-3.0-or-later (uses genbart_block.hpp, which is GPL-2.0-or-later)
//
//  REFERENCE TEMPLATE for Bayesian BART binary classification via
//  genBART's direct sigmoid likelihood. No data-augmentation latent
//  required: `genbart::lik::logistic_lik` implements
//  p(y | lambda) = sigmoid(lambda)^y * (1 - sigmoid(lambda))^(1-y)
//  directly and genBART's RJMCMC samples the trees under that non-
//  conjugate likelihood via Laplace proposals (Linero 2022 Sec.4.1).
//
//  This is the SIMPLER path for C = 2 outcomes. For multinomial
//  (C >= 2 generic, or when you specifically want the C-1 coupled-
//  ensemble identified form), use GBartMultinomial.cpp instead.
//
//  Model
//  -----
//      y_i | r  ~ Bernoulli(sigmoid(r(x_i))),   y_i in {0, 1}
//      r        ~ generalized-BART prior (Linero 2022)
//
//  Block decomposition
//  -------------------
//      r : sampled by genbart_block (one RJMCMC sweep per step).
//
//  BACKEND-NEUTRAL DUAL MODULE
//  ---------------------------
//  This file compiles under three backends from a single source:
//    * AI4BAYESCODE_RCPP_MODULE   -> RcppArmadillo, RCPP_MODULE (R)
//    * AI4BAYESCODE_PYBIND_MODULE -> pure armadillo, PYBIND11_MODULE (Python)
//    * neither defined            -> standalone int main() demo
//  All shared code names only backend-neutral types (arma::vec/mat,
//  AI4BayesCode::state_map / history_map) and routes errors through
//  ai4b::stop. genbart_block is itself Rcpp-free, so no R:: or Rcpp::
//  symbol appears outside the guarded module blocks.
//
//  GENBART RNG NOTE
//  ----------------
//  The genBART kernel draws from its OWN thread-local seedable stream
//  (bart_rng in bart_pure_cpp/src/r_compat.h, via the `arn` adapter); the
//  std::mt19937_64 passed to step() is ignored by genbart_block. Under the
//  pybind / standalone backend a non-zero rng_seed seeds the kernel stream
//  in the constructor (bart_rng::set_seed), so two GBartLogistic objects
//  built with DIFFERENT seeds produce independent chains; the module-level
//  set_kernel_seed(seed) free function seeds the stream directly (e.g. for
//  rng_seed = 0). Under R the kernel uses R's RNG: call set.seed() before
//  construction. The per-point r(x_i) has genBART's intrinsic RJMCMC
//  tree-multimodality; the IDENTIFIED quantity is the fitted probability
//  sigmoid(r) at a fixed grid, which is what converges.
//
//  LICENSE WARNING
//  ---------------
//  This file #includes "AI4BayesCode/genbart_block.hpp", which in turn
//  includes the vendored genBART tree kernel under bart_pure_cpp/src/,
//  derived from the CRAN BART R package (GPL-2.0-or-later). Any binary or
//  source distribution of this translation unit is therefore subject to
//  GPL-2.0-or-later. Do NOT slap a permissive license header on this file
//  or on any downstream sampler that #includes genbart_block.hpp.
// ============================================================================
//
// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("GBartLogistic")
//   set.seed(42); N <- 800L; p <- 3L            # well-identified DGP (= int main)
//   X <- matrix(runif(N * p, -1.5, 1.5), N, p)  # X ~ Uniform(-1.5, 1.5)
//   eta <- 1.5 * X[, 1] - 1.0 * X[, 2] + 0.8 * X[, 3]   # smooth linear predictor
//   y <- as.numeric(runif(N) < 1 / (1 + exp(-eta)))     # y ~ Bernoulli(sigmoid(eta))
//   X_test <- matrix(runif(5 * p, -1.5, 1.5), 5, p)     # 5 held-out rows
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(GBartLogistic, X, y, rng_seed = seed, keep_tree = TRUE, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, list(X = X_test), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                               # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(GBartLogistic, X, y, rng_seed = 42L, keep_tree = TRUE)   # ntrees 50 -- single chain
//   m$step(2000L); str(m$get_current())         # $r linear predictor, $p fitted prob (TRUE adds $X, $y)
//   # ---- Posterior at new X from every stored draw: keep_tree = TRUE ----
//   # (predict(run, list(X = Xn)) requires keep_tree = TRUE in the factory as well)
//   mh <- new(GBartLogistic, X, y, rng_seed = 42L, keep_tree = TRUE, keep_history = TRUE)
//   mh$step(500L); mh$clear_history(); mh$step(500L)      # 500 stored draws, forest of each
//   Xn <- cbind(seq(-1.5, 1.5, by = 0.5), 0, 0)           # 7 new points on the x1 axis
//   pn <- mh$predict_at(list(X = Xn)); dim(pn$p)          # $r, $p, $y_rep: 500 x 7 each
//   rbind(colMeans(pn$p), 1 / (1 + exp(-1.5 * Xn[, 1])))  # posterior mean P(y = 1) vs truth
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(42); N, p = 800, 3          # well-identified DGP (= int main)
//   X = rng.uniform(-1.5, 1.5, size=(N, p))                 # X ~ Uniform(-1.5, 1.5)
//   eta = 1.5 * X[:, 0] - 1.0 * X[:, 1] + 0.8 * X[:, 2]     # smooth linear predictor
//   y = (rng.uniform(size=N) < 1 / (1 + np.exp(-eta))).astype(float)  # Bernoulli(sigmoid)
//   X_test = rng.uniform(-1.5, 1.5, size=(5, p))                      # 5 held-out rows
//   Mod = AI4BayesCode.example("GBartLogistic")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.GBartLogistic(X, y, rng_seed=seed, keep_tree=True, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, {"X": X_test}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                            # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.GBartLogistic(X, y, rng_seed=42, keep_tree=True)   # X, y, seed (ntrees 50)
//   m.step(2000); print(m.get_current())                   # 'r' linear predictor, 'p' fitted prob
//   # ---- Posterior at new X from every stored draw: keep_tree=True ----
//   # (AI4BayesCode.predict(chains, {"X": ...}) requires keep_tree=True in the factory as well)
//   mh = Mod.GBartLogistic(X, y, rng_seed=42, keep_tree=True, keep_history=True)
//   mh.step(500); mh.clear_history(); mh.step(500)          # 500 stored draws, forest of each
//   Xn = np.column_stack([np.linspace(-1.5, 1.5, 7), np.zeros(7), np.zeros(7)])  # 7 new points
//   pn = mh.predict_at({"X": Xn.flatten(order="F")})        # r, p, y_rep: (500, 7) each
//   print(pn["p"].mean(axis=0), 1 / (1 + np.exp(-1.5 * Xn[:, 0])))  # posterior mean vs truth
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
#include "AI4BayesCode/composite_block.hpp"
#include "AI4BayesCode/rcpp_predict_guard.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"

// genBART block (Rcpp-free, transitively pulls in the GPL genBART kernel)
#include "AI4BayesCode/genbart_block.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::genbart_block;
using AI4BayesCode::genbart_block_config;

namespace {
inline double safe_sigmoid(double x) {
    if (x >  36.0) return 1.0 - 1e-16;
    if (x < -36.0) return 1e-16;
    if (x >= 0.0) return 1.0 / (1.0 + std::exp(-x));
    const double e = std::exp(x);
    return e / (1.0 + e);
}

// true when a and b have the same length and equal elements (exact compare).
inline bool same_values(const arma::vec& a, const arma::vec& b) {
    if (a.n_elem != b.n_elem) return false;
    for (arma::uword i = 0; i < a.n_elem; ++i)
        if (!(a[i] == b[i])) return false;
    return true;
}
} // namespace

// ============================================================================
//  User-facing class. Backend-neutral signatures: arma containers,
//  state_map / history_map, ai4b::stop.
// ============================================================================

class GBartLogistic : public AI4BayesCode::kernel_control_mixin<GBartLogistic> {
    friend class AI4BayesCode::kernel_control_mixin<GBartLogistic>;
public:
    GBartLogistic(const arma::mat& X,
                  const arma::vec& y,
                  int  ntrees = 50,
                  int  rng_seed = 1,
                  bool keep_tree    = false,
                  bool keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>("GBartLogistic")),
          keep_tree_(keep_tree),
          keep_history_(keep_history)
    {
        if (X.n_rows != y.n_elem) {
            ai4b::stop("GBartLogistic: X and y must have matching row counts");
        }
        for (std::size_t i = 0; i < y.n_elem; ++i) {
            if (!(y[i] == 0.0 || y[i] == 1.0)) {
                ai4b::stop("GBartLogistic: y must be 0/1 binary");
            }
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

        impl_->data().set("y", y);
        impl_->data().set("r", arma::vec(N, arma::fill::zeros));

        // Store X as a flattened (column-major) vector in shared_data so the
        // predict_at DAG knows about it (the actual matrix lives in the
        // genbart_block_config).
        impl_->data().set("X", arma::vec(arma::vectorise(X)));
        impl_->data().declare_data_input("X");
        x_ncol_ = static_cast<std::size_t>(X.n_cols);
        N_      = N;

        // ---- Full predict-DAG reconstruction (no inlined sigmoid). ----
        //   p = sigmoid(r)           (deterministic intermediate; the name
        //                             get_current() and predict_at use)
        //   y_rep ~ Bernoulli(p)     (stochastic; reads ONLY p)
        // p is kept current during sampling via
        // declare_invalidates("r", {"p"}), so get_current() reads it from
        // the shared data. The forest node r has no refresher (Ruling A):
        // predict_at installs r of each draw, with X, in the replaced
        // context, and these two refreshers compute p and y_rep from it.
        impl_->data().set("p",     arma::vec(N, arma::fill::value(0.5)));
        impl_->data().set("y_rep", arma::vec(N, arma::fill::zeros));
        impl_->data().register_refresher(
            "p",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& r = d.get("r");
                arma::vec p(r.n_elem);
                for (std::size_t i = 0; i < r.n_elem; ++i)
                    p[i] = safe_sigmoid(r[i]);
                return p;
            });
        impl_->data().declare_invalidates("r", {"p"});

        impl_->data().declare_predict_edges("X", {"r"});
        impl_->data().declare_predict_edges("r", {"p"});
        impl_->data().declare_predict_edges("p", {"y_rep"});

        // ---- Generative-DAG context (VIZ-ONLY; predict_at BFS never
        //      reads context_edges_). r ~ generalized-BART prior.
        impl_->data().declare_context_edges("genBART", {"r"});

        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d,
               std::mt19937_64& rng) {
                const arma::vec& prob = d.get("p");
                arma::vec y_rep(prob.n_elem);
                for (std::size_t i = 0; i < prob.n_elem; ++i) {
                    std::bernoulli_distribution bern(prob[i]);  // Bernoulli(success prob prob[i]) on {0, 1}; E[X] = prob[i]
                    y_rep[i] = bern(rng) ? 1.0 : 0.0;
                }
                return y_rep;
            });

        // ---- Add the genBART block --------------------------------------
        likelihood_ = std::make_unique<genbart::lik::logistic_lik>();

        genbart_block_config cfg;
        cfg.name        = "r";
        cfg.x_train     = X;
        cfg.y_init      = y;
        cfg.offset_init = arma::vec();   // no offset
        cfg.lik         = likelihood_.get();
        cfg.ntrees      = static_cast<std::size_t>(ntrees);
        cfg.y_key       = "";            // y fixed (training data)
        cfg.offset_key  = "";

        impl_->add_child(std::make_unique<genbart_block>(std::move(cfg)));

        if (keep_tree_)    impl_->set_keep_tree(true);
        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    // Current draw: r (linear predictor at the training X) and p =
    // sigmoid(r) (fitted probability), both from the shared data. The
    // serialized genBART forest snapshot is reachable separately via
    // get_tree() (a std::string, not a numeric state vector).
    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["r"] = impl_->data().get("r");
        out["p"] = impl_->data().get("p");
        return out;
    }

    // include_data = true: get_current() plus the DATA keys under their
    // constructor names, in the encoding set_current takes: X (N x p,
    // flattened column-major) and y (length N, 0/1).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["X"] = impl_->data().get("X");
            out["y"] = impl_->data().get("y");
        }
        return out;
    }

    // Serialized genBART forest snapshot (round-trips through set_tree(...)).
    // Kept as a separate passthrough so the forest state stays reachable from
    // both backends without putting a string into the numeric state_map.
    std::string get_tree() const {
        auto& blk = dynamic_cast<genbart_block&>(impl_->child(0));
        return blk.get_tree();
    }

    // Write data inputs (any subset of the keys below, in any order):
    //   X : DATA, the N x p design flattened column-major (length N * p).
    //       The forest is kept and r is recomputed at the new X.
    //   y : DATA, the length-N 0/1 response.
    //   N is fixed: genBART keeps the number of observations, so another
    //   length raises an error (construct a new model to change N or p).
    //   r, p : read-only keys of get_current() (the forest fit and
    //       sigmoid(r)); accepted, no state change. set_tree() restores a
    //       forest.
    // Any other key is ignored with one warning. Every key is checked
    // before the first write; a value equal to the stored one is not
    // written, so r and p stay bit-identical; no history row is added.
    void set_current(const AI4BayesCode::state_map& params) {
        ai4b::warn_ignored_set_current_keys("GBartLogistic::set_current", params,
            {"r", "p",      // read-only keys of get_current()
             "X", "y"});    // DATA, constructor names
        const auto end  = params.end();
        const auto it_X = params.find("X");
        const auto it_y = params.find("y");

        // Validate every key; nothing is written before this block ends.
        if (it_X != end) {
            const arma::vec& x_new = it_X->second;
            if (x_new.n_elem != N_ * x_ncol_)
                ai4b::stop("GBartLogistic::set_current: X has %d elements, expected "
                           "N * p = %d * %d (genBART keeps N fixed; construct a new "
                           "model to change N or p)",
                           (int)x_new.n_elem, (int)N_, (int)x_ncol_);
            if (!x_new.is_finite())
                ai4b::stop("GBartLogistic::set_current: X must be finite");
        }
        if (it_y != end) {
            const arma::vec& y_new = it_y->second;
            if (y_new.n_elem != N_)
                ai4b::stop("GBartLogistic::set_current: y has length %d, expected "
                           "N = %d (genBART keeps N fixed; construct a new model "
                           "to change N)", (int)y_new.n_elem, (int)N_);
            for (std::size_t i = 0; i < y_new.n_elem; ++i)
                if (!(y_new[i] == 0.0 || y_new[i] == 1.0))
                    ai4b::stop("GBartLogistic::set_current: y must be 0/1 binary");
        }

        // A value equal to the stored one is not written.
        const bool new_X = it_X != end && !same_values(it_X->second, impl_->data().get("X"));
        const bool new_y = it_y != end && !same_values(it_y->second, impl_->data().get("y"));
        if (!new_X && !new_y) return;

        // Write every copy step() uses: the block's own X / Y and the shared keys.
        auto& blk = dynamic_cast<genbart_block&>(impl_->child(0));
        if (new_X && new_y)
            blk.set_data(arma::reshape(it_X->second, N_, x_ncol_), it_y->second, arma::vec());
        else if (new_X)
            blk.set_X(arma::reshape(it_X->second, N_, x_ncol_));
        else
            blk.set_Y(it_y->second);
        if (new_X) impl_->data().set("X", it_X->second);
        if (new_y) impl_->data().set("y", it_y->second);
        // The forest's r at the training X, and "p" derived from it, in
        // the shared data (get_current and predict_at({}) use them).
        impl_->sync_child(0);
    }

    // Restore the full genBART forest from a serialized snapshot previously
    // obtained from get_tree(). Separate from set_current because a tree is a
    // std::string, not a numeric state vector. Sets shared_data r and
    // "p" from the restored forest.
    void set_tree(const std::string& tree_s) {
        auto* blk = dynamic_cast<genbart_block*>(&impl_->child(0));
        blk->set_tree(tree_s);
        impl_->sync_child(0);
    }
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

    // Predict at new data. Takes a state_map with optional key "X", the
    // declared data input: the N_new x p design FLATTENED column-major
    // (length N_new * p); omitted, the training X is used. Any other key is
    // ignored with one warning. Returns r, p and y_rep, each with N_new
    // columns:
    //   * keep_history = FALSE (or last_draw_only = TRUE): one row from the
    //       current draw; r = the current r at the training X, or the
    //       current forest evaluated at the supplied X.
    //   * keep_history = TRUE: one row per stored draw d; r_d = the stored
    //       r of draw d at the training X, or the forest stored at sweep d
    //       evaluated at the supplied X (genbart_block::predict_history; no
    //       offset). At a supplied X with more than one stored draw this
    //       requires keep_tree = TRUE (the forests of the stored draws are
    //       stored only then); without it the call raises an error. With
    //       keep_tree = FALSE and at most one stored draw, the one row comes
    //       from the current forest.
    // For each row, X and the forest node r (Ruling A: a forest is
    // installed per draw) go into a replaced context, and
    // impl_->predict_at computes p = sigmoid(r) and y_rep ~ Bernoulli(p)
    // with the registered refreshers. Draws only from predict_rng_; does
    // NOT modify MCMC state in any mode.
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
        ai4b::warn_ignored_predict_keys("GBartLogistic::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());

        // Data input X: the supplied value, else the training value.
        const auto it_X = new_data.find("X");
        const bool has_X = it_X != new_data.end();
        const arma::vec x_flat = has_X ? it_X->second : impl_->data().get("X");
        if (x_flat.n_elem == 0 || (x_flat.n_elem % x_ncol_) != 0) {
            ai4b::stop("GBartLogistic::predict_at: X has %d elements, not a "
                       "positive multiple of p = %d",
                       (int)x_flat.n_elem, (int)x_ncol_);
        }
        const std::size_t n_new = x_flat.n_elem / x_ncol_;

        // The forest node r, one row per draw.
        auto& blk = dynamic_cast<genbart_block&>(impl_->child(0));
        arma::mat r_draws;
        if (!use_history) {
            r_draws = has_X
                ? arma::mat(blk.predict_r(arma::reshape(x_flat, n_new, x_ncol_)).t())
                : arma::mat(impl_->data().get("r").t());
        } else if (!has_X) {
            r_draws = impl_->get_history().at("r");          // n_draws x N
        } else {
            r_draws = blk.predict_history(arma::reshape(x_flat, n_new, x_ncol_));
            if (r_draws.n_rows != blk.history_size()) {
                // The forests are stored only with keep_tree = TRUE; without
                // them predict_history returns one row (the current forest),
                // which differs from the number of stored draws once more
                // than one draw is stored.
                if (!keep_tree_)
                    ai4b::stop("GBartLogistic::predict_at: prediction at new X "
                               "with keep_history = TRUE and %d stored draws "
                               "requires keep_tree = TRUE at construction (the "
                               "forests of the stored draws are stored only "
                               "then). Construct with keep_tree = TRUE, or pass "
                               "last_draw_only = TRUE to predict from the "
                               "current forest.", (int)blk.history_size());
                ai4b::stop("GBartLogistic::predict_at: inconsistent history "
                           "sizes (forests=%d, r=%d)",
                           (int)r_draws.n_rows, (int)blk.history_size());
            }
        }

        // One impl_->predict_at call per row: X and r installed, p and y_rep
        // computed by the refreshers; r is added to the output, since
        // impl_->predict_at returns no key of the replaced context.
        const arma::uword n_draws = r_draws.n_rows;
        AI4BayesCode::history_map out;
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced;
            replaced["X"] = x_flat;
            replaced["r"] = arma::vec(r_draws.row(d).t());
            block_context res = impl_->predict_at(replaced, predict_rng_);
            res["r"] = replaced["r"];
            for (const auto& kv : res) {
                auto it = out.find(kv.first);
                if (it == out.end())
                    it = out.emplace(kv.first, arma::mat(n_draws, kv.second.n_elem)).first;
                it->second.row(d) = kv.second.t();
            }
        }
        return out;
    }

    // The composite's neutral history_map (numeric matrices keyed by block
    // name: r [n_draws x N]). Per-draw serialized genBART forests are
    // reachable separately via get_tree_history() (a vector<string>, outside
    // the numeric map).
    AI4BayesCode::history_map get_history() const { return impl_->get_history(); }

    // Per-draw serialized genBART forest snapshots. In stateful mode this is
    // length 1 (the current forest); in history mode (keep_tree = true) it has
    // one entry per stored draw.
    std::vector<std::string> get_tree_history() const {
        auto& blk = dynamic_cast<genbart_block&>(impl_->child(0));
        return blk.get_tree_history();
    }

private:
    std::mt19937_64                      rng_;
    // predict_rng_ is mutable so predict_at() const can advance it when
    // sampling y_rep. Seeded once at construction (rng_seed XOR golden ratio)
    // so posterior-predictive draws are reproducible without stealing entropy
    // from the main RNG. NOTE: the genBART kernel ignores both RNGs (it draws
    // from its own seedable arn stream); these only drive the y_rep Bernoulli
    // refresher and DAG bookkeeping.
    mutable std::mt19937_64              predict_rng_;
    std::unique_ptr<composite_block>     impl_;
    std::unique_ptr<genbart::likelihood> likelihood_;
    std::size_t                          x_ncol_ = 0;
    std::size_t                          N_      = 0;   // fixed: genBART keeps N
    bool                                 keep_tree_    = false;
    bool                                 keep_history_ = false;
};

// ============================================================================
//  Rcpp module: make the class visible to R.
// ============================================================================

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(GBartLogistic_module) {
    Rcpp::class_<GBartLogistic>("GBartLogistic")
        .constructor<arma::mat, arma::vec, int, int>(
            "Short ctor: X, y, ntrees, seed; keep_tree and keep_history "
            "default FALSE.")
        .constructor<arma::mat, arma::vec, int, int, bool>(
            "Ctor with keep_tree only: X, y, ntrees, seed, keep_tree "
            "(EXPENSIVE; required by predict_at at new X with "
            "keep_history = TRUE and more than one stored draw).")
        .constructor<arma::mat, arma::vec, int, int, bool, bool>(
            "Full ctor: X (N x p), y (0/1), ntrees, seed, keep_tree "
            "(forest snapshots per step; EXPENSIVE; default FALSE; "
            "required by predict_at at new X with keep_history = TRUE and "
            "more than one stored draw), "
            "keep_history (numeric per-step buffers; cheap; default FALSE).")
        .method("step", (void (GBartLogistic::*)())    &GBartLogistic::step, "Run one sweep.")
        .method("step", (void (GBartLogistic::*)(int)) &GBartLogistic::step,
                "Run n genBART RJMCMC sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(GBartLogistic)
        .method("set_current", &GBartLogistic::set_current,
                "Write any subset of the data keys from a named list. DATA: "
                "X (the N x p design, flattened column-major, length N * p) "
                "and y (length-N 0/1 response). N is fixed (genBART keeps "
                "the number of observations): another length raises an "
                "error; construct a new model to change N or p. Read-only "
                "keys of get_current(): r (forest fit at the training X) and "
                "p (= sigmoid(r)); accepted, no state change; set_tree() "
                "restores a forest. No settable parameter key; no STRUCTURE "
                "argument. Any other key is ignored with one warning. A "
                "value equal to the stored one is not written; no history "
                "row is added.")
        .method("predict_at",
                (AI4BayesCode::history_map (GBartLogistic::*)(Rcpp::List) const)
                    &GBartLogistic::predict_at_r,
                "Predict at new data. Pass list(X = X_new) (an N_new x p "
                "matrix, or flattened column-major) for r, p and y_rep at "
                "X_new, or list() for the training X. keep_history = TRUE: "
                "one row per stored draw (at new X this requires keep_tree = "
                "TRUE when more than one draw is stored). Any other key is "
                "ignored with one warning. Const, no state mutation.")
        .method("predict_at",
                (AI4BayesCode::history_map (GBartLogistic::*)(Rcpp::List, bool) const)
                    &GBartLogistic::predict_at_r,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",     &GBartLogistic::get_dag,
                "Return the predict DAG as a named list of edges.")
        .method("get_history", &GBartLogistic::get_history,
                "Return the history as a named list of matrices "
                "(r [n_draws x N]).")
        .method("get_tree",    &GBartLogistic::get_tree,
                "Return the serialized genBART forest as a length-1 string "
                "(round-trips through set_tree()).")
        .method("set_tree",    &GBartLogistic::set_tree,
                "Restore the genBART forest from a serialized snapshot string "
                "previously obtained from get_tree().")
        .method("get_tree_history", &GBartLogistic::get_tree_history,
                "Return per-draw serialized genBART forests (one per stored "
                "draw when keep_tree=TRUE; else the current forest).")
        AI4BAYESCODE_BIND_KERNEL_CONTROL(GBartLogistic);
}
#endif

// ============================================================================
//  pybind11 module: make the class visible to Python.
// ============================================================================

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(GBartLogistic, m) {
    AI4BayesCode::register_ai4bayescode_types(m);

    pybind11::class_<GBartLogistic>(m, "GBartLogistic")
        .def(pybind11::init<arma::mat, arma::vec, int, int, bool, bool>(),
             pybind11::arg("X"),
             pybind11::arg("y"),
             pybind11::arg("ntrees")       = 50,
             pybind11::arg("rng_seed")     = 1,
             pybind11::arg("keep_tree")    = false,
             pybind11::arg("keep_history") = false)
        .def("step", (void (GBartLogistic::*)())    &GBartLogistic::step, "Run one sweep.")
        .def("step", (void (GBartLogistic::*)(int)) &GBartLogistic::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(GBartLogistic)
        .def("set_current",      &GBartLogistic::set_current, pybind11::arg("params"))
        .def("predict_at",
             &GBartLogistic::predict_at_py,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",          &GBartLogistic::get_dag)
        .def("get_history",      &GBartLogistic::get_history)
        .def("get_tree",         &GBartLogistic::get_tree)
        .def("set_tree",         &GBartLogistic::set_tree, pybind11::arg("tree_s"))
        .def("get_tree_history", &GBartLogistic::get_tree_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(GBartLogistic);

    // genBART draws from its OWN thread-local kernel RNG stream
    // (bart_rng in bart_pure_cpp/src/r_compat.h); the std::mt19937 passed
    // to step() is ignored. The constructor seeds the kernel stream with a
    // non-zero rng_seed (bart_rng::set_seed), which replaces any earlier
    // seed. This free function seeds the stream directly (kernel plumbing,
    // not model substance), e.g. for a model built with rng_seed = 0 --
    // mirrors the documented bart_rng::set_seed(seed) convention in
    // genbart_block.hpp.
    m.def("set_kernel_seed",
          [](std::uint64_t s) { bart_rng::set_seed(s); },
          pybind11::arg("seed"),
          "Seed the genBART kernel RNG stream of the calling thread. A "
          "constructor with rng_seed != 0 seeds the stream itself, which "
          "replaces a seed set before the construction.");
}
#endif

// ============================================================================
//  Standalone demo: simulate a well-identified logistic DGP, fit, print
//  finite recovery of the fitted probability surface.
// ============================================================================

#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>

int main() {
    // ---- Simulate a well-identified binary DGP --------------------------
    //   smooth, low-dimensional linear predictor:
    //     eta(x) = 1.5 x1 - 1.0 x2 + 0.8 x3
    //   y_i ~ Bernoulli(sigmoid(eta(x_i)))
    //   N large enough for the IDENTIFIED probability surface to converge
    //   (the per-point r carries genBART's intrinsic tree-multimodality).
    const std::size_t N = 800;
    const std::size_t p = 3;

    std::mt19937_64 gen(20260622ULL);
    std::uniform_real_distribution<double> unif(-1.5, 1.5);  // Uniform on [-1.5, 1.5); E[X] = 0
    std::uniform_real_distribution<double> u01(0.0, 1.0);    // Uniform on [0, 1); E[X] = 0.5

    arma::mat X(N, p);
    arma::vec y(N);
    arma::vec eta_true(N);
    for (std::size_t i = 0; i < N; ++i) {
        const double x1 = unif(gen);
        const double x2 = unif(gen);
        const double x3 = unif(gen);
        X(i, 0) = x1; X(i, 1) = x2; X(i, 2) = x3;
        const double eta = 1.5 * x1 - 1.0 * x2 + 0.8 * x3;
        eta_true[i] = eta;
        const double prob = safe_sigmoid(eta);
        y[i] = (u01(gen) < prob) ? 1.0 : 0.0;
    }
    arma::vec p_true(N);
    for (std::size_t i = 0; i < N; ++i) p_true[i] = safe_sigmoid(eta_true[i]);

    // ---- Fit -------------------------------------------------------------
    GBartLogistic model(X, y,
                        /*ntrees=*/50, /*rng_seed=*/42,
                        /*keep_tree=*/false, /*keep_history=*/false);

    const int n_burn = 500;
    const int n_keep = 500;
    model.step(n_burn);

    // Accumulate posterior-mean fitted probability over kept draws.
    arma::vec p_sum(N, arma::fill::zeros);
    for (int it = 0; it < n_keep; ++it) {
        model.step(1);
        AI4BayesCode::state_map cur = model.get_current();
        p_sum += cur.at("p");
    }
    const arma::vec p_hat = p_sum / static_cast<double>(n_keep);

    // ---- Report recovery -------------------------------------------------
    // RMSE / correlation on the IDENTIFIED probability surface, plus
    // classification accuracy of p_hat > 0.5 vs y.
    const double rmse_p = std::sqrt(arma::mean(arma::square(p_hat - p_true)));
    const double cor_p  = arma::as_scalar(arma::cor(p_hat, p_true));
    std::size_t correct = 0;
    for (std::size_t i = 0; i < N; ++i) {
        const double yhat = (p_hat[i] > 0.5) ? 1.0 : 0.0;
        if (yhat == y[i]) ++correct;
    }
    const double accuracy = static_cast<double>(correct) / static_cast<double>(N);

    const bool finite_ok = p_hat.is_finite()
                           && std::isfinite(rmse_p)
                           && std::isfinite(cor_p);

    std::printf("GBartLogistic standalone demo\n");
    std::printf("  N = %zu, p = %zu, ntrees = 50\n", N, p);
    std::printf("  RMSE(p_hat, p_true)      = %.4f\n", rmse_p);
    std::printf("  cor(p_hat, p_true)       = %.4f\n", cor_p);
    std::printf("  classification accuracy  = %.4f\n", accuracy);
    std::printf("  all finite               = %s\n",
                finite_ok ? "YES" : "NO");

    // Finiteness alone would pass a model that returned a constant. Gate on the
    // recovery quantities this demo already computes: accuracy > 0.70 (chance is ~0.5), RMSE(p_hat) < 0.30.
    const bool recovery_ok = accuracy > 0.70 && rmse_p < 0.30;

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
