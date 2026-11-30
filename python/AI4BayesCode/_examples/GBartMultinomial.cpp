// ============================================================================
//  GBartMultinomial.cpp
//
//  Copyright (C) 2026 AI4BayesCode.
//  Licensed under GPL-3.0-or-later (uses genbart_block.hpp, which is GPL-2.0-or-later).
//
//  REFERENCE TEMPLATE for multinomial logistic BART via the
//  Baker 1994 / Forster 2010 Poisson-multinomial gamma augmentation
//  applied to genBART (Linero 2022 RJMCMC tree kernel) in the C-1
//  identified reference-category parameterization (architecture
//  originally proposed by Murray 2021 Sec 3.1; implemented here on
//  genBART's pluggable-likelihood RJMCMC engine).
//
//  Model
//  -----
//      y_i | r ~ Categorical(pi_0(x_i), pi_1(x_i), ..., pi_{C-1}(x_i))
//      pi_0(x)    = 1      / (1 + sum_{l=1..C-1} exp(r_l(x)))    [ref]
//      pi_j(x>=1) = exp(r_j(x)) / (1 + sum_{l=1..C-1} exp(r_l(x)))
//      r_j        ~ independent generalized-BART priors
//
//  Reference-category identification: f^(0) := 1 (so r_0 := 0); log-
//  odds of class j vs reference = r_j(x). This is mathematically
//  equivalent to Murray 2021's unidentified C-tree form for
//  inference on identified quantities (probabilities, odds ratios)
//  while being faster (C-1 tree ensembles instead of C), more
//  interpretable per-parameter, and safer against cross-chain
//  unidentification R-hat pathology.
//
//  Gamma augmentation (see poisson_multinomial_aug_block.hpp header
//  for full derivation and attribution):
//      phi_i | y, r  ~  Gamma(n_i, 1 + sum_{l=1..C-1} exp(r_l(x_i)))
//  For n_i = 1 (common case): phi_i ~ Exp(1 + sum exp(r_l)).
//
//  Given phi_i, the augmented likelihood factorises into C-1
//  conditionally independent Poisson-like likelihoods per observation:
//      genbart_block_j with lik = poisson_lik,
//                           y_key = "u_j" = [y == j],
//                           offset_key = "log_phi_aug".
//
//  Block decomposition
//  -------------------
//      log_phi_aug (alias "phi_aug")  : poisson_multinomial_aug_block
//                                       (writes log_phi + u_1..u_{C-1})
//      r_1  : genbart_block(poisson_lik, offset = log_phi)
//      r_2  : genbart_block(poisson_lik, offset = log_phi)
//      ...
//      r_{C-1} : genbart_block(poisson_lik, offset = log_phi)
//  Gibbs sweep order: aug block first, then each genbart child.
//
//  Predict DAG
//  -----------
//      X     -> r_j for each j = 1..C-1
//      r_1, ..., r_{C-1}  -> probs  (softmax with f^(0) := 1)
//      probs -> y_rep (Categorical)
//
//  BACKEND-NEUTRAL DUAL MODULE
//  ---------------------------
//  This file compiles under three backends from a single source:
//    * AI4BAYESCODE_RCPP_MODULE   -> RcppArmadillo, RCPP_MODULE (R)
//    * AI4BAYESCODE_PYBIND_MODULE -> pure armadillo, PYBIND11_MODULE (Python)
//    * neither defined            -> standalone int main() demo
//  All shared code names only backend-neutral types (arma::vec/mat,
//  AI4BayesCode::state_map / history_map) and routes errors through
//  ai4b::stop.
//
//  RNG NOTE
//  --------
//  The C-1 genBART kernels draw from their OWN seedable RNG stream under the
//  pybind / standalone backend (bart_pure_cpp/src/r_compat.h,
//  bart_rng::engine(), a thread-local std::mt19937_64); the
//  std::mt19937_64 passed to step() drives the phi augmentation block only.
//  A non-zero construction-time rng_seed therefore also seeds the kernel
//  stream (bart_rng::set_seed) under that backend, so two GBartMultinomial
//  objects built with DIFFERENT seeds produce independent chains. Under the
//  Rcpp (R) backend the kernels use R's global RNG instead; R runs call
//  set.seed() before construction.
//
//  LICENSE WARNING
//  ---------------
//  This file #includes "AI4BayesCode/genbart_block.hpp", which in turn
//  includes the vendored genBART tree kernel under bart_pure_cpp/src/,
//  derived from the CRAN BART R package (GPL-2.0-or-later). Any binary
//  or source distribution of this translation unit is therefore subject
//  to GPL-2.0-or-later. Do NOT slap a permissive license header on this
//  file or on any downstream sampler that #includes genbart_block.hpp.
//
// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("GBartMultinomial")
//   set.seed(42); N <- 900L                       # well-identified C=3 DGP
//   X <- matrix(runif(N * 3L, -1.5, 1.5), N, 3L)  # x1,x2,x3 ~ Unif(-1.5,1.5)
//   r1 <-  1.2 * X[,1] - 0.8 * X[,2]              # class 1 vs ref log-odds
//   r2 <- -1.0 * X[,1] + 1.5 * X[,3]              # class 2 vs ref log-odds
//   E  <- cbind(1, exp(r1), exp(r2)); P <- E / rowSums(E)   # softmax(0,r1,r2)
//   y  <- apply(P, 1L, function(p) sample.int(3L, 1L, prob = p)) - 1L  # 0..2
//   X_test <- matrix(runif(5 * 3L, -1.5, 1.5), 5, 3L)                  # 5 held-out rows
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(GBartMultinomial, X, as.numeric(y), n_classes = 3L, rng_seed = seed,
//                          keep_tree = TRUE, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, list(X = X_test), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                               # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m  <- new(GBartMultinomial, X, as.numeric(y), n_classes = 3L, rng_seed = 42L,
//             keep_tree = TRUE, keep_history = TRUE)            # ntrees 50
//   m$step(2000); str(m$get_current())            # $r, $probs, $log_phi_aug (TRUE adds $X, $y)
//   # ---- Posterior at new X from every stored draw: keep_tree = TRUE ----
//   # (predict(run, list(X = Xn)) requires keep_tree = TRUE in the factory as well)
//   mh <- new(GBartMultinomial, X, as.numeric(y), n_classes = 3L, rng_seed = 42L,
//             keep_tree = TRUE, keep_history = TRUE)
//   mh$step(500L); mh$clear_history(); mh$step(500L)     # 500 stored draws, forests of each
//   Xn <- cbind(seq(-1.5, 1.5, by = 0.5), 0, 0)          # 7 new points on the x1 axis
//   pn <- mh$predict_at(list(X = Xn))                    # $r 500 x 14, $probs 500 x 21, $y_rep 500 x 7
//   matrix(colMeans(pn$probs), ncol = 3L, byrow = TRUE)  # posterior mean P(y = 0, 1, 2) per point
//   Et <- cbind(1, exp(1.2 * Xn[, 1]), exp(-Xn[, 1])); Et / rowSums(Et)   # truth
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(42); N = 900       # well-identified C=3 DGP
//   X  = rng.uniform(-1.5, 1.5, size=(N, 3))        # x1,x2,x3 ~ Unif(-1.5,1.5)
//   r1 =  1.2 * X[:,0] - 0.8 * X[:,1]; r2 = -1.0 * X[:,0] + 1.5 * X[:,2]
//   E  = np.column_stack([np.ones(N), np.exp(r1), np.exp(r2)])  # softmax(0,r1,r2)
//   P  = E / E.sum(1, keepdims=True)
//   y  = np.array([rng.choice(3, p=P[i]) for i in range(N)], float)  # 0..2
//   X_test = rng.uniform(-1.5, 1.5, size=(5, 3))                     # 5 held-out rows
//   Mod = AI4BayesCode.example("GBartMultinomial")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.GBartMultinomial(X, y, n_classes=3, rng_seed=seed,
//                                         keep_tree=True, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, {"X": X_test}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                            # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.GBartMultinomial(X, y, n_classes=3, rng_seed=42, keep_tree=True, keep_history=True)
//   m.step(2000); print(m.get_current())            # r, probs, log_phi_aug
//   # ---- Posterior at new X from every stored draw: keep_tree=True ----
//   # (AI4BayesCode.predict(chains, {"X": ...}) requires keep_tree=True in the factory as well)
//   mh = Mod.GBartMultinomial(X, y, n_classes=3, rng_seed=42, keep_tree=True, keep_history=True)
//   mh.step(500); mh.clear_history(); mh.step(500)          # 500 stored draws, forests of each
//   Xn = np.column_stack([np.linspace(-1.5, 1.5, 7), np.zeros(7), np.zeros(7)])  # 7 new points
//   pn = mh.predict_at({"X": Xn.flatten(order="F")})        # r (500, 14), probs (500, 21), y_rep (500, 7)
//   print(pn["probs"].mean(axis=0).reshape(7, 3))           # posterior mean P(y = 0, 1, 2) per point
//   Et = np.column_stack([np.ones(7), np.exp(1.2 * Xn[:, 0]), np.exp(-Xn[:, 0])])
//   print(Et / Et.sum(1, keepdims=True))                    # truth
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

// AI4BayesCode core (pure C++)
#include "AI4BayesCode/block_sampler.hpp"
#include "AI4BayesCode/backend_neutral.hpp"
#include "AI4BayesCode/shared_data.hpp"
#include "AI4BayesCode/composite_block.hpp"
#include "AI4BayesCode/rcpp_predict_guard.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"

// Augmentation + genBART blocks (Rcpp-free; transitively pull in the
// GPL genBART kernel).
#include "AI4BayesCode/poisson_multinomial_aug_block.hpp"
#include "AI4BayesCode/genbart_block.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::genbart_block;
using AI4BayesCode::genbart_block_config;
using AI4BayesCode::poisson_multinomial_aug_block;
using AI4BayesCode::poisson_multinomial_aug_block_config;

namespace {

inline std::string r_key(std::size_t j) {
    return std::string("r_") + std::to_string(j);
}
inline std::string u_key(std::size_t j) {
    return std::string("u_") + std::to_string(j);
}

// probs[i*C + j] = exp(r_j - max) / sum with f^(0) = 1 (r_0 := 0).
inline void softmax_with_ref(std::size_t N, std::size_t C,
                             const std::vector<const arma::vec*>& r_ptrs,
                             arma::vec& probs) {
    probs.set_size(N * C);
    for (std::size_t i = 0; i < N; ++i) {
        double max_r = 0.0;
        for (std::size_t j = 0; j < C - 1; ++j) {
            const double rj = (*r_ptrs[j])[i];
            if (rj > max_r) max_r = rj;
        }
        double denom = std::exp(0.0 - max_r);        // ref f^(0) = 1
        for (std::size_t j = 0; j < C - 1; ++j) {
            denom += std::exp((*r_ptrs[j])[i] - max_r);
        }
        probs[i * C + 0] = std::exp(0.0 - max_r) / denom;
        for (std::size_t j = 0; j < C - 1; ++j) {
            probs[i * C + (j + 1)] =
                std::exp((*r_ptrs[j])[i] - max_r) / denom;
        }
    }
}

// Sentinel separating the C-1 per-class serialized forests inside the
// single get_tree()/set_tree() round-trip string.
const char* const kTreeSep = "\n===GBARTCLASS===\n";

// true when a and b have the same length and equal elements (exact compare).
inline bool same_values(const arma::vec& a, const arma::vec& b) {
    if (a.n_elem != b.n_elem) return false;
    for (arma::uword i = 0; i < a.n_elem; ++i)
        if (!(a[i] == b[i])) return false;
    return true;
}

} // anonymous namespace

// ============================================================================
//  User-facing class. Backend-neutral signatures: arma containers,
//  state_map / history_map, ai4b::stop.
// ============================================================================

class GBartMultinomial : public AI4BayesCode::kernel_control_mixin<GBartMultinomial> {
    friend class AI4BayesCode::kernel_control_mixin<GBartMultinomial>;
public:
    GBartMultinomial(const arma::mat& X,
                     const arma::vec& y,
                     int    n_classes,
                     int    ntrees = 50,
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
          impl_(std::make_unique<composite_block>("GBartMultinomial")),
          C_(static_cast<std::size_t>(n_classes)),
          keep_tree_(keep_tree),
          keep_history_(keep_history)
    {
        if (n_classes < 2) {
            ai4b::stop("GBartMultinomial: n_classes must be >= 2 "
                       "(for n_classes = 2 you may prefer GBartLogistic).");
        }
        if (X.n_rows != y.n_elem) {
            ai4b::stop("GBartMultinomial: X and y must have matching "
                       "row counts");
        }
        for (std::size_t i = 0; i < y.n_elem; ++i) {
            const double yi = y[i];
            if (!(yi >= 0.0) || !(yi <= static_cast<double>(n_classes - 1))
                || yi != std::floor(yi))
            {
                ai4b::stop("GBartMultinomial: y[%d] = %g; must be "
                           "integer in {0, ..., %d}", (int)i, yi, n_classes - 1);
            }
        }
        if (ntrees <= 0) {
            ai4b::stop("GBartMultinomial: ntrees must be > 0");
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
        x_ncol_ = static_cast<std::size_t>(X.n_cols);
        N_      = N;

        // ---- Install fixed data and initial parameter values --------
        impl_->data().set("y", y);

        // Store X as a flattened (column-major) vector in shared_data so
        // the predict_at DAG knows about it (the actual matrix lives in
        // each genbart_block_config).
        impl_->data().set("X", arma::vec(arma::vectorise(X)));

        for (std::size_t j = 0; j < C_ - 1; ++j) {
            impl_->data().set(r_key(j + 1), arma::vec(N, arma::fill::zeros));
        }
        for (std::size_t j = 0; j < C_ - 1; ++j) {
            arma::vec uj(N);
            const double target = static_cast<double>(j + 1);
            for (std::size_t i = 0; i < N; ++i) {
                uj[i] = (y[i] == target) ? 1.0 : 0.0;
            }
            impl_->data().set(u_key(j + 1), uj);
        }
        impl_->data().set("log_phi_aug", arma::vec(N, arma::fill::zeros));

        impl_->data().set("probs",
            arma::vec(N * C_, arma::fill::value(1.0 / C_)));
        impl_->data().set("y_rep", arma::vec(N, arma::fill::zeros));

        // ---- Gibbs DAG ----------------------------------------------
        std::vector<std::string> aug_deps = { "y" };
        for (std::size_t j = 0; j < C_ - 1; ++j) {
            aug_deps.push_back(r_key(j + 1));
        }
        impl_->data().declare_dependencies("log_phi_aug", aug_deps);

        for (std::size_t j = 0; j < C_ - 1; ++j) {
            impl_->data().declare_dependencies(
                r_key(j + 1),
                { u_key(j + 1), "log_phi_aug" });
        }

        // ---- Predict-at data inputs ---------------------------------
        impl_->data().declare_data_input("X");

        // ---- Predict DAG -------------------------------------------
        std::vector<std::string> r_all;
        for (std::size_t j = 0; j < C_ - 1; ++j) {
            r_all.push_back(r_key(j + 1));
        }
        impl_->data().declare_predict_edges("X", r_all);
        for (std::size_t j = 0; j < C_ - 1; ++j) {
            impl_->data().declare_predict_edges(r_key(j + 1), {"probs"});
        }
        impl_->data().declare_predict_edges("probs", { "y_rep" });
        // r = (r_1, ..., r_{C-1}) flattened column-major (N x (C-1)), the
        // name get_current() and predict_at use for the class predictors
        // together. A predict-DAG node of its own, recomputed with probs
        // after the last class forest updates (declare_invalidates below).
        impl_->data().set("r", arma::vec(N * (C_ - 1), arma::fill::zeros));
        {
            const std::size_t C_r = C_;
            impl_->data().register_refresher(
                "r",
                [C_r](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                    const std::size_t N_here = d.get(r_key(1)).n_elem;
                    arma::vec r_flat(N_here * (C_r - 1));
                    for (std::size_t j = 0; j < C_r - 1; ++j) {
                        const arma::vec& rj = d.get(r_key(j + 1));
                        for (std::size_t i = 0; i < N_here; ++i)
                            r_flat[j * N_here + i] = rj[i];
                    }
                    return r_flat;
                });
        }
        for (std::size_t j = 0; j < C_ - 1; ++j) {
            impl_->data().declare_predict_edges(r_key(j + 1), {"r"});
        }

        // ---- Generative-DAG context (VIZ-ONLY; predict_at BFS never
        //      reads context_edges_). Each r_j ~ independent
        //      generalized-BART prior: the shared genBART forest is a
        //      sampled generative parent of every r_j alongside X. Drawn
        //      faded by ai4bayescode_plot_dag.
        impl_->data().declare_context_edges("genBART", r_all);

        // Deterministic refresher: probs = softmax(0, r_1, ..., r_{C-1}).
        const std::size_t C_cap = C_;
        impl_->data().register_refresher(
            "probs",
            [C_cap](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                std::vector<const arma::vec*> ptrs(C_cap - 1);
                for (std::size_t j = 0; j < C_cap - 1; ++j) {
                    ptrs[j] = &d.get(std::string("r_") +
                                     std::to_string(j + 1));
                }
                arma::vec probs;
                const std::size_t N_here = ptrs[0]->n_elem;
                softmax_with_ref(N_here, C_cap, ptrs, probs);
                return probs;
            });
        // probs and r are recomputed after the last class forest r_{C-1}
        // updates. The forests update in the order r_1, ..., r_{C-1} in
        // every sweep (a genbart_block cannot be frozen) and no block uses
        // probs or r, so at the end of each sweep the shared values are the
        // softmax and the stack of the current r_1, ..., r_{C-1};
        // set_tree and set_current(X) write r_j of every forest, the last
        // of them r_{C-1}. get_current() reads both from the shared data.
        impl_->data().declare_invalidates(r_key(C_ - 1), {"probs", "r"});

        // Stochastic refresher: y_rep[i] ~ Categorical(probs[i, :]).
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [C_cap](const AI4BayesCode::shared_data_t& d,
                    std::mt19937_64& rng) {
                const arma::vec& probs = d.get("probs");
                const std::size_t N_here = probs.n_elem / C_cap;
                std::uniform_real_distribution<double> unif(0.0, 1.0);  // Uniform on [0, 1); E[X] = 0.5
                arma::vec yrep(N_here);
                for (std::size_t i = 0; i < N_here; ++i) {
                    const double u = unif(rng);
                    double acc = 0.0;
                    std::size_t chosen = C_cap - 1;
                    for (std::size_t j = 0; j < C_cap; ++j) {
                        acc += probs[i * C_cap + j];
                        if (u < acc) { chosen = j; break; }
                    }
                    yrep[i] = static_cast<double>(chosen);
                }
                return yrep;
            });

        // ---- Add aug block (FIRST) ---------------------------------
        poisson_multinomial_aug_block_config aug_cfg;
        aug_cfg.name  = "log_phi_aug";
        aug_cfg.N     = N;
        aug_cfg.C     = C_;
        aug_cfg.y_key = "y";
        for (std::size_t j = 0; j < C_ - 1; ++j) {
            aug_cfg.r_keys.push_back(r_key(j + 1));
            aug_cfg.u_keys.push_back(u_key(j + 1));
        }
        aug_cfg.initial_y = y;
        impl_->add_child(std::make_unique<poisson_multinomial_aug_block>(
            std::move(aug_cfg)));

        // ---- Add C-1 genbart blocks --------------------------------
        // Each needs its own likelihood instance (poisson_lik has no
        // per-class state but owning separate instances keeps lifetimes
        // explicit).
        lik_pool_.reserve(C_ - 1);
        for (std::size_t j = 0; j < C_ - 1; ++j) {
            lik_pool_.push_back(
                std::make_unique<genbart::lik::poisson_lik>());

            genbart_block_config bart_cfg;
            bart_cfg.name        = r_key(j + 1);
            bart_cfg.x_train     = X;
            // y_init for genbart = indicator u_j (read via y_key at
            // each sweep from shared_data).
            arma::vec uj_init(N);
            const double target = static_cast<double>(j + 1);
            for (std::size_t i = 0; i < N; ++i) {
                uj_init[i] = (y[i] == target) ? 1.0 : 0.0;
            }
            bart_cfg.y_init      = uj_init;
            bart_cfg.offset_init = arma::vec(N, arma::fill::zeros);
            bart_cfg.lik         = lik_pool_.back().get();
            bart_cfg.ntrees      = static_cast<std::size_t>(ntrees);
            bart_cfg.y_key       = u_key(j + 1);
            bart_cfg.offset_key  = "log_phi_aug";

            impl_->add_child(
                std::make_unique<genbart_block>(std::move(bart_cfg)));
        }

        if (keep_tree_)    impl_->set_keep_tree(true);
        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    // Current draw, from the shared data. Backend-neutral state_map:
    //   r       : flattened column-major N x (C-1) matrix of r_j at the
    //             training inputs (length N*(C-1)).
    //   probs   : flattened per-observation N x C probabilities
    //             (probs[i*C + j], col 0 = reference) -- same layout the
    //             refresher / predict_at use.
    //   log_phi_aug : length-N log augmentation variable, under the name of
    //             its block (also its get_history() and freeze() name).
    // The per-class serialized BART forests are NOT numeric state; they
    // are reachable separately via get_tree() (a single string holding
    // all C-1 forests, separated by a sentinel) round-tripping through
    // set_tree().
    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["r"]           = impl_->data().get("r");
        out["probs"]       = impl_->data().get("probs");
        out["log_phi_aug"] = impl_->data().get("log_phi_aug");
        return out;
    }

    // include_data = true: get_current() plus the DATA keys under their
    // constructor names, in the encoding set_current takes: X (N x p,
    // flattened column-major) and y (length N, labels in {0, ..., C-1}).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["X"] = impl_->data().get("X");
            out["y"] = impl_->data().get("y");
        }
        return out;
    }

    // Serialized per-class BART forests, concatenated into ONE string
    // (the C-1 forests joined by a sentinel). Round-trips through
    // set_tree(...). Kept as a separate passthrough so the forest state
    // stays reachable from both backends without putting strings into the
    // numeric state_map.
    std::string get_tree() const {
        std::ostringstream os;
        for (std::size_t j = 0; j < C_ - 1; ++j) {
            auto& g = dynamic_cast<genbart_block&>(impl_->child(1 + j));
            if (j > 0) os << kTreeSep;
            os << g.get_tree();
        }
        return os.str();
    }

    // Restore the C-1 BART forests from a single serialized snapshot
    // previously obtained from get_tree(). Sets shared_data r_j and probs
    // from the restored forests. If a forest of the snapshot is rejected,
    // the forests already replaced get their previous trees back before the
    // error is raised, and r_j and probs are set from the forests: each
    // forest's fit is recomputed from its trees, so it equals the fit
    // before the call up to rounding.
    void set_tree(const std::string& tree_s) {
        // Split on the sentinel.
        std::vector<std::string> parts;
        const std::string sep = kTreeSep;
        std::size_t pos = 0;
        while (true) {
            std::size_t nxt = tree_s.find(sep, pos);
            if (nxt == std::string::npos) {
                parts.push_back(tree_s.substr(pos));
                break;
            }
            parts.push_back(tree_s.substr(pos, nxt - pos));
            pos = nxt + sep.size();
        }
        if (parts.size() != C_ - 1) {
            ai4b::stop("GBartMultinomial::set_tree: snapshot holds %d "
                       "forests but C - 1 = %d",
                       (int)parts.size(), (int)(C_ - 1));
        }
        std::vector<std::string> old(C_ - 1);
        for (std::size_t j = 0; j < C_ - 1; ++j)
            old[j] = dynamic_cast<genbart_block&>(impl_->child(1 + j)).get_tree();
        std::size_t j = 0;
        bool rejected = false;
        std::string reason;
        try {
            for (; j < C_ - 1; ++j)
                dynamic_cast<genbart_block&>(impl_->child(1 + j)).set_tree(parts[j]);
        } catch (const std::exception& e) {
            rejected = true;
            reason   = e.what();
        }
        if (rejected) {
            for (std::size_t k = 0; k < j; ++k)
                dynamic_cast<genbart_block&>(impl_->child(1 + k)).set_tree(old[k]);
            if (j > 0)
                for (std::size_t k = 0; k < C_ - 1; ++k) impl_->sync_child(1 + k);
            ai4b::stop("GBartMultinomial::set_tree: forest " + std::to_string(j + 1) +
                       " of the snapshot was rejected; the forests are unchanged. " +
                       reason);
        }
        for (std::size_t k = 0; k < C_ - 1; ++k) impl_->sync_child(1 + k);
    }

    // Write parameters / data inputs (any subset of the keys below, in any
    // order):
    //   log_phi_aug : parameter, the length-N log augmentation variable of
    //       block "log_phi_aug" (finite); written to the block and the
    //       shared data. The block redraws it in every sweep unless frozen.
    //   y : DATA, length-N labels in {0,...,C-1}. Recomputes the u_j
    //       indicators and pushes them into the aug block and each genbart
    //       child.
    //   X : DATA, the N x p design flattened column-major (length N * p).
    //       Replaces the design matrix of all C-1 forests; the forests are
    //       kept and r_j is recomputed at the new X.
    //   N is fixed: genBART keeps the number of observations, so another
    //   length raises an error (construct a new model to change N or p).
    //   r, probs : read-only keys of get_current() (the forest fits and
    //       their softmax); accepted, no state change. set_tree() restores
    //       the forests.
    //   n_classes : STRUCTURE, fixed at construction; ignored like any
    //       other key, with one warning.
    // Every key is checked before the first write; a value equal to the
    // stored one is not written, so r_j, r and probs stay bit-identical; no
    // history row is added.
    void set_current(const AI4BayesCode::state_map& params) {
        ai4b::warn_ignored_set_current_keys("GBartMultinomial::set_current", params,
            {"log_phi_aug",   // parameter
             "r", "probs",    // read-only keys of get_current()
             "X", "y"});      // DATA, constructor names
        auto* aug_blk =
            dynamic_cast<poisson_multinomial_aug_block*>(&impl_->child(0));

        const auto end  = params.end();
        const auto it_y = params.find("y");
        const auto it_X = params.find("X");
        const auto it_l = params.find("log_phi_aug");

        // Validate every key; nothing is written before this block ends.
        if (it_X != end) {
            const arma::vec& x_flat = it_X->second;
            if (x_flat.n_elem != N_ * x_ncol_)
                ai4b::stop("GBartMultinomial::set_current: X has %d elements, "
                           "expected N * p = %d * %d (genBART keeps N fixed; "
                           "construct a new model to change N or p)",
                           (int)x_flat.n_elem, (int)N_, (int)x_ncol_);
            if (!x_flat.is_finite())
                ai4b::stop("GBartMultinomial::set_current: X must be finite");
        }
        if (it_y != end) {
            const arma::vec& y_new = it_y->second;
            if (y_new.n_elem != N_)
                ai4b::stop("GBartMultinomial::set_current: y has length %d, "
                           "expected N = %d (genBART keeps N fixed; construct a "
                           "new model to change N)", (int)y_new.n_elem, (int)N_);
            for (std::size_t i = 0; i < y_new.n_elem; ++i) {
                const double yi = y_new[i];
                if (!(yi >= 0.0) || !(yi <= static_cast<double>(C_ - 1))
                    || yi != std::floor(yi))
                    ai4b::stop("GBartMultinomial::set_current: y[%d] = %g; must "
                               "be an integer in {0, ..., %d}",
                               (int)i, yi, (int)(C_ - 1));
            }
        }
        if (it_l != end) {
            const arma::vec& l_new = it_l->second;
            if (l_new.n_elem != N_)
                ai4b::stop("GBartMultinomial::set_current: log_phi_aug has length "
                           "%d, expected N = %d", (int)l_new.n_elem, (int)N_);
            if (!l_new.is_finite())
                ai4b::stop("GBartMultinomial::set_current: log_phi_aug must be finite");
        }

        // A value equal to the stored one is not written.
        const bool new_X = it_X != end && !same_values(it_X->second, impl_->data().get("X"));
        const bool new_y = it_y != end && !same_values(it_y->second, impl_->data().get("y"));
        const bool new_l = it_l != end &&
                           !same_values(it_l->second, impl_->data().get("log_phi_aug"));

        if (new_l) {
            aug_blk->set_current(it_l->second);
            // log_phi_aug (and the unchanged u_j) of the aug block in the
            // shared data.
            impl_->sync_child(0);
        }

        if (new_y) {
            const arma::vec& y_new = it_y->second;
            aug_blk->set_y(y_new);
            impl_->data().set("y", y_new);
            // Recompute u_j indicators and push to each genbart_block's Y.
            for (std::size_t j = 0; j < C_ - 1; ++j) {
                arma::vec uj(y_new.n_elem);
                const double target = static_cast<double>(j + 1);
                for (std::size_t i = 0; i < y_new.n_elem; ++i) {
                    uj[i] = (y_new[i] == target) ? 1.0 : 0.0;
                }
                impl_->data().set(u_key(j + 1), uj);
                auto* g = dynamic_cast<genbart_block*>(&impl_->child(1 + j));
                g->set_Y(uj);
            }
        }

        if (new_X) {
            const arma::mat X_new = arma::reshape(it_X->second, N_, x_ncol_);
            for (std::size_t j = 0; j < C_ - 1; ++j) {
                auto* g = dynamic_cast<genbart_block*>(&impl_->child(1 + j));
                g->set_X(X_new);
            }
            impl_->data().set("X", it_X->second);
            // r_j of each forest at the new X, and probs and r, in the
            // shared data.
            for (std::size_t j = 0; j < C_ - 1; ++j) impl_->sync_child(1 + j);
        }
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

    // Predict at new data. Takes a state_map with optional key "X", the
    // declared data input: the N_new x p design flattened column-major
    // (length N_new * p); omitted, the training X is used. Any other key is
    // ignored with one warning. Returns a history_map.
    //
    // Every call returns r_1, ..., r_{C-1} (one class predictor each), r,
    // probs and y_rep:
    //   r_j   : N_new columns, class j's forest at X
    //   r     : N_new*(C-1) columns, r_j flattened column-major
    //   probs : N_new*C columns, softmax(0, r_1, ..., r_{C-1}) per point
    //           (reference class 0), flattened per observation
    //   y_rep : N_new columns; y_rep_i ~ Categorical(probs[i, ])
    //   * keep_history = FALSE (or last_draw_only = TRUE): one row from the
    //       current draw; r_j = the current r_j at the training X, or the
    //       current forest of class j evaluated at the supplied X.
    //   * keep_history = TRUE: one row per stored draw d; r_{j,d} = the
    //       stored r_j of draw d at the training X, or the forest of class
    //       j stored at sweep d evaluated at the supplied X
    //       (genbart_block::predict_history; the augmentation offset log_phi
    //       is not part of r_j). At a supplied X with more than one stored
    //       draw this requires keep_tree = TRUE (the forests of the stored
    //       draws are stored only then); without it the call raises an
    //       error. With keep_tree = FALSE and at most one stored draw, the
    //       one row comes from the current forests.
    // For each row, X and the forest nodes r_1, ..., r_{C-1} (Ruling A: a
    // forest is installed per draw) go into a replaced context, and
    // impl_->predict_at computes r, probs and y_rep with the registered
    // refreshers. Uses predict_rng_ (const-preserving, persistent, seeded
    // at construction). Does NOT modify MCMC state in any mode.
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
        ai4b::warn_ignored_predict_keys("GBartMultinomial::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());

        // Data input X: the supplied value, else the training value.
        const auto it_X = new_data.find("X");
        const bool has_X = it_X != new_data.end();
        const arma::vec x_flat = has_X ? it_X->second : impl_->data().get("X");
        if (x_flat.n_elem == 0 || (x_flat.n_elem % x_ncol_) != 0) {
            ai4b::stop("GBartMultinomial::predict_at: X has %d elements, not a "
                       "positive multiple of p = %d",
                       (int)x_flat.n_elem, (int)x_ncol_);
        }
        const std::size_t N_new = x_flat.n_elem / x_ncol_;

        // The forest nodes r_1, ..., r_{C-1}: r_draws[j](d, i) is class
        // j + 1 at row i of X in draw d.
        std::vector<arma::mat> r_draws(C_ - 1);
        if (!use_history) {
            for (std::size_t j = 0; j < C_ - 1; ++j) {
                auto& g = dynamic_cast<genbart_block&>(impl_->child(1 + j));
                r_draws[j] = has_X
                    ? arma::mat(g.predict_r(arma::reshape(x_flat, N_new, x_ncol_)).t())
                    : arma::mat(impl_->data().get(r_key(j + 1)).t());
            }
        } else if (!has_X) {
            const AI4BayesCode::history_map hist = impl_->get_history();
            for (std::size_t j = 0; j < C_ - 1; ++j)
                r_draws[j] = hist.at(r_key(j + 1));        // n_draws x N
        } else {
            for (std::size_t j = 0; j < C_ - 1; ++j) {
                auto& g = dynamic_cast<genbart_block&>(impl_->child(1 + j));
                r_draws[j] = g.predict_history(arma::reshape(x_flat, N_new, x_ncol_));
            }
            const std::size_t n_rows = r_draws[0].n_rows;
            for (std::size_t j = 0; j < C_ - 1; ++j) {
                auto& g = dynamic_cast<genbart_block&>(impl_->child(1 + j));
                if (r_draws[j].n_rows != n_rows || g.history_size() != n_rows) {
                    // The forests are stored only with keep_tree = TRUE;
                    // without them predict_history returns one row (the
                    // current forest), which differs from the number of
                    // stored draws once more than one draw is stored.
                    if (!keep_tree_)
                        ai4b::stop("GBartMultinomial::predict_at: prediction "
                                   "at new X with keep_history = TRUE and %d "
                                   "stored draws requires keep_tree = TRUE at "
                                   "construction (the forests of the stored "
                                   "draws are stored only then). Construct "
                                   "with keep_tree = TRUE, or pass "
                                   "last_draw_only = TRUE to predict from the "
                                   "current forests.", (int)g.history_size());
                    ai4b::stop("GBartMultinomial::predict_at: inconsistent "
                               "history sizes (forests of r_1=%d, forests of "
                               "r_%d=%d, r_%d=%d)",
                               (int)n_rows, (int)(j + 1),
                               (int)r_draws[j].n_rows, (int)(j + 1),
                               (int)g.history_size());
                }
            }
        }

        // One impl_->predict_at call per row: X and r_1, ..., r_{C-1}
        // installed, r, probs and y_rep computed by the refreshers; r_j is
        // added to the output, since impl_->predict_at returns no key of
        // the replaced context.
        const arma::uword n_draws = r_draws[0].n_rows;
        AI4BayesCode::history_map out;
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced;
            replaced["X"] = x_flat;
            for (std::size_t j = 0; j < C_ - 1; ++j)
                replaced[r_key(j + 1)] = arma::vec(r_draws[j].row(d).t());
            block_context res = impl_->predict_at(replaced, predict_rng_);
            for (std::size_t j = 0; j < C_ - 1; ++j)
                res[r_key(j + 1)] = replaced[r_key(j + 1)];
            for (const auto& kv : res) {
                auto it = out.find(kv.first);
                if (it == out.end())
                    it = out.emplace(kv.first, arma::mat(n_draws, kv.second.n_elem)).first;
                it->second.row(d) = kv.second.t();
            }
        }
        return out;
    }

    // ---- History access --------------------------------------------------
    // The composite's neutral history_map (numeric matrices keyed by block
    // name: log_phi_aug [n_draws x N], r_1..r_{C-1} [n_draws x N]).
    AI4BayesCode::history_map get_history() const { return impl_->get_history(); }

    // Per-class serialized BART forest snapshots. In stateful mode each
    // child contributes one string (its current forest); in history mode
    // (keep_tree=true) each child contributes its full tree-string
    // history. Concatenated class-major (class 1's draws, then class 2's,
    // ...). Callers re-split using C-1 and the known per-class draw count.
    std::vector<std::string> get_tree_history() const {
        std::vector<std::string> out;
        for (std::size_t j = 0; j < C_ - 1; ++j) {
            auto& g = dynamic_cast<genbart_block&>(impl_->child(1 + j));
            std::vector<std::string> hj = g.get_tree_history();
            for (auto& s : hj) out.push_back(std::move(s));
        }
        return out;
    }

private:
    std::mt19937_64                                   rng_;
    mutable std::mt19937_64                           predict_rng_;
    std::unique_ptr<composite_block>                  impl_;
    std::vector<std::unique_ptr<genbart::likelihood>> lik_pool_; // C-1 entries
    std::size_t                                       C_;
    std::size_t                                       x_ncol_ = 0;
    std::size_t                                       N_      = 0;   // fixed: genBART keeps N
    bool                                              keep_tree_    = false;
    bool                                              keep_history_ = false;
};

// ============================================================================
//  Rcpp module: make the class visible to R.
// ============================================================================

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(GBartMultinomial_module) {
    Rcpp::class_<GBartMultinomial>("GBartMultinomial")
        .constructor<arma::mat, arma::vec, int, int, int>(
            "Short ctor: X (N x p), y in {0..n_classes-1}, n_classes, ntrees, seed; "
            "keep_tree and keep_history default FALSE.")
        .constructor<arma::mat, arma::vec, int, int, int, bool>(
            "Ctor with keep_tree only (EXPENSIVE; required by predict_at at "
            "new X with keep_history = TRUE and more than one stored draw).")
        .constructor<arma::mat, arma::vec, int, int, int, bool, bool>(
            "Full ctor: X (N x p), y in {0..n_classes-1}, n_classes (>= 2), ntrees, "
            "seed, keep_tree (forest snapshots; EXPENSIVE; default "
            "FALSE; required by predict_at at new X with keep_history = "
            "TRUE and more than one stored draw), keep_history (numeric "
            "buffers; cheap; default "
            "FALSE).")
        .method("step", (void (GBartMultinomial::*)())    &GBartMultinomial::step, "Run one sweep.")
        .method("step", (void (GBartMultinomial::*)(int)) &GBartMultinomial::step,
                "Run n Gibbs sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(GBartMultinomial)
        .method("set_current", &GBartMultinomial::set_current,
                "Write any subset of the keys from a named list. Parameter: "
                "log_phi_aug (length-N log augmentation variable of the "
                "block of that name, finite; redrawn in every sweep unless "
                "the block is frozen). DATA: X (the N x p design, flattened "
                "column-major, length N * p) and y (length-N labels in "
                "{0, ..., n_classes - 1}). N is fixed (genBART keeps the "
                "number of observations): another length raises an error; "
                "construct a new model to change N or p. Read-only keys of "
                "get_current(): r (forest fits at the training X, flattened "
                "N x (C-1)) and probs (their softmax, flattened N x C); "
                "accepted, no state change; set_tree() restores the forests. "
                "STRUCTURE: n_classes, fixed at construction. Any other key "
                "is ignored with one warning. A value equal to the stored "
                "one is not written; no history row is added.")
        .method("predict_at",
                (AI4BayesCode::history_map (GBartMultinomial::*)(Rcpp::List) const)
                    &GBartMultinomial::predict_at_r,
                "Predict at new data. Pass list(X = X_new) (an N_new x p "
                "matrix, or flattened column-major) or an empty list for the "
                "training X. keep_history = TRUE: one row per stored draw "
                "(at new X this requires keep_tree = TRUE when more than one "
                "draw is stored). Any other key is ignored with one warning. "
                "Const, no state mutation.")
        .method("predict_at",
                (AI4BayesCode::history_map (GBartMultinomial::*)(Rcpp::List, bool) const)
                    &GBartMultinomial::predict_at_r,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",     &GBartMultinomial::get_dag,
                "Return the predict DAG as a named list of edges.")
        .method("get_history", &GBartMultinomial::get_history,
                "Return the history as a named list of matrices "
                "(log_phi_aug, r_1..r_{C-1}, each n_draws x N).")
        .method("get_tree",    &GBartMultinomial::get_tree,
                "Return all C-1 serialized BART forests joined into one "
                "string (round-trips through set_tree()).")
        .method("set_tree",    &GBartMultinomial::set_tree,
                "Restore the C-1 BART forests from a serialized snapshot "
                "string previously obtained from get_tree().")
        .method("get_tree_history", &GBartMultinomial::get_tree_history,
                "Return per-class serialized BART forests (latest per "
                "class, or per-draw when keep_tree=TRUE).")
        AI4BAYESCODE_BIND_KERNEL_CONTROL(GBartMultinomial);
}
#endif

// ============================================================================
//  pybind11 module: make the class visible to Python.
// ============================================================================

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(GBartMultinomial, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<GBartMultinomial>(m, "GBartMultinomial")
        .def(pybind11::init<arma::mat, arma::vec, int, int, int, bool, bool>(),
             pybind11::arg("X"),
             pybind11::arg("y"),
             pybind11::arg("n_classes"),
             pybind11::arg("ntrees")       = 50,
             pybind11::arg("rng_seed")     = 1,
             pybind11::arg("keep_tree")    = false,
             pybind11::arg("keep_history") = false)
        .def("step", (void (GBartMultinomial::*)())    &GBartMultinomial::step, "Run one sweep.")
        .def("step", (void (GBartMultinomial::*)(int)) &GBartMultinomial::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(GBartMultinomial)
        .def("set_current",      &GBartMultinomial::set_current, pybind11::arg("params"))
        .def("predict_at",
             &GBartMultinomial::predict_at_py,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",          &GBartMultinomial::get_dag)
        .def("get_history",      &GBartMultinomial::get_history)
        .def("get_tree",         &GBartMultinomial::get_tree)
        .def("set_tree",         &GBartMultinomial::set_tree, pybind11::arg("tree_s"))
        .def("get_tree_history", &GBartMultinomial::get_tree_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(GBartMultinomial);
}
#endif

// ============================================================================
//  Standalone demo: simulate a 3-class multinomial logistic DGP, fit,
//  print finite recovery + classification accuracy.
// ============================================================================

#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>

int main() {
    // ---- Simulate a well-identified C = 3 multinomial DGP ---------------
    //   true log-odds vs reference class 0:
    //     r_1(x) =  1.2 * x1 - 0.8 * x2       (class 1 vs 0)
    //     r_2(x) = -1.0 * x1 + 1.5 * x3       (class 2 vs 0)
    //   y_i ~ Categorical( softmax(0, r_1, r_2) )
    //   N = 900 (>= ~300 per class on average) for identifiability.
    const std::size_t N = 900;
    const std::size_t p = 3;
    const std::size_t C = 3;

    std::mt19937_64 gen(20260622ULL);
    std::uniform_real_distribution<double> unif(-1.5, 1.5);  // Uniform on [-1.5, 1.5); E[X] = 0
    std::uniform_real_distribution<double> u01(0.0, 1.0);    // Uniform on [0, 1); E[X] = 0.5

    arma::mat X(N, p);
    arma::vec y(N);
    std::vector<std::size_t> class_count(C, 0);
    for (std::size_t i = 0; i < N; ++i) {
        const double x1 = unif(gen);
        const double x2 = unif(gen);
        const double x3 = unif(gen);
        X(i, 0) = x1; X(i, 1) = x2; X(i, 2) = x3;
        const double r1 =  1.2 * x1 - 0.8 * x2;
        const double r2 = -1.0 * x1 + 1.5 * x3;
        const double e0 = 1.0;            // ref f^(0) = 1
        const double e1 = std::exp(r1);
        const double e2 = std::exp(r2);
        const double Z  = e0 + e1 + e2;
        const double p0 = e0 / Z, p1 = e1 / Z;
        const double u  = u01(gen);
        std::size_t cls = (u < p0) ? 0 : (u < p0 + p1 ? 1 : 2);
        y[i] = static_cast<double>(cls);
        class_count[cls]++;
    }

    // ---- Fit -------------------------------------------------------------
    GBartMultinomial model(X, y,
                           /*C=*/static_cast<int>(C),
                           /*ntrees=*/50,
                           /*rng_seed=*/42,
                           /*keep_tree=*/false, /*keep_history=*/false);

    const int n_burn = 400;
    const int n_keep = 400;
    model.step(n_burn);

    // Accumulate posterior-mean class probabilities at the training X.
    arma::vec probs_sum(N * C, arma::fill::zeros);
    double    log_phi_check = 0.0;
    for (int it = 0; it < n_keep; ++it) {
        model.step(1);
        const auto gc = model.get_current();          // copy (avoids dangling ref)
        const arma::vec& probs = gc.at("probs");      // key from get_current()
        const arma::vec& log_phi = gc.at("log_phi_aug");  // key from get_current()
        probs_sum += probs;
        log_phi_check += log_phi[0];
    }
    const arma::vec probs_hat = probs_sum / static_cast<double>(n_keep);

    // ---- Report recovery -------------------------------------------------
    // Posterior-mean MAP classification accuracy on the training data.
    std::size_t correct = 0;
    for (std::size_t i = 0; i < N; ++i) {
        std::size_t argmax = 0;
        double best = probs_hat[i * C + 0];
        for (std::size_t j = 1; j < C; ++j) {
            if (probs_hat[i * C + j] > best) {
                best = probs_hat[i * C + j];
                argmax = j;
            }
        }
        if (argmax == static_cast<std::size_t>(y[i])) correct++;
    }
    const double acc = static_cast<double>(correct) / static_cast<double>(N);

    // Mean predicted probability assigned to the TRUE class (a proper
    // identified summary: should be well above 1/C = 0.333 if r_j fit).
    double mean_true_prob = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        mean_true_prob += probs_hat[i * C + static_cast<std::size_t>(y[i])];
    }
    mean_true_prob /= static_cast<double>(N);

    bool finite_ok = probs_hat.is_finite()
                     && std::isfinite(acc)
                     && std::isfinite(mean_true_prob)
                     && std::isfinite(log_phi_check);

    std::printf("GBartMultinomial standalone demo\n");
    std::printf("  N = %zu, p = %zu, C = %zu, ntrees = 50\n", N, p, C);
    std::printf("  class counts: %zu / %zu / %zu\n",
                class_count[0], class_count[1], class_count[2]);
    std::printf("  training MAP accuracy        = %.4f  (chance ~%.3f)\n",
                acc, 1.0 / static_cast<double>(C));
    std::printf("  mean P(true class)           = %.4f  (chance ~%.3f)\n",
                mean_true_prob, 1.0 / static_cast<double>(C));
    std::printf("  all finite                   = %s\n",
                finite_ok ? "YES" : "NO");

    if (!finite_ok) {
        std::printf("FAIL: non-finite recovery\n");
        return 1;
    }
    if (!(acc > 1.0 / static_cast<double>(C))
        || !(mean_true_prob > 1.0 / static_cast<double>(C))) {
        std::printf("FAIL: no signal recovery (accuracy/true-prob at "
                    "or below chance)\n");
        return 1;
    }
    std::printf("OK: finite recovery, signal above chance\n");
    return 0;
}
#endif
