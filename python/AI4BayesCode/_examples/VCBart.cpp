// ============================================================================
//  VCBart.cpp
//
//  Copyright (C) 2026 AI4BayesCode.
//  Licensed under GPL-3.0-or-later (uses bart_block.hpp, which is GPL-2.0-or-later)
//
//  REFERENCE TEMPLATE for the AI4BayesCode skill -- VARYING-COEFFICIENT BART
//  (VC-BART, Deshpande et al.) built entirely from `bart_block` via BACKFITTING.
//  This is the worked example for the "Composite / varying-coefficient BART via
//  BACKFITTING" recipe in the `bart_block` catalogue card and the `genbart_block`
//  reduction ladder: a model that looks like it needs a custom genbart likelihood
//  is actually p+1 fast CONJUGATE Gaussian bart_block ensembles, Gibbs-backfit.
//
//  Model
//  -----
//      y_i | ...      ~ Normal(mu_i, sigma^2),   i = 1..N
//      mu_i           = beta_0(Z_i) + sum_{j=1..p} beta_j(Z_i) * x_ij
//      beta_j(.)      ~ BART tree-ensemble prior over the modifiers Z, j = 0..p
//      sigma^2        ~ InverseGamma(nu/2, nu*lambda/2)  (BART calibrated default)
//
//  Why bart_block and NOT genbart_block
//  ------------------------------------
//  The observation is Gaussian, so each ensemble keeps bart_block's conjugate
//  closed-form Gaussian leaves. The per-observation multiplier x_ij is handled by
//  a WEIGHTED sweep, not a custom likelihood. Condition ensemble j on the others
//  via the partial residual and fit the SCALED response:
//
//      r_i^(j)  = y_i - sum_{k != j} x_ik * beta_k(Z_i)     (partial residual)
//      ytilde_i = r_i^(j) / x_ij                            (working response)
//      ytilde_i ~ N( beta_j(Z_i),  sigma^2 / x_ij^2 )
//
//  so ensemble j is a bart_block over Z with working_response_key = ytilde^(j)
//  and weights_key w_i = 1/|x_ij| (=> per-obs noise sd w_i*sigma, forwarded to
//  bart_model::update_step_weighted). That reproduces VC-BART's weighted leaf
//  sufficient statistics (sum x_ij^2, sum x_ij r_i) EXACTLY -- p+1 conjugate BART
//  sweeps, far faster than a genbart RJMCMC over a custom VC likelihood.
//
//  Block decomposition
//  -------------------
//      beta_0..beta_p : one bart_block each (child 0..p), over the modifiers Z.
//                       Backfitting is native to composite_block: after each
//                       ensemble updates, refresh_derived_for() recomputes the
//                       OTHER ensembles' working responses (wr_k) and the full
//                       mean mu -- a deterministic systematic-scan Gibbs backfit.
//      sigma          : OWNED by beta_0 (the unweighted intercept ensemble),
//                       drawn each sweep by BART's calibrated conjugate Inv-Chi^2
//                       whose residual is exactly y - mu; beta_1..p read it as
//                       their weighted noise scale. No separate sigma block --
//                       a NUTS-on-sigma freezes under the BART mean/noise
//                       non-identifiability.
//
//  Prediction (predict_at)
//  -----------------------
//  Output keys mu and y_rep, in this order in the R list and the Python dict
//  (mu first, as in 1.1.2), then beta_0..beta_p. new_data is empty (training
//  data), holds both Z (N_new x q) and X (N_new x p), flattened column-major,
//  or holds Z alone (beta_0..beta_p only); x_i0 = 1. A key other than Z and
//  X is ignored with one warning. The wrapper evaluates the forests
//  beta_j(Z) and installs them, with X and sigma, in the context of
//  composite_block::predict_at, whose refreshers compute mu and y_rep.
//    * single draw (keep_history = FALSE, or last_draw_only = TRUE), 1 x N:
//        mu_i = sum_{j=0..p} x_ij beta_j(Z_i), each beta_j evaluated from the
//        current forest of ensemble j at Z (the current beta_j at the
//        training Z); y_rep_i = mu_i + sigma * eps_i with the current sigma.
//    * keep_history = TRUE, training data, one row per stored draw d:
//        mu_{d,i} = sum_{j=0..p} x_ij beta_{j,d}(Z_i), from the stored rows of
//        beta_0..beta_p (get_history()).
//    * keep_history = TRUE, new (X, Z), one row per stored draw d: beta_{j,d}
//        is the forest of ensemble j stored at sweep d, evaluated at Z_new,
//        plus the fmean of that sweep (bart_block::predict_history). The
//        forests are stored only with keep_tree = TRUE; without it the call
//        raises an error when more than one draw is stored.
//    In both history modes y_rep_{d,i} = mu_{d,i} + sigma_d * eps_{d,i}, with
//    sigma_d the sigma of sweep d (row d of get_history()$sigma). With no
//    sweep stored since construction or clear_history(), history mode gives
//    one row, from the current forests and the current sigma.
//    eps are iid N(0, 1) draws from predict_rng_, a std::mt19937_64 seeded at
//    construction (from rng_seed; from std::random_device when rng_seed = 0)
//    and used only by predict_at; the y_rep refresher draws them row by row
//    (d outer, i inner). Each call advances it, so y_rep differs between
//    calls; the MCMC draws of step() do not depend on it.
//
//  BACKEND-NEUTRAL DUAL MODULE
//  ---------------------------
//  Compiles under three backends from a single source:
//    * AI4BAYESCODE_RCPP_MODULE   -> RcppArmadillo, RCPP_MODULE (R)
//    * AI4BAYESCODE_PYBIND_MODULE -> pure armadillo, PYBIND11_MODULE (Python)
//    * neither                    -> standalone int main() demo
//
//  RNG / SEEDING
//  -------------
//  The bart_blocks draw from the BART kernel stream, not from the
//  std::mt19937_64 passed to step(). Under the pybind / standalone backend
//  that stream is bart_rng::engine() (bart_pure_cpp/src/r_compat.h), a
//  thread-local std::mt19937_64 shared by the BART-family models of the
//  thread in one compiled binary (each pybind extension module has its
//  own), and a non-zero rng_seed seeds it (bart_rng::set_seed) in the
//  constructor. A model reproduces the chain of its seed, and models with
//  different seeds give different chains, when no other BART-family model
//  of the thread in the same binary is constructed or stepped between the
//  model's construction and its last sweep (run_chains constructs and runs
//  one chain at a time in each process). Under the Rcpp backend the kernel
//  draws from R's RNG; call set.seed() before construction for a
//  reproducible R run.
// ============================================================================
//
// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("VCBart")
//   set.seed(1); N <- 600L; p <- 2L
//   Z  <- runif(N, -1, 1)                                  # single effect modifier
//   X  <- matrix(runif(N * p, 0.5, 1.5), N, p)             # predictors (bounded away from 0)
//   b0 <- 2 * pmax(Z, 0); b1 <- Z^2; b2 <- -Z              # true coefficient functions of Z
//   y  <- b0 + b1 * X[, 1] + b2 * X[, 2] + rnorm(N, 0, 0.3)
//   m  <- new(VCBart, X, matrix(Z, N, 1), y, rng_seed = 1L, keep_tree = TRUE)  # knobs defaulted
//   m$step(1500L); cur <- m$get_current()                 # $beta_0..$beta_2, $mu, $sigma
//   cor(cur$beta_0, pmax(Z, 0)); cor(cur$beta_1, Z^2)      # recover the coefficient functions
//   # ---- Posterior of mu: keep_history, plus keep_tree for new (X, Z) ----
//   mh <- new(VCBart, X, matrix(Z, N, 1), y, rng_seed = 1L,
//             keep_history = TRUE, keep_tree = TRUE)
//   mh$step(1000L); mh$clear_history(); mh$step(500L)     # 500 stored draws
//   Zn <- matrix(seq(-1, 1, length.out = 21), 21, 1); Xn <- matrix(1, 21, p)  # new (X, Z)
//   dim(mh$predict_at(list())$mu)                         # 500 x 600: per stored draw, training data
//   dim(mh$predict_at(list(Z = Zn, X = Xn))$mu)           # 500 x 21: per stored draw, new (X, Z)
//   dim(mh$predict_at(list(Z = Zn, X = Xn), TRUE)$mu)     # 1 x 21: current forests (last_draw_only)
//   dim(mh$predict_at(list(Z = Zn, X = Xn))$y_rep)        # 500 x 21: row d = mu_d + sigma_d * N(0, 1) noise
//   pp <- mh$predict_at(list())                           # training data: mu and y_rep, 500 x 600 each
//   mean(apply(pp$y_rep - pp$mu, 1, sd) / mh$get_history()$sigma)  # about 1: the noise of row d has sd sigma_d
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(1); N, p = 600, 2
//   Z  = rng.uniform(-1, 1, size=N)
//   X  = rng.uniform(0.5, 1.5, size=(N, p))
//   b0 = 2 * np.maximum(Z, 0); b1 = Z**2; b2 = -Z
//   y  = b0 + b1 * X[:, 0] + b2 * X[:, 1] + rng.normal(0, 0.3, size=N)
//   Mod = AI4BayesCode.example("VCBart")
//   m = Mod.VCBart(X, Z.reshape(-1, 1), y, rng_seed=1, keep_tree=True)   # every tuning knob defaulted
//   m.step(1500); cur = m.get_current()
//   print(np.corrcoef(cur["beta_1"], Z**2)[0, 1])         # recovers beta_1(Z) = Z^2
//   # ---- Posterior of mu: keep_history, plus keep_tree for new (X, Z) ----
//   mh = Mod.VCBart(X, Z.reshape(-1, 1), y, rng_seed=1, keep_history=True, keep_tree=True)
//   mh.step(1000); mh.clear_history(); mh.step(500)       # 500 stored draws
//   Zn = np.linspace(-1, 1, 21); Xn = np.ones((21, p))    # new (X, Z)
//   nd = {"Z": Zn, "X": Xn.flatten(order="F")}            # matrices flattened column-major
//   print(mh.predict_at({})["mu"].shape)                  # (500, 600): per stored draw, training data
//   print(mh.predict_at(nd)["mu"].shape)                  # (500, 21): per stored draw, new (X, Z)
//   print(mh.predict_at(nd, last_draw_only=True)["mu"].shape)  # (1, 21): current forests
//   print(mh.predict_at(nd)["y_rep"].shape)               # (500, 21): row d = mu_d + sigma_d * N(0, 1) noise
//   pp = mh.predict_at({})                                # training data: mu and y_rep, (500, 600) each
//   sd = (pp["y_rep"] - pp["mu"]).std(axis=1, ddof=1)
//   print(np.mean(sd / mh.get_history()["sigma"][:, 0]))  # about 1: the noise of row d has sd sigma_d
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
#include "AI4BayesCode/constraints.hpp"
#include "AI4BayesCode/rcpp_predict_guard.hpp"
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
#include <string>
#include <vector>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::bart_block;
using AI4BayesCode::bart_block_config;

namespace constraints = AI4BayesCode::constraints;

// (sigma is drawn by beta_0's BART kernel via its conjugate Inv-Chi^2; there is
//  no hand-written sigma log-density any more.)

// ============================================================================
//  User-facing class. Backend-neutral: arma containers, state_map/history_map.
// ============================================================================
class VCBart : public AI4BayesCode::kernel_control_mixin<VCBart> {
    friend class AI4BayesCode::kernel_control_mixin<VCBart>;
public:
    VCBart(const arma::mat& X,      // N x p predictors
           const arma::mat& Z,      // N x q effect modifiers
           const arma::vec& y,      // length N response
           int    ntrees = 50,
           double k = 2.0,
           double power = 2.0,
           double base = 0.95,
           double nu = 3.0,
           int    numcut = 100,
           int    rng_seed = 1,
           bool   keep_history = false,
           bool   keep_tree = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>("VCBart")),
          p_(static_cast<int>(X.n_cols)),
          x_ncol_(static_cast<int>(X.n_cols)),
          z_ncol_(static_cast<int>(Z.n_cols)),
          N_(y.n_elem),
          keep_history_(keep_history),
          keep_tree_(keep_tree)
    {
        if (X.n_rows != y.n_elem || Z.n_rows != y.n_elem) {
            ai4b::stop("VCBart: X, Z and y must have matching row counts");
        }

        // ---- Seed the kernel RNG so a construction seed yields an
        //      independent chain (pybind / standalone backend only; the
        //      Rcpp backend uses R's global RNG instead). ----------------
#if !defined(AI4BAYESCODE_RCPP_MODULE)
        if (rng_seed != 0) {
            bart_rng::set_seed(static_cast<std::uint64_t>(rng_seed));
        }
#endif

        const std::size_t N = y.n_elem;
        const int J = p_ + 1;                 // number of ensembles (intercept + p)

        // The per-observation multiplier of ensemble j is x_i0 = 1 for j == 0
        // (the varying intercept beta_0(Z)) and X(i, j-1) for j >= 1 (the
        // varying coefficient beta_j(Z)). The refreshers obtain X, Z and y
        // from the shared data (d.get), where set_current writes them.
        impl_->data().set("y", y);
        impl_->data().set("X", arma::vec(arma::vectorise(X)));   // N x p, column-major
        impl_->data().set("Z", arma::vec(arma::vectorise(Z)));   // N x q, column-major

        // ---- One bart_block per coefficient function -------------------------
        for (int j = 0; j < J; ++j) {
            const std::string bj  = beta_key(j);
            const std::string wrj = wr_key(j);
            const std::string wj  = w_key(j);
            const arma::vec xcol_j = (j == 0) ? arma::vec(arma::ones<arma::vec>(N))
                                              : arma::vec(X.col(j - 1));

            // Initial working response (all other betas = 0): ytilde = y / xcol_j.
            arma::vec wr0 = y / xcol_j;
            // Per-observation weight w_i = 1/|x_ij|  (=> per-obs sd w_i*sigma).
            arma::vec w   = 1.0 / arma::abs(xcol_j);

            impl_->data().set(bj,  arma::zeros<arma::vec>(N));  // beta_j(Z_i)
            impl_->data().set(wrj, wr0);                        // working response
            impl_->data().set(wj,  w);                          // weights (from X)

            // wr_j refresher: partial residual (y - sum_{k!=j} x_ik beta_k) / x_ij.
            impl_->data().register_refresher(
                wrj,
                [J, j](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                    const arma::vec& yv = d.get("y");
                    const arma::vec& Xf = d.get("X");             // N x p, column-major
                    const std::size_t n = yv.n_elem;
                    auto x = [&Xf, n](int kk, std::size_t i) {
                        return kk == 0 ? 1.0 : Xf[i + static_cast<std::size_t>(kk - 1) * n];
                    };
                    arma::vec wr = yv;
                    for (int kk = 0; kk < J; ++kk) {
                        if (kk == j) continue;
                        const arma::vec& bk = d.get(VCBart::beta_key(kk));
                        for (std::size_t i = 0; i < n; ++i)
                            wr[i] -= x(kk, i) * bk[i];
                    }
                    for (std::size_t i = 0; i < n; ++i) wr[i] /= x(j, i);
                    return wr;
                });

            // beta_0 is the intercept (x_i0 == 1): UNWEIGHTED, and it OWNS the
            // shared sigma -- it draws sigma internally via BART's calibrated
            // conjugate Inv-Chi^2 (BartNoise's native path), and its residual is
            // exactly the full VC-BART residual y - mu. beta_1..p are weighted
            // (w_i = 1/|x_ij|) and READ that sigma. Using BART's conjugate draw
            // (not a nuts_block on sigma) avoids the BART mean/noise non-
            // identifiability that freezes a NUTS-on-sigma.
            if (j == 0) impl_->data().declare_dependencies(bj, {wrj});
            else        impl_->data().declare_dependencies(bj, {wrj, wj, "sigma"});
            // When beta_j updates, every OTHER ensemble's working response is
            // stale, and so is the full mean mu. Refresh them (systematic-scan
            // Gibbs backfitting). beta_0 also re-publishes the sigma it just drew.
            std::vector<std::string> inval;
            for (int kk = 0; kk < J; ++kk) if (kk != j) inval.push_back(wr_key(kk));
            inval.push_back("mu");
            if (j == 0) inval.push_back("sigma");
            impl_->data().declare_invalidates(bj, inval);

            bart_block_config bc;
            bc.name                 = bj;
            bc.x_train              = Z;              // ensembles are BARTs over Z
            bc.y_init               = wr0;            // for the leaf-scale prior
            bc.working_response_key = wrj;
            // beta_0: unweighted + draws sigma internally (empty sigma_key).
            // beta_1..p: weighted by 1/|x_ij|, reading the shared sigma.
            bc.weights_key          = (j == 0) ? std::string() : wj;
            bc.sigma_key            = (j == 0) ? std::string() : std::string("sigma");
            bc.ntrees               = ntrees;
            bc.k                    = k;
            bc.power                = power;
            bc.base                 = base;
            bc.nu                   = nu;
            bc.numcut               = numcut;
            bc.sigma_init           = arma::stddev(y);
            impl_->add_child(std::make_unique<bart_block>(std::move(bc)));
        }

        // ---- Full mean mu = sum_j x_ij beta_j(Z_i) (refresher) ---------------
        // Parents beta_0..beta_p and X; N is the length of beta_0, so the same
        // refresher computes mu at N_new points in predict_at.
        impl_->data().set("mu", arma::zeros<arma::vec>(N));
        impl_->data().register_refresher(
            "mu",
            [J](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& Xf = d.get("X");                 // n x p, column-major
                const std::size_t n = d.get(VCBart::beta_key(0)).n_elem;
                arma::vec mu = arma::zeros<arma::vec>(n);
                for (int kk = 0; kk < J; ++kk) {
                    const arma::vec& bk = d.get(VCBart::beta_key(kk));
                    for (std::size_t i = 0; i < n; ++i)
                        mu[i] += (kk == 0 ? 1.0 : Xf[i + static_cast<std::size_t>(kk - 1) * n])
                                 * bk[i];
                }
                return mu;
            });

        // ---- Posterior predictive y_rep ~ N(mu, sigma^2) (predict_at only) ----
        impl_->data().set("y_rep", arma::zeros<arma::vec>(N));
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d, std::mt19937_64& rng) {
                const arma::vec& mu = d.get("mu");
                const double s      = d.get("sigma")[0];
                std::normal_distribution<double> norm(0.0, 1.0);  // N(mean 0, SD 1), SD not variance; E[X] = 0
                arma::vec y_rep(mu.n_elem);
                for (std::size_t i = 0; i < mu.n_elem; ++i) y_rep[i] = mu[i] + s * norm(rng);
                return y_rep;
            });

        // ---- Shared sigma is OWNED by beta_0 (child 0) ----------------------
        // beta_0 draws sigma each sweep via BART's calibrated conjugate Inv-Chi^2
        // (nu passed through to its bart_model). A refresher publishes beta_0's
        // current sigma to the "sigma" key so beta_1..p (weighted) read it.
        impl_->data().set("sigma",
            arma::vec{dynamic_cast<bart_block&>(impl_->child(0)).current_sigma()});
        {
            composite_block* comp = impl_.get();
            impl_->data().register_refresher(
                "sigma",
                [comp](const AI4BayesCode::shared_data_t&) -> arma::vec {
                    return arma::vec{
                        dynamic_cast<bart_block&>(comp->child(0)).current_sigma()};
                });
        }

        // Prime all derived keys (wr_j, mu) before the first sweep.
        impl_->data().refresh_all();
        // set_current recomputes the working responses and mu after every
        // write of X, Z or y.
        {
            std::vector<std::string> refreshed;
            for (int j = 0; j < J; ++j) refreshed.push_back(wr_key(j));
            refreshed.push_back("mu");
            impl_->data().declare_refreshed_after_set_current(refreshed);
        }

        // sigma is drawn by beta_0 (child 0) via BART's internal conjugate
        // Inv-Chi^2 -- there is NO separate sigma block (see the ensemble loop).

        // ---- predict DAG (generative direction) ------------------------------
        // X and Z index the same observations: declared as one data-input
        // group, so get_dag()$data_input_groups states it. The varying
        // coefficients beta_j(Z) are BART forests (no refresher): predict_at
        // evaluates them at the new Z (the current forests, or the forest
        // stored at each sweep in history mode) and installs them per draw,
        // with X and sigma, in the context of composite_block::predict_at,
        // whose "mu" refresher and "y_rep" stochastic refresher compute the
        // rest. With Z alone, X is withheld (mu and y_rep are not computed);
        // with X alone nothing is computable, and the call raises an error
        // that names Z.
        impl_->data().declare_data_input_group({"Z", "X"});
        for (int j = 0; j < J; ++j) {
            impl_->data().declare_predict_edges("Z", {beta_key(j)});
            impl_->data().declare_predict_edges(beta_key(j), {"mu"});
        }
        impl_->data().declare_predict_edges("X",     {"mu"});
        impl_->data().declare_predict_edges("mu",    {"y_rep"});
        impl_->data().declare_predict_edges("sigma", {"y_rep"});

        // keep_tree (the forest of every sweep, in each bart_block's kernel;
        // needed for predict_at at new (X, Z) in history mode) and
        // keep_history (numeric per-sweep buffers) are independent switches.
        if (keep_tree_)    impl_->set_keep_tree(true);
        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg: one sweep (Rcpp/pybind default)
    void step(int n_steps) {
        for (int i = 0; i < n_steps; ++i) {
            impl_->step(rng_);
            // sigma is a refresher-derived key (drawn by beta_0), NOT a child
            // block, so the composite does not record it -- buffer it here so
            // get_history() can surface the sigma chain for diagnostics.
            if (keep_history_)
                sigma_hist_.push_back(impl_->data().get("sigma")[0]);
        }
    }

    // Current draw: each coefficient function at the training Z, the full mean
    // mu, and sigma.
    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        for (int j = 0; j <= p_; ++j)
            out[beta_key(j)] = impl_->data().get(beta_key(j));
        out["mu"]    = impl_->data().get("mu");
        out["sigma"] = impl_->data().get("sigma");
        return out;
    }

    // include_data = true adds the DATA keys under their constructor names,
    // in set_current's encoding: X (N x p) and Z (N x q), each flattened
    // column-major, and y.
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["X"] = impl_->data().get("X");
            out["Z"] = impl_->data().get("Z");
            out["y"] = impl_->data().get("y");
        }
        return out;
    }

    // Update from an outer sampler. Accepted keys (any subset):
    //   X : N x p predictors (DATA), flattened column-major; every entry
    //       finite and nonzero (x_ij divides the working response of
    //       ensemble j, whose per-observation weight is 1/|x_ij|).
    //   Z : N x q effect modifiers (DATA), flattened column-major; loaded
    //       into every ensemble (bart_block::set_X; the cutpoints are kept).
    //   y : length-N response (DATA).
    //   beta_0..beta_p, mu, sigma : read-only, accepted and unchanged. The
    //       beta_j are the fits of the forests at the training Z (set_tree()
    //       restores the forests), mu is computed from them, and sigma is
    //       drawn inside the BART kernel of beta_0, which has no loader for
    //       it.
    // A key outside this list is ignored, with one warning that names it and
    // lists the accepted keys. N rule (fixed): X, Z and y keep the N of
    // construction, because each ensemble holds Z and its working response
    // with that N (bart_block::set_X keeps N); another N raises, and a new N
    // needs a new model (p and q are fixed as well). Every key is checked
    // before anything is written; a value equal to the current one is not
    // written again; a write of X, Z or y recomputes the working responses
    // wr_j and mu; no history row is added.
    void set_current(const AI4BayesCode::state_map& params) {
        ai4b::warn_ignored_set_current_keys("VCBart::set_current", params,
                                            accepted_keys_());
        const auto end  = params.end();
        const auto it_X = params.find("X");
        const auto it_Z = params.find("Z");
        const auto it_y = params.find("y");

        // Every key is checked before anything is written, so a call that
        // throws leaves the state unchanged.
        auto check_matrix = [this](const char* key, const arma::vec& v, int ncol) {
            const std::size_t nc = static_cast<std::size_t>(ncol);
            if (nc == 0 ? v.n_elem != 0 : (v.n_elem == 0 || v.n_elem % nc != 0))
                ai4b::stop("VCBart::set_current: %s has %d elements, not a positive "
                           "multiple of its %d columns (%s is N x %d, flattened "
                           "column-major); construct a new model to change the "
                           "number of columns", key, (int)v.n_elem, ncol, key, ncol);
            if (nc > 0 && v.n_elem / nc != N_)
                ai4b::stop("VCBart::set_current: %s has %d rows, but this model "
                           "fixes N = %d at construction because each BART "
                           "ensemble holds Z and its working response with that "
                           "N; to change N, construct a new model",
                           key, (int)(v.n_elem / nc), (int)N_);
            if (!v.is_finite())
                ai4b::stop("VCBart::set_current: %s must be finite", key);
        };
        if (it_X != end) {
            check_matrix("X", it_X->second, x_ncol_);
            for (std::size_t i = 0; i < it_X->second.n_elem; ++i)
                if (it_X->second[i] == 0.0)
                    ai4b::stop("VCBart::set_current: X has a zero at element %d; "
                               "x_ij divides the working response of ensemble j, "
                               "so every entry must be nonzero", (int)i + 1);
        }
        if (it_Z != end) check_matrix("Z", it_Z->second, z_ncol_);
        if (it_y != end) {
            if (it_y->second.n_elem != N_)
                ai4b::stop("VCBart::set_current: y has length %d, but this model "
                           "fixes N = %d at construction because each BART "
                           "ensemble holds Z and its working response with that "
                           "N; to change N, construct a new model",
                           (int)it_y->second.n_elem, (int)N_);
            if (!it_y->second.is_finite())
                ai4b::stop("VCBart::set_current: y must be finite");
        }

        // Writes: every copy step() uses.
        const bool X_changed = it_X != end && !same_values_(it_X->second, impl_->data().get("X"));
        const bool Z_changed = it_Z != end && !same_values_(it_Z->second, impl_->data().get("Z"));
        const bool y_changed = it_y != end && !same_values_(it_y->second, impl_->data().get("y"));
        if (X_changed) {
            impl_->data().set("X", it_X->second);
            for (int j = 1; j <= p_; ++j)               // w_ij = 1/|x_ij|
                impl_->data().set(w_key(j), arma::vec(1.0 / arma::abs(it_X->second.subvec(
                    static_cast<arma::uword>(j - 1) * N_,
                    static_cast<arma::uword>(j) * N_ - 1))));
        }
        if (y_changed) impl_->data().set("y", it_y->second);
        if (Z_changed) {
            const arma::mat Zm = arma::reshape(it_Z->second, N_,
                                               static_cast<arma::uword>(z_ncol_));
            for (int j = 0; j <= p_; ++j) {
                auto& bj = dynamic_cast<bart_block&>(impl_->child(j));
                no_history_row_ load(bj);
                bj.set_X(Zm);
            }
            impl_->data().set("Z", it_Z->second);
            // beta_j = the fit of forest j at the new Z.
            for (int j = 0; j <= p_; ++j) impl_->sync_child(static_cast<std::size_t>(j));
        }
        if (X_changed || Z_changed || y_changed) {
            for (int j = 0; j <= p_; ++j) impl_->data().refresh_key(wr_key(j));
            impl_->data().refresh_key("mu");
        }
    }

    // Predict beta_0..beta_p, mu and y_rep at new data, or at the training
    // data (empty map). new_data: Z (N_new x q) and X (N_new x p), each
    // flattened column-major (Rcpp flattens an R matrix that way), or Z
    // alone (beta_0..beta_p only: mu and y_rep need X at the same points), or
    // an empty map for the training Z and X; any other key is ignored with
    // one warning. Output keys beta_0..beta_p, mu and y_rep, with x_i0 = 1:
    //   * keep_history = FALSE, or last_draw_only = TRUE: 1 x N_new,
    //       beta_j = the current forest of ensemble j at Z (the current
    //       beta_j at the training Z), mu_i = sum_{j=0..p} x_ij beta_j(Z_i);
    //       y_rep_i = mu_i + sigma * eps_i with the current sigma.
    //   * keep_history = TRUE, empty map: n_draws x N; row d of beta_j is row d
    //       of the stored beta_j (get_history()), and row d of mu is computed
    //       from them.
    //   * keep_history = TRUE, Z (and X) given: n_draws x N_new; row d of
    //       beta_j, and of mu, is computed from the forests stored at sweep d
    //       (bart_block::predict_history: stored forest d at Z_new plus the
    //       fmean of sweep d). Without keep_tree = TRUE the call raises an
    //       error when more than one draw is stored.
    //   In both history modes y_rep_{d,i} = mu_{d,i} + sigma_d * eps_{d,i},
    //   with sigma_d = row d of the stored sigma (get_history()["sigma"]); with
    //   no sweep stored, the one row is computed with the current sigma.
    // Per draw, beta_0..beta_p, Z, X and sigma are installed in the context of
    // composite_block::predict_at; its "mu" refresher and "y_rep" stochastic
    // refresher compute mu and y_rep. eps_{d,i} are iid N(0, 1), drawn from
    // predict_rng_ row by row (d outer, i inner). The MCMC state and the MCMC
    // random streams (rng_, the BART kernel stream) are not changed.
    /// const and returning history_map per the core-six contract
    /// (interface.md): predict_at never mutates MCMC state, and its outputs
    /// are matrices so the stateful and history modes share one shape.
    /// One-argument form: predict_at(new_data) is
    /// predict_at(new_data, last_draw_only = false).
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    /// last_draw_only = true returns the single-draw output (the
    /// keep_history = false output) and leaves the stored draws unchanged.
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data,
                                         bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        // A key that is not a declared data input (Z, X) is ignored, with one
        // warning that names it and the declared data inputs.
        ai4b::warn_ignored_predict_keys("VCBart::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());
        auto it_z = new_data.find("Z");
        auto it_x = new_data.find("X");
        // X and Z are one co-indexed group (get_dag()$data_input_groups): Z
        // alone gives beta_0..beta_p at the new Z; X alone gives nothing, as
        // mu needs the beta_j at the same points.
        if (it_x != new_data.end() && it_z == new_data.end())
            ai4b::stop("VCBart::predict_at: X alone predicts nothing -- mu needs "
                       "the coefficient functions beta_j at the same points; "
                       "supply Z as well (Z alone gives beta_0..beta_p).");
        const bool has_new = it_z != new_data.end();
        const bool z_only  = has_new && it_x == new_data.end();
        const std::size_t J = static_cast<std::size_t>(p_) + 1;   // ensembles

        // Z and X of the call: the supplied values, else the training values.
        arma::vec z_flat, x_flat;
        arma::mat Z_new;
        if (!has_new) {                               // training data
            z_flat = impl_->data().get("Z");
            x_flat = impl_->data().get("X");
        } else {
            const std::size_t q = static_cast<std::size_t>(z_ncol_);
            const std::size_t p = static_cast<std::size_t>(x_ncol_);
            if (q == 0 || it_z->second.n_elem == 0 || it_z->second.n_elem % q != 0)
                ai4b::stop("VCBart::predict_at: Z has %d elements, not a positive "
                           "multiple of q = %d (Z is N_new x q, flattened "
                           "column-major)", (int)it_z->second.n_elem, (int)q);
            const std::size_t n_in = it_z->second.n_elem / q;
            if (!z_only && it_x->second.n_elem != n_in * p)
                ai4b::stop("VCBart::predict_at: X has %d elements; Z gives "
                           "N_new = %d and p = %d (X is N_new x p, flattened "
                           "column-major)",
                           (int)it_x->second.n_elem, (int)n_in, (int)p);
            z_flat = it_z->second;
            if (!z_only) x_flat = it_x->second;
            Z_new = arma::reshape(z_flat, n_in, q);
        }
        // The context of composite_block::predict_at: the data inputs of the
        // call (X left out with Z alone, which withholds mu and y_rep), the
        // values of beta_0..beta_p and the sigma.
        auto context = [&](const std::vector<arma::vec>& beta, double sigma) {
            block_context replaced;
            replaced["Z"] = z_flat;
            if (!z_only) replaced["X"] = x_flat;
            for (std::size_t j = 0; j < J; ++j)
                replaced[beta_key(static_cast<int>(j))] = beta[j];
            replaced["sigma"] = arma::vec{sigma};
            return replaced;
        };

        AI4BayesCode::history_map out;
        if (!use_history) {
            // ---- Single draw: the current forest of each ensemble --------
            // beta_j at the new Z from the current forest, or the current
            // beta_j at the training Z; mu and y_rep from the refreshers.
            // The beta_j are added to the output, since
            // composite_block::predict_at returns no key of the context.
            std::vector<arma::vec> beta(J);
            for (std::size_t j = 0; j < J; ++j) {
                beta[j] = has_new
                    ? dynamic_cast<bart_block&>(impl_->child(j)).predict(Z_new)
                    : arma::vec(impl_->data().get(beta_key(static_cast<int>(j))));
                out.emplace(beta_key(static_cast<int>(j)), arma::mat(beta[j].t()));
            }
            const block_context replaced = context(beta, impl_->data().get("sigma")[0]);
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // ---- History mode: one row per stored draw ------------------------
        // B[j] (n_draws x n_new): beta_j of each stored draw at the points:
        // the stored rows of beta_j at the training Z, or the forest stored
        // at sweep d at the new Z (forest d at Z_new + fmean of sweep d).
        const AI4BayesCode::history_map h = get_history();
        const std::size_t n_draws = h.at(beta_key(0)).n_rows;
        if (has_new && !keep_tree_ && n_draws > 1)
            ai4b::stop("VCBart::predict_at: prediction at new Z with keep_history "
                       "= TRUE and %d stored draws requires keep_tree = TRUE at "
                       "construction (the forests of the stored draws are stored "
                       "only then). Construct with keep_tree = TRUE, or pass "
                       "last_draw_only = TRUE to predict from the current forests.",
                       (int)n_draws);
        std::vector<arma::mat> B(J);
        for (std::size_t j = 0; j < J; ++j)
            B[j] = has_new
                ? dynamic_cast<bart_block&>(impl_->child(j)).predict_history(Z_new)
                : h.at(beta_key(static_cast<int>(j)));
        const arma::mat& S = h.at("sigma");           // n_draws x 1
        for (std::size_t j = 0; j < J; ++j)
            if (B[j].n_rows != n_draws || B[j].n_cols != B[0].n_cols)
                ai4b::stop("VCBart::predict_at: beta_%d has %d x %d stored values "
                           "and beta_0 has %d x %d",
                           (int)j, (int)B[j].n_rows, (int)B[j].n_cols,
                           (int)n_draws, (int)B[0].n_cols);
        if (S.n_rows != n_draws)
            ai4b::stop("VCBart::predict_at: %d stored draws of the betas and "
                       "%d of sigma", (int)n_draws, (int)S.n_rows);
        // Row d: the values of draw d installed in the context, mu and y_rep
        // from the refreshers.
        std::vector<arma::vec> beta(J);
        for (std::size_t d = 0; d < n_draws; ++d) {
            for (std::size_t j = 0; j < J; ++j) beta[j] = B[j].row(d).t();
            const block_context replaced = context(beta, S(d, 0));
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_)) {
                auto it = out.find(kv.first);
                if (it == out.end())
                    it = out.emplace(kv.first, arma::mat(n_draws, kv.second.n_elem)).first;
                it->second.row(d) = kv.second.t();
            }
        }
        for (std::size_t j = 0; j < J; ++j)
            out.emplace(beta_key(static_cast<int>(j)), std::move(B[j]));
        return out;
    }

#ifdef AI4BAYESCODE_RCPP_MODULE
    // R-facing predict_at: the column counts of a matrix Z (q) and a matrix X
    // (p) are checked while the SEXP still has them (rcpp_predict_guard.hpp),
    // and the R list is in the order mu, y_rep, beta_0..beta_p (history_map
    // is an unordered_map, whose iteration order is not defined), so mu is
    // the first element, as in 1.1.2.
    Rcpp::List predict_at_r(Rcpp::List new_data) const {
        return ordered_r_(predict_at(r_input_(new_data)));
    }
    Rcpp::List predict_at_r(Rcpp::List new_data, bool last_draw_only) const {
        return ordered_r_(predict_at(r_input_(new_data), last_draw_only));
    }
    // m$predict_at() == m$predict_at(list()), in the same order. Bound
    // before AI4BAYESCODE_BIND_KERNEL_CONTROL, whose no-argument form is
    // then not reached (Rcpp calls the first method of matching arity).
    Rcpp::List predict_at_r0_() const {
        return ordered_r_(predict_at(AI4BayesCode::state_map{}));
    }
    AI4BayesCode::state_map r_input_(const Rcpp::List& new_data) const {
        ai4b::predict_input(new_data, "Z", static_cast<std::size_t>(z_ncol_));
        return ai4b::predict_input(new_data, "X", static_cast<std::size_t>(x_ncol_));
    }
#endif
#ifdef AI4BAYESCODE_PYBIND_MODULE
    // Python-facing predict_at: the column counts of a 2-D Z (q) and a 2-D X
    // (p) are checked before they are flattened column-major, as
    // predict_at_r does for R matrices, and the dict is in the order mu,
    // y_rep, beta_0..beta_p, as the R list.
    pybind11::dict predict_at_py(const AI4BayesCode::py_new_data& new_data,
                                 bool last_draw_only) const {
        ai4b::predict_input(new_data, "Z", static_cast<std::size_t>(z_ncol_));
        const AI4BayesCode::history_map h = predict_at(
            ai4b::predict_input(new_data, "X", static_cast<std::size_t>(x_ncol_)),
            last_draw_only);
        pybind11::dict out;
        for (const std::string& k : output_order_()) {
            auto it = h.find(k);
            if (it != h.end()) out[pybind11::str(k)] = pybind11::cast(it->second);
        }
        return out;
    }
#endif

    AI4BayesCode::dag_info    get_dag()     const { return impl_->get_dag(); }
    // The composite's history (beta_0..beta_p) plus sigma, which is a
    // refresher-derived key recorded by step(); with no sweep stored, sigma
    // has one row (the current sigma), as the blocks report their current
    // value.
    AI4BayesCode::history_map get_history() const {
        AI4BayesCode::history_map h = impl_->get_history();
        arma::mat sm;
        if (sigma_hist_.empty()) {
            sm.set_size(1, 1);
            sm(0, 0) = impl_->data().get("sigma")[0];
        } else {
            sm.set_size(sigma_hist_.size(), 1);
            for (std::size_t i = 0; i < sigma_hist_.size(); ++i) sm(i, 0) = sigma_hist_[i];
        }
        h["sigma"] = sm;
        return h;
    }

    // Serialized forests of beta_0..beta_p, joined in child order by the
    // separator line kTreeSep (round-trips through set_tree()).
    std::string get_tree() const {
        std::string out;
        for (int j = 0; j <= p_; ++j) {
            if (j > 0) out += kTreeSep;
            out += dynamic_cast<bart_block&>(impl_->child(j)).get_tree();
        }
        return out;
    }

    // Restore the p + 1 forests from a snapshot obtained from get_tree(): each
    // forest is loaded with history recording off, then beta_0..beta_p are
    // the fits of the loaded forests and the working responses and mu are
    // recomputed. If a forest of the snapshot is rejected, every forest
    // replaced so far, and the rejected one, gets its previous trees back
    // before ai4b::stop raises the error.
    void set_tree(const std::string& tree_s) {
        std::vector<std::string> parts;
        const std::string sep = kTreeSep;
        std::size_t pos = 0;
        while (true) {
            const std::size_t nxt = tree_s.find(sep, pos);
            if (nxt == std::string::npos) { parts.push_back(tree_s.substr(pos)); break; }
            parts.push_back(tree_s.substr(pos, nxt - pos));
            pos = nxt + sep.size();
        }
        const std::size_t J = static_cast<std::size_t>(p_) + 1;
        if (parts.size() != J)
            ai4b::stop("VCBart::set_tree: the snapshot holds %d forests but p + 1 = %d",
                       (int)parts.size(), (int)J);
        std::vector<std::string> old(J);
        for (std::size_t j = 0; j < J; ++j)
            old[j] = dynamic_cast<bart_block&>(impl_->child(j)).get_tree();
        std::size_t j = 0;
        bool rejected = false;
        std::string reason;
        try {
            for (; j < J; ++j) {
                auto& bj = dynamic_cast<bart_block&>(impl_->child(j));
                no_history_row_ load(bj);
                bj.set_tree(parts[j]);
            }
        } catch (const std::exception& e) {
            rejected = true;
            reason   = e.what();
        }
        if (rejected) {
            for (std::size_t k = 0; k <= j && k < J; ++k) {
                auto& bk = dynamic_cast<bart_block&>(impl_->child(k));
                no_history_row_ load(bk);
                bk.set_tree(old[k]);
            }
            sync_all_();
            ai4b::stop("VCBart::set_tree: forest " + std::to_string(j + 1) +
                       " of the snapshot was rejected; the forests are unchanged. " +
                       reason);
        }
        sync_all_();
    }

    // Per-draw serialized forests, child by child: the stored forests of
    // beta_0, then of beta_1, ... ((p + 1) x stored draws elements with
    // keep_tree = TRUE; else the p + 1 current forests).
    std::vector<std::string> get_tree_history() const {
        std::vector<std::string> out;
        for (int j = 0; j <= p_; ++j) {
            const std::vector<std::string> hj =
                dynamic_cast<bart_block&>(impl_->child(j)).get_tree_history();
            out.insert(out.end(), hj.begin(), hj.end());
        }
        return out;
    }

    // Called by clear_history() after impl_ is cleared: empties sigma_hist_.
    void clear_extra_history_() { sigma_hist_.clear(); }

    // shared_data key helpers (also used by the refresher closures).
    static std::string beta_key(int j) { return "beta_" + std::to_string(j); }
    // The order of the predict_at output in R and Python.
    std::vector<std::string> output_order_() const {
        std::vector<std::string> keys{"mu", "y_rep"};
        for (int j = 0; j <= p_; ++j) keys.push_back(beta_key(j));
        return keys;
    }
#ifdef AI4BAYESCODE_RCPP_MODULE
    Rcpp::List ordered_r_(const AI4BayesCode::history_map& h) const {
        Rcpp::List out;
        for (const std::string& k : output_order_()) {
            auto it = h.find(k);
            if (it != h.end()) out[k] = Rcpp::wrap(it->second);
        }
        return out;
    }
#endif
    static std::string wr_key(int j)   { return "wr_"   + std::to_string(j); }
    static std::string w_key(int j)    { return "w_"    + std::to_string(j); }

private:
    // The separator line between two forests in get_tree() / set_tree().
    static constexpr const char* kTreeSep = "\n===VCBART-ENSEMBLE===\n";

    // The bart_block loaders (set_X, set_tree) add a row to the block's
    // history when keep_history is on. A load is not a sweep, so they run
    // with keep_history off: the beta_j histories have one row per sweep,
    // like the sigma history.
    struct no_history_row_ {
        AI4BayesCode::block_sampler& blk;
        const bool keep;
        explicit no_history_row_(AI4BayesCode::block_sampler& b)
            : blk(b), keep(b.keep_history()) { blk.set_keep_history(false); }
        ~no_history_row_() { blk.set_keep_history(keep); }
        no_history_row_(const no_history_row_&) = delete;
        no_history_row_& operator=(const no_history_row_&) = delete;
    };

    // Same length and same values: set_current does not write such data
    // again, so the derived keys stay bit-identical.
    static bool same_values_(const arma::vec& a, const arma::vec& b) {
        return a.n_elem == b.n_elem && std::equal(a.begin(), a.end(), b.begin());
    }

    // The keys set_current accepts: the read-only keys of get_current()
    // (beta_0..beta_p, mu, sigma) and the DATA keys X, Z, y.
    std::vector<std::string> accepted_keys_() const {
        std::vector<std::string> keys;
        for (int j = 0; j <= p_; ++j) keys.push_back(beta_key(j));
        for (const char* k : {"mu", "sigma", "X", "Z", "y"}) keys.push_back(k);
        return keys;
    }

    // beta_0..beta_p = the fits of the current forests, then the working
    // responses and mu from them (after a forest or Z was loaded).
    void sync_all_() {
        for (int j = 0; j <= p_; ++j) impl_->sync_child(static_cast<std::size_t>(j));
        for (int j = 0; j <= p_; ++j) impl_->data().refresh_key(wr_key(j));
        impl_->data().refresh_key("mu");
    }

    std::mt19937_64 rng_;
    // eps of y_rep. mutable: predict_at() const advances it. Seeded at
    // construction and used by nothing else, so the MCMC draws do not depend
    // on it.
    mutable std::mt19937_64 predict_rng_;
    std::unique_ptr<composite_block> impl_;
    int  p_;
    int  x_ncol_;
    int  z_ncol_;
    std::size_t N_;                    // N, fixed at construction
    bool keep_history_;
    bool keep_tree_;
    std::vector<double> sigma_hist_;   // per-sweep sigma (recorded when keep_history_)
};

// ============================================================================
//  Rcpp module.
// ============================================================================
#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(VCBart_module) {
    Rcpp::class_<VCBart>("VCBart")
        .constructor<arma::mat, arma::mat, arma::vec,
                     int, double, double, double, double, int, int>(
            "Short constructor; keep_history and keep_tree default FALSE.")
        .constructor<arma::mat, arma::mat, arma::vec,
                     int, double, double, double, double, int, int, bool>(
            "Construct with: X (N x p predictors), Z (N x q effect modifiers), "
            "y (length N), ntrees, k (leaf prior scale, default 2), power "
            "(tree depth penalty, default 2), base (tree depth base, default "
            "0.95), nu (sigma prior df, default 3), numcut (cutpoints per var, "
            "default 100), rng_seed (RNG seed, 0 = random), keep_history (record "
            "per-step buffers; cheap; default FALSE); keep_tree defaults FALSE.")
        .constructor<arma::mat, arma::mat, arma::vec,
                     int, double, double, double, double, int, int, bool, bool>(
            "As the 11-argument constructor, plus keep_tree (store the forest "
            "of every sweep, required by predict_at at new (X, Z) with "
            "keep_history = TRUE and more than one stored draw; EXPENSIVE; "
            "default FALSE).")
        .method("step", (void (VCBart::*)())    &VCBart::step, "Run one Gibbs backfitting sweep.")
        .method("step", (void (VCBart::*)(int)) &VCBart::step, "Run n Gibbs backfitting sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(VCBart)
        .method("set_current",  &VCBart::set_current,
                "Overwrite data from a named list (any subset). DATA: X (N x p "
                "predictors, flattened column-major; entries finite and "
                "nonzero), Z (N x q effect modifiers, flattened column-major) "
                "and y (length N). N rule: fixed -- X, Z and y keep the N of "
                "construction (each BART ensemble holds Z and its working "
                "response with that N); another N raises; construct a new "
                "model to change N (p and q are fixed too). A write of X, Z or "
                "y recomputes every working response and the full mean mu. "
                "Parameters: none can be loaded. Read-only: beta_0..beta_p "
                "(the forests' fits at the training Z; restored by "
                "set_tree()), mu (computed from them) and sigma (drawn inside "
                "the BART kernel of beta_0, which has no loader for it), "
                "accepted and unchanged. STRUCTURE arguments: none. Any other "
                "key is ignored with one warning. Every key is checked before "
                "anything is written; no history row is added.")
        .method("predict_at",
                (Rcpp::List (VCBart::*)(Rcpp::List) const)
                    &VCBart::predict_at_r,
                "Predict mu, y_rep (mu plus sigma times N(0, 1) noise) and "
                "beta_0..beta_p, in that order. Pass list(Z = Z_new, X = X_new) "
                "(matrices with q and p columns, or their column-major "
                "vectors), list(Z = Z_new) for beta_0..beta_p only, or list() "
                "for the training data; another key is ignored with one "
                "warning. keep_history = TRUE: one row per stored draw, y_rep "
                "with the sigma of that draw (at new Z this needs keep_tree = "
                "TRUE; without it the call raises an error when more than one "
                "draw is stored); else one row from the current forests and "
                "sigma.")
        .method("predict_at",
                (Rcpp::List (VCBart::*)(Rcpp::List, bool) const)
                    &VCBart::predict_at_r,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("predict_at",
                (Rcpp::List (VCBart::*)() const) &VCBart::predict_at_r0_,
                "No-argument form: predict_at() == predict_at(list()).")
        .method("get_dag",      &VCBart::get_dag,     "Predict DAG as edge list.")
        .method("get_history",  &VCBart::get_history,
                "History as named matrices: beta_0..beta_p [n_draws x N], "
                "sigma [n_draws x 1].")
        .method("get_tree",     &VCBart::get_tree,
                "The p + 1 serialized forests in one string (round-trips "
                "through set_tree()).")
        .method("set_tree",     &VCBart::set_tree,
                "Restore the p + 1 forests from a string obtained from "
                "get_tree().")
        .method("get_tree_history", &VCBart::get_tree_history,
                "Per-draw serialized forests, ensemble by ensemble ((p + 1) x "
                "stored draws with keep_tree = TRUE; else the p + 1 current "
                "forests).")
        AI4BAYESCODE_BIND_KERNEL_CONTROL(VCBart);
}
#endif

// ============================================================================
//  pybind11 module.
// ============================================================================
#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(VCBart, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<VCBart>(m, "VCBart")
        .def(pybind11::init<arma::mat, arma::mat, arma::vec,
                            int, double, double, double, double, int, int, bool, bool>(),
             pybind11::arg("X"),
             pybind11::arg("Z"),
             pybind11::arg("y"),
             pybind11::arg("ntrees")       = 50,
             pybind11::arg("k")            = 2.0,
             pybind11::arg("power")        = 2.0,
             pybind11::arg("base")         = 0.95,
             pybind11::arg("nu")           = 3.0,
             pybind11::arg("numcut")       = 100,
             pybind11::arg("rng_seed")     = 1,
             pybind11::arg("keep_history") = false,
             pybind11::arg("keep_tree")    = false)
        .def("step", (void (VCBart::*)())    &VCBart::step, "Run one Gibbs backfitting sweep.")
        .def("step", (void (VCBart::*)(int)) &VCBart::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(VCBart)
        .def("set_current",  &VCBart::set_current, pybind11::arg("params"))
        .def("predict_at", &VCBart::predict_at_py,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false,
             "Predict mu, y_rep (mu plus sigma times N(0, 1) noise) and "
             "beta_0..beta_p, in that order. new_data: {'Z': Z_new, 'X': X_new} "
             "(2-D arrays with q and p columns, or flattened column-major), "
             "{'Z': Z_new} for beta_0..beta_p only, or {} for the training "
             "data; another key is ignored with one warning. "
             "keep_history=True: one row per stored draw, y_rep with the "
             "sigma of that draw (new (X, Z) with more than one stored draw "
             "requires keep_tree=True, else the call raises an error); "
             "last_draw_only=True or keep_history=False: one row from the "
             "current forests and sigma.")
        .def("get_dag",      &VCBart::get_dag)
        .def("get_history",  &VCBart::get_history)
        .def("get_tree",         &VCBart::get_tree)
        .def("set_tree",         &VCBart::set_tree, pybind11::arg("tree_s"))
        .def("get_tree_history", &VCBart::get_tree_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(VCBart);
}
#endif

// ============================================================================
//  Standalone demo: simulate VC-BART data, fit, print coefficient recovery.
// ============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>

int main() {
    const std::size_t N = 600;
    const int p = 2;
    std::mt19937_64 g(1);
    std::uniform_real_distribution<double> uZ(-1.0, 1.0),   // Uniform(a = -1, b = 1); E[X] = 0
                                           uX(0.5, 1.5);    // Uniform(a = 0.5, b = 1.5); E[X] = 1
    std::normal_distribution<double> eps(0.0, 0.3);         // N(mean 0, SD 0.3), SD not variance; E[X] = 0

    arma::mat X(N, p), Z(N, 1);
    arma::vec y(N), b0t(N), b1t(N), b2t(N);
    for (std::size_t i = 0; i < N; ++i) {
        const double z = uZ(g);
        Z(i, 0) = z;
        X(i, 0) = uX(g); X(i, 1) = uX(g);
        b0t[i] = 2.0 * std::max(z, 0.0);
        b1t[i] = z * z;
        b2t[i] = -z;
        y[i]   = b0t[i] + b1t[i] * X(i, 0) + b2t[i] * X(i, 1) + eps(g);
    }

    // keep_history so the recovery check uses a POSTERIOR MEAN over kept draws
    // rather than whatever a single final draw happened to be.
    VCBart m(X, Z, y, 50, 2.0, 2.0, 0.95, 3.0, 100, 1, true);
    m.step(500);                                  // burn
    const int M = 1000;
    arma::vec b0(b0t.n_elem, arma::fill::zeros);
    arma::vec b1(b1t.n_elem, arma::fill::zeros);
    arma::vec b2(b2t.n_elem, arma::fill::zeros);
    double sig = 0.0;
    for (int d = 0; d < M; ++d) {
        m.step();
        auto cur = m.get_current();
        b0 += cur["beta_0"]; b1 += cur["beta_1"]; b2 += cur["beta_2"];
        sig += cur["sigma"][0];
    }
    b0 /= M; b1 /= M; b2 /= M; sig /= M;

    auto corr = [](const arma::vec& a, const arma::vec& b) {
        return arma::as_scalar(arma::cor(a, b));
    };
    const double c0 = corr(b0, b0t), c1 = corr(b1, b1t), c2 = corr(b2, b2t);
    std::printf("VC-BART recovery (correlation of posterior-mean beta_j(Z) with truth):\n");
    std::printf("  beta_0 (2 max(Z,0)): %.3f\n", c0);
    std::printf("  beta_1 (Z^2)   : %.3f\n", c1);
    std::printf("  beta_2 (-Z)    : %.3f\n", c2);
    std::printf("  sigma (true 0.3): %.3f\n", sig);

    // Gate, so a regression is visible. The thresholds are deliberately loose:
    // varying-coefficient BART recovers the SHAPE of each beta_j(Z) well before
    // it recovers the scale, and sigma absorbs what the trees miss.
    const bool ok = std::isfinite(sig) && sig > 0.0 && sig < 1.0 &&
                    c0 > 0.7 && c1 > 0.5 && c2 > 0.7;
    if (!ok) {
        std::printf("FAIL: recovery below tolerance\n");
        return 1;
    }
    std::printf("OK: recovery within tolerance\n");
    return 0;
}
#endif
