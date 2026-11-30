// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  IRT1PL_joint.cpp
//
//  One-parameter logistic IRT (Rasch) model with a NON-CENTERED
//  reparameterization (NCR) for the item-difficulty hierarchy. NCR is what
//  resolves the funnel between sigma_b and the difficulties it scales:
//  sigma_b sits in the SAME joint block as (theta, b_raw) --
//  splitting the (sigma_b, b) funnel across two Gibbs blocks.
//
//  Mode 1 fix (joint_nuts_failure.md): fold sigma_b INTO the joint block
//  with NCR so the sampler never has to cross the funnel boundary
//  between a separate sigma_b step and the b-step.
//
//  Model (unchanged from IRT1PL_joint.cpp)
//  ----------------------------------------
//      Y_ij | theta_i, b_j  ~ Bernoulli( sigma(theta_i - b_j) )
//      theta_i              ~ Normal(0, 1)
//      b_j | sigma_b        ~ Normal(0, sigma_b^2)
//      sigma_b              ~ Half-Normal(0, 1)
//
//  NCR reparameterization
//  ----------------------
//      b_j = sigma_b * z_b_j,   z_b_j ~ Normal(0, 1)
//
//  Block decomposition (ONE joint block -- no separate sigma_b nuts_block)
//  -----------------------------------------------------------------------
//      joint_nuts_block "theta_zb_sigma_joint":
//          sub_params:
//              [0]  "theta"   dim N  REAL     (student ability)
//              [1]  "z_b"     dim J  REAL     (standardised item difficulty)
//              [2]  "sigma_b" dim 1  POSITIVE (item-difficulty scale)
//      concatenated natural vector layout:
//          theta_cat[0..N-1]     = theta_i
//          theta_cat[N..N+J-1]   = z_b_j
//          theta_cat[N+J]        = sigma_b          (> 0)
//
//  Derived natural parameter (reconstructed after each step):
//      b_j = sigma_b * z_b_j   (written to shared_data["b"])
//
//  Joint natural-scale log-density (each model term exactly ONCE):
//      lp = -0.5 sum_i theta_i^2                           (theta ~ N(0,1))
//         - 0.5 sum_j z_b_j^2                              (z_b ~ N(0,1))
//         - 0.5 sigma_b^2                                  (sigma_b ~ HalfNormal(0,1))
//         + sum_{(i,j) in Obs} [Y_ij*eta_ij - log1pexp(eta_ij)]  (likelihood)
//      where eta_ij = theta_i - sigma_b * z_b_j.
//
//  NO Jacobian for sigma_b -- the POSITIVE slice in joint_nuts_block adds
//  +log(sigma_b) internally.
//
//  Gradients (natural scale):
//      d/d theta_i  =  sum_{j: (i,j) in Obs} [Y_ij - p_ij] - theta_i
//      d/d z_b_j    = -sigma_b * sum_{i: (i,j) in Obs} [Y_ij - p_ij] - z_b_j
//      d/d sigma_b  = -sum_{j} sum_{i: (i,j) in Obs} z_b_j*[Y_ij - p_ij] - sigma_b
//      where p_ij = sigmoid(eta_ij).
//
//  VALIDATOR CONTRACT
//  ------------------
//  get_current(): theta, z_b, sigma_b (the joint slots) and b = sigma_b * z_b
//  (read-only). get_current(TRUE) adds the DATA key Y (N x J, flattened
//  column-major, NaN at a missing cell). set_current accepts these keys; N
//  and J are fixed at construction. predict_at({}) returns y_rep.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("IRT1PL_joint")
//   set.seed(2026)
//   N <- 200L; J <- 12L; sigma_b <- 1.2          # students, items, item-difficulty scale
//   theta <- rnorm(N)                            # student abilities ~ N(0,1)
//   b     <- sigma_b * rnorm(J)                  # item difficulties b_j = sigma_b * z_b_j
//   eta   <- outer(theta, b, "-")                # eta_ij = theta_i - b_j   (N x J)
//   Y     <- matrix(as.numeric(runif(N * J) < 1 / (1 + exp(-eta))), N, J)  # Bernoulli responses
//   # ctor: Y (N x J, NA = missing); theta_init (zeros), b_init (zeros) and
//   # sigma_b_init (1.0) take their defaults
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(IRT1PL_joint, Y = Y, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(IRT1PL_joint, Y = Y, rng_seed = 7L, keep_history = TRUE)
//   m$step(2500); str(m$get_current())
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(2026)
//   N, J, sigma_b = 200, 12, 1.2                 # students, items, item-difficulty scale
//   theta = rng.standard_normal(N)               # student abilities ~ N(0,1)
//   b     = sigma_b * rng.standard_normal(J)     # item difficulties b_j = sigma_b * z_b_j
//   eta   = theta[:, None] - b[None, :]          # eta_ij = theta_i - b_j   (N x J)
//   Y     = (rng.random((N, J)) < 1 / (1 + np.exp(-eta))).astype(float)    # Bernoulli responses
//   Mod = AI4BayesCode.example("IRT1PL_joint")
//   # ctor: Y (N x J, NaN = missing); theta_init (zeros), b_init (zeros) and
//   # sigma_b_init (1.0) take their defaults
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.IRT1PL_joint(Y, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.IRT1PL_joint(Y, rng_seed=7, keep_history=True)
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
#include "AI4BayesCode/joint_nuts_block.hpp"
#include "AI4BayesCode/composite_block.hpp"
#include "AI4BayesCode/constraints.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::joint_nuts_block;
using AI4BayesCode::joint_nuts_block_config;
using AI4BayesCode::joint_nuts_sub_param;
using AI4BayesCode::joint_constraint;

namespace constraints = AI4BayesCode::constraints;

// ============================================================================
//  Numerically stable helpers.
// ============================================================================

namespace {

inline double log1pexp(double x) {
    if (x > 0.0) return x + std::log1p(std::exp(-x));
    return std::log1p(std::exp(x));
}

inline double sigmoid(double x) {
    if (x >= 0.0) {
        const double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

// ----------------------------------------------------------------------------
//  Joint natural-scale log-density for (theta, z_b, sigma_b) under NCR.
//
//  theta_cat layout:
//      [0 .. N-1]   = theta_i     (student abilities, REAL)
//      [N .. N+J-1] = z_b_j       (standardised item difficulties, REAL)
//      [N+J]        = sigma_b     (item-difficulty scale, POSITIVE -- block enforces > 0)
//
//  lp = -0.5*sum theta_i^2                        (theta ~ N(0,1))
//       -0.5*sum z_b_j^2                           (z_b ~ N(0,1))
//       -0.5*sigma_b^2                             (sigma_b ~ HalfNormal(0,1))
//       + sum_{observed (i,j)} [Y_ij * eta_ij - log1pexp(eta_ij)]
//  where  eta_ij = theta_i - sigma_b * z_b_j.
//
//  NO +log(sigma_b) Jacobian here -- the POSITIVE slice in joint_nuts_block
//  adds it automatically.
//
//  Gradient (natural scale):
//      d/d theta_i  =  sum_{j: obs} (Y_ij - p_ij) - theta_i
//      d/d z_b_j    = -sigma_b * sum_{i: obs} (Y_ij - p_ij) - z_b_j
//      d/d sigma_b  = -sum_{j} z_b_j * sum_{i: obs} (Y_ij - p_ij) - sigma_b
// ----------------------------------------------------------------------------
double joint_theta_zb_sigma_log_density(const arma::vec& theta_cat,
                                        const block_context& ctx,
                                        arma::vec* grad_nat) {
    const arma::vec& Y_flat = ctx.at("Y");
    const arma::vec& M_flat = ctx.at("M");

    const std::size_t N = static_cast<std::size_t>(ctx.at("N")[0]);
    const std::size_t J = static_cast<std::size_t>(ctx.at("J")[0]);

    if (theta_cat.n_elem != N + J + 1) {
        // The joint_nuts_block constructor asserts the length of initial_cat;
        // a slice length that differs from it here is an error, not -inf.
        ai4b::stop("joint log-density: theta_cat has length " +
                   std::to_string(theta_cat.n_elem) + ", expected N + J + 1 = " +
                   std::to_string(N + J + 1));  // dimension assert
    }

    // Slice views (offsets match sub_params declaration order).
    auto theta_slice = theta_cat.subvec(0,     N - 1);
    auto zb_slice    = theta_cat.subvec(N,     N + J - 1);
    const double sigma_b = theta_cat[N + J];

    // sigma_b > 0 is guaranteed by the POSITIVE constraint in the block,
    // but guard defensively in case the function is called during boundary
    // exploration.
    if (sigma_b <= 0.0) {
        if (grad_nat) grad_nat->set_size(N + J + 1);
        return -std::numeric_limits<double>::infinity();
    }

    double lp = 0.0;

    if (grad_nat) {
        grad_nat->set_size(N + J + 1);
        grad_nat->zeros();

        // Priors.
        //   theta_i ~ N(0, 1):  -0.5*theta_i^2, d/dtheta_i = -theta_i
        //   z_b_j   ~ N(0, 1):  -0.5*z_b_j^2,   d/dz_b_j   = -z_b_j
        //   sigma_b ~ HalfNormal(0, 1): -0.5*sigma_b^2, d/dsigma_b = -sigma_b
        for (std::size_t i = 0; i < N; ++i) {
            const double th = theta_slice[i];
            lp             += -0.5 * th * th;
            (*grad_nat)[i]  = -th;
        }
        for (std::size_t j = 0; j < J; ++j) {
            const double zj   = zb_slice[j];
            lp               += -0.5 * zj * zj;
            (*grad_nat)[N + j] = -zj;
        }
        lp                    += -0.5 * sigma_b * sigma_b;
        (*grad_nat)[N + J]     = -sigma_b;   // d/d sigma_b from prior

        // Likelihood (observed entries only).
        for (std::size_t j = 0; j < J; ++j) {
            const double zj    = zb_slice[j];
            const double bj    = sigma_b * zj;          // b_j = sigma_b * z_b_j
            const std::size_t o = j * N;                // column-major offset
            for (std::size_t i = 0; i < N; ++i) {
                if (M_flat[o + i] == 0.0) continue;
                const double y    = Y_flat[o + i];
                const double eta  = theta_slice[i] - bj;
                lp               += y * eta - log1pexp(eta);
                const double resid = y - sigmoid(eta);
                (*grad_nat)[i]      += resid;             // d/d theta_i
                (*grad_nat)[N + j]  -= sigma_b * resid;  // d/d z_b_j (chain: d bj/d zj = sigma_b)
                (*grad_nat)[N + J]  -= zj * resid;       // d/d sigma_b (chain: d bj/d sigma_b = zj)
            }
        }
    } else {
        // No-gradient path (evaluation only).
        for (std::size_t i = 0; i < N; ++i) {
            const double th = theta_slice[i];
            lp += -0.5 * th * th;
        }
        for (std::size_t j = 0; j < J; ++j) {
            const double zj = zb_slice[j];
            lp += -0.5 * zj * zj;
        }
        lp += -0.5 * sigma_b * sigma_b;

        for (std::size_t j = 0; j < J; ++j) {
            const double bj    = sigma_b * zb_slice[j];
            const std::size_t o = j * N;
            for (std::size_t i = 0; i < N; ++i) {
                if (M_flat[o + i] == 0.0) continue;
                const double y   = Y_flat[o + i];
                const double eta = theta_slice[i] - bj;
                lp += y * eta - log1pexp(eta);
            }
        }
    }

    if (!std::isfinite(lp)) {
        return -std::numeric_limits<double>::infinity();
    }
    return lp;
}

} // anonymous namespace

// ============================================================================
//  User-facing class exposed to R.
// ============================================================================

class IRT1PL_joint : public AI4BayesCode::kernel_control_mixin<IRT1PL_joint> {
    friend class AI4BayesCode::kernel_control_mixin<IRT1PL_joint>;
public:
    // theta_init and b_init: an empty vector (the default) stands for zeros
    // of length N = nrow(Y) and J = ncol(Y).
    IRT1PL_joint(const arma::mat& Y,
                   const arma::vec& theta_init = arma::vec(),
                   const arma::vec& b_init = arma::vec(),
                   double sigma_b_init = 1.0,
                   int rng_seed = 1,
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
          impl_(std::make_unique<composite_block>("IRT1PL_joint")),
          keep_history_(keep_history)
    {
        const std::size_t N = Y.n_rows;
        const std::size_t J = Y.n_cols;

        if (N < 1) ai4b::stop("Y must have at least 1 row");
        if (J < 1) ai4b::stop("Y must have at least 1 column");
        // An empty theta_init / b_init (the default) stands for zeros.
        const arma::vec theta0 = theta_init.n_elem ? theta_init
                                                   : arma::vec(N, arma::fill::zeros);
        const arma::vec b0     = b_init.n_elem ? b_init
                                               : arma::vec(J, arma::fill::zeros);
        if (theta0.n_elem != N)
            ai4b::stop("theta_init length must equal nrow(Y)");
        if (b0.n_elem != J)
            ai4b::stop("b_init length must equal ncol(Y)");
        if (sigma_b_init <= 0.0)
            ai4b::stop("sigma_b_init must be > 0");

        // ---- Build Y and observation mask. NaN entries -> missing. -------
        arma::vec Y_clean, M_mask;
        if (const char* err = split_Y_(arma::vectorise(Y), Y_clean, M_mask))
            ai4b::stop(std::string(err));

        // ---- NCR initial values ------------------------------------------
        // z_b_j = b_j / sigma_b_init (standardised initial difficulties).
        arma::vec z_b_init(J);
        for (std::size_t j = 0; j < J; ++j)
            z_b_init[j] = b0[j] / sigma_b_init;

        // ---- shared_data --------------------------------------------------
        impl_->data().set("Y",       Y_clean);
        impl_->data().set("M",       M_mask);
        impl_->data().set("N",       arma::vec{static_cast<double>(N)});
        impl_->data().set("J",       arma::vec{static_cast<double>(J)});
        N_ = N;
        J_ = J;

        // Natural parameters for output.
        impl_->data().set("theta",   theta0);
        impl_->data().set("z_b",     z_b_init);
        impl_->data().set("sigma_b", arma::vec{sigma_b_init});
        // Derived: b = sigma_b * z_b  (kept current by a deterministic
        // refresher declared below; needed by y_rep and cross-validation).
        impl_->data().set("b",       b0);

        // ---- Deterministic refresher: b = sigma_b * z_b ------------------
        // Runs after each joint_nuts_block update (triggered by
        // declare_invalidates on the joint block name), so downstream blocks
        // and generated quantities always read the current b.
        impl_->data().register_refresher(
            "b",
            [J](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const double sigma_b   = d.get("sigma_b")[0];
                const arma::vec& z_b   = d.get("z_b");
                arma::vec b(J);
                for (std::size_t j = 0; j < J; ++j)
                    b[j] = sigma_b * z_b[j];
                return b;
            });

        // ---- Dependency DAG ----------------------------------------------
        // The JOINT block reads Y, M, N, J from data; theta/z_b/sigma_b
        // are INTERNAL to the block. Key under the JOINT BLOCK NAME.
        impl_->data().declare_dependencies(
            "theta_zb_sigma_joint", {"Y", "M", "N", "J"});
        // b is derived from z_b + sigma_b; the joint block invalidates it.
        impl_->data().declare_invalidates(
            "theta_zb_sigma_joint", {"b"});
        // Every set_current call that writes z_b or sigma_b recomputes b.
        impl_->data().declare_refreshed_after_set_current({"b"});

        // ---- Predict DAG + y_rep stochastic refresher --------------------
        // Sub-param names for predict edges (not the block name).
        // The y_rep refresher reads "b" (derived, always current), which
        // transitively depends on z_b and sigma_b.
        impl_->data().declare_predict_edges("theta", {"y_rep"});
        impl_->data().declare_predict_edges("b",     {"y_rep"});

        // ---- Generative-DAG context (VIZ-ONLY). --------------------------
        // sigma_b is the prior parent of z_b (conceptually); b = sigma_b*z_b
        // is the natural-scale item difficulty. theta has N(0,1) hardcoded.
        impl_->data().declare_context_edges("sigma_b", {"b"});
        impl_->data().declare_context_edges("z_b",     {"b"});

        impl_->data().set("y_rep", arma::vec(N * J, arma::fill::zeros));
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [N, J](const AI4BayesCode::shared_data_t& d,
                   std::mt19937_64& rng) {
                const arma::vec& theta = d.get("theta");
                const arma::vec& b     = d.get("b");  // natural-scale b
                std::uniform_real_distribution<double> unif(0.0, 1.0);  // U(0, 1) on [0, 1); E[X] = 0.5
                arma::vec y_rep(N * J);
                // Column-major: y_rep[i + j*N] corresponds to (i, j).
                for (std::size_t j = 0; j < J; ++j) {
                    for (std::size_t i = 0; i < N; ++i) {
                        const double eta = theta[i] - b[j];
                        const double p   = 1.0 / (1.0 + std::exp(-eta));
                        y_rep[i + j * N] = (unif(rng) < p) ? 1.0 : 0.0;
                    }
                }
                return y_rep;
            });

        // ---- ONE joint_nuts_block over (theta, z_b, sigma_b) -------------
        {
            joint_nuts_block_config cfg;
            cfg.name = "theta_zb_sigma_joint";

            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "theta",   N, joint_constraint::REAL     });
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "z_b",     J, joint_constraint::REAL     });
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "sigma_b", 1, joint_constraint::POSITIVE });

            // Concatenated initial value (NATURAL scale):
            // [theta0 (N), z_b_init (J), sigma_b_init (1)].
            arma::vec init_cat(N + J + 1);
            for (std::size_t i = 0; i < N; ++i) init_cat[i]         = theta0[i];
            for (std::size_t j = 0; j < J; ++j) init_cat[N + j]     = z_b_init[j];
            init_cat[N + J] = sigma_b_init;
            cfg.initial_cat = init_cat;

            cfg.log_density_grad = &joint_theta_zb_sigma_log_density;

            // NCR removes the funnel geometry -- diagonal metric is sufficient.
            // More warmup runway than per-param NUTS since dim = N+J+1.
            cfg.use_diagonal_metric  = true;
            cfg.n_warmup_first_call  = 800;

            impl_->add_child(
                std::make_unique<joint_nuts_block>(std::move(cfg)));
        }

        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    // get_current(): the joint slots theta, z_b, sigma_b (natural scale) and
    // the derived natural-scale difficulties b = sigma_b * z_b (read-only).
    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["theta"]   = impl_->data().get("theta");
        out["z_b"]     = impl_->data().get("z_b");
        out["b"]       = impl_->data().get("b");       // derived: sigma_b * z_b
        out["sigma_b"] = impl_->data().get("sigma_b");
        return out;
    }

    // get_current(TRUE) adds the DATA key Y: N x J flattened column-major,
    // the observed 0/1 values and NaN at a missing cell (M == 0), the
    // encoding set_current takes.
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            const arma::vec& Y_clean = impl_->data().get("Y");
            const arma::vec& M_mask  = impl_->data().get("M");
            arma::vec Y_out(Y_clean.n_elem);
            for (arma::uword k = 0; k < Y_clean.n_elem; ++k)
                Y_out[k] = (M_mask[k] != 0.0) ? Y_clean[k] : arma::datum::nan;
            out["Y"] = Y_out;
        }
        return out;
    }

    // The same keys as get_current() (z_b is part of it); kept for callers
    // of the earlier diagnostics accessor.
    AI4BayesCode::state_map get_current_raw() const { return get_current(); }

    void set_current(const AI4BayesCode::state_map& params) {
        // A key outside this list changes nothing and gives one warning.
        ai4b::warn_ignored_set_current_keys("IRT1PL_joint::set_current", params,
            {"theta", "z_b", "sigma_b",   // parameters (joint slots)
             "b",                         // read-only: b = sigma_b * z_b
             "Y"});                       // DATA, constructor name
        auto& jblk = dynamic_cast<joint_nuts_block&>(impl_->child(0));
        const auto end   = params.end();
        const auto it_th = params.find("theta"), it_zb = params.find("z_b"),
                   it_sb = params.find("sigma_b"), it_Y = params.find("Y");

        // Every key is checked before anything is written, so a call that
        // raises changes nothing. b is read-only: whatever its value, it
        // changes nothing (set z_b = b / sigma_b to change b).
        if (it_th != end && it_th->second.n_elem != N_)
            ai4b::stop("IRT1PL_joint::set_current: theta has length %d, "
                       "expected N = %d", static_cast<int>(it_th->second.n_elem),
                       static_cast<int>(N_));
        if (it_zb != end && it_zb->second.n_elem != J_)
            ai4b::stop("IRT1PL_joint::set_current: z_b has length %d, "
                       "expected J = %d", static_cast<int>(it_zb->second.n_elem),
                       static_cast<int>(J_));
        if (it_sb != end && !(it_sb->second.n_elem == 1 && it_sb->second[0] > 0.0))
            ai4b::stop("IRT1PL_joint::set_current: sigma_b must be one "
                       "positive value (got %d value(s))",
                       static_cast<int>(it_sb->second.n_elem));
        arma::vec Y_clean, M_mask;
        if (it_Y != end) {
            if (it_Y->second.n_elem != N_ * J_)
                ai4b::stop("IRT1PL_joint::set_current: Y has %d entries; this "
                           "model fixes N = %d students and J = %d items at "
                           "construction (theta has N and z_b has J entries in "
                           "the joint block), so Y must have N * J = %d entries "
                           "(N x J, column-major). To change N or J, construct "
                           "a new model.", static_cast<int>(it_Y->second.n_elem),
                           static_cast<int>(N_), static_cast<int>(J_),
                           static_cast<int>(N_ * J_));
            if (const char* err = split_Y_(it_Y->second, Y_clean, M_mask))
                ai4b::stop("IRT1PL_joint::set_current: " + std::string(err));
        }

        // Write every copy step() uses: the joint block and shared_data.
        if (it_th != end || it_zb != end || it_sb != end) {
            arma::vec cat_new(N_ + J_ + 1);      // [theta (N), z_b (J), sigma_b]
            cat_new.subvec(0, N_ - 1) =
                (it_th != end ? it_th->second : impl_->data().get("theta"));
            cat_new.subvec(N_, N_ + J_ - 1) =
                (it_zb != end ? it_zb->second : impl_->data().get("z_b"));
            cat_new[N_ + J_] =
                (it_sb != end ? it_sb->second : impl_->data().get("sigma_b"))[0];
            jblk.set_current(cat_new);
            // shared keys = the values the block publishes: a constrained slot round-trips
            // through its transform (exp(log v) can differ from v in the last bit)
            for (const auto& kv : jblk.current_named_outputs()) impl_->data().set(kv.first, kv.second);
            // b = sigma_b * z_b, by the refresher step() uses.
            impl_->data().refresh_derived_for("theta_zb_sigma_joint");
        }
        // Y: the values the log-density uses (0 at a missing cell) and the
        // observation mask M. N and J are unchanged, so nothing is resized.
        if (it_Y != end) {
            impl_->data().set("Y", Y_clean);
            impl_->data().set("M", M_mask);
        }
    }

    // No covariate inputs (no declared data input): a key of new_data is
    // ignored, with one warning, and predict_at returns the
    // posterior-predictive y_rep as an (n_draws or 1) x (N*J) matrix
    // (column-major vectorisation of the N x J response matrix).
    /// One-argument form: predict_at(new_data) = predict_at(new_data, false).
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    /// keep_history = true and last_draw_only = false: one row per stored
    /// draw d, drawn by impl_->predict_at from theta_d and b_d = sigma_b_d *
    /// z_b_d (row d of get_history()). Otherwise one row from the current
    /// state. Every value is drawn with predict_rng_.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data,
            bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        ai4b::warn_ignored_predict_keys("IRT1PL_joint::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());
        AI4BayesCode::history_map out;

        if (!use_history) {
            // The keys the history path installs per draw, at the current
            // state.
            block_context replaced;
            replaced["theta"] = impl_->data().get("theta");
            replaced["b"]     = impl_->data().get("b");
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History mode: theta and b are predict-DAG sources. b is not
        // stored (the joint block stores z_b and sigma_b), so b_d is formed
        // with the formula of the "b" refresher, b_d = sigma_b_d * z_b_d.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& theta_hist   = hist.at("theta");    // n_draws x N
        const arma::mat& zb_hist      = hist.at("z_b");      // n_draws x J
        const arma::mat& sigma_b_hist = hist.at("sigma_b");  // n_draws x 1
        const arma::uword n_draws = theta_hist.n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced;
            replaced["theta"] = theta_hist.row(d).t();
            replaced["b"]     = sigma_b_hist(d, 0) * zb_hist.row(d).t();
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
    // Y (N x J, flattened column-major) -> Y_clean (0 at a missing cell) and
    // the observation mask M (1 = observed, 0 = NaN in Y). Returns the error
    // message when an entry is not 0, 1 or NaN, or no entry is observed;
    // nullptr otherwise.
    static const char* split_Y_(const arma::vec& Y_flat, arma::vec& Y_clean,
                                arma::vec& M_mask) {
        Y_clean.zeros(Y_flat.n_elem);
        M_mask.zeros(Y_flat.n_elem);
        std::size_t n_obs = 0;
        for (arma::uword k = 0; k < Y_flat.n_elem; ++k) {
            const double y = Y_flat[k];
            if (std::isnan(y)) continue;
            if (y != 0.0 && y != 1.0) return "Y must contain only 0, 1, or NA";
            Y_clean[k] = y;
            M_mask[k]  = 1.0;
            ++n_obs;
        }
        return n_obs == 0 ? "Y has no observed entries" : nullptr;
    }

    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    mutable std::mt19937_64          readapt_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    // N students and J items, fixed at construction by Y (the lengths of the
    // theta and z_b slots of the joint block).
    std::size_t                      N_ = 0;
    std::size_t                      J_ = 0;
};

// ============================================================================
//  Rcpp module
// ============================================================================

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(IRT1PL_joint_module) {
    Rcpp::class_<IRT1PL_joint>("IRT1PL_joint")
        .constructor<arma::mat, arma::vec, arma::vec, double, int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::mat, arma::vec, arma::vec, double, int, bool>(
            "NCR version: Y (N x J, NA for missing; DATA), theta_init "
            "(length N, default numeric(0) = zeros), b_init (length J, "
            "default numeric(0) = zeros), sigma_b_init (>0, default 1.0), "
            "rng_seed (default 1), keep_history (default FALSE). "
            "Joint block: (theta, z_b, sigma_b) with b = sigma_b*z_b derived.")
        .method("step", (void (IRT1PL_joint::*)())    &IRT1PL_joint::step, "Run one sweep.")
        .method("step", (void (IRT1PL_joint::*)(int)) &IRT1PL_joint::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(IRT1PL_joint)
        .method("get_current_raw", &IRT1PL_joint::get_current_raw,
                "The same keys as get_current().")
        .method("set_current",     &IRT1PL_joint::set_current,
                "set_current(list(...)): any subset of the parameter keys "
                "theta (length N), z_b (length J) and sigma_b (length 1, > 0); "
                "the read-only key b = sigma_b * z_b, which changes nothing "
                "(set z_b = b / sigma_b to change b); the DATA key Y: N x J "
                "flattened column-major, 0/1 with NA at a missing cell. N and "
                "J are fixed at construction (theta and z_b have N and J "
                "entries): a Y with another number of entries raises; "
                "construct a new model to change them. Any other key is "
                "ignored, with one warning. A value of the wrong length or "
                "support raises and changes nothing; no history row is "
                "added.")
        .method("predict_at",
                (AI4BayesCode::history_map (IRT1PL_joint::*)(const AI4BayesCode::state_map&) const)
                    &IRT1PL_joint::predict_at,
                "predict_at(list()) returns list(y_rep = matrix), Y_ij ~ "
                "Bernoulli(plogis(theta_i - b_j)) for every cell of the N x J "
                "matrix (column-major): keep_history = TRUE, one row per "
                "stored draw; FALSE, one row from the current state. No data "
                "inputs: a key of new_data is ignored, with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (IRT1PL_joint::*)(const AI4BayesCode::state_map&, bool) const)
                    &IRT1PL_joint::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",         &IRT1PL_joint::get_dag)
        .method("get_history",     &IRT1PL_joint::get_history)
        AI4BAYESCODE_BIND_READAPT_NUTS(IRT1PL_joint)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(IRT1PL_joint);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(IRT1PL_joint, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<IRT1PL_joint>(m, "IRT1PL_joint")
        .def(pybind11::init<arma::mat, arma::vec, arma::vec, double, int, bool>(),
             pybind11::arg("Y"),
             pybind11::arg("theta_init")   = arma::vec(),
             pybind11::arg("b_init")       = arma::vec(),
             pybind11::arg("sigma_b_init") = 1.0,
             pybind11::arg("rng_seed")     = 1,
             pybind11::arg("keep_history") = false,
             "NCR Rasch (1PL IRT) model: joint NUTS on (theta, z_b, sigma_b) "
             "with b = sigma_b * z_b reconstructed. theta_init and b_init "
             "default to an empty array, which stands for zeros.")
        .def("step", (void (IRT1PL_joint::*)())    &IRT1PL_joint::step, "Run one sweep.")
        .def("step", (void (IRT1PL_joint::*)(int)) &IRT1PL_joint::step,
             pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(IRT1PL_joint)
        .def("get_current_raw", &IRT1PL_joint::get_current_raw,
             "The same keys as get_current().")
        .def("set_current",     &IRT1PL_joint::set_current,
             pybind11::arg("params"),
             "set_current(params): any subset of theta (length N), z_b "
             "(length J), sigma_b (length 1, > 0); b is read-only (no change); "
             "the DATA key Y: N x J flattened column-major, 0/1 with NaN at a "
             "missing cell, N and J fixed at construction. Any other key is "
             "ignored, with one warning.")
        .def("predict_at",
             (AI4BayesCode::history_map (IRT1PL_joint::*)(const AI4BayesCode::state_map&, bool) const)
                 &IRT1PL_joint::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false,
             "predict_at({}, last_draw_only=False) returns {'y_rep': array}, "
             "one row per stored draw (keep_history=True) or one row from the "
             "current state. No data inputs: a key of new_data is ignored, "
             "with one warning.")
        .def("get_dag",         &IRT1PL_joint::get_dag)
        .def("get_history",     &IRT1PL_joint::get_history)
        AI4BAYESCODE_PYBIND_READAPT_NUTS(IRT1PL_joint)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(IRT1PL_joint);
}
#endif

// ============================================================================
//  Standalone demo (only compiled when NEITHER frontend module is defined).
// ============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
//==============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (pure C++; no Rcpp, no pybind).
//
//  Simulates a 1PL (Rasch) IRT dataset from a KNOWN truth:
//      theta_i ~ N(0,1)            (student abilities, i = 1..N)
//      b_j     = sigma_b * z_b_j   (item difficulties, j = 1..J)
//      Y_ij    ~ Bernoulli(sigmoid(theta_i - b_j))
//  then fits the joint-NUTS NCR sampler and checks posterior-mean recovery of
//  the item difficulties b (identifiable up to the global mean -- abilities and
//  difficulties trade off an overall shift). We therefore compare the CENTERED
//  difficulties (b - mean(b)) against the centered truth, and require the
//  joint-NUTS estimate to beat a naive all-zero baseline.
//==============================================================================
#include <cstdio>

namespace {

// Correlation between two equal-length vectors (used for ability recovery,
// which is only identifiable up to an additive shift).
double corr_vec(const arma::vec& a, const arma::vec& b) {
    const double ma = arma::mean(a), mb = arma::mean(b);
    const arma::vec da = a - ma, db = b - mb;
    const double denom = std::sqrt(arma::dot(da, da) * arma::dot(db, db));
    if (denom <= 0.0) return 0.0;
    return arma::dot(da, db) / denom;
}

} // anonymous namespace

int main() {
    // ---- Simulation truth ----------------------------------------------------
    const std::size_t N         = 200;   // students
    const std::size_t J         = 12;    // items
    const double      sigma_b_t = 1.2;   // item-difficulty scale (truth)

    std::mt19937_64 sim_rng(12345);
    std::normal_distribution<double> rnorm(0.0, 1.0);        // N(mean 0, SD 1), SD not variance; E[X] = 0
    std::uniform_real_distribution<double> runif(0.0, 1.0);  // U(0, 1) on [0, 1); E[X] = 0.5

    arma::vec theta_true(N);
    for (std::size_t i = 0; i < N; ++i) theta_true[i] = rnorm(sim_rng);

    // b_j = sigma_b * z_b_j, z_b_j ~ N(0,1).
    arma::vec b_true(J);
    for (std::size_t j = 0; j < J; ++j) b_true[j] = sigma_b_t * rnorm(sim_rng);

    // Simulate the response matrix.
    arma::mat Y(N, J);
    for (std::size_t j = 0; j < J; ++j) {
        for (std::size_t i = 0; i < N; ++i) {
            const double eta = theta_true[i] - b_true[j];
            const double p   = 1.0 / (1.0 + std::exp(-eta));
            Y(i, j) = (runif(sim_rng) < p) ? 1.0 : 0.0;
        }
    }

    // ---- Inits (deliberately NOT the truth) ---------------------------------
    arma::vec theta_init(N, arma::fill::zeros);
    arma::vec b_init(J, arma::fill::zeros);
    const double sigma_b_init = 1.0;

    // ---- Fit -----------------------------------------------------------------
    IRT1PL_joint model(Y, theta_init, b_init, sigma_b_init,
                       /*rng_seed=*/7, /*keep_history=*/false);
    model.step(800);   // additional warmup beyond the block's first-call warmup

    const int M = 1500;
    arma::vec b_sum(J, arma::fill::zeros);
    arma::vec theta_sum(N, arma::fill::zeros);
    double    sigma_b_sum = 0.0;
    for (int s = 0; s < M; ++s) {
        model.step(1);
        const auto cur = model.get_current();
        b_sum       += cur.at("b");
        theta_sum   += cur.at("theta");
        sigma_b_sum += cur.at("sigma_b")[0];
    }
    const arma::vec b_hat     = b_sum / static_cast<double>(M);
    const arma::vec theta_hat = theta_sum / static_cast<double>(M);
    const double    sigma_b_hat = sigma_b_sum / static_cast<double>(M);

    // ---- Scoring -------------------------------------------------------------
    // Difficulties are identifiable only up to a global additive shift
    // (theta_i - b_j is invariant under theta+=c, b+=c). Compare CENTERED.
    const arma::vec b_true_c = b_true - arma::mean(b_true);
    const arma::vec b_hat_c  = b_hat  - arma::mean(b_hat);

    double rmse_fit = 0.0, rmse_naive = 0.0;
    for (std::size_t j = 0; j < J; ++j) {
        rmse_fit   += (b_hat_c[j]  - b_true_c[j]) * (b_hat_c[j]  - b_true_c[j]);
        rmse_naive +=  b_true_c[j] * b_true_c[j];   // naive: all difficulties = 0
    }
    rmse_fit   = std::sqrt(rmse_fit   / static_cast<double>(J));
    rmse_naive = std::sqrt(rmse_naive / static_cast<double>(J));

    const double theta_corr = corr_vec(theta_hat, theta_true);

    std::printf("IRT1PL_joint demo (N=%zu students, J=%zu items)\n", N, J);
    std::printf("  item difficulty b:  RMSE(fit)=%.3f  RMSE(naive 0)=%.3f"
                "  (centered)\n", rmse_fit, rmse_naive);
    std::printf("  ability theta:      corr(theta_hat, theta_true)=%.3f\n",
                theta_corr);
    std::printf("  sigma_b:            est=%.3f  (truth %.2f)\n",
                sigma_b_hat, sigma_b_t);

    // PASS: joint-NUTS materially beats the naive baseline on difficulty
    // recovery AND abilities are well-correlated with truth.
    const bool ok = (rmse_fit < 0.5 * rmse_naive) &&
                    (theta_corr > 0.7);
    std::printf("%s\n",
        ok ? "[demo PASS] joint-NUTS NCR recovers item difficulties & abilities"
           : "[demo FAIL]");
    return ok ? 0 : 1;
}
#endif
