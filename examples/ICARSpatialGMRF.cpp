// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  ICARSpatialGMRF.cpp
//
//  Intrinsic conditional autoregressive (ICAR) spatial model. The three scalar
//  hyperparameters (Intercept, tau, sigma) are sampled together by one
//  joint_nuts_block; the spatial field phi is sampled by gmrf_precision_block
//  (Rue 2001 direct draw with a hard sum-to-zero constraint).
//
//  Model (identical to ICARSpatialGMRF.cpp)
//  ----------------------------------------
//      y_t       ~ N(Intercept + phi_{node_idx[t]}, sigma)  t = 1..T
//      phi       ~ ICAR(tau) with sum(phi) = 0
//      Intercept ~ N(0, 100)                    // sd = 10, var = 100*100? No: N(0, 10^2) so var=100
//      tau       ~ Gamma(shape = 2, rate = 2)
//      sigma     ~ Half-Normal(0, sd(y))        // Gelman 2006 weakly-informative
//
//  JOINT natural-scale log-density over [Intercept, tau, sigma] (each term
//  exactly ONCE; the SSR term was shared between the Intercept and sigma
//  conditionals in the original -- here it appears once as the full likelihood):
//
//    log p(Intercept, tau, sigma | y, phi) =
//        - T log σ  - SSR / (2 σ²)              # Gaussian likelihood
//      - Intercept² / (2 * 100)                  # N(0, 10²) prior on Intercept
//      + (a - 1) log τ - b τ                     # Gamma(2, 2) prior on tau
//      + (N-1)/2 log τ - τ/2 φᵀRφ               # ICAR normalizer + quadratic
//      - σ² / (2 σ_prior_var)                    # Half-Normal(0, sigma_prior_sd)
//
//  NOTE on the Intercept prior variance:
//    The original says "N(0, 100)" with sd=10, so var = 10^2 = 100.
//    intercept_natural_log_density uses constexpr double intercept_var = 100.0,
//    confirming var = 100, i.e. the full prior term is -Intercept^2 / 200 (= -Intercept^2 / (2*100)).
//
//  Gradients (natural scale):
//    d/d Intercept = sum_resid / σ² - Intercept / 100
//    d/d tau       = (a-1)/τ - b + (N-1)/(2τ) - φᵀRφ/2
//    d/d sigma     = -T/σ + SSR/σ³ - σ/σ_prior_var
//
//  Block decomposition
//  -------------------
//      phi             : gmrf_precision_block (Rue 2001 direct draw, sum-to-zero)
//      (Intercept, tau, sigma) : ONE joint_nuts_block
//                        sub_params = [{ "Intercept", 1, REAL },
//                                      { "tau",       1, POSITIVE },
//                                      { "sigma",     1, POSITIVE }]
//
//  Posterior predictive (predict_at)
//  ---------------------------------
//      y_rep_t ~ N(Intercept + phi_{node_idx[t]}, sigma²),  t = 1..T,
//  the observation equation at the training node_idx; every value is drawn
//  with predict_rng_ by the stochastic refresher of "y_rep" (predict edges
//  Intercept, phi, sigma, node_idx -> y_rep). keep_history = TRUE: one row
//  per stored draw d, from Intercept_d and sigma_d of the joint block and
//  phi_d of the GMRF block (row d of get_history()$Intercept, $sigma, $phi).
//  keep_history = FALSE, or last_draw_only = TRUE: one row, from the current
//  state. The model has no data inputs: predict_at() takes an empty map/list,
//  and a key of new_data is ignored, with one warning.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("ICARSpatialGMRF")
//   P<-5; N<-P*P; cc<-(0:(N-1))%%P; rr<-(0:(N-1))%/%P                   # 5x5 lattice, N=25 nodes
//   ei<-c((1:N)[cc<P-1], (1:N)[rr<P-1]); ej<-c((1:N)[cc<P-1]+1, (1:N)[rr<P-1]+P)  # grid edges (1-based)
//   x<-cc/(P-1); yy<-rr/(P-1); phi<-2*sin(pi*x)*sin(pi*yy)+(x-0.5); phi<-phi-mean(phi)  # sum-to-zero field
//   node<-rep(1:N, each=5L)                                             # 5 replicate obs/node -> identifies sigma
//   set.seed(20260621); y<-4.0+phi[node]+rnorm(N*5L,0,0.5)             # Intercept=4, sigma=0.5
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(ICARSpatialGMRF, y = y, node_idx_1based = node, N_nodes = N,
//                          edges_i_1based = ei, edges_j_1based = ej,
//                          rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]             # prediction in the first chain
//   yrep <- predict(run)$y_rep    # posterior predictive y_rep_t ~ N(Intercept + phi[node_t], sigma^2):
//                                 # 8000 x 125, one row per kept draw of the 4 chains
//   mean(apply(yrep, 1, var) >= var(y))            # posterior predictive p-value of var(y)
//   ai4bayescode_close_models(run)                 # stop the worker processes
//   # ---- Advanced: stateful single-chain control ----
//   m<-new(ICARSpatialGMRF, y = y, node_idx_1based = node, N_nodes = N,
//          edges_i_1based = ei, edges_j_1based = ej, rng_seed = 7L, keep_history = TRUE)
//   m$step(2500); str(m$get_current())
//   dim(m$predict_at(list())$y_rep)                # 2500 x 125: one row per stored draw
// @example:python
//   import numpy as np, AI4BayesCode
//   P = 5; N = P*P
//   cc = np.arange(N) % P; rr = np.arange(N) // P                       # 5x5 lattice, N=25 nodes
//   ei = np.concatenate([np.where(cc < P-1)[0] + 1, np.where(rr < P-1)[0] + 1])           # grid edges (1-based)
//   ej = np.concatenate([np.where(cc < P-1)[0] + 2, np.where(rr < P-1)[0] + 1 + P])
//   x = cc/(P-1); yy = rr/(P-1); phi = 2*np.sin(np.pi*x)*np.sin(np.pi*yy) + (x-0.5)
//   phi = phi - phi.mean()                                              # sum-to-zero field
//   node = np.repeat(np.arange(1, N+1), 5)                              # 5 replicate obs/node -> identifies sigma
//   rng = np.random.default_rng(20260621)
//   y = 4.0 + phi[node-1] + rng.normal(0.0, 0.5, N*5)                   # Intercept=4, sigma=0.5
//   Mod = AI4BayesCode.example("ICARSpatialGMRF")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.ICARSpatialGMRF(y, node.astype(float), N_nodes=N,
//                                        edges_i_1based=ei.astype(float),
//                                        edges_j_1based=ej.astype(float),
//                                        rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                             # prediction in the first chain
//   yrep = AI4BayesCode.predict(chains)["y_rep"]   # posterior predictive y_rep:
//                                                  # (8000, 125), one row per kept draw
//   print((yrep.var(axis=1, ddof=1) >= y.var(ddof=1)).mean())   # predictive p-value of var(y)
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.ICARSpatialGMRF(y, node.astype(float), N_nodes=N,          # indices NUMERIC (no arma::ivec caster)
//                           edges_i_1based=ei.astype(float), edges_j_1based=ej.astype(float),
//                           rng_seed=7, keep_history=True)
//   m.step(2500); print(m.get_current())                               # Intercept~4, sigma~0.5
//   print(m.predict_at({})["y_rep"].shape)     # (2500, 125): one row per stored draw
// @example:end

// [[Rcpp::depends(RcppArmadillo)]]

#ifndef MCMC_ENABLE_ARMA_WRAPPERS
# define MCMC_ENABLE_ARMA_WRAPPERS
#endif
#ifndef ARMA_DONT_USE_WRAPPER
# define ARMA_DONT_USE_WRAPPER
#endif

#ifdef AI4BAYESCODE_RCPP_MODULE
#include <RcppArmadillo.h>
#else
#include <armadillo>
#endif

#include "AI4BayesCode/block_sampler.hpp"
#include "AI4BayesCode/backend_neutral.hpp"
#include "AI4BayesCode/shared_data.hpp"
#include "AI4BayesCode/composite_block.hpp"
#include "AI4BayesCode/constraints.hpp"
#include "AI4BayesCode/joint_nuts_block.hpp"
#include "AI4BayesCode/gmrf_precision_block.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::joint_nuts_block;
using AI4BayesCode::joint_nuts_block_config;
using AI4BayesCode::joint_nuts_sub_param;
using AI4BayesCode::joint_constraint;
using AI4BayesCode::gmrf_precision_block;
using AI4BayesCode::gmrf_precision_block_config;
namespace constraints = AI4BayesCode::constraints;

namespace {

// ----------------------------------------------------------------------------
//  Helper: build the (improper) graph Laplacian R = D - W.
//  (Identical to ICARSpatialGMRF.cpp; duplicated to keep files self-contained.)
// ----------------------------------------------------------------------------
arma::sp_mat
build_graph_laplacian(std::size_t N,
                       const arma::vec& edge_i,
                       const arma::vec& edge_j) {
    arma::sp_mat L(N, N);
    arma::vec    deg(N, arma::fill::zeros);
    const std::size_t E = edge_i.n_elem;
    for (std::size_t e = 0; e < E; ++e) {
        const std::size_t i = static_cast<std::size_t>(edge_i[e]);
        const std::size_t j = static_cast<std::size_t>(edge_j[e]);
        L(i, j) = -1.0;
        L(j, i) = -1.0;
        deg[i] += 1.0;
        deg[j] += 1.0;
    }
    for (std::size_t k = 0; k < N; ++k) L(k, k) = deg[k];
    return L;
}

// ----------------------------------------------------------------------------
//  Helper: phi^T R phi = Σ_{(i,j) ∈ E} (phi_i - phi_j)²  (Rue 2001 eq. 1)
// ----------------------------------------------------------------------------
double
phi_R_phi(const arma::vec& phi,
          const arma::vec& edge_i,
          const arma::vec& edge_j) {
    double s = 0.0;
    const std::size_t E = edge_i.n_elem;
    for (std::size_t e = 0; e < E; ++e) {
        const std::size_t i = static_cast<std::size_t>(edge_i[e]);
        const std::size_t j = static_cast<std::size_t>(edge_j[e]);
        const double d = phi[i] - phi[j];
        s += d * d;
    }
    return s;
}

// ----------------------------------------------------------------------------
//  Joint natural-scale log-density of (Intercept, tau, sigma) given y, phi.
//
//  theta_cat layout (NATURAL scale):
//      theta_cat[0] = Intercept  (real)
//      theta_cat[1] = tau        (positive)
//      theta_cat[2] = sigma      (positive)
//
//  joint_nuts_block handles Jacobians internally; this function must NOT
//  include them (exactly as the single-block versions do not include them).
//
//  Every model term appears EXACTLY ONCE:
//    - Gaussian likelihood:          -T log σ  - SSR/(2σ²)
//    - Intercept N(0, 100) prior:    -Intercept²/200
//    - tau Gamma(2,2) prior:         (a-1) log τ - b τ
//    - ICAR normalizer + quadratic:  (N-1)/2 log τ  - τ/2 φᵀRφ
//    - sigma Half-Normal prior:      -σ²/(2 σ_prior_var)
//
//  The SSR was shared between the two original conditionals; here it appears
//  only once inside the likelihood term.
// ----------------------------------------------------------------------------
double
icar_joint_log_density(const arma::vec& theta_cat,
                       const block_context& ctx,
                       arma::vec* grad_nat) {
    // Slice the concatenated natural-scale vector.
    const double Intercept = theta_cat[0];
    const double tau       = theta_cat[1];
    const double sigma     = theta_cat[2];

    // Guard: positivity of tau and sigma (joint_nuts_block enforces these
    // via its POSITIVE sub-param transforms, but be explicit for safety).
    if (tau <= 0.0 || sigma <= 0.0) {
        if (grad_nat) grad_nat->set_size(3);
        return -std::numeric_limits<double>::infinity();
    }

    // Read TRUE external data from ctx. phi, y, node_idx come from data(),
    // written by the gmrf_precision_block each step. Intercept, tau, sigma
    // are NOT read from ctx -- they come from the concatenated vector above.
    const arma::vec& y              = ctx.at("y");
    const arma::vec& node_idx       = ctx.at("node_idx");
    const arma::vec& phi            = ctx.at("phi");
    const arma::vec& edge_i         = ctx.at("edge_i");
    const arma::vec& edge_j         = ctx.at("edge_j");
    const double     sigma_prior_sd = ctx.at("sigma_prior_sd")[0];
    const std::size_t N             = static_cast<std::size_t>(ctx.at("N")[0]);
    const std::size_t T             = y.n_elem;

    // Pre-compute quantities needed for lp and gradients.
    const double sigma2         = sigma * sigma;
    const double sigma3         = sigma2 * sigma;
    const double sigma_prior_var = sigma_prior_sd * sigma_prior_sd;
    const double Td             = static_cast<double>(T);
    const double Nd             = static_cast<double>(N);
    const double n_minus_1      = Nd - 1.0;

    // SSR and sum_resid (for grad wrt Intercept).
    double SSR       = 0.0;
    double sum_resid = 0.0;
    for (std::size_t t = 0; t < T; ++t) {
        const std::size_t k = static_cast<std::size_t>(node_idx[t]);
        const double r = y[t] - Intercept - phi[k];
        SSR       += r * r;
        sum_resid += r;
    }

    // phi^T R phi (needed by tau terms).
    const double pair_sum_sq = phi_R_phi(phi, edge_i, edge_j);

    // ---- Gamma(2,2) hyperparams -----------------------------------------
    constexpr double a_gamma = 2.0;
    constexpr double b_gamma = 2.0;

    // ---- Intercept prior variance ----------------------------------------
    constexpr double intercept_var = 100.0;  // N(0, 10^2): var = 100

    // ---- Assemble log p ---------------------------------------------------
    const double log_tau   = std::log(tau);
    const double log_sigma = std::log(sigma);

    const double lp =
        // Gaussian likelihood (full, including log σ term)
        - Td * log_sigma
        - 0.5 * SSR / sigma2
        // Intercept prior N(0, 100)
        - 0.5 * Intercept * Intercept / intercept_var
        // tau Gamma(2,2) prior
        + (a_gamma - 1.0) * log_tau - b_gamma * tau
        // ICAR normalizer + quadratic: p(phi|tau) normalizer contribution
        + 0.5 * n_minus_1 * log_tau
        - 0.5 * tau * pair_sum_sq
        // sigma Half-Normal prior
        - 0.5 * sigma2 / sigma_prior_var;

    if (grad_nat) {
        grad_nat->set_size(3);
        // d/d Intercept: likelihood contributes sum_resid/σ², prior contributes -Intercept/intercept_var
        (*grad_nat)[0] = sum_resid / sigma2 - Intercept / intercept_var;
        // d/d tau: Gamma prior + ICAR terms
        (*grad_nat)[1] = (a_gamma - 1.0) / tau - b_gamma
                          + 0.5 * n_minus_1 / tau
                          - 0.5 * pair_sum_sq;
        // d/d sigma: likelihood -T/σ + SSR/σ³, Half-Normal prior -σ/σ_prior_var
        (*grad_nat)[2] = -Td / sigma + SSR / sigma3 - sigma / sigma_prior_var;
    }

    return lp;
}

}  // anonymous namespace

class ICARSpatialGMRF : public AI4BayesCode::kernel_control_mixin<ICARSpatialGMRF> {
    friend class AI4BayesCode::kernel_control_mixin<ICARSpatialGMRF>;
public:
    ICARSpatialGMRF(const arma::vec& y,
                         const arma::vec& node_idx_1based,   // 1-based node index
                                                             // per obs; passed as
                                                             // NUMERIC so both the
                                                             // R-list and Python-dict
                                                             // backend casters apply
                                                             // (no arma::ivec caster
                                                             // exists in pybind_casters)
                         int N_nodes,
                         const arma::vec& edges_i_1based,    // 1-based edge endpoints
                         const arma::vec& edges_j_1based,    // (numeric; see above)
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
          impl_(std::make_unique<composite_block>("ICARSpatialGMRF")),
          keep_history_(keep_history)
    {
        const std::size_t T = y.n_elem;
        const std::size_t N = static_cast<std::size_t>(N_nodes);
        const std::size_t E = edges_i_1based.n_elem;
        if (edges_j_1based.n_elem != E) {
            ai4b::stop("edges_i and edges_j must have the same length");
        }
        if (N < 2) ai4b::stop("N_nodes must be >= 2");
        if (E < 1) ai4b::stop("E must be >= 1");
        if (node_idx_1based.n_elem != T) {
            ai4b::stop("node_idx must have same length as y");
        }

        // Convert 1-based -> 0-based. Indices arrive as NUMERIC (double); round
        // to the nearest integer before subtracting 1 (cf. HierarchicalLM_joint).
        arma::vec node_idx(T);
        for (std::size_t t = 0; t < T; ++t) {
            const int k = static_cast<int>(std::llround(node_idx_1based[t])) - 1;
            if (k < 0 || k >= static_cast<int>(N)) {
                ai4b::stop("node_idx entries must be in 1..N_nodes");
            }
            node_idx[t] = static_cast<double>(k);
        }
        arma::vec edge_i(E), edge_j(E);
        for (std::size_t e = 0; e < E; ++e) {
            const int i0 = static_cast<int>(std::llround(edges_i_1based[e])) - 1;
            const int j0 = static_cast<int>(std::llround(edges_j_1based[e])) - 1;
            if (i0 < 0 || j0 < 0 ||
                i0 >= static_cast<int>(N) || j0 >= static_cast<int>(N)) {
                ai4b::stop("edge endpoints must be in 1..N_nodes");
            }
            edge_i[e] = static_cast<double>(i0);
            edge_j[e] = static_cast<double>(j0);
        }

        // Build R once (the graph is STRUCTURE). The per-node observation
        // counts are computed from node_idx inside Q_fn (below).
        R_           = build_graph_laplacian(N, edge_i, edge_j);
        N_ = N;
        T_ = T;

        const double y_sd           = arma::stddev(y);
        const double sigma_prior_sd = (y_sd > 0.0) ? y_sd : 1.0;

        // Initial values (natural scale).
        const double Intercept_init = arma::mean(y);
        const double tau_init       = 1.0;
        const double sigma_init     = sigma_prior_sd;

        // ---- shared_data ---------------------------------------------------
        impl_->data().set("y",              y);
        impl_->data().set("node_idx",       node_idx);
        impl_->data().set("edge_i",         edge_i);
        impl_->data().set("edge_j",         edge_j);
        impl_->data().set("N",              arma::vec{static_cast<double>(N)});
        impl_->data().set("T",              arma::vec{static_cast<double>(T)});
        impl_->data().set("E",              arma::vec{static_cast<double>(E)});
        impl_->data().set("sigma_prior_sd", arma::vec{sigma_prior_sd});
        // Sub-param slots: joint_nuts_block writes back under these names.
        impl_->data().set("Intercept", arma::vec{Intercept_init});
        impl_->data().set("tau",       arma::vec{tau_init});
        impl_->data().set("sigma",     arma::vec{sigma_init});
        impl_->data().set("phi",       arma::vec(N, arma::fill::zeros));

        // ---- Gibbs DAG declarations ----------------------------------------
        // phi's dependencies (for gmrf_precision_block): it reads y, node_idx,
        // Intercept, tau, sigma from shared_data.
        impl_->data().declare_dependencies(
            "phi", {"y", "node_idx", "Intercept", "tau", "sigma"});
        // Joint block's dependencies are keyed under the JOINT BLOCK NAME.
        // They are the union of what Intercept, tau, sigma individually need
        // from data(), MINUS the cross-reads of each other (those are now
        // internal to the joint block's concatenated vector):
        //   - Intercept needs: y, node_idx, phi  (sigma read from cat)
        //   - tau needs: phi, edge_i, edge_j, N  (no y, sigma)
        //   - sigma needs: y, node_idx, phi       (Intercept read from cat)
        //   Union external: y, node_idx, phi, edge_i, edge_j, N, sigma_prior_sd
        impl_->data().declare_dependencies(
            "params_joint",
            {"y", "node_idx", "phi", "edge_i", "edge_j", "N", "sigma_prior_sd"});

        // ---- posterior predictive y_rep_t ~ N(Intercept + phi[node_idx[t]],
        //      sigma²) --------------------------------------------------------
        // This refresher is called only by predict_at(). Intercept, phi and
        // sigma come from predict_at's scratch copy of the shared data: the
        // current state, or the values of a stored draw.
        impl_->data().set("y_rep", arma::vec(T, arma::fill::zeros));
        impl_->data().declare_predict_edges("Intercept", {"y_rep"});
        impl_->data().declare_predict_edges("phi",       {"y_rep"});
        impl_->data().declare_predict_edges("sigma",     {"y_rep"});
        impl_->data().declare_predict_edges("node_idx",  {"y_rep"});
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d, std::mt19937_64& rng) {
                const arma::vec& node_idx  = d.get("node_idx");   // 0-based
                const arma::vec& phi       = d.get("phi");
                const double     Intercept = d.get("Intercept")[0];
                const double     sigma     = d.get("sigma")[0];
                std::normal_distribution<double> nd(0.0, 1.0);  // N(mean 0, SD 1), SD not variance; E[X] = 0
                arma::vec y_rep(node_idx.n_elem);
                for (std::size_t t = 0; t < node_idx.n_elem; ++t) {
                    const std::size_t k = static_cast<std::size_t>(node_idx[t]);
                    y_rep[t] = Intercept + phi[k] + sigma * nd(rng);
                }
                return y_rep;
            });

        // ---- gmrf_precision_block for phi ----------------------------------
        // R (STRUCTURE: fixed by the graph) is captured by copy to avoid
        // lifetime issues. The observation count of each node is computed
        // from node_idx in the block's context at every call, so a node_idx
        // written by set_current enters Q.
        const arma::sp_mat R_copy      = R_;
        const std::size_t  N_cap       = N_;

        // Sampling note: phi is sampled centred (phi | tau ~ ICAR(tau)): the
        // GMRF block draws phi exactly from its Gaussian full conditional,
        // and each node carries several observations (5 per node in the
        // @example blocks), so the data determine each phi_k directly.
        gmrf_precision_block_config gmrf_cfg;
        gmrf_cfg.name = "phi";
        gmrf_cfg.n    = N_;
        gmrf_cfg.Q_fn =
            [R_copy, N_cap](const block_context& ctx2)
            -> arma::sp_mat {
                const double tau2    = ctx2.at("tau")[0];
                const double sigma2v = ctx2.at("sigma")[0];
                const double s2      = sigma2v * sigma2v;
                const arma::vec& node_idx_v = ctx2.at("node_idx");   // 0-based
                arma::vec counts(N_cap, arma::fill::zeros);
                for (std::size_t t = 0; t < node_idx_v.n_elem; ++t)
                    counts[static_cast<std::size_t>(node_idx_v[t])] += 1.0;
                arma::sp_mat Q = tau2 * R_copy;
                for (std::size_t i = 0; i < N_cap; ++i) {
                    Q(i, i) += counts[i] / s2;
                }
                return Q;
            };
        gmrf_cfg.b_fn =
            [N_cap](const block_context& ctx2) -> arma::vec {
                const arma::vec& y_v        = ctx2.at("y");
                const arma::vec& node_idx_v = ctx2.at("node_idx");
                const double     Intercept2 = ctx2.at("Intercept")[0];
                const double     sigma2v    = ctx2.at("sigma")[0];
                const double     s2         = sigma2v * sigma2v;
                arma::vec b(N_cap, arma::fill::zeros);
                const std::size_t T_loc = y_v.n_elem;
                for (std::size_t t = 0; t < T_loc; ++t) {
                    const std::size_t k =
                        static_cast<std::size_t>(node_idx_v[t]);
                    b[k] += (y_v[t] - Intercept2) / s2;
                }
                return b;
            };
        gmrf_cfg.sum_to_zero = true;
        impl_->add_child(
            std::make_unique<gmrf_precision_block>(std::move(gmrf_cfg)));

        // ---- ONE joint_nuts_block over (Intercept, tau, sigma) ------------
        {
            joint_nuts_block_config cfg;
            cfg.name = "params_joint";
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "Intercept", 1, joint_constraint::REAL });
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "tau",       1, joint_constraint::POSITIVE });
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "sigma",     1, joint_constraint::POSITIVE });
            // initial_cat is NATURAL-scale: [Intercept_init, tau_init, sigma_init].
            cfg.initial_cat = arma::vec{ Intercept_init, tau_init, sigma_init };
            cfg.log_density_grad = &icar_joint_log_density;
            // Intercept is real-valued (could be e.g. 0), tau and sigma are
            // positive with different scales. use_diagonal_metric is required
            // for faithfulness across sub-params with very different variances.
            cfg.use_diagonal_metric = true;
            // Give the joint block adequate warmup runway (3 params).
            cfg.n_warmup_first_call = 800;
            impl_->add_child(std::make_unique<joint_nuts_block>(std::move(cfg)));
        }

        if (keep_history_) impl_->set_keep_history(true);
    }

    // ---- Canonical 6-method R interface --------------------------------

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        if (n_steps < 0) ai4b::stop("n_steps must be >= 0");
        // node_idx_1based may be written alone with a new number of
        // observations T; y has to follow with the same T before a sweep.
        const std::size_t T_node = impl_->data().get("node_idx").n_elem;
        const std::size_t T_y    = impl_->data().get("y").n_elem;
        if (T_node != T_y)
            ai4b::stop("ICARSpatialGMRF::step: node_idx_1based has %d entries "
                       "and y has length %d; write the other key with the same "
                       "number of observations first", static_cast<int>(T_node),
                       static_cast<int>(T_y));
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["Intercept"] = impl_->data().get("Intercept");   // length-1 vec
        out["tau"]       = impl_->data().get("tau");          // length-1 vec
        out["sigma"]     = impl_->data().get("sigma");        // length-1 vec
        out["phi"]       = impl_->data().get("phi");          // length-N vec
        return out;
    }

    // get_current(TRUE) adds the DATA keys under their constructor names:
    // y (length T) and node_idx_1based (length T, 1-based, as passed to the
    // constructor or set_current).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["y"]               = impl_->data().get("y");
            out["node_idx_1based"] = impl_->data().get("node_idx") + 1.0;
        }
        return out;
    }

    void set_current(const AI4BayesCode::state_map& params) {
        // A key outside this list (a typo, the STRUCTURE arguments N_nodes,
        // edges_i_1based, edges_j_1based) changes nothing and gives one
        // warning.
        ai4b::warn_ignored_set_current_keys("ICARSpatialGMRF::set_current", params,
            {"Intercept", "tau", "sigma", "phi",   // parameters
             "y", "node_idx_1based"});             // DATA, constructor names
        // The joint block is child(1); the gmrf block is child(0).
        auto& jblk = dynamic_cast<joint_nuts_block&>(impl_->child(1));
        const auto end   = params.end();
        const auto it_I  = params.find("Intercept"), it_tau = params.find("tau"),
                   it_s  = params.find("sigma"),     it_phi = params.find("phi"),
                   it_y  = params.find("y"),         it_nd  = params.find("node_idx_1based");

        // Every key is checked before anything is written, so a call that
        // raises leaves the state unchanged.
        if (it_I != end && it_I->second.n_elem != 1)
            ai4b::stop("ICARSpatialGMRF::set_current: Intercept has length %d, "
                       "expected 1", static_cast<int>(it_I->second.n_elem));
        if (it_tau != end && !(it_tau->second.n_elem == 1 && it_tau->second[0] > 0.0))
            ai4b::stop("ICARSpatialGMRF::set_current: tau must be one positive "
                       "value (got %d value(s))", static_cast<int>(it_tau->second.n_elem));
        if (it_s != end && !(it_s->second.n_elem == 1 && it_s->second[0] > 0.0))
            ai4b::stop("ICARSpatialGMRF::set_current: sigma must be one positive "
                       "value (got %d value(s))", static_cast<int>(it_s->second.n_elem));
        if (it_phi != end && it_phi->second.n_elem != N_)
            ai4b::stop("ICARSpatialGMRF::set_current: phi has length %d, expected "
                       "N_nodes = %d", static_cast<int>(it_phi->second.n_elem),
                       static_cast<int>(N_));
        // node_idx_1based leads the number of observations T: written alone
        // it may change T (y then follows with that T); y written alone has
        // the current T.
        std::size_t T_new = T_;
        arma::vec node_new;
        if (it_nd != end) {
            const arma::vec& v = it_nd->second;
            if (v.n_elem == 0)
                ai4b::stop("ICARSpatialGMRF::set_current: node_idx_1based is empty");
            node_new.set_size(v.n_elem);
            for (std::size_t t = 0; t < v.n_elem; ++t) {
                const double k = std::round(v[t]) - 1.0;   // the constructor's rounding
                if (!(k >= 0.0 && k < static_cast<double>(N_)))
                    ai4b::stop("ICARSpatialGMRF::set_current: node_idx_1based[%d] "
                               "= %g is not in 1..N_nodes = %d", static_cast<int>(t + 1),
                               v[t], static_cast<int>(N_));
                node_new[t] = k;
            }
            T_new = v.n_elem;
        }
        if (it_y != end && it_y->second.n_elem != T_new)
            ai4b::stop("ICARSpatialGMRF::set_current: y has length %d, expected "
                       "T = %d (the length of node_idx_1based)",
                       static_cast<int>(it_y->second.n_elem), static_cast<int>(T_new));

        // Write every copy step() uses.
        if (it_I != end || it_tau != end || it_s != end) {
            arma::vec cat_new(3);                           // [Intercept, tau, sigma]
            cat_new[0] = (it_I   != end ? it_I->second   : impl_->data().get("Intercept"))[0];
            cat_new[1] = (it_tau != end ? it_tau->second : impl_->data().get("tau"))[0];
            cat_new[2] = (it_s   != end ? it_s->second   : impl_->data().get("sigma"))[0];
            jblk.set_current(cat_new);
            // shared keys = the values the block publishes: a constrained slot round-trips
            // through its transform (exp(log v) can differ from v in the last bit)
            for (const auto& kv : jblk.current_named_outputs()) impl_->data().set(kv.first, kv.second);
        }
        if (it_phi != end) {
            const arma::vec& v = it_phi->second;
            impl_->data().set("phi", v);
            auto* blk = dynamic_cast<gmrf_precision_block*>(&impl_->child(0));
            if (blk) blk->set_current(v);
        }
        // node_idx (0-based) is a context key of both blocks and an input of
        // the y_rep refresher; the per-node counts in Q are computed from it.
        if (it_nd != end) {
            impl_->data().set("node_idx", node_new);
            if (T_new != T_) {
                impl_->data().set("T",     arma::vec{static_cast<double>(T_new)});
                impl_->data().set("y_rep", arma::vec(T_new, arma::fill::zeros));
                if (keep_history_) clear_history();   // the mixin's
                T_ = T_new;
            }
        }
        if (it_y != end) impl_->data().set("y", it_y->second);
    }

    /// Posterior predictive y_rep at the current node_idx. One-argument
    /// form: predict_at(new_data, false).
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    /// keep_history = true and last_draw_only = false: y_rep with one row per
    /// stored draw d, y_rep[d, t] ~ N(Intercept_d + phi_d[node_idx[t]],
    /// sigma_d²) with Intercept_d, sigma_d, phi_d the values of draw d (row d
    /// of get_history()$Intercept, $sigma, $phi). Otherwise one row, drawn
    /// from the current state. Every value is drawn with predict_rng_. The
    /// model has no data inputs: a key of new_data is ignored, with one
    /// warning.
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data,
                                         bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        ai4b::warn_ignored_predict_keys("ICARSpatialGMRF::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());
        AI4BayesCode::history_map out;

        if (!use_history) {
            // The keys the history path installs per draw, at the current
            // state.
            block_context replaced;
            replaced["Intercept"] = impl_->data().get("Intercept");
            replaced["sigma"]     = impl_->data().get("sigma");
            replaced["phi"]       = impl_->data().get("phi");
            const block_context result = impl_->predict_at(replaced, predict_rng_);
            for (const auto& kv : result)
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History mode: the values of each stored draw replace Intercept,
        // sigma (sub-parameters of the joint block) and phi (the GMRF block)
        // in predict_at's scratch copy of the shared data.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& I_hist   = hist.at("Intercept");   // n_draws x 1
        const arma::mat& s_hist   = hist.at("sigma");       // n_draws x 1
        const arma::mat& phi_hist = hist.at("phi");         // n_draws x N
        const arma::uword n_draws = I_hist.n_rows;
        if (s_hist.n_rows != n_draws || phi_hist.n_rows != n_draws) {
            ai4b::stop("ICARSpatialGMRF::predict_at: the stored draws of "
                       "Intercept, sigma and phi differ in number ("
                       + std::to_string(n_draws) + ", "
                       + std::to_string(s_hist.n_rows) + ", "
                       + std::to_string(phi_hist.n_rows) + ").");
        }
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced;
            replaced["Intercept"] = arma::vec{I_hist(d, 0)};
            replaced["sigma"]     = arma::vec{s_hist(d, 0)};
            replaced["phi"]       = phi_hist.row(d).t();
            const block_context result = impl_->predict_at(replaced, predict_rng_);
            for (const auto& kv : result) {
                auto it = out.find(kv.first);
                if (it == out.end())
                    it = out.emplace(kv.first,
                                     arma::mat(n_draws, kv.second.n_elem)).first;
                it->second.row(d) = kv.second.t();
            }
        }
        return out;
    }

    AI4BayesCode::dag_info     get_dag()     const { return impl_->get_dag();     }
    AI4BayesCode::history_map  get_history() const { return impl_->get_history(); }

    // FORK MARKER (2026-07-26 restore) [target_accept API expose, default=0.55]
    // 4-arg CORE + 3-arg backward-compat forwarder. Rcpp modules ignore
    // C++ default args so both arities are also exposed as separate
    // bindings below; from C++, this forwarder keeps pre-existing
    // readapt_NUTS(n, reset, mtd) call sites working.
    void readapt_NUTS(int n, bool reset, int max_tree_depth, double target_accept) {
        if (n < 0) ai4b::stop("n must be >= 0");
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

    arma::sp_mat                     R_;
    std::size_t                      N_ = 0;   // N_nodes (STRUCTURE)
    std::size_t                      T_ = 0;   // observations: length of node_idx
};

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(ICARSpatialGMRF_module) {
    Rcpp::class_<ICARSpatialGMRF>("ICARSpatialGMRF")
        .constructor<arma::vec, arma::vec, int, arma::vec, arma::vec, int>(
            "Legacy constructor; keep_history defaults to FALSE. Args: "
            "y, node_idx_1based, N_nodes, edges_i_1based, edges_j_1based, "
            "rng_seed.")
        .constructor<arma::vec, arma::vec, int, arma::vec, arma::vec, int, bool>(
            "JOINT-NUTS ICARSpatialGMRF: y (T-length observation vec), "
            "node_idx_1based (T-length 1-based node index per obs), N_nodes "
            "(graph node count), edges_i_1based / edges_j_1based (1-based "
            "edge endpoints; undirected), rng_seed, keep_history. "
            "gmrf_precision_block for phi (Rue 2001 direct draw + hard "
            "sum-to-zero) + ONE joint_nuts_block for (Intercept, tau, sigma).")
        .method("step", (void (ICARSpatialGMRF::*)())    &ICARSpatialGMRF::step, "Run one sweep.")
        .method("step", (void (ICARSpatialGMRF::*)(int)) &ICARSpatialGMRF::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(ICARSpatialGMRF)
        .method("set_current",  &ICARSpatialGMRF::set_current,
                "set_current(list(...)): any subset of the parameter keys "
                "Intercept (length 1), tau (length 1, > 0), sigma (length 1, "
                "> 0) and phi (length N_nodes), and of the DATA keys y "
                "(length T) and node_idx_1based (length T, 1-based node of "
                "each observation, entries in 1..N_nodes). node_idx_1based "
                "leads the number of observations T: written alone it may "
                "change T (step() then raises until y is written with that "
                "T; a change of T empties the history); y written alone has "
                "the current T. sigma_prior_sd stays sd() of the y passed to "
                "the constructor. No read-only keys. N_nodes, edges_i_1based "
                "and edges_j_1based are fixed at construction. Any other key "
                "is ignored, with one warning; a value of the wrong length or "
                "range raises and changes nothing; no history row is added.")
        .method("predict_at",
                (AI4BayesCode::history_map (ICARSpatialGMRF::*)(const AI4BayesCode::state_map&) const)
                    &ICARSpatialGMRF::predict_at,
                "predict_at(list()) returns list(y_rep = matrix): the posterior "
                "predictive y_rep_t ~ N(Intercept + phi[node_idx[t]], sigma^2) "
                "at the T observations of the current node_idx. keep_history "
                "= TRUE: one row "
                "per stored draw, drawn from the Intercept, sigma and phi of "
                "that draw (the same row of get_history()$Intercept, $sigma, "
                "$phi); one row, from the current state, before the first "
                "sweep or right after clear_history(). keep_history = FALSE: "
                "one row, from the current state. No data inputs: a key of "
                "new_data is ignored, with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (ICARSpatialGMRF::*)(const AI4BayesCode::state_map&, bool) const)
                    &ICARSpatialGMRF::predict_at,
                "predict_at(list(), last_draw_only): TRUE returns one row, "
                "drawn from the current state, without discarding the history; "
                "FALSE is predict_at(list()).")
        .method("get_dag",      &ICARSpatialGMRF::get_dag)
        .method("get_history",  &ICARSpatialGMRF::get_history)
        AI4BAYESCODE_BIND_READAPT_NUTS(ICARSpatialGMRF)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(ICARSpatialGMRF);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(ICARSpatialGMRF, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<ICARSpatialGMRF>(m, "ICARSpatialGMRF")
        .def(pybind11::init<arma::vec, arma::vec, int,
                            arma::vec, arma::vec, int, bool>(),
             pybind11::arg("y"),
             pybind11::arg("node_idx_1based"),
             pybind11::arg("N_nodes"),
             pybind11::arg("edges_i_1based"),
             pybind11::arg("edges_j_1based"),
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (ICARSpatialGMRF::*)())    &ICARSpatialGMRF::step, "Run one sweep.")
        .def("step", (void (ICARSpatialGMRF::*)(int)) &ICARSpatialGMRF::step,        pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(ICARSpatialGMRF)
        .def("set_current",  &ICARSpatialGMRF::set_current, pybind11::arg("params"),
             "set_current(params): any subset of Intercept, tau (> 0), sigma "
             "(> 0), phi (length N_nodes) and of the DATA keys y and "
             "node_idx_1based (length T, 1-based). node_idx_1based leads T: "
             "written alone it may change T, and y follows with that T. "
             "N_nodes and the edges are fixed at construction. Any other key "
             "is ignored, with one warning.")
        .def("predict_at",
             (AI4BayesCode::history_map (ICARSpatialGMRF::*)(const AI4BayesCode::state_map&, bool) const)
                 &ICARSpatialGMRF::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false,
             "predict_at({}, last_draw_only=False) returns {'y_rep': array}: "
             "the posterior predictive y_rep_t ~ N(Intercept + "
             "phi[node_idx[t]], sigma^2) at the T observations. "
             "keep_history=True: one row per stored draw, drawn from the "
             "Intercept, sigma and phi of that draw (the same row of "
             "get_history()). keep_history=False, or last_draw_only=True: one "
             "row, from the current state. No data inputs: a key of new_data "
             "is ignored, with one warning.")
        .def("get_dag",      &ICARSpatialGMRF::get_dag)
        .def("get_history",  &ICARSpatialGMRF::get_history)
        AI4BAYESCODE_PYBIND_READAPT_NUTS(ICARSpatialGMRF)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(ICARSpatialGMRF);
}
#endif

#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
//==============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (pure C++; no Rcpp, no pybind).
//
//  Builds a 5x5 lattice graph (N=25 nodes, 4-neighbour adjacency), draws a
//  true spatial field phi_true from the ICAR prior (smoothed lattice surface,
//  centered to sum-to-zero), then simulates 5 observations per node, as in
//  the @example blocks:
//      y_t = Intercept_true + phi_true[node] + sigma_true * noise.
//  Fits the joint-NUTS + gmrf model and checks recovery of Intercept and sigma,
//  AND that the posterior-mean spatial field correlates with phi_true (the GMRF
//  block actually recovers the spatial structure, not just the scalars).
//==============================================================================
#include <cstdio>

namespace {

// Build a P x P lattice graph; return edges (1-based) and node count.
void build_lattice(int P,
                   std::vector<int>& ei,
                   std::vector<int>& ej,
                   int& N_nodes) {
    N_nodes = P * P;
    auto idx = [P](int r, int c) { return r * P + c + 1; };  // 1-based
    for (int r = 0; r < P; ++r) {
        for (int c = 0; c < P; ++c) {
            if (c + 1 < P) { ei.push_back(idx(r, c)); ej.push_back(idx(r, c + 1)); }
            if (r + 1 < P) { ei.push_back(idx(r, c)); ej.push_back(idx(r + 1, c)); }
        }
    }
}

double pearson_corr(const arma::vec& a, const arma::vec& b) {
    const double ma = arma::mean(a), mb = arma::mean(b);
    double cov = 0.0, va = 0.0, vb = 0.0;
    for (std::size_t i = 0; i < a.n_elem; ++i) {
        const double da = a[i] - ma, db = b[i] - mb;
        cov += da * db; va += da * da; vb += db * db;
    }
    return cov / std::sqrt(va * vb);
}

}  // anonymous namespace

int main() {
    // ---- Build a 5x5 lattice graph -------------------------------------
    const int P = 5;
    std::vector<int> ei_v, ej_v;
    int N_nodes = 0;
    build_lattice(P, ei_v, ej_v, N_nodes);
    const std::size_t N = static_cast<std::size_t>(N_nodes);
    const std::size_t E = ei_v.size();

    arma::vec edges_i(E), edges_j(E);   // numeric 1-based endpoints (see ctor)
    for (std::size_t e = 0; e < E; ++e) {
        edges_i[e] = static_cast<double>(ei_v[e]);
        edges_j[e] = static_cast<double>(ej_v[e]);
    }

    // ---- True parameters ------------------------------------------------
    const double Intercept_true = 4.0;
    const double sigma_true     = 0.5;

    // ---- True spatial field: smooth lattice surface, sum-to-zero -------
    arma::vec phi_true(N);
    for (int r = 0; r < P; ++r) {
        for (int c = 0; c < P; ++c) {
            // smooth deterministic surface (plane + bump) -> spatially coherent
            const double x = static_cast<double>(c) / (P - 1);
            const double yy = static_cast<double>(r) / (P - 1);
            phi_true[r * P + c] =
                2.0 * std::sin(3.14159265 * x) * std::sin(3.14159265 * yy)
                + 1.0 * (x - 0.5);
        }
    }
    phi_true -= arma::mean(phi_true);  // enforce sum-to-zero like the model

    // ---- Simulate 5 observations per node -------------------------------
    const std::size_t T = 5 * N;  // 5 obs per node, as in the @example blocks
    arma::vec  node_idx_1based(T);   // numeric 1-based node index (see ctor)
    arma::vec  y(T);
    std::mt19937_64 sim_rng(20260621ULL);
    std::normal_distribution<double> noise(0.0, sigma_true);  // N(mean 0, SD sigma_true = 0.5), SD not variance; E[X] = 0
    for (std::size_t t = 0; t < T; ++t) {
        const std::size_t k = t / 5;  // node k
        node_idx_1based[t] = static_cast<double>(k) + 1.0;  // 1-based
        y[t] = Intercept_true + phi_true[k] + noise(sim_rng);
    }

    // ---- Fit -------------------------------------------------------------
    ICARSpatialGMRF model(y, node_idx_1based, N_nodes,
                          edges_i, edges_j,
                          /*rng_seed=*/7, /*keep_history=*/false);
    model.step(1000);  // warmup (joint block auto-warms on first call too)

    const int M = 2000;
    double Intercept_bar = 0.0, sigma_bar = 0.0;
    arma::vec phi_bar(N, arma::fill::zeros);
    for (int s = 0; s < M; ++s) {
        model.step(1);
        const auto cur = model.get_current();
        Intercept_bar += cur.at("Intercept")[0];
        sigma_bar     += cur.at("sigma")[0];
        phi_bar       += cur.at("phi");
    }
    Intercept_bar /= static_cast<double>(M);
    sigma_bar     /= static_cast<double>(M);
    phi_bar       /= static_cast<double>(M);

    // ---- Recovery checks -------------------------------------------------
    const double phi_corr = pearson_corr(phi_bar, phi_true);

    std::printf("ICARSpatialGMRF demo (5x5 lattice, N=%d nodes, %zu edges, T=%zu obs)\n",
                N_nodes, E, T);
    std::printf("  Intercept_hat = %.3f   (truth %.1f)\n", Intercept_bar, Intercept_true);
    std::printf("  sigma_hat     = %.3f   (truth %.1f)\n", sigma_bar, sigma_true);
    std::printf("  corr(phi_hat, phi_true) = %.3f   (spatial-field recovery)\n", phi_corr);

    const bool ok_intercept = std::abs(Intercept_bar - Intercept_true) < 0.4;
    const bool ok_sigma     = std::abs(sigma_bar - sigma_true)         < 0.4;
    const bool ok_phi       = phi_corr > 0.8;  // posterior field tracks truth
    const bool ok = ok_intercept && ok_sigma && ok_phi;

    if (ok) {
        std::printf("[demo PASS] joint-NUTS + GMRF recovers (Intercept, sigma) "
                    "and the spatial field\n");
    } else {
        std::printf("[demo FAIL] Intercept_ok=%d sigma_ok=%d phi_ok=%d\n",
                    static_cast<int>(ok_intercept),
                    static_cast<int>(ok_sigma),
                    static_cast<int>(ok_phi));
    }
    return ok ? 0 : 1;
}
#endif
