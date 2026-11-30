// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  ODE_SIR.cpp
//
//  SIR compartmental ODE model fitted to prevalence data. (beta, gamma, sigma)
//  are sampled together by one joint_nuts_block, so the strong beta-gamma
//  correlation the ODE induces is traversed within a single HMC trajectory.
//
//  Model
//  ---------------------------------
//      dS/dt = -beta * S * I / N
//      dI/dt =  beta * S * I / N  -  gamma * I
//      dR/dt =  gamma * I
//
//  Observation: I_obs(t_k) ~ LogNormal(log I(t_k; beta, gamma), sigma^2),
//  I(t; beta, gamma) the infected compartment at time t of the solution with
//  state (S0, I0, R0) at time 0; t_obs is strictly increasing with
//  t_obs[0] >= 0 (when t_obs[0] > 0, the solve starts at time 0, and the row
//  of time 0 is dropped).
//
//  Priors:
//      beta  ~ half-Normal(0, 1)    =>  -0.5 * beta^2
//      gamma ~ half-Normal(0, 1)    =>  -0.5 * gamma^2
//      sigma ~ Jeffreys             =>  -log(sigma)
//
//  JOINT natural-scale log-density over x = [beta, gamma, sigma] (each model
//  term exactly ONCE -- no double-counting):
//
//    log p(beta, gamma, sigma | data) =
//        -N * log(sigma) - 0.5 * SSE / sigma^2        (LogNormal likelihood)
//      - log(sigma)                                     (Jeffreys prior on sigma)
//      - 0.5 * (beta^2 + gamma^2)                       (half-Normal priors on beta, gamma)
//    = -(N+1) * log(sigma) - 0.5 * SSE / sigma^2 - 0.5 * (beta^2 + gamma^2)
//
//  where SSE = sum_k (log I_obs[k] - log I_pred[k])^2.
//
//  Gradient (skills/codegen_priors.md "ODE-model gradients" default):
//      d/d beta, d/d gamma = forward sensitivity -- ONE augmented solve
//          (ode::rk45_sens_fd_inplace) gives I(t) and S = d I/d theta;
//          ode::sens_chain folds S against d(log lik)/d I.
//      d/d sigma           = -(N+1)/sigma + SSE/sigma^3    (analytic)
//
//  The single augmented solve replaces the old central-FD path's (1 + 2p)
//  ODE re-solves; central FD stays the fallback for non-smooth RHS.
//
//  Block decomposition
//  -------------------
//      (beta, gamma, sigma) : ONE joint_nuts_block, sub_params
//          [{ "theta", 2, POSITIVE }, { "sigma", 1, POSITIVE }]
//      (theta = [beta, gamma], the data() key of both rates.)
//
//  Posterior predictive (predict_at)
//  ---------------------------------
//  new_data is empty or holds any of "t_obs" (prediction times t_1 < ... <
//  t_n, finite, t_1 >= 0) and "S0", "I0", "R0" (initial compartments at
//  time 0, one value each, finite, >= 0, S0 + I0 + R0 > 0); a key left out
//  is set to its training value, and any other key ("y0" of earlier
//  versions among them) is ignored with one warning. With y0 = (S0, I0, R0),
//  for stored draw d (row d of get_history()$theta = (beta_d, gamma_d) and
//  of get_history()$sigma = sigma_d):
//      I_traj[d, i] = I(t_i; beta_d, gamma_d, y0)
//      y_rep[d, i]  = I_traj[d, i] * exp(sigma_d * z_{d,i}),  z ~ N(0, 1),
//  i.e. y_rep[d, i] ~ LogNormal(log I_traj[d, i], sigma_d^2), the likelihood
//  above. I(t; beta, gamma, y0) is the infected compartment at time t of the
//  SIR solution with state y0 at time 0, computed by ode::rk45 with
//  rtol = atol = 1e-6 (the training path's solver) and its step size capped
//  at the largest spacing of the training t_obs (from time 0 when
//  t_obs[0] > 0): when t_1 > 0, time 0 is added to the solver's output
//  times and its row is dropped. At the training t_obs the cap changes no
//  step, so I_traj there equals the I of the training solve bit for bit; at
//  other times every step is at most the largest training spacing, for any
//  set of requested times and any scale of
//  y0 (tests/test_fix_examples_ODE_SIR.cpp, C12: at t = 30, 60, 90, 120,
//  relative error below 3e-6 against an RK4 solve with step 1/64, for y0 in
//  counts and in fractions). A value of I_traj below 0 (rounding error where
//  I(t) is near 0) is set to 0.
//  z_{d,i} comes from predict_rng_, in the order i = 1..n within
//  d = 1..n_draws. Output: I_traj and y_rep, n_draws x n (history mode, one
//  row per stored draw), or 1 x n from the current (beta, gamma, sigma)
//  (keep_history = false or last_draw_only = true); an EMPTY new_data uses
//  the training t_obs and (S0, I0, R0) in both paths.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("ODE_SIR")
//   set.seed(1)
//   beta_t <- 0.6; gamma_t <- 0.2; sigma_t <- 0.05         # ground truth
//   S0 <- 990; I0 <- 10; R0 <- 0                            # initial compartments at t=0
//   t_obs <- 0:14                                           # 15 obs times (t_obs[0]=0)
//   sir <- function(y, p) { N <- sum(y)
//     c(-p[1]*y[1]*y[2]/N, p[1]*y[1]*y[2]/N - p[2]*y[2], p[2]*y[2]) }
//   y <- c(S0, I0, R0); I_true <- numeric(15); I_true[1] <- I0   # RK4 ODE solve
//   for (k in 2:15) { h <- 1
//     k1<-sir(y,c(beta_t,gamma_t)); k2<-sir(y+h/2*k1,c(beta_t,gamma_t))
//     k3<-sir(y+h/2*k2,c(beta_t,gamma_t)); k4<-sir(y+h*k3,c(beta_t,gamma_t))
//     y <- y + h/6*(k1+2*k2+2*k3+k4); I_true[k] <- y[2] }
//   I_obs <- I_true * exp(sigma_t * rnorm(15))              # LogNormal noise; rnorm: N(mean 0, SD 1), E = 0
//   t_obs_test <- 15:21                                     # held-out days 15-21, from new (S0, I0, R0) below
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(ODE_SIR, S0, I0, R0, t_obs, I_obs, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, list(t_obs = t_obs_test, S0 = 980, I0 = 20, R0 = 0), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                                                                  # prediction in the first chain
//   fc <- predict(run, list(t_obs = 0:28))         # I_traj, y_rep at t = 0..28: 8000 x 29
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(ODE_SIR, S0, I0, R0, t_obs, I_obs, rng_seed = 7L, keep_history = TRUE)
//   m$step(2500); str(m$get_current())
//   str(m$predict_at(list(t_obs = c(20, 30), S0 = 900, I0 = 100, R0 = 0), TRUE))  # current draw only
// @example:python
//   import numpy as np, AI4BayesCode
//   beta_t, gamma_t, sigma_t = 0.6, 0.2, 0.05              # ground truth
//   S0, I0, R0 = 990.0, 10.0, 0.0                          # initial compartments at t=0
//   t_obs = np.arange(15.0)                                # 15 obs times (t_obs[0]=0)
//   def sir(y, p):
//       N = y.sum()
//       return np.array([-p[0]*y[0]*y[1]/N, p[0]*y[0]*y[1]/N - p[1]*y[1], p[1]*y[1]])
//   y = np.array([S0, I0, R0]); I_true = np.empty(15); I_true[0] = I0  # RK4 ODE solve
//   for k in range(1, 15):
//       k1=sir(y,[beta_t,gamma_t]); k2=sir(y+0.5*k1,[beta_t,gamma_t])
//       k3=sir(y+0.5*k2,[beta_t,gamma_t]); k4=sir(y+k3,[beta_t,gamma_t])
//       y = y + (k1+2*k2+2*k3+k4)/6.0; I_true[k] = y[1]
//   rng = np.random.default_rng(1); I_obs = I_true * np.exp(sigma_t * rng.standard_normal(15))  # N(mean 0, SD 1), E = 0
//   t_obs_test = np.arange(15.0, 22.0)                     # held-out days 15-21, from new (S0, I0, R0) below
//   Mod = AI4BayesCode.example("ODE_SIR")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.ODE_SIR(S0, I0, R0, t_obs, I_obs, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   nd_test = {"t_obs": t_obs_test, "S0": 980.0, "I0": 20.0, "R0": 0.0}
//   pred = AI4BayesCode.predict(chains, nd_test, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                      # prediction in the first chain
//   fc = chains.predict({"t_obs": np.arange(29.0)})  # I_traj, y_rep at t = 0..28: 8000 x 29
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.ODE_SIR(S0, I0, R0, t_obs, I_obs, rng_seed=7, keep_history=True); m.step(2500); print(m.get_current())
//   nd = {"t_obs": np.array([20.0, 30.0]), "S0": 900.0, "I0": 100.0, "R0": 0.0}
//   print(m.predict_at(nd, True))              # current draw only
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
#include "AI4BayesCode/joint_nuts_block.hpp"
#include "AI4BayesCode/constraints.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"
#include "AI4BayesCode/ode_rk45.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::joint_nuts_block;
using AI4BayesCode::joint_nuts_block_config;
using AI4BayesCode::joint_nuts_sub_param;
using AI4BayesCode::joint_constraint;

namespace constraints = AI4BayesCode::constraints;
namespace ode         = AI4BayesCode::ode;

namespace {

// SIR RHS.
inline arma::vec sir_rhs(double /*t*/, const arma::vec& y,
                         const arma::vec& theta_ode) {
    const double beta  = theta_ode[0];
    const double gamma = theta_ode[1];
    const double S = y[0], I = y[1], R = y[2];
    const double N = S + I + R;
    arma::vec dy(3);
    dy[0] = -beta * S * I / N;
    dy[1] =  beta * S * I / N - gamma * I;
    dy[2] =  gamma * I;
    return dy;
}

// SIR RHS, in-place form for the forward-sensitivity solver.
inline void sir_rhs_ip(double /*t*/, const double* y, const double* theta_ode,
                       double* dy) {
    const double beta  = theta_ode[0];
    const double gamma = theta_ode[1];
    const double S = y[0], I = y[1], R = y[2];
    const double N = S + I + R;
    dy[0] = -beta * S * I / N;
    dy[1] =  beta * S * I / N - gamma * I;
    dy[2] =  gamma * I;
}

// y0 = (S0, I0, R0), the state at time 0, from the one-value keys S0, I0, R0.
inline arma::vec y0_of(const arma::vec& S0, const arma::vec& I0, const arma::vec& R0) {
    return arma::vec{S0[0], I0[0], R0[0]};
}

// The output times of the training solve for the observation times t
// (strictly increasing, t[0] >= 0): t itself when t[0] == 0, else time 0
// followed by t, since ode::rk45 takes its first output time as the time of
// y0 (time 0). `off` (0 or 1) is the row of t[0] in the solution.
inline arma::vec solve_grid(const arma::vec& t, arma::uword& off) {
    off = (t[0] > 0.0) ? 1u : 0u;
    if (off == 0) return t;
    arma::vec ts(t.n_elem + 1);
    ts[0] = 0.0;
    ts.subvec(1, t.n_elem) = t;
    return ts;
}

// h_cap of sir_I_at for the training times t: the largest spacing of the
// grid of solve_grid(t).
inline double grid_h_cap(const arma::vec& t) {
    arma::uword off = 0;
    const arma::vec ts = solve_grid(t, off);
    return arma::max(arma::diff(ts));
}

// Solve SIR from y0 at time 0 and return I at the observation times t_obs.
// Takes S0, I0, R0 and t_obs from ctx.
inline arma::vec solve_sir_I(double beta, double gamma,
                             const block_context& ctx) {
    const arma::vec y0     = y0_of(ctx.at("S0"), ctx.at("I0"), ctx.at("R0"));
    const arma::vec& t_obs = ctx.at("t_obs");
    arma::uword off = 0;
    const arma::vec ts = solve_grid(t_obs, off);
    const arma::vec theta_ode = {beta, gamma};
    arma::mat y_traj = ode::rk45(sir_rhs, y0, ts, theta_ode,
                                  /*rtol=*/1e-6, /*atol=*/1e-6);  // Stan integrate_ode_rk45 default; 1e-8 forces tiny adaptive steps (~tens x slower) for no MCMC-relevant accuracy gain
    return y_traj(arma::span(off, off + t_obs.n_elem - 1), 1);   // infected compartment
}

// I(t_i) of the SIR solution with state y0 at time 0, at the times t
// (strictly increasing, t[0] >= 0), from ode::rk45 with rtol = atol = 1e-6
// and the step size capped at h_cap, the largest spacing of the training
// t_obs. ode::rk45 uses its first output time as the initial time, so when
// t[0] > 0, time 0 is put in front of t and the row of time 0 is dropped from
// the result. An ode::rk45 step never passes the next output time, so on a
// grid whose spacings are all <= h_cap (every training t_obs among them) the
// cap changes no step and the result equals
// ode::rk45(sir_rhs, y0, t, theta, 1e-6, 1e-6).col(1) bit for bit. On a
// coarser grid every step is at most h_cap, as on the training grid. The
// exact I(t) is >= 0, so a value below 0 (rounding error where I(t) is near
// 0) is set to 0.
inline arma::vec sir_I_at(const arma::vec& y0, const arma::vec& t,
                          const arma::vec& theta, double h_cap) {
    if (t.n_elem == 0) return arma::vec();
    const bool from_zero = t[0] > 0.0;
    arma::vec ts = t;
    if (from_zero) {
        ts.set_size(t.n_elem + 1);
        ts[0] = 0.0;
        ts.subvec(1, t.n_elem) = t;
    }
    // At least (ts[last] - ts[0]) / h_cap steps, plus one per output time;
    // max_iter allows 20 times that, and never less than the default 100000.
    const double n_steps =
        (ts[ts.n_elem - 1] - ts[0]) / h_cap + static_cast<double>(ts.n_elem);
    const std::size_t max_iter = static_cast<std::size_t>(
        std::min(1e15, std::max(1e5, 20.0 * n_steps)));
    const arma::mat y_traj = ode::rk45(sir_rhs, y0, ts, theta, 1e-6, 1e-6,
                                       /*max_h=*/h_cap * (1.0 + 1e-9),
                                       /*min_h=*/1e-14, max_iter);
    arma::vec I = from_zero ? arma::vec(y_traj(arma::span(1, t.n_elem), 1))
                            : arma::vec(y_traj.col(1));
    for (arma::uword i = 0; i < I.n_elem; ++i)
        if (I[i] < 0.0) I[i] = 0.0;
    return I;
}

// ----------------------------------------------------------------------------
//  Joint natural-scale log-density for (beta, gamma, sigma).
//
//  theta_cat layout: [beta (nat[0]), gamma (nat[1]), sigma (nat[2])]
//
//  lp = -(N+1)*log(sigma) - 0.5*SSE/sigma^2 - 0.5*(beta^2 + gamma^2)
//
//  Gradient:
//    d/d beta, d/d gamma : forward sensitivity (one augmented ODE solve)
//    d/d sigma           : analytic = -(N+1)/sigma + SSE/sigma^3
//
//  joint_nuts_block adds the POSITIVE-slice Jacobians (+log(beta), +log(gamma),
//  +log(sigma)) internally. This function stays on the NATURAL scale.
// ----------------------------------------------------------------------------
double sir_joint_log_density(const arma::vec& theta_cat,
                             const block_context& ctx,
                             arma::vec* grad_nat) {
    const double beta  = theta_cat[0];
    const double gamma = theta_cat[1];
    const double sigma = theta_cat[2];

    // All three must be strictly positive (POSITIVE constraint ensures this
    // in practice, but guard defensively for the unconstrained path).
    if (!(beta > 0.0) || !(gamma > 0.0) || !(sigma > 0.0)) {
        if (grad_nat) grad_nat->set_size(3);
        return -std::numeric_limits<double>::infinity();
    }

    const arma::vec& I_obs = ctx.at("I_obs");
    const std::size_t N    = I_obs.n_elem;
    const arma::vec& t_obs = ctx.at("t_obs");
    if (t_obs.n_elem != N)   // dimension assert; step() checks it first
        ai4b::stop("ODE_SIR joint log-density: t_obs has length %d and I_obs has "
                   "length %d", (int)t_obs.n_elem, (int)N);

    const double Nd     = static_cast<double>(N);
    const double sigma2 = sigma * sigma;
    const double sigma3 = sigma2 * sigma;

    // --- ODE solve ---------------------------------------------------------
    // Gradient path: ONE augmented forward-sensitivity solve yields both the
    // trajectory I_pred and the parameter Jacobian S = d I(t)/d(beta,gamma),
    // replacing the old central-FD path's (1 + 2p) ODE re-solves. Value-only
    // path: a single cheap base solve. Both solve on the grid of solve_grid:
    // t_obs, with time 0 in front when t_obs[0] > 0 (row `off` holds t_obs[0]).
    arma::vec I_pred;
    const arma::vec y0     = y0_of(ctx.at("S0"), ctx.at("I0"), ctx.at("R0"));
    arma::uword off = 0;
    const arma::vec ts     = solve_grid(t_obs, off);
    arma::vec theta_ode    = {beta, gamma};
    ode::rk45_sens_result R;
    try {
        if (grad_nat) {
            R = ode::rk45_sens_fd_inplace(sir_rhs_ip, y0, ts, theta_ode,
                                          arma::uvec(), 1e-6, 1e-6);
            I_pred = R.y(arma::span(off, off + N - 1), 1);
        } else {
            I_pred = solve_sir_I(beta, gamma, ctx);
        }
    } catch (const std::exception&) {
        if (grad_nat) grad_nat->set_size(3);
        return -std::numeric_limits<double>::infinity();
    }

    // Guard: I_pred must be strictly positive everywhere.
    for (arma::uword k = 0; k < N; ++k) {
        if (!(I_pred[k] > 0.0)) {
            if (grad_nat) grad_nat->set_size(3);
            return -std::numeric_limits<double>::infinity();
        }
    }

    // Compute SSE = sum_k (log I_obs[k] - log I_pred[k])^2
    double sse = 0.0;
    for (arma::uword k = 0; k < N; ++k) {
        const double r = std::log(I_obs[k]) - std::log(I_pred[k]);
        sse += r * r;
    }

    // Joint log-density (each term exactly once):
    //   likelihood: -N*log(sigma) - 0.5*SSE/sigma^2
    //   Jeffreys:   -log(sigma)
    //   theta prior: -0.5*(beta^2 + gamma^2)
    const double lp =
          -(Nd + 1.0) * std::log(sigma)
        - 0.5 * sse / sigma2
        - 0.5 * (beta * beta + gamma * gamma);

    if (!grad_nat) return lp;

    grad_nat->set_size(3);

    // --- Analytic gradient w.r.t. sigma ------------------------------------
    // d/d sigma = -(N+1)/sigma + SSE/sigma^3
    (*grad_nat)[2] = -(Nd + 1.0) / sigma + sse / sigma3;

    // --- Forward-sensitivity gradient w.r.t. beta and gamma ----------------
    //   d(lp)/d theta = sum_k [ d(lp)/d I_pred[k] ] * S[k]  +  prior derivative,
    //   d(lp)/d I_pred[k] = (log I_obs[k] - log I_pred[k]) / (sigma^2 I_pred[k]).
    // Only the infected compartment (column 1) carries likelihood weight; the
    // row of time 0 added by solve_grid (off = 1) has none.
    arma::mat dlp(ts.n_elem, 3, arma::fill::zeros);
    for (arma::uword k = 0; k < N; ++k)
        dlp(k + off, 1) = (std::log(I_obs[k]) - std::log(I_pred[k])) / (sigma2 * I_pred[k]);
    arma::vec g_lik = ode::sens_chain(R, dlp);   // [d/d beta, d/d gamma] of the likelihood
    (*grad_nat)[0] = g_lik[0] - beta;            // + half-Normal(0,1) prior derivative
    (*grad_nat)[1] = g_lik[1] - gamma;

    return lp;
}

} // anonymous namespace

class ODE_SIR : public AI4BayesCode::kernel_control_mixin<ODE_SIR> {
    friend class AI4BayesCode::kernel_control_mixin<ODE_SIR>;
public:
    ODE_SIR(double S0, double I0, double R0,
                  const arma::vec& t_obs,
                  const arma::vec& I_obs,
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
          impl_(std::make_unique<composite_block>("ODE_SIR")),
          keep_history_(keep_history)
    {
        if (!std::isfinite(S0) || !(S0 > 0) || !std::isfinite(I0) || !(I0 > 0) ||
            !std::isfinite(R0) || !(R0 >= 0))
            ai4b::stop("ODE_SIR: S0, I0 must be finite and > 0, R0 must be finite and >= 0");
        if (t_obs.n_elem != I_obs.n_elem)
            ai4b::stop("ODE_SIR: t_obs and I_obs must have same length");
        check_t_obs_(t_obs, 2, "ODE_SIR");
        check_I_obs_(I_obs, t_obs.n_elem, "ODE_SIR");

        // Fixed data, under the constructor names (S0, I0, R0 one value each).
        impl_->data().set("S0",    arma::vec{S0});
        impl_->data().set("I0",    arma::vec{I0});
        impl_->data().set("R0",    arma::vec{R0});
        impl_->data().set("t_obs", t_obs);
        impl_->data().set("I_obs", I_obs);
        // h_cap of sir_I_at: the largest spacing of the training grid
        // (solve_grid); set_current recomputes it with t_obs.
        impl_->data().set("h_cap", arma::vec{grid_h_cap(t_obs)});

        // Initial natural-scale parameter values.
        const arma::vec theta_init = {0.3, 0.1};   // [beta, gamma]
        const double    sigma_init = 0.1;

        impl_->data().set("theta", theta_init);
        impl_->data().set("sigma", arma::vec{sigma_init});

        // Predictive keys: I_traj (I at t_obs) and y_rep (a replicate of I_obs).
        impl_->data().set("y_rep",  arma::vec(t_obs.n_elem, arma::fill::zeros));
        impl_->data().set("I_traj", arma::vec(t_obs.n_elem, arma::fill::zeros));

        // ---- Dependency DAG -----------------------------------------------
        // The joint block's dependencies are keyed under the JOINT BLOCK NAME
        // ("theta_sigma_joint"): the data keys of sir_joint_log_density, S0,
        // I0, R0 (the state y0 at time 0), t_obs and I_obs. theta and sigma
        // come from the joint block's own concatenated draw, not from data()
        // cross-reads.
        impl_->data().declare_dependencies(
            "theta_sigma_joint", {"S0", "I0", "R0", "t_obs", "I_obs"});

        // Data inputs of predict_at (get_dag()$data_inputs): the keys of
        // new_data, under the constructor names. A key left out of new_data
        // is set to its training value; predict_at passes all four to the BFS.
        impl_->data().declare_data_input("S0");
        impl_->data().declare_data_input("I0");
        impl_->data().declare_data_input("R0");
        impl_->data().declare_data_input("t_obs");

        // ---- Predict DAG ----------------------------------------------------
        //   S0, I0, R0, t_obs, theta, h_cap -> I_traj  (deterministic ODE solve, sir_I_at)
        //   I_traj, sigma                  -> y_rep   (LogNormal noise draw)
        // declare_predict_edges is keyed by SUB-PARAM NAME (theta, sigma),
        // not by the joint block's name.
        impl_->data().declare_predict_edges("S0",     {"I_traj"});
        impl_->data().declare_predict_edges("I0",     {"I_traj"});
        impl_->data().declare_predict_edges("R0",     {"I_traj"});
        impl_->data().declare_predict_edges("t_obs",  {"I_traj"});
        impl_->data().declare_predict_edges("theta",  {"I_traj"});
        impl_->data().declare_predict_edges("h_cap",  {"I_traj"});
        impl_->data().declare_predict_edges("I_traj", {"y_rep"});
        impl_->data().declare_predict_edges("sigma",  {"y_rep"});

        // I_traj refresher: I at t_obs of the solution from y0 = (S0, I0, R0)
        // at time 0 with the rates theta; h_cap, the largest spacing of the
        // training grid, caps the solver step. At the training t_obs sir_I_at
        // equals the uncapped rk45 solve of the log-density; a t_obs that
        // predict_at installs may start after time 0.
        impl_->data().register_refresher(
            "I_traj",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                return sir_I_at(y0_of(d.get("S0"), d.get("I0"), d.get("R0")),
                                d.get("t_obs"), d.get("theta"), d.get("h_cap")[0]);
            });
        // Keyed under the JOINT BLOCK NAME (the joint block updates theta+sigma
        // together; composite_block calls refresh_derived_for(block_name)).
        impl_->data().declare_invalidates("theta_sigma_joint", {"I_traj"});
        // set_current recomputes I_traj after every write of a value it is
        // computed from (beta, gamma, theta, S0, I0, R0, t_obs).
        impl_->data().declare_refreshed_after_set_current({"I_traj"});

        // y_rep stochastic refresher: y_rep[k] = I_traj[k] * exp(sigma * z_k),
        // z_k ~ N(0, 1), i.e. LogNormal(log I_traj[k], sigma^2).
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d,
               std::mt19937_64& rng) {
                const arma::vec& I_traj = d.get("I_traj");
                const double sigma = d.get("sigma")[0];
                std::normal_distribution<double> nd(0.0, 1.0);   // N(mean 0, SD 1), SD not variance; E[X] = 0
                arma::vec I_rep(I_traj.n_elem);
                for (arma::uword k = 0; k < I_traj.n_elem; ++k)
                    I_rep[k] = I_traj[k] * std::exp(sigma * nd(rng));
                return I_rep;
            });

        // ---- ONE joint_nuts_block over (theta=[beta,gamma], sigma) --------
        {
            joint_nuts_block_config cfg;
            cfg.name = "theta_sigma_joint";

            // sub_params: theta (beta, gamma) = POSITIVE x 2; sigma = POSITIVE x 1.
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "theta", 2, joint_constraint::POSITIVE });
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "sigma", 1, joint_constraint::POSITIVE });

            // initial_cat on the NATURAL scale: [beta, gamma, sigma].
            cfg.initial_cat = arma::vec{ theta_init[0], theta_init[1], sigma_init };

            cfg.log_density_grad = &sir_joint_log_density;

            // ODE curvature is strong; give the joint block generous warmup.
            // Diagonal metric required: beta/gamma live in (0,2) while sigma
            // lives in (0, 0.5), very different scales.
            cfg.initial_step_size   = 0.01;
            cfg.n_warmup_first_call = 800;
            cfg.use_diagonal_metric = true;

            impl_->add_child(std::make_unique<joint_nuts_block>(std::move(cfg)));
        }

        // "I_traj" = the ODE solution at the initial theta, so predict_at
        // before the first sweep draws I_rep around it.
        impl_->data().refresh_all();

        N_ = t_obs.n_elem;
        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        if (n_steps < 0) ai4b::stop("ODE_SIR::step: n_steps must be >= 0");
        check_same_N_("ODE_SIR::step");   // before any sweep
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        const arma::vec& theta = impl_->data().get("theta");
        AI4BayesCode::state_map out;
        out["beta"]  = arma::vec{theta[0]};
        out["gamma"] = arma::vec{theta[1]};
        out["sigma"] = impl_->data().get("sigma");
        return out;
    }

    /// include_data = true adds the DATA keys under their constructor names:
    /// S0, I0, R0 (one value each), t_obs and I_obs (length N each).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data)
            for (const char* k : {"S0", "I0", "R0", "t_obs", "I_obs"})
                out[k] = impl_->data().get(k);
        return out;
    }

    void set_current(const AI4BayesCode::state_map& params) {
        // 1. Keys outside this list are ignored, with one warning.
        ai4b::warn_ignored_set_current_keys("ODE_SIR::set_current", params,
            {"beta", "gamma", "sigma",                 // parameters
             "theta",                                  // joint slot = (beta, gamma)
             "S0", "I0", "R0", "t_obs", "I_obs"});     // DATA, constructor names
        const auto end      = params.end();
        const auto it_beta  = params.find("beta"),  it_gamma = params.find("gamma"),
                   it_sigma = params.find("sigma"), it_theta = params.find("theta"),
                   it_S0    = params.find("S0"),    it_I0    = params.find("I0"),
                   it_R0    = params.find("R0"),    it_t     = params.find("t_obs"),
                   it_I     = params.find("I_obs");

        // 2. Validate every key; nothing is written before this block ends,
        //    so a call that raises changes nothing.
        auto& jblk = dynamic_cast<joint_nuts_block&>(impl_->child(0));
        arma::vec cat_new = jblk.current();   // [beta, gamma, sigma]
        auto one_value = [](const arma::vec& v, const char* key, bool zero_ok) {
            if (v.n_elem != 1)
                ai4b::stop("ODE_SIR::set_current: %s has length %d, expected 1",
                           key, (int)v.n_elem);
            if (!std::isfinite(v[0]) || !(zero_ok ? v[0] >= 0.0 : v[0] > 0.0))
                ai4b::stop("ODE_SIR::set_current: %s must be finite and %s 0; received %g",
                           key, zero_ok ? ">=" : ">", v[0]);
            return v[0];
        };
        if (it_theta != end && (it_beta != end || it_gamma != end))
            ai4b::stop("ODE_SIR::set_current: theta = (beta, gamma) and beta or gamma "
                       "in one call; give either theta or beta and gamma");
        if (it_theta != end) {
            const arma::vec& th = it_theta->second;
            if (th.n_elem != 2)
                ai4b::stop("ODE_SIR::set_current: theta has length %d, expected 2 "
                           "(beta, gamma)", (int)th.n_elem);
            cat_new[0] = one_value(arma::vec{th[0]}, "theta[0] (beta)", false);
            cat_new[1] = one_value(arma::vec{th[1]}, "theta[1] (gamma)", false);
        }
        if (it_beta  != end) cat_new[0] = one_value(it_beta->second,  "beta",  false);
        if (it_gamma != end) cat_new[1] = one_value(it_gamma->second, "gamma", false);
        if (it_sigma != end) cat_new[2] = one_value(it_sigma->second, "sigma", false);
        if (it_S0 != end) one_value(it_S0->second, "S0", false);
        if (it_I0 != end) one_value(it_I0->second, "I0", false);
        if (it_R0 != end) one_value(it_R0->second, "R0", true);
        std::size_t N_new = N_;               // the length of t_obs in this call, else the current N
        if (it_t != end) {
            check_t_obs_(it_t->second, 2, "ODE_SIR::set_current");
            N_new = it_t->second.n_elem;
        }
        if (it_I != end) check_I_obs_(it_I->second, N_new, "ODE_SIR::set_current");
        const bool touched = it_beta != end || it_gamma != end || it_sigma != end ||
                             it_theta != end;

        // 3. "I_traj" at the new values (predict_at({}) uses it), computed on a
        //    copy of the shared data before anything is written, so a call for
        //    which the ODE solver stops with an error leaves the model
        //    unchanged.
        const bool traj = it_beta != end || it_gamma != end || it_theta != end ||
                          it_S0 != end || it_I0 != end || it_R0 != end || it_t != end;
        arma::vec I_traj_new;
        if (traj) {
            AI4BayesCode::shared_data_t trial = impl_->data();
            trial.set("theta", arma::vec{cat_new[0], cat_new[1]});
            if (it_S0 != end) trial.set("S0", it_S0->second);
            if (it_I0 != end) trial.set("I0", it_I0->second);
            if (it_R0 != end) trial.set("R0", it_R0->second);
            if (it_t != end) {
                trial.set("t_obs", it_t->second);
                trial.set("h_cap", arma::vec{grid_h_cap(it_t->second)});
            }
            try {
                trial.refresh_key("I_traj");
            } catch (const std::exception& e) {
                ai4b::stop(std::string("ODE_SIR::set_current: the SIR solution at the "
                                       "loaded values could not be computed (")
                           + e.what() + ")");
            }
            I_traj_new = trial.get("I_traj");
        }

        // 4. Write every copy step() uses: the joint block (natural-scale
        //    [beta, gamma, sigma]) and the shared keys.
        if (touched) {
            jblk.set_current(cat_new);
            // shared keys = the values the block publishes: a constrained slot round-trips
            // through its transform (exp(log v) can differ from v in the last bit)
            for (const auto& kv : jblk.current_named_outputs()) impl_->data().set(kv.first, kv.second);
        }
        if (it_S0 != end) impl_->data().set("S0", it_S0->second);
        if (it_I0 != end) impl_->data().set("I0", it_I0->second);
        if (it_R0 != end) impl_->data().set("R0", it_R0->second);
        // Dynamic N led by t_obs: t_obs may be written alone with a new N, and
        // I_obs afterwards with that N; step() raises while their lengths differ.
        if (it_t != end) {
            impl_->data().set("t_obs", it_t->second);
            impl_->data().set("h_cap", arma::vec{grid_h_cap(it_t->second)});
            if (N_new != N_) {
                impl_->data().set("y_rep", arma::vec(N_new, arma::fill::zeros));
                if (keep_history_) clear_history();   // the mixin's
                N_ = N_new;
            }
        }
        if (it_I != end) impl_->data().set("I_obs", it_I->second);
        if (traj) impl_->data().set("I_traj", I_traj_new);
    }

    /// One-argument form: predict_at(new_data) = predict_at(new_data, false).
    /// The overload below adds the trailing switch.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    /// new_data: empty, or any of "t_obs" (prediction times) and "S0", "I0",
    /// "R0" (initial compartments at time 0); a key left out is set to its
    /// training value, and any other key (y0 of earlier versions among them)
    /// is ignored with one warning. Output: I_traj and y_rep at those times
    /// (formulas: "Posterior predictive" in the file header), one row per
    /// stored draw in history mode. last_draw_only = true returns the
    /// single-draw output (the keep_history = false output) and leaves the
    /// stored draws unchanged: one row from the current (beta, gamma, sigma).
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data,
            bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        // A key that is not a declared data input (S0, I0, R0, t_obs) is
        // ignored, with one warning that names it and the declared data inputs.
        const auto& inputs = impl_->data().valid_predict_inputs();
        ai4b::warn_ignored_predict_keys("ODE_SIR::predict_at", new_data, inputs);

        // Data inputs: the supplied value, else the training value. All four
        // are installed, so the BFS recomputes I_traj from them.
        block_context data_in;
        for (const char* k : {"S0", "I0", "R0", "t_obs"}) data_in[k] = impl_->data().get(k);
        for (const auto& kv : new_data)
            if (inputs.count(kv.first)) data_in[kv.first] = kv.second;
        check_t_obs_(data_in.at("t_obs"), 1, "ODE_SIR::predict_at");
        check_y0_(data_in.at("S0"), data_in.at("I0"), data_in.at("R0"));
        AI4BayesCode::history_map out;

        if (!use_history) {
            // One row: the current theta and sigma (the keys of the history
            // loop) are installed with the data inputs; the BFS recomputes
            // I_traj and draws y_rep around it.
            block_context replaced = data_in;
            replaced["theta"] = impl_->data().get("theta");
            replaced["sigma"] = impl_->data().get("sigma");
            block_context result = impl_->predict_at(replaced, predict_rng_);
            for (const auto& kv : result) {
                arma::mat m(1, kv.second.n_elem);
                for (std::size_t j = 0; j < kv.second.n_elem; ++j)
                    m(0, j) = kv.second[j];
                out.emplace(kv.first, std::move(m));
            }
            return out;
        }

        // History mode: theta and sigma are sub-outputs of the joint block
        // (keyed by sub-param name in get_history(), NOT by block name).
        // For each stored draw d, the BFS recomputes I_traj from S0, I0, R0,
        // t_obs and theta_d and draws y_rep from I_traj and sigma_d.
        AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& theta_hist = hist.at("theta");   // n_draws x 2: [beta, gamma]
        const arma::mat& sigma_hist = hist.at("sigma");   // n_draws x 1
        const std::size_t n_draws   = theta_hist.n_rows;

        std::unordered_map<std::string, std::vector<arma::vec>> collected;
        for (std::size_t d = 0; d < n_draws; ++d) {
            // Inject sub-param draws so the predict DAG BFS can run.
            // theta and sigma are keyed by sub-param name (not block name).
            block_context replaced = data_in;
            replaced["theta"] = theta_hist.row(d).t();
            replaced["sigma"] = arma::vec{sigma_hist(d, 0)};
            block_context result = impl_->predict_at(replaced, predict_rng_);
            for (const auto& kv : result)
                collected[kv.first].push_back(kv.second);
        }

        for (const auto& kv : collected) {
            if (kv.second.empty()) continue;
            const std::size_t dim = kv.second[0].n_elem;
            arma::mat m(n_draws, dim);
            for (std::size_t d = 0; d < n_draws; ++d)
                for (std::size_t j = 0; j < dim; ++j)
                    m(d, j) = kv.second[d][j];
            out.emplace(kv.first, std::move(m));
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
        if (n < 0) ai4b::stop("readapt_NUTS: n must be non-negative");
        // The re-adaptation evaluates sir_joint_log_density, which pairs
        // t_obs[k] with I_obs[k]: the same check as step().
        check_same_N_("ODE_SIR::readapt_NUTS");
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
    // Checks of the data. t_obs: at least min_n times, each finite and >= 0
    // (y0 is the state at time 0), strictly increasing (ode::rk45 requires
    // strictly increasing output times); the constructor and set_current
    // take min_n = 2, predict_at min_n = 1. I_obs: N values, each finite and
    // > 0. For predict_at, (S0, I0, R0): one value each, finite and >= 0,
    // with a finite S0 + I0 + R0 > 0 (the SIR right-hand side divides by
    // N = S + I + R).
    static std::string num_(double x) {
        std::ostringstream os;
        os << x;
        return os.str();
    }
    static void check_t_obs_(const arma::vec& t, std::size_t min_n, const char* where) {
        if (t.n_elem < min_n)
            ai4b::stop(std::string(where) + ": 't_obs' has " + std::to_string(t.n_elem) +
                       " element(s); at least " + std::to_string(min_n) + " required" +
                       (min_n == 1 ? " (leave 't_obs' out for the training times)" : "") + ".");
        for (arma::uword i = 0; i < t.n_elem; ++i) {
            if (!std::isfinite(t[i]) || t[i] < 0.0)
                ai4b::stop(std::string(where) + ": every 't_obs' must be finite and >= 0 "
                           "(y0 is the state at time 0); got " + num_(t[i]) + ".");
            if (i > 0 && !(t[i] > t[i - 1]))
                ai4b::stop(std::string(where) + ": 't_obs' must be strictly increasing; got "
                           + num_(t[i]) + " after " + num_(t[i - 1]) + ".");
        }
    }
    static void check_I_obs_(const arma::vec& I, std::size_t n, const char* where) {
        if (I.n_elem != n)
            ai4b::stop("%s: I_obs has length %d, expected N = %d, the length of t_obs",
                       where, (int)I.n_elem, (int)n);
        for (arma::uword i = 0; i < I.n_elem; ++i)
            if (!std::isfinite(I[i]) || !(I[i] > 0.0))
                ai4b::stop("%s: I_obs[%d] (0-based) = %g; I_obs must be finite and "
                           "strictly positive", where, (int)i, I[i]);
    }
    static void check_y0_(const arma::vec& S0, const arma::vec& I0, const arma::vec& R0) {
        const char* key[3] = {"S0", "I0", "R0"};
        const arma::vec* v[3] = {&S0, &I0, &R0};
        for (int j = 0; j < 3; ++j) {
            if (v[j]->n_elem != 1)
                ai4b::stop(std::string("ODE_SIR::predict_at: '") + key[j] + "' must be one "
                           "value (the compartment at time 0); got " +
                           std::to_string(v[j]->n_elem) + " values.");
            if (!std::isfinite((*v[j])[0]) || (*v[j])[0] < 0.0)
                ai4b::stop(std::string("ODE_SIR::predict_at: '") + key[j] + "' must be "
                           "finite and >= 0; got " + num_((*v[j])[0]) + ".");
        }
        const double N0 = S0[0] + I0[0] + R0[0];
        if (!(N0 > 0.0) || !std::isfinite(N0))
            ai4b::stop("ODE_SIR::predict_at: S0 + I0 + R0 must be finite and > 0 "
                       "(the SIR equations divide by N = S + I + R).");
    }
    // t_obs written alone with a new N leaves I_obs at the old length until
    // I_obs is written with that N; the log-density pairs t_obs[k] with
    // I_obs[k], so the lengths must agree.
    void check_same_N_(const char* where) const {
        const std::size_t N_t = impl_->data().get("t_obs").n_elem;
        const std::size_t N_I = impl_->data().get("I_obs").n_elem;
        if (N_t != N_I)
            ai4b::stop("%s: t_obs has length %d and I_obs has length %d; write the "
                       "other key with the same N first", where, (int)N_t, (int)N_I);
    }

    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    mutable std::mt19937_64          readapt_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    std::size_t                      N_ = 0;
};

// ============================================================================
//  Host-language module declarations.
// ============================================================================

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(ODE_SIR_module) {
    Rcpp::class_<ODE_SIR>("ODE_SIR")
        .constructor<double, double, double, arma::vec, arma::vec, int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<double, double, double, arma::vec, arma::vec, int, bool>(
            "Joint-NUTS SIR ODE model. Args: S0, I0, R0 (initial compartments "
            "at t=0), t_obs (strictly increasing, t_obs[0] >= 0), I_obs (observed "
            "infected counts > 0 at each t_obs), rng_seed, keep_history. "
            "Infers (beta, gamma, sigma) jointly via one joint_nuts_block. "
            "Priors: beta,gamma ~ half-Normal(0,1); sigma ~ Jeffreys. "
            "Gradient w.r.t. beta/gamma via forward sensitivity; w.r.t. sigma analytic.")
        .method("step", (void (ODE_SIR::*)())    &ODE_SIR::step, "Run one sweep.")
        .method("step", (void (ODE_SIR::*)(int)) &ODE_SIR::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(ODE_SIR)
        .method("set_current",  &ODE_SIR::set_current,
                "set_current(params): any subset, in any order, of the parameter keys "
                "beta, gamma and sigma (one value each, finite and > 0), the joint "
                "slot theta = (beta, gamma) (length 2; not with beta or gamma in one "
                "call; get_current() reports it as beta and gamma), and the DATA keys "
                "S0, I0 (one value each, finite and > 0), R0 (one value, finite and "
                ">= 0), t_obs (length N >= 2; finite, >= 0, strictly increasing; "
                "(S0, I0, R0) is the state at time 0) and I_obs (length N; finite and "
                "> 0). Dynamic N led by t_obs: t_obs may be written alone with a new N "
                "(y_rep is resized and, with keep_history, the history is cleared), "
                "then I_obs with that N; step() and readapt_NUTS raise while their "
                "lengths differ. I_traj (not a key) is recomputed at the new values; a "
                "call for which the ODE solve fails raises. No read-only keys and no "
                "STRUCTURE arguments. Any other key is ignored with one warning; a call "
                "that raises changes nothing, and no history row is added.")
        .method("predict_at",
                (AI4BayesCode::history_map (ODE_SIR::*)(const AI4BayesCode::state_map&) const)
                    &ODE_SIR::predict_at,
                "predict_at(new_data): new_data = list() for the training t_obs "
                "and (S0, I0, R0), or a list of any of t_obs = <times: finite, >= 0, "
                "strictly increasing>, S0, I0, R0 (one value each, finite, >= 0, "
                "S0 + I0 + R0 > 0); a key left out is set to its training value, and "
                "any other key (y0 of earlier versions among them) is ignored with "
                "one warning. Returns I_traj (I(t) of the SIR solution from "
                "(S0, I0, R0) at time 0) and y_rep (LogNormal(log I_traj, sigma^2)), "
                "one row per stored draw of (beta, gamma, sigma) with keep_history = "
                "TRUE, else one row from the current draw.")
        .method("predict_at",
                (AI4BayesCode::history_map (ODE_SIR::*)(const AI4BayesCode::state_map&, bool) const)
                    &ODE_SIR::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",      &ODE_SIR::get_dag)
        .method("get_history",  &ODE_SIR::get_history)
        AI4BAYESCODE_BIND_READAPT_NUTS(ODE_SIR)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(ODE_SIR);
}
#endif  // AI4BAYESCODE_RCPP_MODULE

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"

PYBIND11_MODULE(ODE_SIR, m) {
    AI4BayesCode::register_ai4bayescode_types(m);

    pybind11::class_<ODE_SIR>(m, "ODE_SIR")
        .def(pybind11::init<double, double, double, arma::vec, arma::vec,
                            int, bool>(),
             pybind11::arg("S0"), pybind11::arg("I0"), pybind11::arg("R0"),
             pybind11::arg("t_obs"), pybind11::arg("I_obs"),
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false,
             "Joint-NUTS SIR ODE model. Infers (beta, gamma, sigma) in one "
             "joint_nuts_block. Priors: beta,gamma ~ half-Normal(0,1); "
             "sigma ~ Jeffreys. Gradient w.r.t. beta/gamma via forward "
             "sensitivity; w.r.t. sigma analytic.")
        .def("step", (void (ODE_SIR::*)())    &ODE_SIR::step, "Run one sweep.")
        .def("step", (void (ODE_SIR::*)(int)) &ODE_SIR::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(ODE_SIR)
        .def("set_current",  &ODE_SIR::set_current, pybind11::arg("params"),
             "set_current(params): any subset, in any order, of the parameter keys "
             "beta, gamma and sigma (one value each, finite and > 0), the joint "
             "slot theta = (beta, gamma) (length 2; not with beta or gamma in one "
             "call; get_current() reports it as beta and gamma), and the DATA keys "
             "S0, I0 (one value each, finite and > 0), R0 (one value, finite and "
             ">= 0), t_obs (length N >= 2; finite, >= 0, strictly increasing; "
             "(S0, I0, R0) is the state at time 0) and I_obs (length N; finite and "
             "> 0). Dynamic N led by t_obs: t_obs may be written alone with a new N "
             "(y_rep is resized and, with keep_history, the history is cleared), "
             "then I_obs with that N; step() and readapt_NUTS raise while their "
             "lengths differ. I_traj (not a key) is recomputed at the new values; a "
             "call for which the ODE solve fails raises. No read-only keys and no "
             "STRUCTURE arguments. Any other key is ignored with one warning; a call "
             "that raises changes nothing, and no history row is added.")
        .def("predict_at",
             (AI4BayesCode::history_map (ODE_SIR::*)(const AI4BayesCode::state_map&, bool) const)
                 &ODE_SIR::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false,
             "predict_at(new_data, last_draw_only=False): new_data = {} for the "
             "training t_obs and (S0, I0, R0), or a dict of any of 't_obs' (times: "
             "finite, >= 0, strictly increasing) and 'S0', 'I0', 'R0' (one value "
             "each, finite, >= 0, S0 + I0 + R0 > 0); a key left out is set to its "
             "training value, and any other key ('y0' of earlier versions among "
             "them) is ignored with one warning. Returns I_traj (I(t) of the SIR "
             "solution from (S0, I0, R0) at time 0) and y_rep (LogNormal(log "
             "I_traj, sigma^2)), one row per stored draw of (beta, gamma, sigma) "
             "with keep_history=True, else one row from the current draw. "
             "last_draw_only=True takes the single-draw path without discarding "
             "the history.")
        .def("get_dag",      &ODE_SIR::get_dag)
        .def("get_history",  &ODE_SIR::get_history)
        AI4BAYESCODE_PYBIND_READAPT_NUTS(ODE_SIR)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(ODE_SIR);
}
#endif  // AI4BAYESCODE_PYBIND_MODULE

// ============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (compiled only when NOT a host module).
// ============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
//==============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (pure C++; no Rcpp, no pybind).
//
//  Simulates an SIR epidemic from a KNOWN (beta, gamma, sigma):
//    - solve the SIR ODE forward with the rk45 integrator to get I(t),
//    - corrupt with LogNormal(log I(t), sigma^2) noise to get I_obs,
//  then fits the model via the joint-NUTS block and checks that the posterior
//  means recover (beta, gamma, sigma). The recovered fit is also compared to a
//  naive baseline (the prior means under the half-Normal / fixed sigma guess)
//  to confirm the data actually informs the estimate.
//==============================================================================
#include <cstdio>

int main() {
    // ---- Known ground truth -------------------------------------------------
    const double beta_true  = 0.6;
    const double gamma_true = 0.2;
    const double sigma_true = 0.05;     // small LogNormal observation noise

    const double S0 = 990.0, I0 = 10.0, R0 = 0.0;

    // Observation times: t=0 plus 14 daily-ish observations.
    const std::size_t n_obs = 15;
    arma::vec t_obs(n_obs);
    for (std::size_t k = 0; k < n_obs; ++k)
        t_obs[k] = static_cast<double>(k);   // 0,1,2,...,14

    // ---- Simulate the true infected trajectory via the ODE solver ----------
    auto sir_rhs_sim = [](double /*t*/, const arma::vec& y,
                          const arma::vec& th) -> arma::vec {
        const double b = th[0], g = th[1];
        const double S = y[0], I = y[1], R = y[2];
        const double N = S + I + R;
        arma::vec dy(3);
        dy[0] = -b * S * I / N;
        dy[1] =  b * S * I / N - g * I;
        dy[2] =  g * I;
        return dy;
    };
    const arma::vec y0_sim{S0, I0, R0};
    const arma::vec th_sim{beta_true, gamma_true};
    arma::mat traj = AI4BayesCode::ode::rk45(sir_rhs_sim, y0_sim, t_obs, th_sim,
                                             1e-9, 1e-9);
    arma::vec I_true = traj.col(1);   // true infected at each t_obs

    // ---- Add LogNormal observation noise -----------------------------------
    std::mt19937_64 sim_rng(20260621ULL);
    std::normal_distribution<double> noise(0.0, 1.0);   // N(mean 0, SD 1), SD not variance; E[X] = 0
    arma::vec I_obs(n_obs);
    for (std::size_t k = 0; k < n_obs; ++k)
        I_obs[k] = I_true[k] * std::exp(sigma_true * noise(sim_rng));

    // ---- Fit the model ------------------------------------------------------
    ODE_SIR model(S0, I0, R0, t_obs, I_obs, /*rng_seed=*/7,
                  /*keep_history=*/false);

    model.step(1000);   // warmup (joint block also self-warms 800 on first call)

    double beta_bar = 0.0, gamma_bar = 0.0, sigma_bar = 0.0;
    const int M = 2000;
    for (int s = 0; s < M; ++s) {
        model.step(1);
        const auto cur = model.get_current();
        beta_bar  += cur.at("beta")[0];
        gamma_bar += cur.at("gamma")[0];
        sigma_bar += cur.at("sigma")[0];
    }
    beta_bar  /= static_cast<double>(M);
    gamma_bar /= static_cast<double>(M);
    sigma_bar /= static_cast<double>(M);

    // ---- Report -------------------------------------------------------------
    std::printf("ODE_SIR demo (joint-NUTS over beta, gamma, sigma)\n");
    std::printf("  beta : post mean %.4f   (truth %.3f)\n", beta_bar,  beta_true);
    std::printf("  gamma: post mean %.4f   (truth %.3f)\n", gamma_bar, gamma_true);
    std::printf("  sigma: post mean %.4f   (truth %.3f)\n", sigma_bar, sigma_true);

    // Recovery tolerances (relative for beta/gamma; absolute floor for sigma).
    const double beta_err  = std::abs(beta_bar  - beta_true);
    const double gamma_err = std::abs(gamma_bar - gamma_true);
    const double sigma_err = std::abs(sigma_bar - sigma_true);

    // Naive baseline: prior mean for the half-Normal(0,1) on beta/gamma is
    // sqrt(2/pi) ~ 0.7979 -- the no-data guess. The posterior must beat it.
    const double prior_mean = std::sqrt(2.0 / M_PI);
    const double naive_beta_err  = std::abs(prior_mean - beta_true);
    const double naive_gamma_err = std::abs(prior_mean - gamma_true);

    const bool beats_naive =
        beta_err  < naive_beta_err &&
        gamma_err < naive_gamma_err;

    const bool ok =
        beta_err  < 0.08 &&        // ~13% of truth 0.6
        gamma_err < 0.04 &&        // ~20% of truth 0.2
        sigma_err < 0.05 &&        // sigma small; loose absolute tol
        beats_naive;

    std::printf("  |err| beta=%.4f gamma=%.4f sigma=%.4f  "
                "(naive prior-mean err beta=%.4f gamma=%.4f)\n",
                beta_err, gamma_err, sigma_err,
                naive_beta_err, naive_gamma_err);
    std::printf("%s\n",
                ok ? "[demo PASS] joint-NUTS recovers (beta, gamma, sigma) "
                     "and beats the prior-mean baseline"
                   : "[demo FAIL] posterior did not recover within tolerance");
    return ok ? 0 : 1;
}
#endif  // standalone demo guard
