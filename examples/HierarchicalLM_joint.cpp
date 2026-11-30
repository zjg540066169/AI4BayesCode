// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  HierarchicalLM_joint.cpp
//
//  Hierarchical linear model with non-centered random effects. tau, sigma and
//  the non-centered random effects z_u all sit in ONE joint_nuts_block, so the
//  funnel between a scale and the effects it scales is traversed within a
//  single HMC trajectory rather than across Gibbs sweeps.
//
//  Model
//  -----------------------------------------------
//      y_n | alpha, beta, u, sigma  ~ Normal(alpha + X_n' beta + u_{g[n]}, sigma^2)
//      u_g | tau                     ~ Normal(0, tau^2),   g = 1..G
//      alpha                         ~ Normal(0, 10^2)
//      beta_p                        ~ Normal(0, 10^2)
//      sigma                         ~ Half-Normal(0, 5)
//      tau                           ~ Half-Normal(0, 5)
//
//  Non-centered reparameterization (NCR)
//  --------------------------------------
//      z_u_g ~ Normal(0, 1)  (SAMPLED)
//      u_g   = tau * z_u_g   (DERIVED, written to shared_data after each step)
//
//  The log-density in terms of the sampled parameters (alpha, beta, z_u, tau, sigma):
//
//    log p = -0.5 * sum_n (y_n - alpha - X_n' beta - tau * z_u_{g[n]})^2 / sigma^2
//           - N * log(sigma)                                                 [Gaussian normalizer, N terms]
//           - 0.5 * sum_g z_u_g^2                                           [z_u ~ N(0,1)]
//           - 0.5 * alpha^2 / (10^2)                                        [alpha prior]
//           - 0.5 * sum_p beta_p^2 / (10^2)                                 [beta prior]
//           - 0.5 * sigma^2 / (5^2)                                         [sigma HalfNormal]
//           - 0.5 * tau^2 / (5^2)                                           [tau HalfNormal]
//
//  No Jacobians in this function: the block adds +log(sigma) + log(tau)
//  internally for the POSITIVE slices.
//
//  Block decomposition (ONE block)
//  --------------------------------
//      (alpha, beta, z_u, tau, sigma) : ONE joint_nuts_block
//          sub_params = [ {alpha, 1, REAL}, {beta, p, REAL},
//                         {z_u, G, REAL}, {tau, 1, POSITIVE}, {sigma, 1, POSITIVE} ]
//
//      No separate nuts_blocks for tau or sigma.
//
//  get_current() exposes the joint slots alpha, beta, z_u, tau, sigma (NATURAL
//  scale) and the derived u (= tau * z_u, read-only); get_current(TRUE) adds
//  the DATA keys y, X and g_idx_1based. get_history() holds the joint slots.
//
//  Prediction (predict_at)
//  -----------------------
//      y_rep_n = alpha + X_n' beta + u_{g[n]} + sigma * e_n,   e_n ~ N(0, 1),
//  per stored draw (history mode) or at the current state. g[n] is
//  g_idx_1based: an integer >= 1, one per row of X (per row of the current X
//  when X is absent). A group g > G has no training rows; its u_g = tau * z,
//  z ~ N(0, 1) from predict_rng_, is drawn at the first row of that group and
//  used for every row of that group in the same draw (with that draw's tau).
//  The earlier 0-based predict key g_idx is not a data input: it is ignored,
//  with one warning.
// ============================================================================
//
// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("HierarchicalLM_joint")
//   set.seed(2024); G<-8L; p<-2L; per<-5L; N<-G*per                # balanced hierarchical LM
//   g<-rep(1:G, each=per); u<-rnorm(G, 0, 1.2)                      # u_g ~ N(0, tau=1.2)
//   X<-matrix(rnorm(N*p), N, p)                                     # design matrix N x p
//   y<-1.5 + X %*% c(2.0,-1.0) + u[g] + rnorm(N, 0, 0.7)           # alpha=1.5,beta=(2,-1),sigma=0.7
//   X_test<-matrix(rnorm(5*p), 5, p)                               # 5 held-out rows
//   g_idx_test<-sample.int(G, 5, TRUE)                             # group of each row (1-based)
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(                                # sigma_init = tau_init = 1.0 (defaults)
//       function(seed) new(HierarchicalLM_joint, y = as.numeric(y), X = X, g_idx_1based = as.numeric(g),
//                          G = G, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, list(X = X_test, g_idx_1based = g_idx_test), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                                                          # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m<-new(HierarchicalLM_joint, y = as.numeric(y), X = X, g_idx_1based = as.numeric(g), G = G,
//          rng_seed = 7L, keep_history = TRUE)
//   m$step(2500); str(m$get_current())
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(2024)
//   G, p, per = 8, 2, 5; N = G * per                              # balanced hierarchical LM
//   g = np.repeat(np.arange(1, G + 1), per)                        # 1-based group index, length N
//   u = rng.normal(0.0, 1.2, G)                                    # u_g ~ N(0, tau=1.2)
//   X = rng.normal(0.0, 1.0, (N, p))                               # design matrix N x p
//   y = 1.5 + X @ np.array([2.0, -1.0]) + u[g - 1] + rng.normal(0.0, 0.7, N)  # alpha=1.5,beta=(2,-1),sigma=0.7
//   X_test = rng.normal(0.0, 1.0, (5, p))                                     # 5 held-out rows
//   g_idx_test = rng.integers(1, G + 1, 5).astype(float)                      # group of each row (1-based)
//   Mod = AI4BayesCode.example("HierarchicalLM_joint")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(                                         # sigma_init = tau_init = 1.0 (defaults)
//       lambda seed: Mod.HierarchicalLM_joint(y, X, g.astype(np.int32), G=G, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, {"X": X_test, "g_idx_1based": g_idx_test}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                                                        # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.HierarchicalLM_joint(y, X, g.astype(np.int32), G=G, rng_seed=7, keep_history=True)  # y, X, g_idx_1based (1-based)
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
#include <unordered_map>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::joint_nuts_block;
using AI4BayesCode::joint_nuts_block_config;
using AI4BayesCode::joint_nuts_sub_param;
using AI4BayesCode::joint_constraint;

namespace constraints = AI4BayesCode::constraints;

namespace {

// ----------------------------------------------------------------------------
//  Joint NCR log-density on the NATURAL scale.
//
//  Layout of theta_cat (length 1 + p + G + 1 + 1):
//      index 0           -> alpha
//      index 1 .. p      -> beta_{1..p}
//      index p+1 .. p+G  -> z_u_{1..G}    (non-centered; u_g = tau * z_u_g)
//      index p+G+1       -> tau   (> 0, block enforces; NO Jacobian here)
//      index p+G+2       -> sigma (> 0, block enforces; NO Jacobian here)
//
//  Context keys: y, X (flat column-major), g_idx_1based (1-based), p, G.
//  tau and sigma come from theta_cat (they are sub-params of this block).
// ----------------------------------------------------------------------------
double ncr_joint_log_density(const arma::vec& theta_cat,
                              const block_context& ctx,
                              arma::vec* grad_nat) {
    const arma::vec& y      = ctx.at("y");
    const arma::vec& X_flat = ctx.at("X");
    const arma::vec& g_idx1 = ctx.at("g_idx_1based");   // 1-based, in 1..G
    const std::size_t N = static_cast<std::size_t>(y.n_elem);
    const std::size_t p = static_cast<std::size_t>(ctx.at("p")[0]);
    const std::size_t G = static_cast<std::size_t>(ctx.at("G")[0]);

    const std::size_t dim_expected = 1 + p + G + 2;
    if (theta_cat.n_elem != dim_expected) {
        // The joint_nuts_block constructor asserts the length of initial_cat;
        // a slice length that differs from it here is an error, not -inf.
        ai4b::stop("joint log-density: theta_cat has length " +
                   std::to_string(theta_cat.n_elem) + ", expected 1 + p + G + 2 = " +
                   std::to_string(dim_expected));  // dimension assert
    }

    // Slice the joint vector.
    const double alpha   = theta_cat[0];
    // beta: indices 1..p (length p, may be zero-length)
    // z_u: indices p+1..p+G (length G)
    // tau:   index p+G+1
    // sigma: index p+G+2
    const double tau   = theta_cat[p + G + 1];
    const double sigma = theta_cat[p + G + 2];

    if (tau <= 0.0 || sigma <= 0.0) {
        if (grad_nat) { grad_nat->set_size(dim_expected); grad_nat->zeros(); }
        return -std::numeric_limits<double>::infinity();
    }

    const double sigma2 = sigma * sigma;
    const double tau2   = tau   * tau;

    constexpr double prior_sd_alpha_beta = 10.0;
    const double prior_var = prior_sd_alpha_beta * prior_sd_alpha_beta;
    constexpr double prior_sd_scale = 5.0;
    const double prior_var_scale = prior_sd_scale * prior_sd_scale;

    double lp = 0.0;

    if (grad_nat) {
        grad_nat->set_size(dim_expected);
        grad_nat->zeros();
    }

    // ---- Prior on alpha --------------------------------------------------
    lp += -0.5 * alpha * alpha / prior_var;
    if (grad_nat) (*grad_nat)[0] += -alpha / prior_var;

    // ---- Prior on beta ---------------------------------------------------
    for (std::size_t j = 0; j < p; ++j) {
        const double bj = theta_cat[1 + j];
        lp += -0.5 * bj * bj / prior_var;
        if (grad_nat) (*grad_nat)[1 + j] += -bj / prior_var;
    }

    // ---- Prior on z_u: z_u_g ~ N(0,1) -----------------------------------
    for (std::size_t g = 0; g < G; ++g) {
        const double zg = theta_cat[1 + p + g];
        lp += -0.5 * zg * zg;
        if (grad_nat) (*grad_nat)[1 + p + g] += -zg;
    }

    // ---- HalfNormal prior on tau -----------------------------------------
    lp += -0.5 * tau2 / prior_var_scale;
    if (grad_nat) (*grad_nat)[p + G + 1] += -tau / prior_var_scale;

    // ---- HalfNormal prior on sigma ---------------------------------------
    lp += -0.5 * sigma2 / prior_var_scale;
    if (grad_nat) (*grad_nat)[p + G + 2] += -sigma / prior_var_scale;

    // ---- Gaussian likelihood -N*log(sigma) - 0.5*sum_r^2/sigma^2 --------
    // We also accumulate gradients for alpha, beta, z_u, tau, sigma here.
    lp += -static_cast<double>(N) * std::log(sigma);
    if (grad_nat) (*grad_nat)[p + G + 2] += -static_cast<double>(N) / sigma;

    double sum_r2 = 0.0;

    for (std::size_t n = 0; n < N; ++n) {
        // X_flat is column-major: X_flat[n + k * N] = X(n, k)
        double xb = 0.0;
        for (std::size_t k = 0; k < p; ++k) {
            xb += X_flat[n + k * N] * theta_cat[1 + k];
        }
        const std::size_t gn = static_cast<std::size_t>(g_idx1[n]) - 1;   // 0-based
        if (gn >= G) {
            if (grad_nat) { grad_nat->zeros(); }
            return -std::numeric_limits<double>::infinity();
        }
        const double z_gn = theta_cat[1 + p + gn];
        const double u_gn = tau * z_gn;                    // u_g = tau * z_u_g
        const double mu_n = alpha + xb + u_gn;
        const double r    = y[n] - mu_n;
        sum_r2 += r * r;

        if (grad_nat) {
            const double g_mu = r / sigma2;                // d log p / d mu_n
            (*grad_nat)[0]          += g_mu;               // d/d alpha
            for (std::size_t k = 0; k < p; ++k)
                (*grad_nat)[1 + k]  += g_mu * X_flat[n + k * N];  // d/d beta_k
            (*grad_nat)[1 + p + gn]+= g_mu * tau;         // d/d z_u_gn (chain rule via u_gn=tau*z_gn)
            (*grad_nat)[p + G + 1] += g_mu * z_gn;        // d/d tau (chain rule via u_gn=tau*z_gn)
        }
    }

    lp += -0.5 * sum_r2 / sigma2;
    if (grad_nat) {
        // d (-0.5 sum_r^2/sigma^2) / d sigma = sum_r^2 / sigma^3
        (*grad_nat)[p + G + 2] += sum_r2 / (sigma2 * sigma);
    }

    if (!std::isfinite(lp)) {
        if (grad_nat) grad_nat->zeros();
        return -std::numeric_limits<double>::infinity();
    }
    return lp;
}

} // anonymous namespace

class HierarchicalLM_joint : public AI4BayesCode::kernel_control_mixin<HierarchicalLM_joint> {
    friend class AI4BayesCode::kernel_control_mixin<HierarchicalLM_joint>;
public:
    HierarchicalLM_joint(const arma::vec& y,
                            const arma::mat& X,
                            const arma::vec& g_idx_1based,    // 1-based group index
                                                              // (passed as numeric so
                                                              // both the R-list and
                                                              // Python-dict backend
                                                              // casters apply; no
                                                              // arma::ivec caster
                                                              // exists in pybind_casters)
                            int G,
                            double sigma_init = 1.0,
                            double tau_init = 1.0,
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
          impl_(std::make_unique<composite_block>("HierarchicalLM_joint")),
          keep_history_(keep_history)
    {
        const std::size_t N = y.n_elem;
        const std::size_t p = X.n_cols;
        if (X.n_rows != N) ai4b::stop("X rows must equal length(y)");
        if (g_idx_1based.n_elem != static_cast<arma::uword>(N))
            ai4b::stop("g_idx length must equal length(y)");
        if (G < 1) ai4b::stop("G must be >= 1");
        if (sigma_init <= 0.0 || tau_init <= 0.0)
            ai4b::stop("sigma_init and tau_init must be > 0");

        // g_idx_1based arrives as numeric; each entry is rounded to the
        // nearest integer group label, which must lie in 1..G. The labels
        // are stored 1-based under the constructor name (the DATA key of
        // set_current, get_current(TRUE) and predict_at).
        arma::vec g_idx1(N);
        for (std::size_t n = 0; n < N; ++n) {
            const double gn = std::round(g_idx_1based[n]);
            if (!(gn >= 1.0 && gn <= static_cast<double>(G)))
                ai4b::stop("g_idx_1based entries must be in 1..G");
            g_idx1[n] = gn;
        }

        // Initial values.
        const double alpha_init = arma::mean(y);
        arma::vec beta_init(p, arma::fill::zeros);
        // z_u_init = 0 => u_init = tau_init * 0 = 0.
        arma::vec z_u_init(G, arma::fill::zeros);
        arma::vec u_init(G, arma::fill::zeros);  // u = tau * z_u

        // Store data in shared_data.
        impl_->data().set("y",     y);
        impl_->data().set("X",     arma::vectorise(X));
        impl_->data().set("g_idx_1based", g_idx1);
        impl_->data().set("p",     arma::vec{static_cast<double>(p)});
        impl_->data().set("G",     arma::vec{static_cast<double>(G)});

        // Natural-scale parameter slots.
        impl_->data().set("alpha", arma::vec{alpha_init});
        impl_->data().set("beta",  beta_init);
        impl_->data().set("z_u",   z_u_init);
        impl_->data().set("u",     u_init);    // derived: u_g = tau * z_u_g
        impl_->data().set("sigma", arma::vec{sigma_init});
        impl_->data().set("tau",   arma::vec{tau_init});

        // u is derived from (tau, z_u) after each step. Register refresher.
        impl_->data().register_refresher(
            "u",
            [G](const AI4BayesCode::shared_data_t& d) {
                const double tau      = d.get("tau")[0];
                const arma::vec& z_u  = d.get("z_u");
                arma::vec u(G);
                for (std::size_t g = 0; g < static_cast<std::size_t>(G); ++g)
                    u[g] = tau * z_u[g];
                return u;
            });

        // mu_fixed = alpha + X*beta (no random effect); used for predict.
        impl_->data().set("mu_fixed",
                          arma::vec(N, arma::fill::value(alpha_init)));
        impl_->data().register_refresher(
            "mu_fixed",
            [p](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const double alpha      = d.get("alpha")[0];
                const arma::vec& beta   = d.get("beta");
                const arma::vec& X_flat = d.get("X");
                // N is DERIVED from X, not captured: predict_at may replace X
                // with a different number of rows, and a captured training N
                // would read the new matrix with the old column stride.
                if (p == 0 || X_flat.n_elem % p != 0)
                    ai4b::stop("HierarchicalLM_joint: X length %zu is not a "
                               "multiple of p = %zu",
                               static_cast<std::size_t>(X_flat.n_elem), p);
                const std::size_t N = X_flat.n_elem / p;
                arma::vec mf(N);
                for (std::size_t n = 0; n < N; ++n) {
                    double xb = 0.0;
                    for (std::size_t k = 0; k < p; ++k)
                        xb += X_flat[n + k * N] * beta[k];
                    mf[n] = alpha + xb;
                }
                return mf;
            });

        // Dependency DAG: joint block's context needs y, X, g_idx_1based, p,
        // G. tau and sigma come from the block's own sub-params, NOT from
        // ctx. Key dependencies under the JOINT BLOCK NAME.
        impl_->data().declare_dependencies(
            "ncr_joint", {"y", "X", "g_idx_1based", "p", "G"});

        // The joint block invalidates mu_fixed and u when it updates.
        impl_->data().declare_invalidates(
            "ncr_joint", {"mu_fixed", "u"});
        // Every set_current call that writes alpha, beta, z_u, tau or X
        // recomputes both.
        impl_->data().declare_refreshed_after_set_current({"mu_fixed", "u"});

        // Predict DAG (edges keyed by sub-param name or derived node name).
        // X and g_idx_1based index the SAME observations: y_rep needs the
        // group each row belongs to. Supplying only X therefore leaves y_rep
        // not predictable, while mu_fixed = alpha + X*beta still is.
        // g_idx_1based is a LABEL of the rows: supplied alone (one label per
        // row of the current X) it relabels those rows, so mu_fixed and
        // y_rep are computed at the current X.
        impl_->data().declare_data_input_group({"X", "g_idx_1based"});
        impl_->data().declare_data_input_labels({"g_idx_1based"});
        N_ = N;
        p_ = p;
        G_ = static_cast<std::size_t>(G);
        impl_->data().declare_predict_edges("X",        {"mu_fixed"});
        impl_->data().declare_predict_edges("alpha",    {"mu_fixed"});
        impl_->data().declare_predict_edges("beta",     {"mu_fixed"});
        impl_->data().declare_predict_edges("mu_fixed", {"y_rep"});
        impl_->data().declare_predict_edges("u",        {"y_rep"});
        impl_->data().declare_predict_edges("g_idx_1based", {"y_rep"});
        impl_->data().declare_predict_edges("tau",      {"y_rep"});
        impl_->data().declare_predict_edges("sigma",    {"y_rep"});

        // Generative DAG: tau -> u (VIZ-ONLY context edge).
        impl_->data().declare_context_edges("tau", {"u"});

        // y_rep stochastic refresher: reads alpha, beta, u (natural scale), sigma.
        impl_->data().set("y_rep", arma::vec(N, arma::fill::zeros));
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d,
               std::mt19937_64& rng) {
                const arma::vec& mf  = d.get("mu_fixed");   // alpha + X*beta
                const arma::vec& u   = d.get("u");          // natural-scale u, length G
                const arma::vec& gix = d.get("g_idx_1based");   // 1-based
                const double tau     = d.get("tau")[0];
                const double s       = d.get("sigma")[0];
                const std::size_t G  = u.n_elem;
                // Derived, not captured -- see the mu_fixed refresher.
                const std::size_t N  = mf.n_elem;
                if (gix.n_elem != N)
                    ai4b::stop("HierarchicalLM_joint: g_idx_1based has %zu "
                               "entries but X has %zu rows -- they index the "
                               "same observations and must be replaced together",
                               static_cast<std::size_t>(gix.n_elem), N);
                std::normal_distribution<double> norm(0.0, 1.0);  // N(mean 0, SD 1), SD not variance; E[X] = 0
                // A group g > G (1-based) has no training rows: u_g = tau *
                // z, z ~ N(0, 1), is drawn at the first row of g and used for
                // every row of g in this call.
                std::unordered_map<std::size_t, double> u_unseen;
                arma::vec y_rep(N);
                for (std::size_t i = 0; i < N; ++i) {
                    const std::size_t g = static_cast<std::size_t>(gix[i]) - 1;   // 0-based
                    double re;
                    if (g < G) {
                        re = u[g];
                    } else {
                        auto it = u_unseen.find(g);
                        if (it == u_unseen.end())
                            it = u_unseen.emplace(g, tau * norm(rng)).first;
                        re = it->second;
                    }
                    y_rep[i] = mf[i] + re + s * norm(rng);
                }
                return y_rep;
            });

        // ---- ONE joint_nuts_block over (alpha, beta, z_u, tau, sigma) ----
        {
            joint_nuts_block_config cfg;
            cfg.name = "ncr_joint";

            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "alpha", 1,
                                      joint_constraint::REAL });
            if (p > 0) {
                cfg.sub_params.push_back(
                    joint_nuts_sub_param{ "beta", p,
                                          joint_constraint::REAL });
            }
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "z_u", static_cast<std::size_t>(G),
                                      joint_constraint::REAL });
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "tau", 1,
                                      joint_constraint::POSITIVE });
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "sigma", 1,
                                      joint_constraint::POSITIVE });

            // Initial natural-scale vector: [alpha, beta, z_u, tau, sigma].
            const std::size_t dim = 1 + p + G + 2;
            arma::vec init_cat(dim);
            init_cat[0] = alpha_init;
            for (std::size_t k = 0; k < p; ++k) init_cat[1 + k] = 0.0;
            for (std::size_t g = 0; g < static_cast<std::size_t>(G); ++g)
                init_cat[1 + p + g] = 0.0;
            init_cat[p + G + 1] = tau_init;
            init_cat[p + G + 2] = sigma_init;
            cfg.initial_cat = init_cat;

            cfg.log_density_grad    = &ncr_joint_log_density;
            // RULE: cfg.use_diagonal_metric = true (per mandate).
            cfg.use_diagonal_metric = true;
            cfg.n_warmup_first_call = 800;

            impl_->add_child(std::make_unique<joint_nuts_block>(std::move(cfg)));
        }

        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        // X may be written alone with a new N; y and g_idx_1based have to
        // follow with that N before a sweep.
        const std::size_t N_X = p_ ? impl_->data().get("X").n_elem / p_ : N_;
        const std::size_t N_y = impl_->data().get("y").n_elem;
        const std::size_t N_g = impl_->data().get("g_idx_1based").n_elem;
        if (N_X != N_y || N_X != N_g)
            ai4b::stop("HierarchicalLM_joint::step: X has %d rows, y has length "
                       "%d and g_idx_1based has length %d; write the other keys "
                       "with the same N first", static_cast<int>(N_X),
                       static_cast<int>(N_y), static_cast<int>(N_g));
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    // get_current: the joint slots alpha, beta, z_u, tau, sigma (NATURAL
    // scale) and the derived u = tau * z_u (read-only).
    // Backend-neutral: returns a state_map (map<string,arma::vec>); scalars
    // are length-1 arma::vec, vectors are passed through as-is. The
    // rcpp_wrap.hpp / pybind glue converts to an R list / Python dict.
    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["alpha"] = impl_->data().get("alpha");   // length-1
        out["beta"]  = impl_->data().get("beta");    // length p
        out["z_u"]   = impl_->data().get("z_u");     // length G
        out["u"]     = impl_->data().get("u");       // length G
        out["sigma"] = impl_->data().get("sigma");   // length-1
        out["tau"]   = impl_->data().get("tau");     // length-1
        return out;
    }

    // get_current(TRUE) adds the DATA keys under their constructor names:
    // y (length N), X (N x p, flattened column-major) and g_idx_1based
    // (length N, 1-based), in the encoding set_current takes.
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["y"]            = impl_->data().get("y");
            out["X"]            = impl_->data().get("X");
            out["g_idx_1based"] = impl_->data().get("g_idx_1based");
        }
        return out;
    }

    // set_current: any subset of the parameters {alpha, beta, z_u, tau,
    // sigma} and the DATA keys {y, X, g_idx_1based}. u is derived from (tau,
    // z_u) and recomputed: as a key it is read-only and changes nothing (set
    // z_u instead). X leads N: written alone it may change N, and y and
    // g_idx_1based follow with that N.
    // Backend-neutral: takes a state_map (map<string,arma::vec>); read each
    // entry via params.find, no Rcpp::as.
    void set_current(const AI4BayesCode::state_map& params) {
        // A key outside this list (a typo, the STRUCTURE argument G) changes
        // nothing and gives one warning.
        ai4b::warn_ignored_set_current_keys("HierarchicalLM_joint::set_current", params,
            {"alpha", "beta", "z_u", "tau", "sigma",   // parameters (joint slots)
             "u",                                    // read-only: u = tau * z_u
             "y", "X", "g_idx_1based"});             // DATA, constructor names
        auto& joint_blk = dynamic_cast<joint_nuts_block&>(impl_->child(0));
        const auto end  = params.end();
        const auto it_a = params.find("alpha"), it_b = params.find("beta"),
                   it_z = params.find("z_u"),   it_t = params.find("tau"),
                   it_s = params.find("sigma"), it_y = params.find("y"),
                   it_X = params.find("X"),     it_g = params.find("g_idx_1based");

        // Every key is checked before anything is written, so a call that
        // raises leaves the state unchanged.
        if (it_a != end && it_a->second.n_elem != 1)
            ai4b::stop("HierarchicalLM_joint::set_current: alpha has length %d, "
                       "expected 1", static_cast<int>(it_a->second.n_elem));
        if (it_b != end && it_b->second.n_elem != p_)
            ai4b::stop("HierarchicalLM_joint::set_current: beta has length %d, "
                       "expected p = %d", static_cast<int>(it_b->second.n_elem),
                       static_cast<int>(p_));
        if (it_z != end && it_z->second.n_elem != G_)
            ai4b::stop("HierarchicalLM_joint::set_current: z_u has length %d, "
                       "expected G = %d", static_cast<int>(it_z->second.n_elem),
                       static_cast<int>(G_));
        if (it_t != end && !(it_t->second.n_elem == 1 && it_t->second[0] > 0.0))
            ai4b::stop("HierarchicalLM_joint::set_current: tau must be one "
                       "positive value (got %d value(s))",
                       static_cast<int>(it_t->second.n_elem));
        if (it_s != end && !(it_s->second.n_elem == 1 && it_s->second[0] > 0.0))
            ai4b::stop("HierarchicalLM_joint::set_current: sigma must be one "
                       "positive value (got %d value(s))",
                       static_cast<int>(it_s->second.n_elem));
        std::size_t N_new = N_;
        if (it_X != end) {
            const std::size_t nX = it_X->second.n_elem;
            if (p_ == 0 || nX == 0 || nX % p_ != 0)
                ai4b::stop("HierarchicalLM_joint::set_current: X has %d elements, "
                           "not a positive multiple of p = %d; construct a new "
                           "model to change p", static_cast<int>(nX),
                           static_cast<int>(p_));
            N_new = nX / p_;
        }
        if (it_y != end && it_y->second.n_elem != N_new)
            ai4b::stop("HierarchicalLM_joint::set_current: y has length %d, "
                       "expected N = %d (the rows of X)",
                       static_cast<int>(it_y->second.n_elem), static_cast<int>(N_new));
        arma::vec g_new;
        if (it_g != end) {
            const arma::vec& g = it_g->second;
            if (g.n_elem != N_new)
                ai4b::stop("HierarchicalLM_joint::set_current: g_idx_1based has "
                           "length %d, expected N = %d (the rows of X)",
                           static_cast<int>(g.n_elem), static_cast<int>(N_new));
            g_new.set_size(g.n_elem);
            for (std::size_t n = 0; n < g.n_elem; ++n) {
                const double gn = std::round(g[n]);    // the constructor's rounding
                if (!(gn >= 1.0 && gn <= static_cast<double>(G_)))
                    ai4b::stop("HierarchicalLM_joint::set_current: g_idx_1based[%d] "
                               "= %g is not in 1..G = %d", static_cast<int>(n + 1),
                               g[n], static_cast<int>(G_));
                g_new[n] = gn;
            }
        }

        // Write every copy step() uses: the joint block and shared_data.
        const bool touch_joint = it_a != end || it_b != end || it_z != end ||
                                 it_t != end || it_s != end;
        if (touch_joint) {
            arma::vec cat(1 + p_ + G_ + 2);   // [alpha, beta (p), z_u (G), tau, sigma]
            cat[0] = (it_a != end ? it_a->second : impl_->data().get("alpha"))[0];
            if (p_ > 0)
                cat.subvec(1, p_) = (it_b != end ? it_b->second : impl_->data().get("beta"));
            cat.subvec(1 + p_, p_ + G_) =
                (it_z != end ? it_z->second : impl_->data().get("z_u"));
            cat[p_ + G_ + 1] = (it_t != end ? it_t->second : impl_->data().get("tau"))[0];
            cat[p_ + G_ + 2] = (it_s != end ? it_s->second : impl_->data().get("sigma"))[0];
            joint_blk.set_current(cat);
            // shared keys = the values the block publishes: a constrained slot round-trips
            // through its transform (exp(log v) can differ from v in the last bit)
            for (const auto& kv : joint_blk.current_named_outputs()) impl_->data().set(kv.first, kv.second);
        }
        if (it_X != end) {
            impl_->data().set("X", it_X->second);
            if (N_new != N_) {
                impl_->data().set("y_rep", arma::vec(N_new, arma::fill::zeros));
                if (keep_history_) clear_history();   // the mixin's
                N_ = N_new;
            }
        }
        if (it_y != end) impl_->data().set("y", it_y->second);
        if (it_g != end) impl_->data().set("g_idx_1based", g_new);
        // u = tau * z_u and mu_fixed = alpha + X beta, by the refreshers
        // step() uses (declared refreshed after set_current).
        if (touch_joint || it_X != end)
            impl_->data().refresh_derived_for("ncr_joint");
    }

    AI4BayesCode::history_map get_history() const { return impl_->get_history(); }

    // Backend-neutral predict_at: takes a state_map of replaced data inputs
    // (X and/or g_idx_1based; empty for the current data) and returns a
    // history_map (map<string,arma::mat>). The rcpp_wrap.hpp / pybind glue
    // converts each matrix to an R matrix / Python 2D array. Formula and the
    // rule for groups > G: "Prediction" in the file header.
    /// One-argument form: predict_at(new_data) equals
    /// predict_at(new_data, false). The overload below adds the switch.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    /// keep_history = true and last_draw_only = false: one row per stored
    /// draw d, computed by impl_->predict_at from draw d's alpha, beta, tau,
    /// sigma and u_d = tau_d * z_u_d. Otherwise one row from the current
    /// state. Every value is drawn with predict_rng_.
    AI4BayesCode::history_map
    predict_at(const AI4BayesCode::state_map& new_data,
            bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        // A key that is not a declared data input (X, g_idx_1based) -- the
        // earlier 0-based key g_idx among them -- is ignored, with one
        // warning.
        ai4b::warn_ignored_predict_keys("HierarchicalLM_joint::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());

        // X arrives vectorised column-major (N_new * p). g_idx_1based: one
        // integer >= 1 per row of X, or per row of the current X when X is
        // absent; an entry > G is a group with no training rows. Either may
        // be supplied on its own -- with only X, g_idx_1based (a member of
        // the co-indexed group that is not a label) is withheld, so the
        // predict DAG computes mu_fixed and leaves y_rep out; with only
        // g_idx_1based (a label of the rows), mu_fixed and y_rep at the
        // current X.
        auto it_X = new_data.find("X");
        auto it_g = new_data.find("g_idx_1based");
        const bool has_X = it_X != new_data.end();
        const bool has_g = it_g != new_data.end();
        std::size_t N_rows = N_;
        if (has_X) {
            if (p_ == 0 || it_X->second.n_elem == 0 || it_X->second.n_elem % p_ != 0)
                ai4b::stop("HierarchicalLM_joint::predict_at: X has %zu elements, "
                           "not a positive multiple of p = %zu (X is N_new x p, "
                           "vectorised column-major)",
                           static_cast<std::size_t>(it_X->second.n_elem), p_);
            N_rows = it_X->second.n_elem / p_;
        }
        if (has_g) {
            const arma::vec& g = it_g->second;
            if (g.n_elem != N_rows)
                ai4b::stop("HierarchicalLM_joint::predict_at: g_idx_1based has "
                           "%zu entries but %s has %zu rows",
                           static_cast<std::size_t>(g.n_elem),
                           has_X ? "X" : "the current X", N_rows);
            // An integer-valued double in [1, 2^53]: every such value is
            // exact, and its conversion to std::size_t is defined.
            for (std::size_t i = 0; i < g.n_elem; ++i)
                if (!(g[i] >= 1.0 && g[i] <= 9007199254740992.0 &&
                      g[i] == std::floor(g[i])))
                    ai4b::stop("HierarchicalLM_joint::predict_at: "
                               "g_idx_1based[%zu] = %g is not an integer in "
                               "[1, 2^53] (g_idx_1based is 1-based)", i + 1, g[i]);
        }

        // Data inputs: the supplied value, else the current one -- except
        // g_idx_1based when X is supplied without it (withheld).
        block_context data_in;
        data_in["X"] = has_X ? it_X->second : impl_->data().get("X");
        if (has_g)
            data_in["g_idx_1based"] = it_g->second;
        else if (!has_X)
            data_in["g_idx_1based"] = impl_->data().get("g_idx_1based");

        AI4BayesCode::history_map out;

        if (!use_history) {
            // The keys the history path installs per draw, at the current
            // state, so mu_fixed and y_rep are recomputed from them.
            block_context replaced = data_in;
            for (const char* k : {"alpha", "beta", "u", "tau", "sigma"})
                replaced[k] = impl_->data().get(k);
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History mode: alpha, beta, tau and sigma are stored joint slots.
        // u is DERIVED, not stored (the joint block samples z_u and u_g =
        // tau * z_u_g, see the model description at the top of this file),
        // so u_d is formed with the formula of the "u" refresher.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& alpha_hist = hist.at("alpha");   // n_draws x 1
        const arma::mat& beta_hist  = hist.at("beta");    // n_draws x p
        const arma::mat& z_u_hist   = hist.at("z_u");     // n_draws x G
        const arma::mat& tau_hist   = hist.at("tau");     // n_draws x 1
        const arma::mat& sigma_hist = hist.at("sigma");   // n_draws x 1
        const arma::uword n_draws = alpha_hist.n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced = data_in;
            replaced["alpha"] = alpha_hist.row(d).t();
            replaced["beta"]  = beta_hist.row(d).t();
            replaced["u"]     = tau_hist(d, 0) * z_u_hist.row(d).t();
            replaced["tau"]   = tau_hist.row(d).t();
            replaced["sigma"] = sigma_hist.row(d).t();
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
    // set_current and predict_at validate X / g_idx_1based against these.
    // N_: rows of the current X, the length of a g_idx_1based supplied
    // without X. G_: a label > G_ is a group with no training rows.
    std::size_t                      N_ = 0;
    std::size_t                      p_ = 0;
    std::size_t                      G_ = 0;
};

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(HierarchicalLM_joint_module) {
    Rcpp::class_<HierarchicalLM_joint>("HierarchicalLM_joint")
        .constructor<arma::vec, arma::mat, arma::vec, int,
                     double, double, int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::vec, arma::mat, arma::vec, int,
                     double, double, int, bool>(
            "NCR refactor: joint NUTS over (alpha, beta, z_u, tau, sigma). "
            "u_g = tau * z_u_g is exposed in get_current() for cross-val. "
            "Args: y, X (N x p), g_idx_1based (1-based group of each row, "
            "length N) -- DATA; G (number of groups) -- STRUCTURE; "
            "sigma_init (>0, default 1.0), tau_init (>0, default 1.0), "
            "rng_seed (default 1), keep_history (default FALSE).")
        .method("step", (void (HierarchicalLM_joint::*)())    &HierarchicalLM_joint::step, "Run one sweep.")
        .method("step", (void (HierarchicalLM_joint::*)(int)) &HierarchicalLM_joint::step,
                "Run n Gibbs sweeps (each is one joint NUTS step).")
        AI4BAYESCODE_BIND_GET_CURRENT(HierarchicalLM_joint)
        .method("set_current",  &HierarchicalLM_joint::set_current,
                "set_current(list(...)): any subset of the parameter keys "
                "alpha (length 1), beta (length p), z_u (length G), tau and "
                "sigma (length 1, > 0); the read-only key u = tau * z_u, "
                "which changes nothing (set z_u to change u); the DATA keys "
                "y (length N), X (N x p, flattened column-major) and "
                "g_idx_1based (length N, 1-based, entries in 1..G). X leads "
                "N: written alone it may change N (step() then raises until "
                "y and g_idx_1based are written with that N; a change of N "
                "empties the history); y and g_idx_1based written alone have "
                "the current N; p is fixed (construct a new model to change "
                "it). G is fixed at construction. Any other key is ignored, "
                "with one warning; a value of the wrong length or range "
                "raises and changes nothing; no history row is added.")
        .method("predict_at",
                (AI4BayesCode::history_map (HierarchicalLM_joint::*)(const AI4BayesCode::state_map&) const)
                    &HierarchicalLM_joint::predict_at,
                "predict_at(new_data): new_data = list(X = <N_new x p>, "
                "g_idx_1based = <1-based group of each row>), either one "
                "alone, or list() for the current data. g_idx_1based: "
                "integers >= 1, one per row of X (per row of the current X "
                "without X); for an entry > G the group's random effect is "
                "drawn from N(0, tau^2), once per group and draw. With X "
                "alone, y_rep is left out (the groups of the new rows are "
                "not given). Any other key, the earlier 0-based g_idx among "
                "them, is ignored, with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (HierarchicalLM_joint::*)(const AI4BayesCode::state_map&, bool) const)
                    &HierarchicalLM_joint::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",      &HierarchicalLM_joint::get_dag)
        .method("get_history",  &HierarchicalLM_joint::get_history)
        AI4BAYESCODE_BIND_READAPT_NUTS(HierarchicalLM_joint)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(HierarchicalLM_joint);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(HierarchicalLM_joint, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<HierarchicalLM_joint>(m, "HierarchicalLM_joint")
        .def(pybind11::init<arma::vec, arma::mat, arma::vec, int,
                            double, double, int, bool>(),
             pybind11::arg("y"),
             pybind11::arg("X"),
             pybind11::arg("g_idx_1based"),
             pybind11::arg("G"),
             pybind11::arg("sigma_init") = 1.0,
             pybind11::arg("tau_init")   = 1.0,
             pybind11::arg("rng_seed")   = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (HierarchicalLM_joint::*)())    &HierarchicalLM_joint::step, "Run one sweep.")
        .def("step", (void (HierarchicalLM_joint::*)(int)) &HierarchicalLM_joint::step,
             pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(HierarchicalLM_joint)
        .def("set_current",  &HierarchicalLM_joint::set_current,
             pybind11::arg("params"),
             "set_current(params): any subset of alpha, beta, z_u, tau, sigma; "
             "u is read-only (no change); the DATA keys y, X (N x p, flattened "
             "column-major) and g_idx_1based (1-based). X leads N: written "
             "alone it may change N, and y and g_idx_1based follow with that "
             "N. G is fixed at construction. Any other key is ignored, with "
             "one warning.")
        .def("predict_at",
             (AI4BayesCode::history_map (HierarchicalLM_joint::*)(const AI4BayesCode::state_map&, bool) const)
                 &HierarchicalLM_joint::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false,
             "predict_at(new_data, last_draw_only=False): new_data = "
             "{'X': <N_new x p, flattened column-major>, 'g_idx_1based': "
             "<1-based group of each row>}, either one alone, or {} for the "
             "current data. g_idx_1based: integers >= 1, one per row of X "
             "(per row of the current X without X); for an entry > G the "
             "group's random effect is drawn from N(0, tau^2), once per group "
             "and draw. Any other key, the earlier 0-based g_idx among them, "
             "is ignored, with one warning.")
        .def("get_dag",      &HierarchicalLM_joint::get_dag)
        .def("get_history",  &HierarchicalLM_joint::get_history)
        AI4BAYESCODE_PYBIND_READAPT_NUTS(HierarchicalLM_joint)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(HierarchicalLM_joint);
}
#endif

#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
//==============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (pure C++; no Rcpp, no pybind).
//
//  Simulates a hierarchical linear model with G groups from a KNOWN truth,
//  fits via the joint-NUTS block (NCR over alpha, beta, z_u, tau, sigma), and
//  checks posterior-mean recovery of the fixed effects (alpha, beta), the
//  residual scale (sigma), and the random-effect scale (tau). Also confirms
//  the fit beats a naive intercept-only baseline (pooled mean of y) in RMSE.
//==============================================================================
#include <cstdio>
int main() {
    // ---- KNOWN truth -------------------------------------------------------
    const std::size_t G          = 8;     // number of groups
    const std::size_t p          = 2;     // number of covariates
    const std::size_t per_group  = 30;    // obs per group
    const std::size_t N          = G * per_group;

    const double alpha_true      = 1.5;
    const arma::vec beta_true     = {2.0, -1.0};
    const double sigma_true      = 0.7;   // residual scale
    const double tau_true        = 1.2;   // random-effect scale

    std::mt19937_64 sim_rng(2024);
    std::normal_distribution<double> norm(0.0, 1.0);  // N(mean 0, SD 1), SD not variance; E[X] = 0

    // Group random effects u_g ~ N(0, tau^2).
    arma::vec u_true(G);
    for (std::size_t g = 0; g < G; ++g) u_true[g] = tau_true * norm(sim_rng);

    // Design matrix X (N x p), group index g_idx (1-based), response y.
    arma::mat  X(N, p);
    arma::vec  g_idx_1based(N);
    arma::vec  y(N);
    for (std::size_t n = 0; n < N; ++n) {
        const std::size_t g = n / per_group;     // balanced design
        g_idx_1based[n] = static_cast<double>(g) + 1.0;
        double mu = alpha_true + u_true[g];
        for (std::size_t k = 0; k < p; ++k) {
            const double xnk = norm(sim_rng);
            X(n, k) = xnk;
            mu += beta_true[k] * xnk;
        }
        y[n] = mu + sigma_true * norm(sim_rng);
    }

    // ---- Fit ---------------------------------------------------------------
    HierarchicalLM_joint model(y, X, g_idx_1based, static_cast<int>(G),
                               /*sigma_init=*/1.0, /*tau_init=*/1.0,
                               /*rng_seed=*/11, /*keep_history=*/false);
    model.step(800);   // extra warmup beyond the block's internal adaptation

    // ---- Sample posterior, accumulate means --------------------------------
    const int M = 3000;
    double alpha_bar = 0.0, sigma_bar = 0.0, tau_bar = 0.0;
    arma::vec beta_bar(p, arma::fill::zeros);
    arma::vec u_bar(G, arma::fill::zeros);
    for (int s = 0; s < M; ++s) {
        model.step(1);
        const auto cur = model.get_current();
        alpha_bar += cur.at("alpha")[0];
        sigma_bar += cur.at("sigma")[0];
        tau_bar   += cur.at("tau")[0];
        beta_bar  += cur.at("beta");
        u_bar     += cur.at("u");
    }
    const double Md = static_cast<double>(M);
    alpha_bar /= Md;
    sigma_bar /= Md;
    tau_bar   /= Md;
    beta_bar  /= Md;
    u_bar     /= Md;

    // ---- In-sample fit RMSE vs naive pooled-mean baseline ------------------
    double sse_fit = 0.0, sse_naive = 0.0;
    const double y_mean = arma::mean(y);
    for (std::size_t n = 0; n < N; ++n) {
        const std::size_t g = static_cast<std::size_t>(g_idx_1based[n]) - 1;
        double mu = alpha_bar + u_bar[g];
        for (std::size_t k = 0; k < p; ++k) mu += beta_bar[k] * X(n, k);
        const double r_fit   = y[n] - mu;
        const double r_naive = y[n] - y_mean;
        sse_fit   += r_fit * r_fit;
        sse_naive += r_naive * r_naive;
    }
    const double rmse_fit   = std::sqrt(sse_fit   / static_cast<double>(N));
    const double rmse_naive = std::sqrt(sse_naive / static_cast<double>(N));

    // ---- Report ------------------------------------------------------------
    std::printf("HierarchicalLM_joint demo (G=%zu, p=%zu, N=%zu)\n",
                G, p, N);
    std::printf("  alpha_hat=%.3f (truth %.2f)\n", alpha_bar, alpha_true);
    for (std::size_t k = 0; k < p; ++k)
        std::printf("  beta[%zu]_hat=%.3f (truth %.2f)\n",
                    k, beta_bar[k], beta_true[k]);
    std::printf("  sigma_hat=%.3f (truth %.2f)\n", sigma_bar, sigma_true);
    std::printf("  tau_hat=%.3f (truth %.2f)\n",   tau_bar,   tau_true);
    std::printf("  RMSE fit=%.3f  vs  naive pooled-mean=%.3f\n",
                rmse_fit, rmse_naive);

    // ---- PASS criteria (derived from actual computed comparisons) ----------
    bool ok_alpha = std::abs(alpha_bar - alpha_true) < 0.5;
    bool ok_beta  = true;
    for (std::size_t k = 0; k < p; ++k)
        ok_beta = ok_beta && (std::abs(beta_bar[k] - beta_true[k]) < 0.3);
    bool ok_sigma = std::abs(sigma_bar - sigma_true) < 0.3;
    bool ok_tau   = std::abs(tau_bar   - tau_true)   < 0.8;  // tau noisier (G=8)
    bool ok_rmse  = rmse_fit < rmse_naive;                   // beats baseline

    const bool ok = ok_alpha && ok_beta && ok_sigma && ok_tau && ok_rmse;
    std::printf("%s\n",
                ok ? "[demo PASS] joint-NUTS recovers hierarchical LM params"
                   : "[demo FAIL]");
    return ok ? 0 : 1;
}
#endif
