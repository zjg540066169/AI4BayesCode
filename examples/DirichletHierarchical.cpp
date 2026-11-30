// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  DirichletHierarchical.cpp
//
//  Hierarchical Dirichlet model. (s, kappa, theta) are sampled together by a
//  single joint_nuts_block: they are tightly coupled -- s and kappa share a
//  kappa*s_i argument to lgamma, and s and theta share the Dirichlet prior
//  alpha = theta/P -- so one HMC trajectory mixes the dependence directly.
//
//  Model (identical to DirichletHierarchical.cpp)
//  -----------------------------------------------
//      s_k | s, kappa         ~ Dirichlet(kappa * s),   k = 1..K
//      s                      ~ Dirichlet(theta/P, ..., theta/P)
//      kappa                  ~ Gamma(shape = 1, rate = 1)    ( == Exp(1) )
//      theta / (theta + P)    ~ Beta(a, b)
//
//  Sub-params: [{s, P, SIMPLEX}, {kappa, 1, POSITIVE}, {theta, 1, POSITIVE}].
//  Concatenated natural vector: x = [s(0)...s(P-1), kappa, theta], length P+2.
//
//  JOINT natural-scale log-density (each model term EXACTLY ONCE):
//
//    log p(s, kappa, theta | L, K) =
//        sum_i [ -K * lgamma(kappa*s_i) + kappa*s_i*L_i + (theta/P-1)*log s_i ]
//      + K * lgamma(kappa) - kappa
//      + lgamma(theta) - P*lgamma(theta/P) + (a-1)*log(theta) - (a+b)*log(theta+P)
//
//  The three original per-block conditionals SHARE cross-terms:
//    - The s conditional contains kappa cross-terms and the Dir(s) kernel.
//    - The kappa conditional ALSO contains -K*sum_i lgamma(kappa*s_i) and
//      kappa*sum_i s_i*L_i from the observation likelihood. These are ALREADY
//      in the s block's sum, so kappa contributes ONLY its unique terms:
//      K*lgamma(kappa) (Dir-normalizer contribution) and -kappa (Exp(1) prior).
//    - The theta conditional also contains (theta/P-1)*sum_i log s_i (already
//      in the s block sum), so theta contributes ONLY its normalizer and prior.
//
//  Gradients (natural scale, no Jacobians -- joint_nuts_block adds them):
//    d/d s_i   = -K*kappa*psi(kappa*s_i) + kappa*L_i + (theta/P-1)/s_i
//    d/d kappa = K*psi(kappa) - K*sum_i s_i*psi(kappa*s_i) + sum_i s_i*L_i - 1
//    d/d theta = psi(theta) - psi(theta/P) + (1/P)*sum_i log s_i
//                + (a-1)/theta - (a+b)/(theta+P)
//
//  joint_nuts_block adds per-slice Jacobians (stick-breaking for s, log for
//  kappa and theta) internally; this function stays on the NATURAL scale.
// ============================================================================
//
// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("DirichletHierarchical")
//   set.seed(2026)
//   ## Simulate K=400 simplexes ~ Dirichlet(kappa_true * s_true): well
//   ## replicated (400 obs to identify a length-4 base simplex + kappa + theta).
//   P <- 4L; K <- 400L; kappa_true <- 30
//   s_true <- c(0.50, 0.25, 0.15, 0.10); s_true <- s_true / sum(s_true)
//   rdir <- function(a) { g <- rgamma(length(a), shape = a, rate = 1); g / sum(g) }
//   S_obs <- t(replicate(K, pmax(rdir(kappa_true * s_true), 1e-8)))
//   S_obs <- S_obs / rowSums(S_obs)
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(DirichletHierarchical, S_obs, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(DirichletHierarchical,
//            S_obs,               # K x P matrix of observed simplexes
//            rng_seed = 7L,       # 0 = random
//            keep_history = TRUE)
//   # beta_a and beta_b (the Beta hyperprior shapes on theta/(theta+P))
//   # default to 0.5 and 1.0; name either one to retune it:
//   #   new(DirichletHierarchical, S_obs, beta_a = 0.8, rng_seed = 7L)
//   m$step(2500); str(m$get_current())
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(2026)
//   ## Simulate K=400 simplexes ~ Dirichlet(kappa_true * s_true).
//   P, K, kappa_true = 4, 400, 30.0
//   s_true = np.array([0.50, 0.25, 0.15, 0.10]); s_true = s_true / s_true.sum()
//   def rdir(a):
//       g = rng.gamma(shape=a, scale=1.0); return g / g.sum()
//   S_obs = np.vstack([np.maximum(rdir(kappa_true * s_true), 1e-8) for _ in range(K)])
//   S_obs = S_obs / S_obs.sum(axis=1, keepdims=True)
//   Mod = AI4BayesCode.example("DirichletHierarchical")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.DirichletHierarchical(S_obs, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.DirichletHierarchical(S_obs, rng_seed=7, keep_history=True)  # beta_a 0.5, beta_b 1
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
#include <cstring>
#include <limits>
#include <memory>
#include <random>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::joint_nuts_block;
using AI4BayesCode::joint_nuts_block_config;
using AI4BayesCode::joint_nuts_sub_param;
using AI4BayesCode::joint_constraint;

namespace constraints = AI4BayesCode::constraints;

namespace {

// ----------------------------------------------------------------------------
//  Joint natural-scale log-density of (s, kappa, theta) given (L, K, a, b).
//
//  x layout: [s(0), ..., s(P-1), kappa, theta],  length P+2.
//
//  log p(s, kappa, theta | L, K, beta_a, beta_b) =
//      sum_i [ -K*lgamma(kappa*s_i) + kappa*s_i*L_i + (theta/P-1)*log s_i ]
//    + K*lgamma(kappa) - kappa
//    + lgamma(theta) - P*lgamma(theta/P) + (a-1)*log(theta) - (a+b)*log(theta+P)
//
//  Cross-term accounting (to avoid double-counting):
//    The s conditional includes: -K*lgamma(kappa*s_i)+kappa*s_i*L_i+(theta/P-1)*log s_i.
//    kappa's conditional also has those kappa-s cross-terms, so kappa contributes
//    ONLY its unique prior terms: K*lgamma(kappa) - kappa.
//    theta's conditional also has (theta/P-1)*sum log s_i, so theta contributes
//    ONLY its normalizer and hyperprior.
//
//  joint_nuts_block adds Jacobians for each slice (SIMPLEX stick-breaking,
//  POSITIVE log) internally; NO Jacobians here.
// ----------------------------------------------------------------------------
double s_kappa_theta_joint_log_density(const arma::vec& x,
                                       const block_context& ctx,
                                       arma::vec* grad_nat) {
    const arma::vec& L  = ctx.at("L");         // length P
    const double K      = ctx.at("K")[0];
    const double a      = ctx.at("beta_a")[0];
    const double b      = ctx.at("beta_b")[0];
    const std::size_t P = L.n_elem;

    // Slice the concatenated vector.
    const double kappa  = x[P];
    const double theta  = x[P + 1];

    if (kappa <= 0.0 || theta <= 0.0) {
        if (grad_nat) grad_nat->set_size(P + 2);
        return -std::numeric_limits<double>::infinity();
    }

    const double Pd     = static_cast<double>(P);
    const double alpha  = theta / Pd;          // Dirichlet shape parameter for s

    // --- Accumulate the s-block sum and kappa/theta shared summands --------
    double sum_log_s   = 0.0;   // sum_i log s_i  (needed for theta grad)
    double sum_s_L     = 0.0;   // sum_i s_i * L_i
    double sum_lgamma_ks = 0.0; // sum_i lgamma(kappa * s_i)
    double sum_s_psi_ks  = 0.0; // sum_i s_i * psi(kappa * s_i)

    double lp_s = 0.0;
    for (std::size_t i = 0; i < P; ++i) {
        const double si = x[i];
        if (si <= 0.0) {
            if (grad_nat) grad_nat->set_size(P + 2);
            return -std::numeric_limits<double>::infinity();
        }
        const double ks  = kappa * si;
        const double lsi = std::log(si);
        const double lgks = ai4b::lgammafn(ks);
        sum_log_s     += lsi;
        sum_s_L       += si * L[i];
        sum_lgamma_ks += lgks;
        sum_s_psi_ks  += si * ai4b::digamma(ks);
        lp_s += -K * lgks + kappa * si * L[i] + (alpha - 1.0) * lsi;
    }

    // kappa unique terms: K*lgamma(kappa) - kappa
    const double lp_kappa = K * ai4b::lgammafn(kappa) - kappa;

    // theta unique terms: lgamma(theta) - P*lgamma(theta/P) + (a-1)*log(theta)
    //                     - (a+b)*log(theta+P)
    const double lp_theta =
          ai4b::lgammafn(theta)
        - Pd * ai4b::lgammafn(alpha)
        + (a - 1.0) * std::log(theta)
        - (a + b) * std::log(theta + Pd);

    const double lp = lp_s + lp_kappa + lp_theta;

    if (!std::isfinite(lp)) {
        if (grad_nat) grad_nat->set_size(P + 2);
        return -std::numeric_limits<double>::infinity();
    }

    if (grad_nat) {
        grad_nat->set_size(P + 2);
        // d/d s_i = -K*kappa*psi(kappa*s_i) + kappa*L_i + (alpha-1)/s_i
        for (std::size_t i = 0; i < P; ++i) {
            const double si = x[i];
            const double ks = kappa * si;
            (*grad_nat)[i] =
                  -K * kappa * ai4b::digamma(ks)
                + kappa * L[i]
                + (alpha - 1.0) / si;
        }
        // d/d kappa = K*psi(kappa) - K*sum_i s_i*psi(kappa*s_i) + sum_i s_i*L_i - 1
        (*grad_nat)[P] =
              K * ai4b::digamma(kappa)
            - K * sum_s_psi_ks
            + sum_s_L
            - 1.0;
        // d/d theta = psi(theta) - psi(theta/P) + (1/P)*sum_i log s_i
        //             + (a-1)/theta - (a+b)/(theta+P)
        (*grad_nat)[P + 1] =
              ai4b::digamma(theta)
            - ai4b::digamma(alpha)
            + sum_log_s / Pd
            + (a - 1.0) / theta
            - (a + b) / (theta + Pd);
    }
    return lp;
}

} // anonymous namespace

// ============================================================================
//  User-facing class exposed to R.
// ============================================================================

class DirichletHierarchical : public AI4BayesCode::kernel_control_mixin<DirichletHierarchical> {
    friend class AI4BayesCode::kernel_control_mixin<DirichletHierarchical>;
public:
    DirichletHierarchical(const arma::mat& S_obs,  // K x P matrix of data
                               double beta_a = 0.5,
                               double beta_b = 1.0,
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
          impl_(std::make_unique<composite_block>("DirichletHierarchical")),
          keep_history_(keep_history)
    {
        const int K = static_cast<int>(S_obs.n_rows);
        const int P = static_cast<int>(S_obs.n_cols);
        if (K < 1) {
            ai4b::stop("S_obs must have at least 1 row");
        }
        if (P < 2) {
            ai4b::stop("S_obs must have at least 2 columns");
        }
        if (beta_a <= 0.0 || beta_b <= 0.0) {
            ai4b::stop("beta_a, beta_b must be > 0");
        }

        // ---- Pick initial values internally --------------------------------
        const double kappa_init = 1.0;
        const double theta_init = beta_a / (beta_a + beta_b);

        // ---- Precompute sufficient statistic L_i = sum_k log s_{k,i} ------
        for (int k = 0; k < K; ++k) {
            for (int i = 0; i < P; ++i) {
                const double sk = S_obs(k, i);
                if (!(sk > 0.0 && std::isfinite(sk))) {
                    ai4b::stop("S_obs entries must be finite and strictly positive");
                }
            }
        }
        // S_obs flattened column-major (the encoding of set_current and
        // get_current(TRUE)); L from it by the helper set_current also uses.
        const arma::vec S_flat = arma::vectorise(S_obs);
        const arma::vec L = log_col_sums_(S_flat, static_cast<std::size_t>(K),
                                          static_cast<std::size_t>(P));

        // ---- Install fixed data -------------------------------------------
        impl_->data().set("S_obs",  S_flat);   // DATA: get_current(TRUE), set_current
        impl_->data().set("L",      L);
        impl_->data().set("K",      arma::vec{static_cast<double>(K)});
        impl_->data().set("beta_a", arma::vec{beta_a});
        impl_->data().set("beta_b", arma::vec{beta_b});

        // ---- Initial s: column means of S_obs, jittered toward Dir(1) -----
        const double s_init_alpha = 1.0;
        arma::vec s_init = arma::vectorise(arma::mean(S_obs, 0));
        s_init += s_init_alpha;
        s_init /= arma::sum(s_init);

        impl_->data().set("s",     s_init);
        impl_->data().set("kappa", arma::vec{kappa_init});
        impl_->data().set("theta", arma::vec{theta_init});

        // ---- Dependency DAG -----------------------------------------------
        // Joint block dependencies keyed under the JOINT BLOCK NAME.
        // These are the union of external data() inputs that the sub-params
        // read from data() (minus the now-internal cross-reads of each other).
        // s, kappa, theta all read L and K from data(); theta also reads
        // beta_a and beta_b. The mutual reads of s/kappa/theta are now
        // internal to the joint block.
        impl_->data().declare_dependencies("s_kappa_theta_joint",
            {"L", "K", "beta_a", "beta_b"});

        // Predict edges keyed by SUB-PARAM name (unchanged).
        impl_->data().declare_predict_edges("s",     {"y_rep"});
        impl_->data().declare_predict_edges("kappa", {"y_rep"});

        // Generative-DAG context (VIZ-ONLY; predict_at BFS never reads it).
        impl_->data().declare_context_edges("theta",  {"s"});
        impl_->data().declare_context_edges("beta_a", {"theta"});
        impl_->data().declare_context_edges("beta_b", {"theta"});

        // y_rep: one new simplex observation ~ Dirichlet(kappa * s), length P
        // (independent of the number of observed rows K).
        impl_->data().set("y_rep", arma::vec(static_cast<arma::uword>(P),
                                              arma::fill::zeros));
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d,
               std::mt19937_64& rng) {
                const arma::vec& s  = d.get("s");
                const double kappa  = d.get("kappa")[0];
                const std::size_t P = s.n_elem;
                arma::vec y_rep(P);
                double sum_g = 0.0;
                for (std::size_t k = 0; k < P; ++k) {
                    const double alpha_k = std::max(kappa * s[k], 1e-10);
                    // Gamma(shape alpha_k, scale 1), scale not rate; E[X] = alpha_k
                    std::gamma_distribution<double> gam(alpha_k, 1.0);
                    double g = gam(rng);
                    if (g < 1e-300) g = 1e-300;
                    y_rep[k] = g;
                    sum_g   += g;
                }
                if (sum_g > 0.0) y_rep /= sum_g;
                return y_rep;
            });

        // ---- ONE joint_nuts_block over (s SIMPLEX, kappa POSITIVE,
        //       theta POSITIVE), total natural dim = P+2. -----------------
        {
            joint_nuts_block_config cfg;
            cfg.name = "s_kappa_theta_joint";
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "s",    static_cast<std::size_t>(P),
                                      joint_constraint::SIMPLEX });
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "kappa", 1, joint_constraint::POSITIVE });
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "theta", 1, joint_constraint::POSITIVE });
            // initial_cat is NATURAL-scale: [s_init (P), kappa_init, theta_init].
            arma::vec init_cat(static_cast<arma::uword>(P) + 2);
            for (int i = 0; i < P; ++i) init_cat[static_cast<arma::uword>(i)] = s_init[i];
            init_cat[static_cast<arma::uword>(P)]     = kappa_init;
            init_cat[static_cast<arma::uword>(P) + 1] = theta_init;
            cfg.initial_cat = init_cat;
            cfg.log_density_grad = &s_kappa_theta_joint_log_density;
            // Simplex + two positive params at very different scales; diagonal
            // metric adapts independently per dimension.
            cfg.use_diagonal_metric = true;
            // Give the joint block more warmup runway -- adapting over (P+2)
            // dimensions with heterogeneous scales (simplex vs. positive)
            // needs more trajectory exploration than a single-param block.
            cfg.n_warmup_first_call = 800;
            impl_->add_child(std::make_unique<joint_nuts_block>(std::move(cfg)));
        }
        // Shared s, kappa and theta = the block's natural-scale values (the
        // initial values mapped to the unconstrained scale and back), so a
        // slot frozen before the first step() has after step() the value
        // get_current() reported before it, bit for bit.
        impl_->sync_child(0);

        if (keep_history_) {
            impl_->set_keep_history(true);
        }
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["s"]     = impl_->data().get("s");        // length-P simplex vector
        out["kappa"] = impl_->data().get("kappa");    // length-1 arma::vec
        out["theta"] = impl_->data().get("theta");    // length-1 arma::vec
        return out;
    }

    /// get_current(true): get_current() plus the DATA key S_obs (the K x P
    /// matrix last passed to the constructor or to set_current, flattened
    /// column-major).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) out["S_obs"] = impl_->data().get("S_obs");   // DATA, constructor name
        return out;
    }

    /// Keys: s, kappa, theta (parameters) and S_obs (DATA). A key outside
    /// {s, kappa, theta, S_obs} is ignored with one warning. Every key is
    /// validated before anything is written.
    void set_current(const AI4BayesCode::state_map& params) {
        ai4b::warn_ignored_set_current_keys("DirichletHierarchical::set_current", params,
                                            {"s", "kappa", "theta",   // parameters
                                             "S_obs"});               // DATA, constructor name
        auto& jblk = dynamic_cast<joint_nuts_block&>(impl_->child(0));
        const std::size_t P = jblk.sub_param_dim("s");
        const auto end      = params.end();
        const auto it_s     = params.find("s");
        const auto it_kappa = params.find("kappa");
        const auto it_theta = params.find("theta");
        const auto it_S     = params.find("S_obs");

        // Validate every key; nothing is written before this block ends.
        arma::vec cat_new = jblk.current();   // [s(0)...s(P-1), kappa, theta]
        if (it_s != end) {
            arma::vec s_new = it_s->second;
            if (s_new.n_elem != P)
                ai4b::stop("DirichletHierarchical::set_current: s has length %d, expected P = %d",
                           static_cast<int>(s_new.n_elem), static_cast<int>(P));
            for (arma::uword i = 0; i < P; ++i)
                if (!(s_new[i] > 0.0 && std::isfinite(s_new[i])))
                    ai4b::stop("DirichletHierarchical::set_current: s[%d] = %g, expected a finite value > 0",
                               static_cast<int>(i) + 1, s_new[i]);
            const double ssum = arma::sum(s_new);
            if (std::abs(ssum - 1.0) > 1e-8) s_new /= ssum;   // rescaled onto the simplex
            cat_new.subvec(0, P - 1) = s_new;
        }
        if (it_kappa != end) {
            if (it_kappa->second.n_elem != 1)
                ai4b::stop("DirichletHierarchical::set_current: kappa has length %d, expected 1",
                           static_cast<int>(it_kappa->second.n_elem));
            const double k_new = it_kappa->second[0];
            if (!(k_new > 0.0 && std::isfinite(k_new)))
                ai4b::stop("DirichletHierarchical::set_current: kappa = %g, expected a finite value > 0",
                           k_new);
            cat_new[P] = k_new;
        }
        if (it_theta != end) {
            if (it_theta->second.n_elem != 1)
                ai4b::stop("DirichletHierarchical::set_current: theta has length %d, expected 1",
                           static_cast<int>(it_theta->second.n_elem));
            const double th_new = it_theta->second[0];
            if (!(th_new > 0.0 && std::isfinite(th_new)))
                ai4b::stop("DirichletHierarchical::set_current: theta = %g, expected a finite value > 0",
                           th_new);
            cat_new[P + 1] = th_new;
        }
        std::size_t K_new = 0;
        if (it_S != end) {
            const arma::vec& S_new = it_S->second;
            if (S_new.n_elem == 0 || S_new.n_elem % P != 0)
                ai4b::stop("DirichletHierarchical::set_current: S_obs has %d elements, not a positive "
                           "multiple of P = %d (S_obs is K x P, flattened column-major); P is fixed "
                           "by s, construct a new model to change it",
                           static_cast<int>(S_new.n_elem), static_cast<int>(P));
            for (arma::uword j = 0; j < S_new.n_elem; ++j)
                if (!(S_new[j] > 0.0 && std::isfinite(S_new[j])))
                    ai4b::stop("DirichletHierarchical::set_current: S_obs element %d = %g, expected a "
                               "finite value > 0", static_cast<int>(j) + 1, S_new[j]);
            K_new = S_new.n_elem / P;
        }

        // Write every copy step() uses.
        if (it_s != end || it_kappa != end || it_theta != end) {
            // An unchanged value is not reloaded, so set_current(get_current())
            // leaves the block's unconstrained state bit-identical. sync_child
            // writes the block's natural-scale s, kappa and theta to the
            // shared keys.
            if (!same_bits_(cat_new, jblk.current())) jblk.set_current(cat_new);
            impl_->sync_child(0);
        }
        if (it_S != end) {
            // Dynamic K: S_obs may be written with any number of rows. L and K
            // (the context of the joint block) are recomputed from it; y_rep
            // has length P whatever K is. A new K discards the stored draws.
            const arma::vec& S_new = it_S->second;
            const std::size_t K_old =
                static_cast<std::size_t>(impl_->data().get("K")[0]);
            impl_->data().set("S_obs", S_new);
            impl_->data().set("L", log_col_sums_(S_new, K_new, P));
            impl_->data().set("K", arma::vec{static_cast<double>(K_new)});
            if (K_new != K_old && keep_history_) clear_history();   // the mixin's
        }
    }

    // Posterior-predictive: y_rep ~ Dirichlet(kappa * s), one new simplex obs
    // of length P. No data inputs are declared: every key of new_data is
    // ignored, with one warning.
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
        ai4b::warn_ignored_predict_keys("DirichletHierarchical::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());
        AI4BayesCode::history_map out;

        if (!use_history) {
            // One row from the current state; s and kappa are installed as the
            // history path installs them per draw.
            block_context replaced;
            for (const char* k : {"s", "kappa"}) replaced[k] = impl_->data().get(k);
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History path: s and kappa are joint sub-outputs keyed by sub-param
        // name in get_history(), both declared predict-DAG sources of y_rep;
        // draw d's values go in a fresh replaced context.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& s_hist     = hist.at("s");      // n_draws x P
        const arma::mat& kappa_hist = hist.at("kappa");  // n_draws x 1
        const arma::uword n_draws   = s_hist.n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced;
            replaced["s"]     = s_hist.row(d).t();
            replaced["kappa"] = kappa_hist.row(d).t();
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_)) {
                auto it = out.find(kv.first);
                if (it == out.end())
                    it = out.emplace(kv.first, arma::mat(n_draws, kv.second.n_elem)).first;
                it->second.row(d) = kv.second.t();
            }
        }
        return out;
    }

    AI4BayesCode::dag_info get_dag() const { return impl_->get_dag(); }

    AI4BayesCode::history_map get_history() const { return impl_->get_history(); }

    /// Re-tune the NUTS step size (dual averaging; the mass matrix is kept)
    /// without advancing chain state.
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
    // L_i = sum_k log S(k, i) for the K x P matrix S flattened column-major,
    // S(k, i) = S_flat[k + i K]; the rows are added in the order k = 0..K-1,
    // so an equal S gives a bit-identical L.
    static arma::vec log_col_sums_(const arma::vec& S_flat, std::size_t K,
                                   std::size_t P) {
        arma::vec L(static_cast<arma::uword>(P), arma::fill::zeros);
        for (std::size_t k = 0; k < K; ++k)
            for (std::size_t i = 0; i < P; ++i)
                L[i] += std::log(S_flat[k + i * K]);
        return L;
    }

    // Same length and the same bits in every element.
    static bool same_bits_(const arma::vec& a, const arma::vec& b) {
        return a.n_elem == b.n_elem &&
               (a.n_elem == 0 ||
                std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0);
    }

    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    mutable std::mt19937_64          readapt_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
};

// ============================================================================
//  Rcpp module
// ============================================================================

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(DirichletHierarchical_module) {
    Rcpp::class_<DirichletHierarchical>("DirichletHierarchical")
        .constructor<arma::mat, double, double, int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::mat, double, double, int, bool>(
            "Joint-NUTS DirichletHierarchical: (s, kappa, theta) in one "
            "joint_nuts_block (SIMPLEX + POSITIVE + POSITIVE). Construct with "
            "S_obs (K x P), Beta hyperprior shapes (beta_a, beta_b), RNG seed "
            "(0 = random), and keep_history (default FALSE).")
        .method("step", (void (DirichletHierarchical::*)())    &DirichletHierarchical::step, "Run one sweep.")
        .method("step", (void (DirichletHierarchical::*)(int)) &DirichletHierarchical::step,
                "Run n sweeps (each: one JOINT NUTS update of (s, kappa, theta)).")
        AI4BAYESCODE_BIND_GET_CURRENT(DirichletHierarchical)
        .method("set_current", &DirichletHierarchical::set_current,
                "set_current(params), params a named list of any subset of: s (parameter; length P, entries > 0, rescaled to sum 1); kappa, theta (parameters; one value > 0 each); S_obs (DATA; the K x P matrix of observed simplexes flattened column-major, entries > 0; P is fixed by s, K may change: dynamic K, S_obs is the only observation-indexed key; L and K are recomputed from it, and a new K discards the stored draws). A key outside {s, kappa, theta, S_obs} is ignored with one warning. No read-only keys; no STRUCTURE arguments (beta_a and beta_b are settings fixed at construction). set_current does not re-tune NUTS; call readapt_NUTS(n, FALSE, -1L) after an S_obs write to re-tune the step size for the new data.")
        .method("predict_at",
                (AI4BayesCode::history_map (DirichletHierarchical::*)(const AI4BayesCode::state_map&) const)
                    &DirichletHierarchical::predict_at,
                "No data inputs: every key of new_data is ignored with one warning; returns y_rep ~ Dirichlet(kappa * s) of length P.")
        .method("predict_at",
                (AI4BayesCode::history_map (DirichletHierarchical::*)(const AI4BayesCode::state_map&, bool) const)
                    &DirichletHierarchical::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",     &DirichletHierarchical::get_dag,
                "Return the predict DAG.")
        .method("get_history", &DirichletHierarchical::get_history,
                "History of [s, kappa, theta] draws.")
        AI4BAYESCODE_BIND_READAPT_NUTS(DirichletHierarchical)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(DirichletHierarchical);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(DirichletHierarchical, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<DirichletHierarchical>(m, "DirichletHierarchical")
        .def(pybind11::init<arma::mat, double, double, int, bool>(),
             pybind11::arg("S_obs"),
             pybind11::arg("beta_a") = 0.5,
             pybind11::arg("beta_b") = 1.0,
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (DirichletHierarchical::*)())    &DirichletHierarchical::step, "Run one sweep.")
        .def("step", (void (DirichletHierarchical::*)(int)) &DirichletHierarchical::step,    pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(DirichletHierarchical)
        .def("set_current",  &DirichletHierarchical::set_current, pybind11::arg("params"))
        .def("predict_at",
             (AI4BayesCode::history_map (DirichletHierarchical::*)(const AI4BayesCode::state_map&, bool) const)
                 &DirichletHierarchical::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",      &DirichletHierarchical::get_dag)
        .def("get_history",  &DirichletHierarchical::get_history)
        AI4BAYESCODE_PYBIND_READAPT_NUTS(DirichletHierarchical)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(DirichletHierarchical);
}
#endif

// ============================================================================
//  Standalone demo: simulate -> fit -> recover.
//
//  Generative truth:
//    - Pick a known base simplex s_true (length P) and concentration
//      kappa_true. Each observed row S_obs(k, :) ~ Dirichlet(kappa_true *
//      s_true), exactly the per-document model s_k | s, kappa.
//    - Fit the joint_nuts_block model and recover the posterior mean of s.
//
//  PASS criterion (honest recovery check):
//    (1) the posterior-mean s must beat the uniform simplex (1/P) baseline in
//        L2 distance to s_true (the data is informative), AND
//    (2) the posterior-mean kappa must be the right order of magnitude
//        (within a factor of ~3 of kappa_true).
//
//  State is read via the full contract get_current() (keys: s, kappa, theta)
//  instead of a minimal accessor.
// ============================================================================

#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>

namespace {

// Draw one Dirichlet(alpha) simplex via independent Gammas.
arma::vec dh_rdirichlet(const arma::vec& alpha, std::mt19937_64& rng) {
    const std::size_t P = alpha.n_elem;
    arma::vec out(P);
    double sum_g = 0.0;
    for (std::size_t i = 0; i < P; ++i) {
        // Gamma(shape max(alpha_i, 1e-10), scale 1), scale not rate; E[X] = shape
        std::gamma_distribution<double> gam(std::max(alpha[i], 1e-10), 1.0);
        double g = gam(rng);
        if (g < 1e-300) g = 1e-300;
        out[i] = g;
        sum_g += g;
    }
    out /= sum_g;
    return out;
}

}  // namespace

int main() {
    // ---- Known truth ------------------------------------------------------
    const std::size_t P = 4;
    const int         K = 400;          // number of observed simplexes (docs)
    const double kappa_true = 30.0;     // concentration: rows cluster near s_true
    arma::vec s_true = {0.50, 0.25, 0.15, 0.10};   // base simplex
    s_true /= arma::sum(s_true);

    std::mt19937_64 sim_rng(20260621ULL);

    // ---- Simulate K rows ~ Dirichlet(kappa_true * s_true) -----------------
    arma::mat S_obs(static_cast<arma::uword>(K), static_cast<arma::uword>(P));
    const arma::vec dir_alpha = kappa_true * s_true;
    for (int k = 0; k < K; ++k) {
        arma::vec row = dh_rdirichlet(dir_alpha, sim_rng);
        // Guard against exact zeros (model requires strictly positive entries).
        for (std::size_t i = 0; i < P; ++i)
            row[i] = std::max(row[i], 1e-8);
        row /= arma::sum(row);
        S_obs.row(k) = row.t();
    }

    // ---- Fit --------------------------------------------------------------
    const double beta_a = 0.5, beta_b = 1.0;
    const int    seed   = 12345;
    DirichletHierarchical model(S_obs, beta_a, beta_b, seed);

    const int n_warm = 300;   // warmup sweeps (joint block also self-warms 800 on first call)
    const int n_keep = 1500;  // kept sweeps
    model.step(n_warm);       // discard

    arma::vec s_sum(static_cast<arma::uword>(P), arma::fill::zeros);
    double kappa_sum = 0.0, theta_sum = 0.0;
    for (int it = 0; it < n_keep; ++it) {
        model.step(1);
        const auto gc = model.get_current();          // copy (avoids dangling ref)
        const arma::vec& s     = gc.at("s");
        const arma::vec& kappa = gc.at("kappa");
        const arma::vec& theta = gc.at("theta");
        s_sum     += s;
        kappa_sum += kappa[0];
        theta_sum += theta[0];
    }
    const arma::vec s_hat   = s_sum / static_cast<double>(n_keep);
    const double    kappa_hat = kappa_sum / static_cast<double>(n_keep);
    const double    theta_hat = theta_sum / static_cast<double>(n_keep);

    // ---- Compare to truth + uniform baseline ------------------------------
    const arma::vec s_unif(static_cast<arma::uword>(P),
                           arma::fill::value(1.0 / static_cast<double>(P)));
    const double err_hat  = arma::norm(s_hat  - s_true, 2);
    const double err_unif = arma::norm(s_unif - s_true, 2);

    std::printf("=== DirichletHierarchical standalone demo ===\n");
    std::printf("  P = %zu, K = %d, kappa_true = %.2f\n", P, K, kappa_true);
    std::printf("  s_true   = [");
    for (std::size_t i = 0; i < P; ++i) std::printf(" %.4f", s_true[i]);
    std::printf(" ]\n  s_hat    = [");
    for (std::size_t i = 0; i < P; ++i) std::printf(" %.4f", s_hat[i]);
    std::printf(" ]\n  s_unif   = [");
    for (std::size_t i = 0; i < P; ++i) std::printf(" %.4f", s_unif[i]);
    std::printf(" ]\n");
    std::printf("  ||s_hat - s_true||_2  = %.5f\n", err_hat);
    std::printf("  ||s_unif - s_true||_2 = %.5f   (naive baseline)\n", err_unif);
    std::printf("  kappa_hat = %.3f   (truth %.3f)\n", kappa_hat, kappa_true);
    std::printf("  theta_hat = %.4f\n", theta_hat);

    const bool beats_baseline = err_hat < 0.5 * err_unif;   // clearly better than uniform
    const bool kappa_ok = (kappa_hat > kappa_true / 3.0) &&
                          (kappa_hat < kappa_true * 3.0);
    const bool ok = beats_baseline && kappa_ok && std::isfinite(theta_hat);

    std::printf("  recovery beats baseline: %s   kappa order-of-magnitude: %s\n",
                beats_baseline ? "yes" : "NO",
                kappa_ok ? "yes" : "NO");
    std::printf(ok ? "[demo PASS]\n" : "[demo FAIL]\n");
    return ok ? 0 : 1;
}
#endif
