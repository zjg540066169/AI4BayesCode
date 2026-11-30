// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  DPGaussianMixture_DerivedAlpha.cpp
//
//  REFERENCE TEMPLATE for the "alpha-as-function-of-other-params" pattern:
//  alpha = complex_function(phi), where phi holds prior hyperparameters of
//  the base distribution and may be high-dimensional.
//
//  This file demonstrates the COMPOSITION mechanics. Identical to
//  `DPGaussianMixture.cpp` except:
//
//   - We introduce a real-valued scalar `phi` sampled by a
//     `univariate_slice_sampling_block`
//     with prior phi ~ Normal(0, 1).
//   - alpha is REGISTERED as a deterministic refresher of phi:
//                   alpha = exp(phi)
//     via `register_refresher("alpha", ...)` and
//     `declare_invalidates("phi", {"alpha"})`. Whenever phi is updated
//     by its slice step, alpha is automatically refreshed.
//   - Downstream blocks (`stick_breaking_block`'s b_fn, etc.) read
//     `alpha` from ctx UNCHANGED -- their code is the same whether alpha
//     comes from a refresher or from a sampler. This is the core
//     of the modular-block architecture.
//
//  In real applications, alpha could be any function of any subset of
//  the prior hyperparameters (kappa_0, mu_0_norm, etc.). The pattern
//  is identical: write the function inside the refresher closure, and
//  declare the appropriate invalidates edges.
//
//  Block decomposition (Gibbs sweep order)
//  ---------------------------------------
//      child(0) z              categorical_gibbs_block
//      child(1) cluster_params normal_gamma_cluster_gibbs_block
//      child(2) pi             stick_breaking_block (DP a_fn / b_fn)
//      child(3) phi            univariate_slice_sampling_block (REAL constraint)
//
//  LABEL SWITCHING
//  ---------------
//  DEFAULT / RECOMMENDED: resolve label switching POST-MCMC on the recorded
//  draws (skills/label_switching.md) -- simple descending-pi / mu sort for
//  well-separated components, or Stephens 2000 + Hungarian for overlapping
//  ones. The truncated-DP mixture likelihood is invariant under permutation of
//  the K_trunc component labels, so a clean raw exchangeable-component sampler
//  is the preferred design and per-slot rank-R-hat is computed AFTER relabeling.
//  alpha (= exp(phi)) and the likelihood are label-invariant and converge as-is.
//
//  THIS SAMPLER STAYS RAW -- no in-sampler canonicalizer. The raw per-slot
//  pi[slot]/mu[slot] are exchangeable and not identified, so their raw R-hat
//  looks high (benign label switching); the label-invariant summaries (cluster
//  proportions, sorted occupied centres, occupied-cluster count) converge
//  as-is. Resolve labelling POST-MCMC via
//  ai4bayescode_diagnose(..., order_components = TRUE), which reports
//  order-statistic R-hat on the sorted components. An in-sampler ordering /
//  canonicalizer is a discouraged fallback (skills/label_switching.md) and is
//  deliberately NOT used here.
//
//  Note alpha has NO sampler block -- it is a derived key. The alpha
//  log-density is rewritten as a phi log-density via change of variables;
//  the Jacobian d alpha / d phi = exp(phi) IS automatically handled
//  because phi is on the user-natural scale (Normal prior at phi-level)
//  and the LIKELIHOOD term is written directly in terms of phi (no
//  additional Jacobian).
//
//  Specifically:
//      log p(phi | V) = log Normal(phi; 0, 1)
//                     + sum_{k=0..K_trunc-2}
//                         [log(exp(phi)) + (exp(phi) - 1) log(1 - V_k)]
//                     = -0.5 phi^2 - 0.5 log(2 pi)
//                     + (K_trunc - 1) phi
//                     + (exp(phi) - 1) sum_k log(1 - V_k)
//
//      d log p(phi) / d phi
//          = -phi
//          + (K_trunc - 1)
//          + exp(phi) * sum_k log(1 - V_k)
//
//  Verified at gen-time via FD verify file (deleted on PASS).
//
// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("DPGaussianMixture_DerivedAlpha")
//   set.seed(2026)
//   ## DGP: 3 well-separated 2-D Gaussian clusters; fit DP mixture with
//   ## K_trunc = 8 truncation slots, alpha = exp(phi) derived from phi.
//   N_k <- 100L; d <- 2L
//   centers <- rbind(c(-4, -4), c(0, 4), c(5, -1))
//   y <- do.call(rbind, lapply(1:3, function(k)
//            matrix(rnorm(N_k * d, mean = centers[k, ], sd = 0.7),
//                   ncol = d, byrow = TRUE)))
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(DPGaussianMixture_DerivedAlpha, y = y, K_trunc = 8L,
//                          rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run, keys = c("phi", "pi", "stick_V", "mu", "lambda"), order_components = TRUE))  # label-invariant (sorted per draw)
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(DPGaussianMixture_DerivedAlpha, y = y, K_trunc = 8L, rng_seed = 7L)
//   m$step(1500)
//   cur <- m$get_current()
//   ## # occupied clusters ~ 3; alpha = exp(phi) finite & positive
//   cat("alpha =", cur$alpha, " n_occupied =",
//       length(unique(round(cur$z))), "\n")
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(2026)
//   ## DGP: 3 well-separated 2-D Gaussian clusters.
//   N_k, d = 100, 2
//   centers = np.array([[-4.0, -4.0], [0.0, 4.0], [5.0, -1.0]])
//   y = np.vstack([rng.normal(centers[k], 0.7, size=(N_k, d)) for k in range(3)])
//   Mod = AI4BayesCode.example("DPGaussianMixture_DerivedAlpha")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.DPGaussianMixture_DerivedAlpha(y, K_trunc=8, rng_seed=seed,
//                                                       keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains, keys=["phi", "pi", "stick_V", "mu", "lambda"], order_components=True))  # label-invariant (sorted per draw)
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.DPGaussianMixture_DerivedAlpha(y, K_trunc=8, rng_seed=7)
//   m.step(1500)
//   cur = m.get_current()
//   alpha = float(np.asarray(cur["alpha"]).ravel()[0])
//   n_occ = len(np.unique(np.round(np.asarray(cur["z"]))))
//   print("alpha =", alpha, " n_occupied =", n_occ)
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

#include "AI4BayesCode/block_sampler.hpp"
#include "AI4BayesCode/backend_neutral.hpp"
#include "AI4BayesCode/shared_data.hpp"
#include "AI4BayesCode/composite_block.hpp"
#include "AI4BayesCode/constraints.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"

#include "AI4BayesCode/categorical_gibbs_block.hpp"
#include "AI4BayesCode/nuts_block.hpp"
#include "AI4BayesCode/univariate_slice_sampling_block.hpp"
#include "AI4BayesCode/stick_breaking_block.hpp"
#include "AI4BayesCode/stick_label_swap_block.hpp"
#include "AI4BayesCode/normal_gamma_cluster_gibbs_block.hpp"
#include "AI4BayesCode/bnp_utils.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <vector>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::categorical_gibbs_block;
using AI4BayesCode::categorical_gibbs_block_config;
using AI4BayesCode::nuts_block;
using AI4BayesCode::nuts_block_config;
using AI4BayesCode::univariate_slice_sampling_block;
using AI4BayesCode::univariate_slice_sampling_block_config;
using AI4BayesCode::stick_breaking_block;
using AI4BayesCode::stick_label_swap_block;
using AI4BayesCode::stick_label_swap_block_config;
using AI4BayesCode::stick_breaking_block_config;
using AI4BayesCode::normal_gamma_cluster_gibbs_block;
using AI4BayesCode::normal_gamma_cluster_gibbs_block_config;
namespace constraints = AI4BayesCode::constraints;
namespace bnp = AI4BayesCode::bnp;

namespace {

inline double diag_normal_log_density(const double* y, const double* mu,
                                       const double* lambda,
                                       std::size_t d) {
    double lp = 0.0;
    constexpr double kLog2Pi = 1.83787706640934548356065947281;
    for (std::size_t j = 0; j < d; ++j) {
        const double dev = y[j] - mu[j];
        lp += 0.5 * std::log(lambda[j])
            - 0.5 * kLog2Pi
            - 0.5 * lambda[j] * dev * dev;
    }
    return lp;
}

/// digamma (psi) for x > 0: recurrence to x>=6 then the asymptotic expansion;
/// matches R's digamma() to ~1e-12. std has no digamma; example is frontend-independent.
double digamma_psi(double x) {
    double result = 0.0;
    while (x < 6.0) { result -= 1.0 / x; x += 1.0; }
    const double inv  = 1.0 / x;
    const double inv2 = inv * inv;
    result += std::log(x) - 0.5 * inv
            - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0)));
    return result;
}

/// log p(phi | k, n) where alpha = exp(phi) -- the COLLAPSED / exact-DP concentration
/// conditional (Antoniak 1974; Escobar & West 1995) in the log-parameterisation.
/// alpha's SUFFICIENT STATISTICS are k = #OCCUPIED clusters and n = #observations;
/// it does NOT depend on the stick weights. The previous version conditioned on the
/// truncated sticks, coupling alpha to the empty-cluster sticks (each Beta(1,alpha),
/// pure prior draws) -> alpha mixed terribly (split-R-hat ~2-3; an exact draw is just
/// as bad). Conditioning on (k, n) decouples them and mixes (R-hat ~1.0). NOTE this
/// demonstrates the Antoniak update with a NON-Gamma prior: here alpha = exp(phi),
/// phi ~ N(0,1), i.e. alpha is LOG-NORMAL -- the (k,n) marginal is prior-agnostic.
///
///   p(k | alpha, n) ∝ alpha^k * Gamma(alpha) / Gamma(alpha + n)   [Antoniak]
///   prior: phi ~ N(0,1)   <-- swap THIS term for any prior on phi/alpha
///   alpha = exp(phi);  alpha^k = exp(k phi)
///   => log p(phi|k,n) = -0.5 phi^2 - 0.5 log(2 pi)
///                       + k*phi + lgamma(alpha) - lgamma(alpha + n)
///   d/d phi = -phi + k + alpha*( digamma(alpha) - digamma(alpha + n) )
double phi_natural_log_density(const arma::vec& phi_nat,
                                const block_context& ctx,
                                arma::vec* grad_nat) {
    constexpr double kLog2Pi = 1.83787706640934548356065947281;
    const double phi = phi_nat[0];
    if (!std::isfinite(phi)) {
        if (grad_nat) { grad_nat->set_size(1); (*grad_nat)[0] = 0.0; }
        return -std::numeric_limits<double>::infinity();
    }
    const arma::vec& counts = ctx.at("cluster_counts");
    // k = number of OCCUPIED clusters; n = total observations = sum(counts).
    double n = 0.0;
    std::size_t k = 0;
    for (std::size_t j = 0; j < counts.n_elem; ++j) {
        n += counts[j];
        if (counts[j] > 0.5) ++k;
    }
    const double kk    = static_cast<double>(k);
    const double alpha = std::exp(phi);

    // (k,n) term: lgamma(alpha)-lgamma(alpha+n) and its derivative
    // digamma(alpha)-digamma(alpha+n). For LARGE alpha the direct lgamma/digamma
    // differences suffer CATASTROPHIC CANCELLATION: both lgammas are ~alpha*log(alpha)
    // (~4e25 at alpha=8e23) and their true difference (~ -n*log(alpha)) is lost
    // below the float ULP, computing as ~0. That makes a NUTS fling to huge alpha
    // (here alpha=exp(phi)) get a SPURIOUSLY GOOD lp -> the chain freezes there and
    // the escape guards are fooled. The alpha>>n asymptotic restores the correct
    // value + gradient (matches the exact -sum log(alpha+i) to many digits).
    double kn_lp, kn_d;   // lgamma(a)-lgamma(a+n) ; digamma(a)-digamma(a+n)
    if (alpha > 1.0e6) {
        kn_lp = -(n * std::log(alpha) + n * (n - 1.0) / (2.0 * alpha));
        kn_d  = -n / alpha + n * (n - 1.0) / (2.0 * alpha * alpha);
    } else {
        kn_lp = std::lgamma(alpha) - std::lgamma(alpha + n);
        kn_d  = digamma_psi(alpha) - digamma_psi(alpha + n);
    }

    const double lp =
        -0.5 * phi * phi - 0.5 * kLog2Pi + kk * phi + kn_lp;

    if (grad_nat) {
        grad_nat->set_size(1);
        (*grad_nat)[0] = -phi + kk + alpha * kn_d;
    }
    return lp;
}

}  // anonymous namespace

class DPGaussianMixture_DerivedAlpha : public AI4BayesCode::kernel_control_mixin<DPGaussianMixture_DerivedAlpha> {
    friend class AI4BayesCode::kernel_control_mixin<DPGaussianMixture_DerivedAlpha>;
public:
    // Data-driven weakly-informative Normal-Gamma hypers (see CRITICAL
    // note in skills/block_catalogue/index.md; verified on DPGaussianMixture).
    // Fixed mis-scaled hypers over-segment into a WRONG posterior R-hat
    // cannot flag; computing from y fixes it.
    static arma::vec dd_mu0_(const arma::mat& y) {
        const int n = static_cast<int>(y.n_rows), d = static_cast<int>(y.n_cols);
        arma::vec m(d);
        for (int j = 0; j < d; ++j) {
            double s = 0.0;
            for (int i = 0; i < n; ++i) s += y(i, j);
            m[j] = (n > 0) ? s / n : 0.0;
        }
        return m;
    }
    static double dd_blambda_(const arma::mat& y) {
        const int n = static_cast<int>(y.n_rows), d = static_cast<int>(y.n_cols);
        double acc = 0.0; int used = 0;
        for (int j = 0; j < d; ++j) {
            double s = 0.0;
            for (int i = 0; i < n; ++i) s += y(i, j);
            const double mean = (n > 0) ? s / n : 0.0;
            double ss = 0.0;
            for (int i = 0; i < n; ++i) {
                const double dv = y(i, j) - mean; ss += dv * dv;
            }
            const double v = (n > 1) ? ss / (n - 1) : 1.0;
            if (std::isfinite(v) && v > 0.0) { acc += v; ++used; }
        }
        const double b = (used > 0) ? acc / used : 1.0;
        return (std::isfinite(b) && b > 0.0) ? b : 1.0;
    }

    DPGaussianMixture_DerivedAlpha(const arma::mat& y,
                                   int K_trunc = 20,
                                   int rng_seed = 1,
                                   bool keep_history = false)
        : DPGaussianMixture_DerivedAlpha(y, K_trunc,
                                         dd_mu0_(y), 0.01, 2.0,
                                         dd_blambda_(y),
                                         rng_seed, keep_history) {}

    DPGaussianMixture_DerivedAlpha(const arma::mat& y,
                                    int K_trunc,
                                    const arma::vec& mu_0,
                                    double kappa_0,
                                    double a_lambda_0,
                                    double b_lambda_0,
                                    int rng_seed = 1,
                                    bool keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>(
                "DPGaussianMixture_DerivedAlpha")),
          keep_history_(keep_history)
    {
        if (y.n_rows < 2)        ai4b::stop("N must be >= 2");
        if (y.n_cols < 1)        ai4b::stop("d must be >= 1");
        if (K_trunc < 2)         ai4b::stop("K_trunc must be >= 2");
        if (mu_0.n_elem != y.n_cols)
            ai4b::stop("mu_0 length must equal d");
        if (!(kappa_0 > 0.0))      ai4b::stop("kappa_0 must be > 0");
        if (!(a_lambda_0 > 0.0))   ai4b::stop("a_lambda_0 must be > 0");
        if (!(b_lambda_0 > 0.0))   ai4b::stop("b_lambda_0 must be > 0");

        N_ = static_cast<std::size_t>(y.n_rows);
        d_ = static_cast<std::size_t>(y.n_cols);
        K_ = static_cast<std::size_t>(K_trunc);

        arma::vec y_flat(N_ * d_);
        for (std::size_t i = 0; i < N_; ++i)
            for (std::size_t j = 0; j < d_; ++j)
                y_flat[i * d_ + j] = y(i, j);
        impl_->data().set("y", y_flat);

        arma::vec mu0_arma(d_);
        for (std::size_t j = 0; j < d_; ++j) mu0_arma[j] = mu_0[j];
        impl_->data().set("mu_0", mu0_arma);
        impl_->data().set("kappa_0",     arma::vec{kappa_0});
        impl_->data().set("a_lambda_0",  arma::vec{a_lambda_0});
        impl_->data().set("b_lambda_0",  arma::vec{b_lambda_0});

        // phi sampled directly; alpha derived. Initial phi = 0 => alpha=1.
        impl_->data().set("phi",   arma::vec{0.0});
        impl_->data().set("alpha", arma::vec{1.0});

        // Initial state for the rest.
        arma::vec z_init(N_);
        for (std::size_t i = 0; i < N_; ++i)
            z_init[i] = static_cast<double>((i % K_) + 1);
        impl_->data().set("z", z_init);

        arma::vec pi_init(K_, arma::fill::value(1.0 / static_cast<double>(K_)));
        impl_->data().set("pi", pi_init);
        arma::vec V_init(K_, arma::fill::zeros);
        {
            double rem = 1.0;
            for (std::size_t k = 0; k + 1 < K_; ++k) {
                V_init[k] = pi_init[k] / rem;
                if (V_init[k] > 1.0) V_init[k] = 1.0;
                if (V_init[k] < 0.0) V_init[k] = 0.0;
                rem *= (1.0 - V_init[k]);
            }
            V_init[K_ - 1] = 1.0;
        }
        impl_->data().set("stick_V", V_init);

        arma::vec mu_init(K_ * d_, arma::fill::zeros);
        arma::vec lambda_init(K_ * d_,
                              arma::fill::value(a_lambda_0 / b_lambda_0));
        for (std::size_t k = 0; k < K_; ++k) {
            const std::size_t i_anchor = (k * N_) / K_;
            for (std::size_t j = 0; j < d_; ++j) {
                mu_init[k * d_ + j] = y(i_anchor, j);
            }
        }
        impl_->data().set("mu", mu_init);
        impl_->data().set("lambda", lambda_init);

        impl_->data().set("cluster_counts", arma::vec(K_, arma::fill::zeros));
        impl_->data().register_refresher("cluster_counts",
            [K = K_](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& z = d.get("z");
                return bnp::counts_from_z(z, K);
            });

        // *** KEY DEMONSTRATION ***
        // Register alpha as a deterministic refresher of phi:
        //     alpha = exp(phi)
        impl_->data().register_refresher("alpha",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const double phi = d.get("phi")[0];
                return arma::vec{std::exp(phi)};
            });

        // ---- DAG ---------------------------------------------------
        impl_->data().declare_dependencies("z",
            {"y", "pi", "mu", "lambda"});
        impl_->data().declare_dependencies("cluster_params",
            {"z", "y"});
        impl_->data().declare_dependencies("pi",
            {"cluster_counts", "alpha"});
        // cluster_counts -- the exact-DP (Antoniak) update, NOT on the sticks.
        impl_->data().declare_dependencies("phi",
            {"cluster_counts"});

        impl_->data().declare_invalidates("z",   {"cluster_counts"});
        impl_->data().declare_dependencies("label_swap", {"z", "mu", "lambda", "pi", "stick_V", "alpha"});
        impl_->data().declare_invalidates("label_swap", {"cluster_counts"});
        impl_->data().declare_invalidates("phi", {"alpha"});
        // set_current(z) recomputes cluster_counts (sync_child(0)) and
        // set_current(phi) recomputes alpha, also while z / phi is frozen.
        impl_->data().declare_refreshed_after_set_current({"cluster_counts", "alpha"});

        // (No declare_data_input here -- y is an observed terminal,
        // not a replaceable covariate. The y_rep refresher reads
        // pi/mu/lambda, NOT y.)
        impl_->data().declare_predict_edges("pi",     {"y_rep"});
        impl_->data().declare_predict_edges("mu",     {"y_rep"});
        impl_->data().declare_predict_edges("lambda", {"y_rep"});

        // ---- Generative-DAG context (VIZ-ONLY; predict_at BFS never
        //      reads context_edges_). alpha = exp(phi), phi ~ N(0,1)
        //      (derived-alpha pattern, alpha is a refresher of phi);
        //      alpha drives the stick-breaking; (mu_k, lambda_k) ~
        //      NormalGamma(mu_0, kappa_0, a_lambda_0, b_lambda_0).
        //      Drawn faded by ai4bayescode_plot_dag.
        impl_->data().declare_context_edges("phi",         {"alpha"});
        impl_->data().declare_context_edges("alpha",       {"stick_V"});
        impl_->data().declare_context_edges("stick_V",     {"pi"});
        impl_->data().declare_context_edges("mu_0",        {"mu"});
        impl_->data().declare_context_edges("kappa_0",     {"mu"});
        impl_->data().declare_context_edges("a_lambda_0",  {"lambda"});
        impl_->data().declare_context_edges("b_lambda_0",  {"lambda"});

        impl_->data().set("y_rep", arma::vec(N_ * d_, arma::fill::zeros));
        impl_->data().register_stochastic_refresher("y_rep",
            [N = N_, d = d_, K = K_](
                const AI4BayesCode::shared_data_t& dat,
                std::mt19937_64& rng) -> arma::vec {
                const arma::vec& pi  = dat.get("pi");
                const arma::vec& mu  = dat.get("mu");
                const arma::vec& lam = dat.get("lambda");
                std::uniform_real_distribution<double> uniform(0.0, 1.0);  // U(0, 1); E[X] = 0.5
                std::normal_distribution<double> stdnorm(0.0, 1.0);        // N(mean 0, SD 1), SD not variance; E[X] = 0
                arma::vec out(N * d);
                for (std::size_t i = 0; i < N; ++i) {
                    const double u = uniform(rng);
                    double cumul = 0.0;
                    std::size_t z_i = K - 1;
                    for (std::size_t k = 0; k < K; ++k) {
                        cumul += pi[k];
                        if (u < cumul) { z_i = k; break; }
                    }
                    for (std::size_t j = 0; j < d; ++j) {
                        const double mu_kj  = mu[z_i * d + j];
                        const double lam_kj = lam[z_i * d + j];
                        const double sd = 1.0 / std::sqrt(lam_kj);
                        out[i * d + j] = mu_kj + sd * stdnorm(rng);
                    }
                }
                return out;
            });

        impl_->data().refresh_all();

        // ---- children ---------------------------------------------------
        // child(0) z
        {
            categorical_gibbs_block_config cfg;
            cfg.name           = "z";
            cfg.n_obs          = N_;
            cfg.n_categories   = K_;
            cfg.initial_labels = z_init;
            const std::size_t d_capture = d_;
            const std::size_t N_capture = N_;
            const std::size_t K_capture = K_;
            cfg.log_probs_fn = [d_capture, N_capture, K_capture]
                (const block_context& ctx) -> arma::mat {
                const arma::vec& y_flat = ctx.at("y");
                const arma::vec& pi     = ctx.at("pi");
                const arma::vec& mu     = ctx.at("mu");
                const arma::vec& lam    = ctx.at("lambda");
                arma::mat lp(N_capture, K_capture);
                for (std::size_t i = 0; i < N_capture; ++i) {
                    for (std::size_t k = 0; k < K_capture; ++k) {
                        const double log_pi_k = std::log(pi[k] + 1e-300);
                        lp(i, k) = log_pi_k
                                 + diag_normal_log_density(
                                     y_flat.memptr() + i * d_capture,
                                     mu.memptr()     + k * d_capture,
                                     lam.memptr()    + k * d_capture,
                                     d_capture);
                    }
                }
                return lp;
            };
            impl_->add_child(
                std::make_unique<categorical_gibbs_block>(std::move(cfg)));
        }

        // child(1) cluster_params
        {
            normal_gamma_cluster_gibbs_block_config cfg;
            cfg.name        = "cluster_params";
            cfg.K_trunc     = K_;
            cfg.d           = d_;
            cfg.N           = N_;
            cfg.z_key       = "z";
            cfg.y_key       = "y";
            cfg.mu_name     = "mu";
            cfg.lambda_name = "lambda";
            cfg.mu_0        = mu0_arma;
            cfg.kappa_0     = kappa_0;
            cfg.a_lambda_0  = a_lambda_0;
            cfg.b_lambda_0  = b_lambda_0;
            cfg.initial_mu      = mu_init;
            cfg.initial_lambda  = lambda_init;
            impl_->add_child(
                std::make_unique<normal_gamma_cluster_gibbs_block>(
                    std::move(cfg)));
        }

        // child(2) pi (DP weights, reads alpha from refresher)
        {
            stick_breaking_block_config cfg;
            cfg.name        = "pi";
            cfg.K_trunc     = K_;
            cfg.counts_key  = "cluster_counts";
            cfg.v_name      = "stick_V";
            cfg.a_fn = [](std::size_t k, const arma::vec& counts,
                          const block_context& /*ctx*/) -> double {
                return 1.0 + counts[k];
            };
            cfg.b_fn = [](std::size_t k, const arma::vec& counts,
                          const block_context& ctx) -> double {
                const double a = ctx.at("alpha")[0];  // from refresher!
                double tail = 0.0;
                for (std::size_t j = k + 1; j < counts.n_elem; ++j) {
                    tail += counts[j];
                }
                return a + tail;
            };
            cfg.initial_pi = pi_init;
            impl_->add_child(
                std::make_unique<stick_breaking_block>(std::move(cfg)));
        }

        // child(3) phi (univariate slice on REAL)
        {
            univariate_slice_sampling_block_config cfg;
            cfg.name        = "phi";
            cfg.initial_unc = arma::vec{0.0};
            // No constrain/unconstrain => identity (REAL).
            cfg.log_density =
                [](const arma::vec& t_unc, const block_context& ctx) -> double {
                    return phi_natural_log_density(t_unc, ctx, nullptr);
                };
            impl_->add_child(std::make_unique<univariate_slice_sampling_block>(std::move(cfg)));
        }
        // ---- child(4) label_swap: relabel whole clusters so the slot weights mix
        //      (stick_label_swap_block; does not change the posterior)
        {
            stick_label_swap_block_config cfg;
            cfg.name      = "label_swap";
            cfg.K_trunc   = K_;
            cfg.atom_keys = {{"mu", d_}, {"lambda", d_}};
            impl_->add_child(std::make_unique<stick_label_swap_block>(std::move(cfg)));
        }

        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        if (n_steps < 0)
            ai4b::stop("DPGaussianMixture_DerivedAlpha::step: n_steps must be >= 0");
        // label_swap (child 4) relabels z, mu, lambda, pi and stick_V
        // together. While freeze() holds z, cluster_params (whole or a
        // sub-key) or pi, these sweeps run with label_swap frozen as well,
        // so step() leaves the held values unchanged.
        struct release_t {
            AI4BayesCode::block_sampler* b;
            ~release_t() { if (b) b->unfreeze(); }
        } release{hold_label_swap_()};
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    // Backend-neutral get_current: returns a state_map (map<string, arma::vec>).
    // mu and lambda are returned as FLAT row-major (k*d_+j) arma::vec of length
    // K_trunc*d (reshape to K_trunc x d in R/Python if a matrix is wanted);
    // phi/alpha/K_trunc are 1-element arma::vec (read scalar as x[0] / x.ravel()[0]).
    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["z"]       = impl_->data().get("z");
        out["pi"]      = impl_->data().get("pi");
        out["mu"]      = impl_->data().get("mu");      // flat K_trunc*d (k*d_+j)
        out["lambda"]  = impl_->data().get("lambda");  // flat K_trunc*d (k*d_+j)
        out["phi"]     = impl_->data().get("phi");     // length-1
        out["alpha"]   = impl_->data().get("alpha");   // length-1
        out["K_trunc"] = arma::vec{static_cast<double>(K_)};
        return out;
    }

    /// include_data = true adds the DATA key y (N x d), flattened
    /// column-major as set_current takes it: y(i, j) at j*N + i (the shared
    /// copy is row-major, y(i, j) at i*d + j).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            const arma::vec& y_flat = impl_->data().get("y");
            arma::vec y_col(N_ * d_);
            for (std::size_t i = 0; i < N_; ++i)
                for (std::size_t j = 0; j < d_; ++j)
                    y_col[j * N_ + i] = y_flat[i * d_ + j];
            out["y"] = y_col;
        }
        return out;
    }

    // Backend-neutral set_current: read from a state_map (map<string,arma::vec>).
    // A key outside the accepted list is ignored, with one warning.
    // "y" arrives as a vectorised COLUMN-MAJOR arma::vec of a N_ x d_ matrix
    // (the standard state_map matrix convention), i.e. y_col[j*N_ + i] = y(i,j);
    // it is restored into the model's row-major (i*d_+j) "y" buffer. mu and
    // lambda use the layout get_current() reports (row-major k*d_+j). alpha
    // (= exp(phi), recomputed from phi) and K_trunc (fixed at construction)
    // are read-only keys of get_current(): accepted, they change nothing.
    // Every supplied key is checked before anything is written, so a call
    // that throws leaves the model unchanged.
    void set_current(const AI4BayesCode::state_map& params) {
        ai4b::warn_ignored_set_current_keys("DPGaussianMixture_DerivedAlpha::set_current",
            params,
            {"z", "pi", "mu", "lambda", "phi",   // parameters
             "alpha", "K_trunc",                 // read-only keys of get_current()
             "y"});                              // DATA
        auto it_y = params.find("y");
        arma::vec yflat;
        if (it_y != params.end()) {
            const arma::vec& y_col = it_y->second;   // column-major N_ x d_
            // STRICT-N legitimate: z allocation length-N.
            if (y_col.n_elem != N_ * d_)
                ai4b::stop("DPGaussianMixture_DerivedAlpha::set_current: y has "
                           "%d elements; N*d = %d is fixed at construction (z "
                           "is length-N). Construct a new model to change N "
                           "or d.",
                           static_cast<int>(y_col.n_elem),
                           static_cast<int>(N_ * d_));
            yflat.set_size(N_ * d_);
            for (std::size_t i = 0; i < N_; ++i)
                for (std::size_t j = 0; j < d_; ++j)
                    yflat[i * d_ + j] = y_col[j * N_ + i];
        }
        auto it_z = params.find("z");
        if (it_z != params.end()) {
            const arma::vec& znew = it_z->second;
            if (znew.n_elem != N_)
                ai4b::stop("DPGaussianMixture_DerivedAlpha::set_current: z has "
                           "length %d, expected N = %d",
                           static_cast<int>(znew.n_elem), static_cast<int>(N_));
            for (std::size_t i = 0; i < N_; ++i) {
                const long lab = static_cast<long>(std::llround(znew[i]));
                if (lab < 1 || static_cast<std::size_t>(lab) > K_)
                    ai4b::stop("DPGaussianMixture_DerivedAlpha::set_current: "
                               "z[%d] = %g is not in {1, ..., K_trunc = %d}",
                               static_cast<int>(i), znew[i], static_cast<int>(K_));
            }
        }
        auto it_pi = params.find("pi");
        if (it_pi != params.end()) {
            // The conditions of stick_breaking_block::set_current.
            const arma::vec& pinew = it_pi->second;
            if (pinew.n_elem != K_)
                ai4b::stop("DPGaussianMixture_DerivedAlpha::set_current: pi has "
                           "length %d, expected K_trunc = %d",
                           static_cast<int>(pinew.n_elem), static_cast<int>(K_));
            if (std::abs(arma::sum(pinew) - 1.0) > 1e-8)
                ai4b::stop("DPGaussianMixture_DerivedAlpha::set_current: pi "
                           "must sum to 1 (sum = %.17g)", arma::sum(pinew));
            for (std::size_t k = 0; k < K_; ++k)
                if (!(pinew[k] > 0.0))
                    ai4b::stop("DPGaussianMixture_DerivedAlpha::set_current: pi "
                               "entries must be > 0 (pi[%d] = %g)",
                               static_cast<int>(k), pinew[k]);
        }
        auto it_mu  = params.find("mu");
        auto it_lam = params.find("lambda");
        if (it_mu != params.end() && it_mu->second.n_elem != K_ * d_)
            ai4b::stop("DPGaussianMixture_DerivedAlpha::set_current: mu has "
                       "length %d, expected K_trunc*d = %d",
                       static_cast<int>(it_mu->second.n_elem),
                       static_cast<int>(K_ * d_));
        if (it_lam != params.end()) {
            const arma::vec& lam_new = it_lam->second;
            if (lam_new.n_elem != K_ * d_)
                ai4b::stop("DPGaussianMixture_DerivedAlpha::set_current: lambda "
                           "has length %d, expected K_trunc*d = %d",
                           static_cast<int>(lam_new.n_elem),
                           static_cast<int>(K_ * d_));
            for (std::size_t i = 0; i < K_ * d_; ++i)
                if (!(lam_new[i] > 0.0))
                    ai4b::stop("DPGaussianMixture_DerivedAlpha::set_current: "
                               "lambda entries must be > 0 (got %g)", lam_new[i]);
        }
        auto it_phi = params.find("phi");
        if (it_phi != params.end() && it_phi->second.n_elem != 1)
            ai4b::stop("DPGaussianMixture_DerivedAlpha::set_current: phi has "
                       "length %d, expected 1",
                       static_cast<int>(it_phi->second.n_elem));
        const double p_new = it_phi != params.end() ? it_phi->second[0] : 0.0;
        if (it_phi != params.end() && !std::isfinite(p_new))
            ai4b::stop("DPGaussianMixture_DerivedAlpha::set_current: phi must be "
                       "finite (got %g)", p_new);

        if (it_y != params.end()) impl_->data().set("y", yflat);
        if (it_z != params.end()) {
            dynamic_cast<categorical_gibbs_block&>(
                impl_->child(0)).set_current(it_z->second);
            // The shared z is the block's labels (the input rounded), and
            // cluster_counts their counts.
            impl_->sync_child(0);
        }
        if (it_pi != params.end()) {
            dynamic_cast<stick_breaking_block&>(
                impl_->child(2)).set_current(it_pi->second);
            // pi and the sticks stick_V the block computes from it
            // (label_swap uses stick_V).
            impl_->sync_child(2);
        }
        if (it_mu != params.end() || it_lam != params.end()) {
            // The cluster block holds [mu; lambda]; for a key that is not
            // supplied, the current value is used. mu and lambda are then
            // written from the block.
            arma::vec cluster_concat(2 * K_ * d_);
            cluster_concat.head(K_ * d_) = it_mu != params.end()
                ? it_mu->second : impl_->data().get("mu");
            cluster_concat.tail(K_ * d_) = it_lam != params.end()
                ? it_lam->second : impl_->data().get("lambda");
            dynamic_cast<normal_gamma_cluster_gibbs_block&>(
                impl_->child(1)).set_current(cluster_concat);
            impl_->sync_child(1);
        }
        if (it_phi != params.end()) {
            dynamic_cast<univariate_slice_sampling_block&>(impl_->child(3))
                .set_current(arma::vec{p_new});
            impl_->data().set("phi", arma::vec{p_new});
            impl_->data().refresh_derived_for("phi");  // updates alpha
        }
    }

    // Backend-neutral predict_at: the model declares no data input (no
    // covariates), so every key of new_data is ignored with one warning; it
    // returns a history_map (map<string, arma::mat>). In no-history mode each
    // refreshed node is a 1-row arma::mat (y_rep is 1 x N_*d_, FLAT row-major
    // i*d_+j -- reshape to N_ x d_ downstream). In history mode y_rep is
    // n_draws x N_*d_.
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
        ai4b::warn_ignored_predict_keys("DPGaussianMixture_DerivedAlpha::predict_at",
                                        new_data, impl_->data().valid_predict_inputs());

        // The parents of y_rep, installed per draw (cluster-major layout, as
        // the shared data and the history store them).
        static const char* const kParents[] = {"pi", "mu", "lambda"};
        AI4BayesCode::history_map out;

        if (!use_history) {
            block_context replaced;
            for (const char* k : kParents) replaced[k] = impl_->data().get(k);
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History mode: one row per retained draw, the predict DAG evaluated
        // at that draw's pi, mu and lambda.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::uword n_draws = hist.at("pi").n_rows;
        for (arma::uword r = 0; r < n_draws; ++r) {
            block_context replaced;
            for (const char* k : kParents) replaced[k] = hist.at(k).row(r).t();
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_)) {
                auto it = out.find(kv.first);
                if (it == out.end())
                    it = out.emplace(kv.first,
                                     arma::mat(n_draws, kv.second.n_elem)).first;
                it->second.row(r) = kv.second.t();
            }
        }
        return out;
    }

    AI4BayesCode::dag_info     get_dag()     const { return impl_->get_dag(); }
    AI4BayesCode::history_map  get_history() const { return impl_->get_history(); }

private:
    // When freeze() holds z, cluster_params (whole or a sub-key) or pi, each
    // held block first loads its shared value (label_swap may have relabelled
    // it after the block's last step), so the block holds, and its history
    // records, the value get_current() reports. Then label_swap, unless
    // already frozen, is frozen with zero accepted moves; the return value
    // is label_swap in that case (step() unfreezes it), else nullptr.
    AI4BayesCode::block_sampler* hold_label_swap_() {
        bool z_held = false, cp_held = false, pi_held = false;
        for (const std::string& nm : impl_->get_frozen()) {
            const std::string top = nm.substr(0, nm.find('.'));
            z_held  = z_held  || top == "z";
            cp_held = cp_held || top == "cluster_params";
            pi_held = pi_held || top == "pi";
        }
        if (!(z_held || cp_held || pi_held)) return nullptr;
        const auto& dat = impl_->data();
        if (z_held) impl_->child(0).set_current(dat.get("z"));
        if (cp_held)
            impl_->child(1).set_current(arma::join_cols(dat.get("mu"), dat.get("lambda")));
        const arma::vec& pi = dat.get("pi");
        if (pi_held && std::abs(arma::sum(pi) - 1.0) <= 1e-8 && pi.min() > 0.0)
            impl_->child(2).set_current(pi);
        AI4BayesCode::block_sampler& swap = impl_->child(4);
        if (swap.is_frozen()) return nullptr;
        swap.set_current(arma::vec(2, arma::fill::zeros));
        swap.freeze();
        return &swap;
    }

    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    std::size_t                      N_ = 0;
    std::size_t                      d_ = 0;
    std::size_t                      K_ = 0;
};

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(DPGaussianMixture_DerivedAlpha_module) {
    Rcpp::class_<DPGaussianMixture_DerivedAlpha>(
        "DPGaussianMixture_DerivedAlpha")
        .constructor<arma::mat, int, int>(
            "DEFAULT (data-driven) ctor; keep_history=FALSE. "
            "DPGaussianMixture_DerivedAlpha(y, K_trunc, seed).")
        .constructor<arma::mat, int, int, bool>(
            "DEFAULT ctor: (y, K_trunc, seed, keep_history). Normal-Gamma "
            "cluster hypers computed data-driven from y (mu_0=col means, "
            "kappa_0=0.01, a_lambda=2, b_lambda=mean col var) so the "
            "sampler is correctly scaled and recovers the true cluster "
            "structure. Prefer this; the explicit-hyper ctor is advanced.")
        .constructor<arma::mat, int, arma::vec,
                     double, double, double, int>(
            "Advanced explicit-hyper constructor; keep_history=FALSE. "
            "Prefer the data-driven ctor above.")
        .constructor<arma::mat, int, arma::vec,
                     double, double, double, int, bool>(
            "Construct DPGaussianMixture_DerivedAlpha(y, K_trunc, mu_0, "
            "kappa_0, a_lambda_0, b_lambda_0, seed, keep_history). "
            "DP mixture where alpha = exp(phi) is DERIVED from phi via "
            "register_refresher; phi has Normal(0, 1) prior and is "
            "sampled by slice. Demonstrates the alpha-as-derived "
            "composition pattern.")
        .method("step", (void (DPGaussianMixture_DerivedAlpha::*)())    &DPGaussianMixture_DerivedAlpha::step, "Run one sweep.")
        .method("step", (void (DPGaussianMixture_DerivedAlpha::*)(int)) &DPGaussianMixture_DerivedAlpha::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(DPGaussianMixture_DerivedAlpha)
        .method("set_current", &DPGaussianMixture_DerivedAlpha::set_current,
                "set_current(params): any subset of the keys below; another "
                "key is ignored with one warning. Parameters: z (length N, "
                "labels 1..K_trunc), pi (length K_trunc, > 0, sums to 1), mu "
                "and lambda (K_trunc x d, flattened row-major k*d + j as "
                "get_current() reports them; lambda > 0), phi (one finite "
                "value). Read-only: alpha (= exp(phi), recomputed from phi) "
                "and K_trunc (fixed at construction); any value changes "
                "nothing. DATA: y (N x d, flattened column-major); N and d "
                "are fixed at construction (a y of another length raises; "
                "construct a new model to change N), and mu_0 and b_lambda_0 "
                "keep the values computed from the construction y. No "
                "STRUCTURE arguments.")
        .method("predict_at",
                (AI4BayesCode::history_map (DPGaussianMixture_DerivedAlpha::*)(const AI4BayesCode::state_map&) const)
                    &DPGaussianMixture_DerivedAlpha::predict_at,
                "predict_at(new_data): posterior predictive y_rep at the "
                "training data, one row per retained draw (N*d columns, "
                "row-major over observations). The model has no data input: "
                "every key of new_data is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (DPGaussianMixture_DerivedAlpha::*)(const AI4BayesCode::state_map&, bool) const)
                    &DPGaussianMixture_DerivedAlpha::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path (current state) without discarding the "
                "history.")
        .method("get_dag",     &DPGaussianMixture_DerivedAlpha::get_dag)
        .method("get_history", &DPGaussianMixture_DerivedAlpha::get_history)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(DPGaussianMixture_DerivedAlpha);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(DPGaussianMixture_DerivedAlpha, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<DPGaussianMixture_DerivedAlpha>(
        m, "DPGaussianMixture_DerivedAlpha")
        // DEFAULT data-driven ctor: (y, K_trunc, rng_seed, keep_history).
        // Normal-Gamma cluster hypers computed data-driven from y. alpha =
        // exp(phi) DERIVED from phi (Normal(0,1) prior, slice-sampled) via
        // register_refresher.
        .def(pybind11::init<arma::mat, int, int, bool>(),
             pybind11::arg("y"),
             pybind11::arg("K_trunc") = 20,
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        // Advanced explicit-hyper ctor.
        .def(pybind11::init<arma::mat, int, arma::vec,
                            double, double, double, int, bool>(),
             pybind11::arg("y"),
             pybind11::arg("K_trunc"),
             pybind11::arg("mu_0"),
             pybind11::arg("kappa_0"),
             pybind11::arg("a_lambda_0"),
             pybind11::arg("b_lambda_0"),
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (DPGaussianMixture_DerivedAlpha::*)())    &DPGaussianMixture_DerivedAlpha::step, "Run one sweep.")
        .def("step", (void (DPGaussianMixture_DerivedAlpha::*)(int)) &DPGaussianMixture_DerivedAlpha::step,
             pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(DPGaussianMixture_DerivedAlpha)
        .def("set_current",  &DPGaussianMixture_DerivedAlpha::set_current,
             pybind11::arg("params"),
             "set_current(params): any subset of z, pi, mu, lambda, phi "
             "(parameters), alpha and K_trunc (read-only; change nothing) and "
             "y (DATA, N x d, flattened column-major; N and d fixed at "
             "construction). Another key is ignored with one warning.")
        .def("predict_at",
             (AI4BayesCode::history_map (DPGaussianMixture_DerivedAlpha::*)(const AI4BayesCode::state_map&, bool) const)
                 &DPGaussianMixture_DerivedAlpha::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false,
             "Posterior predictive y_rep at the training data; the model has "
             "no data input, so every key of new_data is ignored with one "
             "warning.")
        .def("get_dag",      &DPGaussianMixture_DerivedAlpha::get_dag)
        .def("get_history",  &DPGaussianMixture_DerivedAlpha::get_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(DPGaussianMixture_DerivedAlpha);
}
#endif

// ============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (pure C++; no Rcpp, no pybind).
//  Active only when NEITHER binding macro is defined. Reads state via the
//  full contract get_current() (keys: pi, mu, lambda, alpha) rather than
//  minimal accessors. Same simulation / seeds / tolerances / checks as the
//  core version.
//
//  Simulates a 1-D, 3-component Gaussian mixture from a KNOWN truth, fits the
//  DP mixture (alpha = exp(phi) derived, phi ~ N(0,1), sampled by slice), and
//  checks recovery via two label-invariant checks:
//   (1) posterior-mean mixture density beats a single-Gaussian baseline;
//   (2) each true component mean is matched by an occupied fitted cluster.
// ============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>

namespace {

// True 1-D 3-component mixture density at point x.
double true_density(double x,
                    const double* w, const double* m, const double* s,
                    int K) {
    constexpr double kInvSqrt2Pi = 0.39894228040143267794;
    double dens = 0.0;
    for (int k = 0; k < K; ++k) {
        const double z = (x - m[k]) / s[k];
        dens += w[k] * (kInvSqrt2Pi / s[k]) * std::exp(-0.5 * z * z);
    }
    return dens;
}

}  // anonymous namespace

int main() {
    // ---- 1. Simulate from a KNOWN 3-component 1-D Gaussian mixture --------
    constexpr int   Kt        = 3;
    const double    w_true[Kt] = {0.4, 0.35, 0.25};
    const double    m_true[Kt] = {-4.0, 0.0, 5.0};
    const double    s_true[Kt] = {0.7, 0.7, 0.7};

    const std::size_t N = 600;
    const std::size_t d = 1;

    std::mt19937_64 sim_rng(123);
    std::uniform_real_distribution<double> unif(0.0, 1.0);   // U(0, 1); E[X] = 0.5
    std::normal_distribution<double>       snorm(0.0, 1.0);  // N(mean 0, SD 1), SD not variance; E[X] = 0

    arma::mat y(N, d);
    for (std::size_t i = 0; i < N; ++i) {
        const double u = unif(sim_rng);
        double cum = 0.0; int comp = Kt - 1;
        for (int k = 0; k < Kt; ++k) { cum += w_true[k]; if (u < cum) { comp = k; break; } }
        y(i, 0) = m_true[comp] + s_true[comp] * snorm(sim_rng);
    }

    // Single-Gaussian baseline (the "naive" model the mixture must beat).
    double base_mu = 0.0, base_var = 0.0;
    for (std::size_t i = 0; i < N; ++i) base_mu += y(i, 0);
    base_mu /= static_cast<double>(N);
    for (std::size_t i = 0; i < N; ++i) {
        const double dv = y(i, 0) - base_mu; base_var += dv * dv;
    }
    base_var /= static_cast<double>(N - 1);
    const double base_sd = std::sqrt(base_var);

    // ---- 2. Fit the DP mixture (alpha = exp(phi) derived) -----------------
    const int K_trunc = 10;
    DPGaussianMixture_DerivedAlpha model(
        y, K_trunc, /*rng_seed=*/7, /*keep_history=*/false);

    model.step(2000);  // warmup

    // ---- 3. Accumulate posterior-mean mixture density on a grid -----------
    const int    G    = 121;
    const double xlo  = -8.0, xhi = 8.0;
    std::vector<double> grid(G), post_dens(G, 0.0);
    for (int g = 0; g < G; ++g)
        grid[g] = xlo + (xhi - xlo) * g / (G - 1);

    const int    M = 1500;
    constexpr double kInvSqrt2Pi = 0.39894228040143267794;
    double alpha_bar = 0.0;

    std::vector<int> matched_count(Kt, 0);
    const double loc_tol  = 0.6;   // cluster-mean match tolerance
    const double pi_floor = 0.03;  // "occupied" threshold

    for (int sdraw = 0; sdraw < M; ++sdraw) {
        model.step(1);

        // Read state via the FULL contract get_current() (copy; avoid dangling).
        const auto gc = model.get_current();
        const arma::vec& pi  = gc.at("pi");
        const arma::vec& mu  = gc.at("mu");
        const arma::vec& lam = gc.at("lambda");
        alpha_bar += gc.at("alpha")[0];

        // accumulate predictive density: sum_k pi_k Normal(x; mu_k, 1/lam_k)
        for (int g = 0; g < G; ++g) {
            double dval = 0.0;
            for (int k = 0; k < K_trunc; ++k) {
                const double sd_k = 1.0 / std::sqrt(lam[k]);  // d == 1
                const double z = (grid[g] - mu[k]) * std::sqrt(lam[k]);
                dval += pi[k] * (kInvSqrt2Pi / sd_k) * std::exp(-0.5 * z * z);
            }
            post_dens[g] += dval;
        }

        // per-true-mean recovery (occupied clusters only)
        for (int t = 0; t < Kt; ++t) {
            for (int k = 0; k < K_trunc; ++k) {
                if (pi[k] >= pi_floor &&
                    std::abs(mu[k] - m_true[t]) <= loc_tol) {
                    matched_count[t]++;
                    break;
                }
            }
        }
    }
    alpha_bar /= static_cast<double>(M);
    for (int g = 0; g < G; ++g) post_dens[g] /= static_cast<double>(M);

    // ---- 4. Honest comparisons --------------------------------------------
    double err_mix = 0.0, err_base = 0.0;
    for (int g = 0; g < G; ++g) {
        const double td = true_density(grid[g], w_true, m_true, s_true, Kt);
        err_mix  += std::abs(post_dens[g] - td);
        const double bz = (grid[g] - base_mu) / base_sd;
        const double bd = (kInvSqrt2Pi / base_sd) * std::exp(-0.5 * bz * bz);
        err_base += std::abs(bd - td);
    }
    err_mix  /= static_cast<double>(G);
    err_base /= static_cast<double>(G);

    double min_match_frac = 1.0;
    for (int t = 0; t < Kt; ++t) {
        const double f = static_cast<double>(matched_count[t])
                       / static_cast<double>(M);
        if (f < min_match_frac) min_match_frac = f;
    }

    std::printf("DPGaussianMixture_DerivedAlpha demo\n");
    std::printf("  N=%zu  K_trunc=%d  true components=%d\n",
                N, K_trunc, Kt);
    std::printf("  posterior-mean alpha = exp(phi) : %.3f\n", alpha_bar);
    std::printf("  mean|density err|  mixture=%.5f   single-Gaussian baseline=%.5f\n",
                err_mix, err_base);
    std::printf("  true-mean recovery fraction (occupied cluster within %.2f):\n",
                loc_tol);
    for (int t = 0; t < Kt; ++t) {
        std::printf("     mu_true=%+.1f : %.3f\n",
                    m_true[t],
                    static_cast<double>(matched_count[t]) / static_cast<double>(M));
    }

    const bool beats_baseline = err_mix < 0.5 * err_base;
    const bool all_recovered  = min_match_frac > 0.8;
    const bool alpha_ok       = std::isfinite(alpha_bar) && alpha_bar > 0.0;
    const bool ok = beats_baseline && all_recovered && alpha_ok;

    std::printf("%s\n",
        ok ? "[demo PASS] DP mixture recovers 3-component structure; "
             "derived alpha=exp(phi) drives stick-breaking correctly"
           : "[demo FAIL] see numbers above");
    return ok ? 0 : 1;
}
#endif
