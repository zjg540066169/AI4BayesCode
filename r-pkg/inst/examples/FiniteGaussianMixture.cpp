// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  FiniteGaussianMixture.cpp
//
//  REFERENCE TEMPLATE for FINITE-K Gaussian mixture with diagonal
//  Normal-Gamma cluster prior (Bishop PRML Sec.10.2, Murphy 2007 Sec.11.4).
//  K is FIXED at construction; cluster mixing weights π are sampled
//  exactly from a symmetric Dirichlet conditional via the SHIPPED
//  `dirichlet_gibbs_block` (this is the first reference example using
//  that block -- it complements the BNP truncated-SBP path in
//  `DPGaussianMixture.cpp`).
//
//  Model
//  -----
//      y_i      ~ N(μ_{z_i}, diag(1 / λ_{z_i}))      i = 1..N
//      z_i      ~ Categorical(π)
//      π        ~ Dirichlet(α/K, ..., α/K)           (symmetric)
//      (μ_k, λ_k) ~ NormalGamma(μ_0, κ_0, a_λ_0, b_λ_0)
//      K        : FIXED at construction (user-specified)
//      α        : FIXED at construction
//
//  Block decomposition (Gibbs sweep order)
//  ---------------------------------------
//      child(0) z              categorical_gibbs_block
//      child(1) cluster_params normal_gamma_cluster_gibbs_block
//      child(2) pi             dirichlet_gibbs_block
//                              (alpha_post_fn = α/K + cluster_counts)
//
//  Refreshers
//  ----------
//      cluster_counts   register_refresher (deterministic)
//                       counts_from_z(z, K) -- invalidated by z
//      y_rep            register_stochastic_refresher (predict-time)
//
//  COMPARISON TO DPGaussianMixture
//  -------------------------------
//  | Aspect             | DPGaussianMixture                | FiniteGaussianMixture    |
//  |--------------------|----------------------------------|--------------------------|
//  | K                  | TRUNCATED at K_trunc, varies     | FIXED at K               |
//  | π conditional      | Beta-stick (DP truncated SBP)    | Dirichlet (conjugate)    |
//  | Mass prior         | Stick-breaking with α            | Symmetric Dirichlet(α/K) |
//  | Sparsity           | Heavy-tail in K_active           | Spreads across K slots   |
//  | Truth K recovery   | NOT guaranteed (over-clusters)   | EXACT if K=K_true given  |
//
//  When the user knows K_true (from domain knowledge or model
//  selection), this finite-K wrapper recovers the cluster structure
//  exactly. When K is genuinely unknown, use `DPGaussianMixture.cpp`
//  but understand the prior-data tradeoff.
//
//  LABEL SWITCHING
//  ---------------
//  Same as DP: K exchangeable clusters -> label switching at posterior.
//  Per `skills/label_switching.md`, post-MCMC Stephens 2000 + Hungarian
//  match to truth is the user's responsibility for per-component
//  posterior summaries. Convergence is judged on label-invariant
//  (order-statistic) R-hat and predictive moments -- per-component means
//  are not comparable across chains under label switching.
//
//  Sampling note:
//  - z is DISCRETE -> categorical_gibbs_block (Exception 1 from
//    codegen_priors.md Sec.2b). Conditional independence holds because
//    π is sampled separately.
//  - π conditional is EXACTLY Dirichlet (Dirichlet-Categorical
//    conjugate) -> dirichlet_gibbs_block (Exception 1 from
//    codegen_priors.md Sec.2b).
//  - (μ, λ): normal_gamma_cluster_gibbs_block.
//
//  No hand-written log-density: all 3 children are conjugate Gibbs.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("FiniteGaussianMixture")
//   set.seed(20260621)                              # 2-cluster 2-D mixture DGP
//   n_per <- 150L; K <- 2L                          # 150 points per cluster
//   mu_true <- rbind(c(-3, -3), c(3, 3))            # well-separated centers, sd=1
//   y <- rbind(matrix(rnorm(n_per * 2, mu_true[1, ], 1), n_per, 2, byrow = TRUE),
//              matrix(rnorm(n_per * 2, mu_true[2, ], 1), n_per, 2, byrow = TRUE))
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(FiniteGaussianMixture, y = y, K = K, rng_seed = seed,
//                          keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run, keys = c("pi", "mu", "lambda"), order_components = TRUE))  # label-invariant (sorted per draw)
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(FiniteGaussianMixture, y = y, K = K, rng_seed = 12345L,
//            keep_history = TRUE)                      # y is N x d
//   m$step(2500); str(m$get_current())
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(20260621)            # 2-cluster 2-D mixture DGP
//   n_per, K = 150, 2                                # 150 points per cluster
//   mu_true = np.array([[-3.0, -3.0], [3.0, 3.0]])   # well-separated, sd=1
//   y = np.vstack([rng.normal(mu_true[0], 1.0, (n_per, 2)),
//                  rng.normal(mu_true[1], 1.0, (n_per, 2))])
//   Mod = AI4BayesCode.example("FiniteGaussianMixture")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.FiniteGaussianMixture(y, K=K, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains, keys=["pi", "mu", "lambda"], order_components=True))  # label-invariant (sorted per draw)
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.FiniteGaussianMixture(y, K=K, rng_seed=12345, keep_history=True)  # y is N x d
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
#include "AI4BayesCode/composite_block.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"

#include "AI4BayesCode/categorical_gibbs_block.hpp"
#include "AI4BayesCode/dirichlet_gibbs_block.hpp"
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
using AI4BayesCode::dirichlet_gibbs_block;
using AI4BayesCode::dirichlet_gibbs_block_config;
using AI4BayesCode::normal_gamma_cluster_gibbs_block;
using AI4BayesCode::normal_gamma_cluster_gibbs_block_config;
namespace bnp = AI4BayesCode::bnp;

// ============================================================================
//  Free helpers
// ============================================================================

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

}  // anonymous namespace

// ============================================================================
//  Wrapper class
//  (backend-neutral: arma-typed ctor + state_map / history_map interface, so
//   the SAME class compiles for BOTH the Rcpp module and the pybind module.
//   The standalone demo at the end of this file drives the class directly.)
// ============================================================================

class FiniteGaussianMixture : public AI4BayesCode::kernel_control_mixin<FiniteGaussianMixture> {
    friend class AI4BayesCode::kernel_control_mixin<FiniteGaussianMixture>;
public:
    // Data-driven weakly-informative Normal-Gamma hypers (see CRITICAL
    // note in skills/block_catalogue/index.md; verified on DPGaussianMixture).
    static arma::vec dd_mu0_(const arma::mat& y) {
        const std::size_t n = y.n_rows, d = y.n_cols;
        arma::vec m(d, arma::fill::zeros);
        for (std::size_t j = 0; j < d; ++j) {
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i) s += y(i, j);
            m[j] = (n > 0) ? s / static_cast<double>(n) : 0.0;
        }
        return m;
    }
    static double dd_blambda_(const arma::mat& y) {
        const std::size_t n = y.n_rows, d = y.n_cols;
        double acc = 0.0; std::size_t used = 0;
        for (std::size_t j = 0; j < d; ++j) {
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i) s += y(i, j);
            const double mean = (n > 0) ? s / static_cast<double>(n) : 0.0;
            double ss = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double dv = y(i, j) - mean; ss += dv * dv;
            }
            const double v = (n > 1) ? ss / static_cast<double>(n - 1) : 1.0;
            if (std::isfinite(v) && v > 0.0) { acc += v; ++used; }
        }
        const double b = (used > 0) ? acc / static_cast<double>(used) : 1.0;
        return (std::isfinite(b) && b > 0.0) ? b : 1.0;
    }

    FiniteGaussianMixture(const arma::mat& y,
                          int K = 5,
                          int rng_seed = 1,
                          bool keep_history = false)
        : FiniteGaussianMixture(y, K,
                                dd_mu0_(y), 0.01, 2.0, dd_blambda_(y),
                                1.0, rng_seed, keep_history) {}

    FiniteGaussianMixture(const arma::mat& y,
                          int K,
                          const arma::vec& mu_0,
                          double kappa_0,
                          double a_lambda_0,
                          double b_lambda_0,
                          double alpha_dir,
                          int rng_seed = 1,
                          bool keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>("FiniteGaussianMixture")),
          keep_history_(keep_history)
    {
        if (y.n_rows < 2)
            ai4b::stop("FiniteGaussianMixture: N must be >= 2");
        if (y.n_cols < 1)
            ai4b::stop("FiniteGaussianMixture: d must be >= 1");
        if (K < 2)
            ai4b::stop("FiniteGaussianMixture: K must be >= 2");
        if (mu_0.n_elem != y.n_cols)
            ai4b::stop("FiniteGaussianMixture: mu_0 length must equal d");
        if (!(kappa_0 > 0.0))    ai4b::stop("kappa_0 must be > 0");
        if (!(a_lambda_0 > 0.0)) ai4b::stop("a_lambda_0 must be > 0");
        if (!(b_lambda_0 > 0.0)) ai4b::stop("b_lambda_0 must be > 0");
        if (!(alpha_dir > 0.0))  ai4b::stop("alpha_dir must be > 0");

        N_ = static_cast<std::size_t>(y.n_rows);
        d_ = static_cast<std::size_t>(y.n_cols);
        K_ = static_cast<std::size_t>(K);

        // ---- Data + priors -----------------------------------------
        arma::vec y_flat(N_ * d_);
        for (std::size_t i = 0; i < N_; ++i) {
            for (std::size_t j = 0; j < d_; ++j) {
                y_flat[i * d_ + j] = y(i, j);
            }
        }
        impl_->data().set("y", y_flat);

        arma::vec mu0_arma(d_);
        for (std::size_t j = 0; j < d_; ++j) mu0_arma[j] = mu_0[j];
        impl_->data().set("mu_0", mu0_arma);
        impl_->data().set("kappa_0",     arma::vec{kappa_0});
        impl_->data().set("a_lambda_0",  arma::vec{a_lambda_0});
        impl_->data().set("b_lambda_0",  arma::vec{b_lambda_0});
        impl_->data().set("alpha_dir",   arma::vec{alpha_dir});

        // ---- Initial sampler state ---------------------------------
        // z: spread (i mod K) + 1.
        arma::vec z_init(N_);
        for (std::size_t i = 0; i < N_; ++i) {
            z_init[i] = static_cast<double>((i % K_) + 1);
        }
        impl_->data().set("z", z_init);

        // π: uniform 1/K (matches symmetric Dirichlet(α/K) prior mode-ish).
        arma::vec pi_init(K_, arma::fill::value(1.0 / static_cast<double>(K_)));
        impl_->data().set("pi", pi_init);

        // μ: data-driven anchor spread; λ: prior mean.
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

        // cluster_counts: derived (refresher).
        impl_->data().set("cluster_counts",
                          arma::vec(K_, arma::fill::zeros));
        impl_->data().register_refresher("cluster_counts",
            [K = K_](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& z = d.get("z");
                return bnp::counts_from_z(z, K);
            });

        // ---- Gibbs DAG dependencies / invalidations ----------------
        impl_->data().declare_dependencies("z",
            {"y", "pi", "mu", "lambda"});
        impl_->data().declare_dependencies("cluster_params",
            {"z", "y"});
        impl_->data().declare_dependencies("pi",
            {"cluster_counts", "alpha_dir"});

        impl_->data().declare_invalidates("z", {"cluster_counts"});
        // set_current(z) recomputes cluster_counts (sync_child(0)), also
        // while z is frozen.
        impl_->data().declare_refreshed_after_set_current({"cluster_counts"});

        // ---- Predict DAG + y_rep stochastic refresher --------------
        // (No declare_data_input here -- y is an observed terminal,
        // not a replaceable covariate. The y_rep refresher reads
        // pi/mu/lambda, NOT y.)
        impl_->data().declare_predict_edges("pi",     {"y_rep"});
        impl_->data().declare_predict_edges("mu",     {"y_rep"});
        impl_->data().declare_predict_edges("lambda", {"y_rep"});

        // ---- Generative-DAG context (VIZ-ONLY; predict_at BFS never
        //      reads context_edges_). Finite mixture:
        //        pi ~ Dirichlet(alpha_dir/K, ..., alpha_dir/K);
        //        (mu_k, lambda_k) ~ NormalGamma(mu_0, kappa_0,
        //                                       a_lambda_0, b_lambda_0).
        //      Drawn faded by ai4bayescode_plot_dag.
        impl_->data().declare_context_edges("alpha_dir",   {"pi"});
        impl_->data().declare_context_edges("mu_0",        {"mu"});
        impl_->data().declare_context_edges("kappa_0",     {"mu"});
        impl_->data().declare_context_edges("a_lambda_0",  {"lambda"});
        impl_->data().declare_context_edges("b_lambda_0",  {"lambda"});

        impl_->data().set("y_rep", arma::vec(N_ * d_, arma::fill::zeros));
        impl_->data().register_stochastic_refresher("y_rep",
            [N = N_, d = d_, K = K_](
                const AI4BayesCode::shared_data_t& dat,
                std::mt19937_64& rng) -> arma::vec {
                // Marginal posterior predictive: z_rep_i ~ Cat(pi),
                // y_rep_i ~ N(mu_{z_rep_i}, diag(1/lambda_{z_rep_i})).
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

        // ---- Children in Gibbs sweep order -------------------------
        // child(0) z (categorical_gibbs_block)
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

        // child(1) cluster_params (normal_gamma_cluster_gibbs_block)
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

        // child(2) pi (dirichlet_gibbs_block)
        // Symmetric prior Dirichlet(α/K, ..., α/K); posterior conjugate
        // is Dirichlet(α/K + n_1, ..., α/K + n_K).
        {
            dirichlet_gibbs_block_config cfg;
            cfg.name           = "pi";
            cfg.n_categories   = K_;
            cfg.initial_values = pi_init;
            const std::size_t K_capture = K_;
            cfg.alpha_post_fn = [K_capture]
                (const block_context& ctx) -> arma::vec {
                const arma::vec& counts = ctx.at("cluster_counts");
                const double alpha      = ctx.at("alpha_dir")[0];
                const double per_k = alpha / static_cast<double>(K_capture);
                arma::vec out(K_capture);
                for (std::size_t k = 0; k < K_capture; ++k) {
                    out[k] = per_k + counts[k];
                }
                return out;
            };
            impl_->add_child(
                std::make_unique<dirichlet_gibbs_block>(std::move(cfg)));
        }

        if (keep_history_) impl_->set_keep_history(true);
    }

    // ---- Six-method R interface --------------------------------------------

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        if (n_steps < 0) ai4b::stop("FiniteGaussianMixture::step: n_steps must be >= 0");
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        // mu / lambda are K x d cluster parameters. We expose them as
        // COLUMN-MAJOR flat arma::vec (arma's native vectorise order): the
        // internal storage is row-major (k*d_ + j), so transcribe into a
        // (K x d) arma::mat then vectorise() => column-major flat vector.
        // K, a STRUCTURE argument, is not reported (set_current ignores it
        // with a warning); d is a read-only key.
        const arma::vec& mu_flat  = impl_->data().get("mu");
        const arma::vec& lam_flat = impl_->data().get("lambda");
        arma::mat mu_mat(K_, d_);
        arma::mat lam_mat(K_, d_);
        for (std::size_t k = 0; k < K_; ++k) {
            for (std::size_t j = 0; j < d_; ++j) {
                mu_mat(k, j)  = mu_flat[k * d_ + j];
                lam_mat(k, j) = lam_flat[k * d_ + j];
            }
        }
        AI4BayesCode::state_map out;
        out["z"]         = impl_->data().get("z");
        out["pi"]        = impl_->data().get("pi");
        out["mu"]        = arma::vectorise(mu_mat);   // K*d, column-major
        out["lambda"]    = arma::vectorise(lam_mat);  // K*d, column-major
        out["alpha_dir"] = arma::vec{impl_->data().get("alpha_dir")[0]};
        out["d"]         = arma::vec{static_cast<double>(d_)};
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

    void set_current(const AI4BayesCode::state_map& params) {
        // Keys outside this list are ignored, with one warning; K, a
        // STRUCTURE argument fixed at construction, is such a key.
        ai4b::warn_ignored_set_current_keys("FiniteGaussianMixture::set_current", params,
            {"z", "pi", "mu", "lambda", "alpha_dir",   // parameters / hyperparameter
             "d",                                     // read-only key of get_current()
             "y"});                                   // DATA
        // y arrives (if present) as a COLUMN-MAJOR vectorised (N x d) arma::vec.
        // mu and lambda use the layout get_current() reports (K x d,
        // column-major). d (fixed at construction) changes nothing. Every
        // supplied key is checked before anything is written, so a call
        // that throws leaves the model unchanged.
        auto it_y = params.find("y");
        arma::vec yflat;
        if (it_y != params.end()) {
            const arma::vec& y_new = it_y->second;
            // STRICT-N legitimate: z allocation length-N.
            if (y_new.n_elem != N_ * d_)
                ai4b::stop("FiniteGaussianMixture::set_current: y has %d "
                           "elements; N*d = %d is fixed at construction (z "
                           "allocation length-N). Construct a new model to "
                           "change N or d.",
                           static_cast<int>(y_new.n_elem),
                           static_cast<int>(N_ * d_));
            // Reinterpret column-major (N x d) -> internal row-major (i*d+j).
            yflat.set_size(N_ * d_);
            for (std::size_t i = 0; i < N_; ++i)
                for (std::size_t j = 0; j < d_; ++j)
                    yflat[i * d_ + j] = y_new[j * N_ + i];  // column-major in
        }
        auto it_z = params.find("z");
        if (it_z != params.end()) {
            const arma::vec& znew = it_z->second;
            if (znew.n_elem != N_)
                ai4b::stop("FiniteGaussianMixture::set_current: z has length %d, "
                           "expected N = %d",
                           static_cast<int>(znew.n_elem), static_cast<int>(N_));
            for (std::size_t i = 0; i < N_; ++i) {
                const long lab = static_cast<long>(std::llround(znew[i]));
                if (lab < 1 || static_cast<std::size_t>(lab) > K_)
                    ai4b::stop("FiniteGaussianMixture::set_current: z[%d] = %g "
                               "is not in {1, ..., K = %d}",
                               static_cast<int>(i), znew[i], static_cast<int>(K_));
            }
        }
        auto it_pi = params.find("pi");
        if (it_pi != params.end()) {
            // The conditions of dirichlet_gibbs_block::set_current.
            const arma::vec& pinew = it_pi->second;
            if (pinew.n_elem != K_)
                ai4b::stop("FiniteGaussianMixture::set_current: pi has length "
                           "%d, expected K = %d",
                           static_cast<int>(pinew.n_elem), static_cast<int>(K_));
            if (std::abs(arma::sum(pinew) - 1.0) > 1e-8)
                ai4b::stop("FiniteGaussianMixture::set_current: pi must sum to "
                           "1 (sum = %.17g)", arma::sum(pinew));
            for (std::size_t k = 0; k < K_; ++k)
                if (!(pinew[k] > 0.0))
                    ai4b::stop("FiniteGaussianMixture::set_current: pi entries "
                               "must be strictly positive (pi[%d] = %g)",
                               static_cast<int>(k), pinew[k]);
        }
        // mu and lambda: the current values with the supplied ones in place
        // (column-major K x d -> internal row-major [k*d + j]).
        auto it_mu  = params.find("mu");
        auto it_lam = params.find("lambda");
        arma::vec mu_flat  = impl_->data().get("mu");
        arma::vec lam_flat = impl_->data().get("lambda");
        if (it_mu != params.end()) {
            const arma::vec& mu_new = it_mu->second;
            if (mu_new.n_elem != K_ * d_)
                ai4b::stop("FiniteGaussianMixture::set_current: mu has length "
                           "%d, expected K*d = %d",
                           static_cast<int>(mu_new.n_elem), static_cast<int>(K_ * d_));
            for (std::size_t k = 0; k < K_; ++k)
                for (std::size_t j = 0; j < d_; ++j)
                    mu_flat[k * d_ + j] = mu_new[j * K_ + k];
        }
        if (it_lam != params.end()) {
            const arma::vec& lam_new = it_lam->second;
            if (lam_new.n_elem != K_ * d_)
                ai4b::stop("FiniteGaussianMixture::set_current: lambda has "
                           "length %d, expected K*d = %d",
                           static_cast<int>(lam_new.n_elem), static_cast<int>(K_ * d_));
            for (std::size_t k = 0; k < K_; ++k)
                for (std::size_t j = 0; j < d_; ++j) {
                    const double v = lam_new[j * K_ + k];
                    if (!(v > 0.0))
                        ai4b::stop("FiniteGaussianMixture::set_current: lambda "
                                   "entries must be > 0 (got %g)", v);
                    lam_flat[k * d_ + j] = v;
                }
        }
        auto it_a = params.find("alpha_dir");
        if (it_a != params.end() && it_a->second.n_elem != 1)
            ai4b::stop("FiniteGaussianMixture::set_current: alpha_dir has "
                       "length %d, expected 1", static_cast<int>(it_a->second.n_elem));
        const double a_new = it_a != params.end() ? it_a->second[0] : 0.0;
        if (it_a != params.end() && !(a_new > 0.0))
            ai4b::stop("FiniteGaussianMixture::set_current: alpha_dir must be "
                       "> 0 (got %g)", a_new);

        if (it_y != params.end()) impl_->data().set("y", yflat);
        if (it_z != params.end()) {
            dynamic_cast<categorical_gibbs_block&>(
                impl_->child(0)).set_current(it_z->second);
            // The shared z is the block's labels (the input rounded), and
            // cluster_counts their counts.
            impl_->sync_child(0);
        }
        if (it_pi != params.end()) {
            dynamic_cast<dirichlet_gibbs_block&>(
                impl_->child(2)).set_current(it_pi->second);
            impl_->data().set("pi", it_pi->second);
        }
        if (it_mu != params.end() || it_lam != params.end()) {
            // The cluster block holds [mu; lambda]; mu and lambda are then
            // written from the block.
            arma::vec cluster_concat(2 * K_ * d_);
            cluster_concat.head(K_ * d_) = mu_flat;
            cluster_concat.tail(K_ * d_) = lam_flat;
            dynamic_cast<normal_gamma_cluster_gibbs_block&>(
                impl_->child(1)).set_current(cluster_concat);
            impl_->sync_child(1);
        }
        if (it_a != params.end())
            impl_->data().set("alpha_dir", arma::vec{a_new});
    }

    /// Unchanged one-argument form: predict_at(new_data) means exactly what
    /// it always did. The overload below adds the trailing switch.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    /// last_draw_only = true takes the SINGLE-DRAW path -- the one this
    /// function already takes when keep_history is false -- without giving up
    /// the retained history.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data,
            bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        // The model declares no data input (y is the observed response, not
        // a covariate), so every key of new_data is ignored, with one warning.
        ai4b::warn_ignored_predict_keys("FiniteGaussianMixture::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());

        // The parents of y_rep, installed per draw (cluster-major layout, as
        // the shared data and the history store them).
        static const char* const kParents[] = {"pi", "mu", "lambda"};
        AI4BayesCode::history_map out;

        if (!use_history) {
            // 1 x n_elem row (single posterior-predictive draw from the
            // current state).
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
    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    std::size_t                      N_ = 0;
    std::size_t                      d_ = 0;
    std::size_t                      K_ = 0;
};

// ============================================================================
//  Rcpp module
// ============================================================================

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(FiniteGaussianMixture_module) {
    Rcpp::class_<FiniteGaussianMixture>("FiniteGaussianMixture")
        .constructor<arma::mat, int, int>(
            "DEFAULT (data-driven) ctor; keep_history=FALSE. "
            "FiniteGaussianMixture(y, K, seed).")
        .constructor<arma::mat, int, int, bool>(
            "DEFAULT ctor: (y, K, seed, keep_history). Normal-Gamma "
            "cluster hypers computed data-driven from y (mu_0=col means, "
            "kappa_0=0.01, a_lambda=2, b_lambda=mean col var); symmetric "
            "Dirichlet alpha_dir=1. Correctly scaled, recovers the true "
            "clusters. Prefer this; explicit-hyper ctor is advanced.")
        .constructor<arma::mat, int, arma::vec,
                     double, double, double, double, int>(
            "Advanced explicit-hyper constructor; keep_history=FALSE. "
            "Prefer the data-driven ctor above.")
        .constructor<arma::mat, int, arma::vec,
                     double, double, double, double, int, bool>(
            "Construct FiniteGaussianMixture(y, K, mu_0, kappa_0, "
            "a_lambda_0, b_lambda_0, alpha_dir, seed, keep_history). "
            "y is N x d. K is FIXED at construction. Symmetric Dirichlet "
            "prior on π with concentration α/K per component (sparse "
            "if α<K, uniform if α=K). Diagonal Normal-Gamma cluster "
            "prior. Gibbs sweep: z → (μ,λ) → π. Use this when K is "
            "known (or chosen via model selection); for unknown K use "
            "DPGaussianMixture.cpp.")
        .method("step", (void (FiniteGaussianMixture::*)())    &FiniteGaussianMixture::step, "Run one sweep.")
        .method("step", (void (FiniteGaussianMixture::*)(int)) &FiniteGaussianMixture::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(FiniteGaussianMixture)
        .method("set_current", &FiniteGaussianMixture::set_current,
                "set_current(params): any subset of the keys below; another "
                "key is ignored with one warning. Parameters: z (length N, "
                "labels 1..K), pi (length K, > 0, sums to 1), mu and lambda "
                "(K x d, flattened column-major; lambda > 0); hyperparameter "
                "alpha_dir (one value > 0). Read-only: d (fixed at "
                "construction; any value changes nothing). DATA: y (N x d, "
                "flattened column-major); N and d are fixed at construction "
                "(a y of another length raises; construct a new model to "
                "change N), and mu_0 and b_lambda_0 keep the values computed "
                "from the construction y. STRUCTURE: K, fixed at construction "
                "(set_current ignores it with the warning).")
        .method("predict_at",
                (AI4BayesCode::history_map (FiniteGaussianMixture::*)(const AI4BayesCode::state_map&) const)
                    &FiniteGaussianMixture::predict_at,
                "predict_at(new_data): posterior predictive y_rep at the "
                "training data, one row per retained draw (N*d columns, "
                "row-major over observations). The model has no data input: "
                "every key of new_data is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (FiniteGaussianMixture::*)(const AI4BayesCode::state_map&, bool) const)
                    &FiniteGaussianMixture::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path (current state) without discarding the "
                "history.")
        .method("get_dag",     &FiniteGaussianMixture::get_dag)
        .method("get_history", &FiniteGaussianMixture::get_history)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(FiniteGaussianMixture);
}
#endif

// ============================================================================
//  pybind11 module (mirrors the Rcpp module: same class, same methods).
// ============================================================================

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(FiniteGaussianMixture, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<FiniteGaussianMixture>(m, "FiniteGaussianMixture")
        // DEFAULT (data-driven) ctor: (y, K, seed, keep_history).
        .def(pybind11::init<arma::mat, int, int, bool>(),
             pybind11::arg("y"),
             pybind11::arg("K") = 5,
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        // Advanced explicit-hyper ctor:
        // (y, K, mu_0, kappa_0, a_lambda_0, b_lambda_0, alpha_dir, seed, keep).
        .def(pybind11::init<arma::mat, int, arma::vec,
                            double, double, double, double, int, bool>(),
             pybind11::arg("y"),
             pybind11::arg("K"),
             pybind11::arg("mu_0"),
             pybind11::arg("kappa_0"),
             pybind11::arg("a_lambda_0"),
             pybind11::arg("b_lambda_0"),
             pybind11::arg("alpha_dir"),
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (FiniteGaussianMixture::*)())    &FiniteGaussianMixture::step, "Run one sweep.")
        .def("step", (void (FiniteGaussianMixture::*)(int)) &FiniteGaussianMixture::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(FiniteGaussianMixture)
        .def("set_current", &FiniteGaussianMixture::set_current,
             pybind11::arg("params"),
             "set_current(params): any subset of z, pi, mu, lambda, alpha_dir, "
             "d (read-only; changes nothing) and y (DATA, N x d, flattened "
             "column-major; N and d fixed at construction). Another key, "
             "including the STRUCTURE argument K, is ignored with one warning.")
        .def("predict_at",
             (AI4BayesCode::history_map (FiniteGaussianMixture::*)(const AI4BayesCode::state_map&, bool) const)
                 &FiniteGaussianMixture::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false,
             "Posterior predictive y_rep at the training data; the model has "
             "no data input, so every key of new_data is ignored with one "
             "warning.")
        .def("get_dag",     &FiniteGaussianMixture::get_dag)
        .def("get_history", &FiniteGaussianMixture::get_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(FiniteGaussianMixture);
}
#endif

// ============================================================================
//  Frontend-independent standalone demo (active ONLY as a standalone binary,
//  not when compiled as an Rcpp / pybind module).
//
//  Simulate a 2-cluster, 2-D Gaussian mixture from a known truth, fit the
//  finite-K (K=2) Gibbs sampler via the Tier-A FiniteGaussianMixture class,
//  read posterior state through the FULL contract (get_current()), and check
//  that the posterior-mean cluster centers recover the two truth centers
//  (matched up to label switching) and that the fitted mixture beats a
//  single-Gaussian (K=1) baseline in mean log-likelihood on the training data.
//
//  NOTE: get_current() returns mu/lambda as COLUMN-MAJOR (K x d) vectorised
//  arma::vec, i.e. element (k, j) lives at index [k + j * K] -- NOT the internal
//  row-major [k * d + j]. The recovery checks below index accordingly.
// ============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)

#include <cstdio>

int main() {
    // ---- 1. Known truth -----------------------------------------------------
    const std::size_t d = 2;
    const int         K_int = 2;
    const std::size_t K = 2;
    const std::size_t n_per = 150;
    const std::size_t N = K * n_per;

    // True cluster centers (well separated) and per-dim precision (var = 1).
    const double true_mu[2][2] = {{-3.0, -3.0}, {3.0, 3.0}};
    const double true_sd = 1.0;
    const double true_pi[2] = {0.5, 0.5};

    std::mt19937_64 sim_rng(20260621ULL);
    std::normal_distribution<double> snorm(0.0, 1.0);  // N(mean 0, SD 1), SD not variance; E[X] = 0

    arma::mat y(N, d);
    {
        std::size_t i = 0;
        for (std::size_t k = 0; k < K; ++k) {
            for (std::size_t r = 0; r < n_per; ++r, ++i) {
                for (std::size_t j = 0; j < d; ++j)
                    y(i, j) = true_mu[k][j] + true_sd * snorm(sim_rng);
            }
        }
    }

    // ---- 2. Fit via the FULL-contract Tier-A class (data-driven ctor) -------
    // Same seed (12345) and data-driven hypers as the original wiring.
    FiniteGaussianMixture model(y, K_int, 12345, /*keep_history=*/false);

    // ---- 3. Warmup + sampling, accumulate posterior means -------------------
    // Read state via the FULL contract get_current(). mu/lambda come back
    // COLUMN-MAJOR (K x d): element (k, j) at index [k + j * K].
    const int n_warmup = 500;
    const int n_keep   = 1500;

    model.step(n_warmup);

    arma::vec mu_sum(K * d, arma::fill::zeros);   // column-major layout
    arma::vec lam_sum(K * d, arma::fill::zeros);  // column-major layout
    arma::vec pi_sum(K, arma::fill::zeros);
    for (int s = 0; s < n_keep; ++s) {
        model.step(1);
        const auto gc = model.get_current();
        const arma::vec& mu_cur  = gc.at("mu");      // K*d column-major
        const arma::vec& lam_cur = gc.at("lambda");  // K*d column-major
        const arma::vec& pi_cur  = gc.at("pi");
        mu_sum  += mu_cur;
        lam_sum += lam_cur;
        pi_sum  += pi_cur;
    }
    const arma::vec mu_hat  = mu_sum  / static_cast<double>(n_keep);
    const arma::vec lam_hat = lam_sum / static_cast<double>(n_keep);
    const arma::vec pi_hat  = pi_sum  / static_cast<double>(n_keep);

    // Column-major (K x d) accessor: element (k, j) at [k + j * K].
    auto MU  = [&](std::size_t k, std::size_t j) { return mu_hat [k + j * K]; };
    auto LAM = [&](std::size_t k, std::size_t j) { return lam_hat[k + j * K]; };

    // ---- 4. Match recovered clusters to truth (label-switch invariant) ------
    // For K=2: try both label assignments, pick the one with smaller total
    // center error, then report that error.
    auto center_err = [&](int map0, int map1) {
        const int map[2] = {map0, map1};
        double e = 0.0;
        for (std::size_t k = 0; k < K; ++k) {
            for (std::size_t j = 0; j < d; ++j) {
                const double dv = MU(k, j) - true_mu[map[k]][j];
                e += dv * dv;
            }
        }
        return std::sqrt(e / (K * d));
    };
    const double err_identity = center_err(0, 1);
    const double err_swapped  = center_err(1, 0);
    const double rmse_centers = std::min(err_identity, err_swapped);

    // ---- 5. Mixture vs single-Gaussian baseline mean log-likelihood ---------
    // Mixture log p(y_i) = logsumexp_k [ log pi_k + N(y_i | mu_k, 1/lam_k) ].
    // Pack per-cluster mu/lambda contiguously (row-major k*d+j) for the
    // diag_normal_log_density helper.
    double mu_row[2 * 2], lam_row[2 * 2];
    for (std::size_t k = 0; k < K; ++k)
        for (std::size_t j = 0; j < d; ++j) {
            mu_row [k * d + j] = MU(k, j);
            lam_row[k * d + j] = LAM(k, j);
        }
    double mix_ll = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        double comps[2];
        double maxc = -std::numeric_limits<double>::infinity();
        double yi[2];
        for (std::size_t j = 0; j < d; ++j) yi[j] = y(i, j);
        for (std::size_t k = 0; k < K; ++k) {
            const double c = std::log(pi_hat[k] + 1e-300)
                + diag_normal_log_density(yi, mu_row + k * d,
                                          lam_row + k * d, d);
            comps[k] = c;
            if (c > maxc) maxc = c;
        }
        double se = 0.0;
        for (std::size_t k = 0; k < K; ++k) se += std::exp(comps[k] - maxc);
        mix_ll += maxc + std::log(se);
    }
    mix_ll /= static_cast<double>(N);

    // Single-Gaussian baseline: MLE mean + per-dim precision.
    double base_mu[2], base_lam[2];
    for (std::size_t j = 0; j < d; ++j) base_mu[j] = arma::mean(y.col(j));
    for (std::size_t j = 0; j < d; ++j) {
        double ss = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            const double dv = y(i, j) - base_mu[j]; ss += dv * dv;
        }
        const double var = ss / static_cast<double>(N);
        base_lam[j] = 1.0 / (var > 0.0 ? var : 1.0);
    }
    double base_ll = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        double yi[2];
        for (std::size_t j = 0; j < d; ++j) yi[j] = y(i, j);
        base_ll += diag_normal_log_density(yi, base_mu, base_lam, d);
    }
    base_ll /= static_cast<double>(N);

    // ---- 6. Report ----------------------------------------------------------
    std::printf("FiniteGaussianMixture standalone demo\n");
    std::printf("  N=%zu  d=%zu  K=%zu  (warmup=%d, keep=%d)\n",
                N, d, K, n_warmup, n_keep);
    std::printf("  true centers : (%.2f,%.2f) (%.2f,%.2f)\n",
                true_mu[0][0], true_mu[0][1], true_mu[1][0], true_mu[1][1]);
    const int sw = (err_swapped < err_identity) ? 1 : 0;  // matched labels
    const std::size_t k0 = (sw == 0) ? 0 : 1;
    const std::size_t k1 = (sw == 0) ? 1 : 0;
    std::printf("  fit centers  : (%.2f,%.2f) (%.2f,%.2f)  [matched to truth]\n",
                MU(k0, 0), MU(k0, 1), MU(k1, 0), MU(k1, 1));
    std::printf("  pi_hat       : %.3f %.3f   (true %.3f %.3f)\n",
                pi_hat[0], pi_hat[1], true_pi[0], true_pi[1]);
    std::printf("  RMSE(centers vs truth) = %.4f\n", rmse_centers);
    std::printf("  mean loglik : mixture=%.4f  single-Gaussian=%.4f\n",
                mix_ll, base_ll);

    // PASS criteria (derived from real comparisons, not hard-coded):
    //  (a) recovered centers within 0.3 RMSE of truth (well-separated, easy);
    //  (b) mixture clearly beats the single-Gaussian baseline.
    const bool centers_ok  = rmse_centers < 0.30;
    const bool beats_base  = mix_ll > base_ll + 0.5;
    const bool ok = centers_ok && beats_base;

    std::printf("  [check] centers_ok=%d  beats_baseline=%d\n",
                centers_ok ? 1 : 0, beats_base ? 1 : 0);
    std::printf(ok ? "[demo PASS]\n" : "[demo FAIL]\n");
    return ok ? 0 : 1;
}
#endif
