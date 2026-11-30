// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
// GPClassification.cpp
//
// Gaussian-process classification with a logit link, in the WHITENED
// parameterisation (Murray & Adams 2010), with the two covariance
// hyperparameters and the whole latent sampled TOGETHER by one
// joint_nuts_block.
//
// MODEL
// ------------------------------------------
//   y_i | f(x_i)  ~ Bernoulli(sigmoid(f(x_i))),   y_i in {0, 1}
//   f             = L z,  L L' = K_amplitude_lengthscale(X, X),  z ~ N(0, I)
//   amplitude     ~ half-Normal(0, 1)
//   lengthscale   ~ InverseGamma(5, median pairwise distance)
//
//   K_ij = amplitude^2 * (exp(-r_ij^2 / (2 lengthscale^2)) + 1e-8 * 1(i == j))
//
// The jitter is MULTIPLICATIVE, inside the amplitude^2 factor, so that
// L = amplitude * chol(R + eps I) holds EXACTLY. That makes df/d amplitude =
// f / amplitude exact rather than approximate, which is what lets the
// amplitude gradient below be O(N) instead of another O(N^3) Cholesky
// derivative.
//
// WHY WHITENED
// ------------
// The centred latent (sample f directly with prior covariance K) has two
// problems. It funnels: p(f | amplitude) shrinks with amplitude, so the
// chain collapses toward (amplitude ~= 0, f ~= 0). And log p(f | amplitude,
// lengthscale) is a term that belongs to no block by default, so a
// hyperparameter block that omits it samples from its PRIOR on every dataset
// while the latent fit and every R-hat still look healthy. Whitening removes
// the term rather than relying on someone to remember it: z's prior is
// N(0, I), free of the hyperparameters, so the only place the data enters is
// the Bernoulli likelihood at f = L z.
//
// WHY ONE BLOCK AND NOT GIBBS
// ---------------------------
// Whitening alone is not enough. Splitting the sweep into "hyperparameters
// given z" and "z given hyperparameters" -- for instance with an
// elliptical_slice_sampling_block on z -- leaves the two strongly coupled:
// with z held fixed, f = L(theta) z is a deterministic function of theta, so
// p(theta | z, y) is far sharper than the marginal p(theta | y) and the
// alternation random-walks. Putting (amplitude, lengthscale, z) in ONE NUTS
// trajectory removes the alternation entirely.
//
// Measured on the @example:R dataset below, 4 chains x (1000 burn + 2000
// keep), cross-chain rank R-hat / bulk ESS on the worst component:
//
//                              amplitude        lengthscale      f
//   ESS-Gibbs, diagonal metric  1.623 / 7        1.179 / 41      1.279 / 11
//   ESS-Gibbs, dense metric     1.102 / 28       1.159 / 17      1.067 / 49
//   ONE joint block (this)      1.001 / 1937     1.002 / 1539    1.003 / 3074
//
// against a library bar of R-hat < 1.01. The Gibbs alternation is not merely
// slower; it does not converge at this budget.
//
// BLOCK
// -----
//   amp_ell_joint : ONE joint_nuts_block, sub_params
//                   [{amplitude, 1, POSITIVE},
//                    {lengthscale, 1, POSITIVE},
//                    {z, N, REAL}].
//   f             : DERIVED, refresher f = L_chol * z.
//
// JOINT natural-scale log-density (each term appearing exactly once;
// joint_nuts_block adds the two POSITIVE-slice Jacobians internally, so the
// oracle must NOT include them):
//
//   log p(amplitude, lengthscale, z | y)
//       = sum_i [ y_i f_i - softplus(f_i) ]          f = L z, Bernoulli-logit
//       - 0.5 z'z                                    whitened prior
//       - 0.5 amplitude^2 / amp_prior_sd^2           half-Normal
//       - (a+1) log(lengthscale) - b / lengthscale   InverseGamma(a, b)
//
//   The GP prior's -0.5 log|K| cancels against the whitening Jacobian; only
//   z's unit-Normal survives.
//
//   Gradients, with r = y - sigmoid(f) = d loglik / d f:
//       d/d z           = L' r - z
//       d/d amplitude   = (r . f) / amplitude - amplitude / amp_prior_sd^2
//                         (exact: L = amplitude * L_R, so df/d amplitude = f / amplitude)
//       d/d lengthscale = r' L Phi(L^-1 (dK/d lengthscale) L^-T) z + prior'
//                         Phi(A) = tril(A) with the diagonal halved -- the
//                         Cholesky derivative dL = L Phi(L^-1 dK L^-T)
//                         (Murray 2016).
//       dK/d lengthscale = amplitude^2 * R .* r_ij^2 / lengthscale^3
//
// Class name: GPClassification. Module: GPClassification_module.
//
// LICENSE: libgp_kernels is BSD-3 (GPL-compatible). AI4BayesCode itself is
// GPL-2.0-or-later; combined work remains GPL-2.0-or-later.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("GPClassification")
//   set.seed(2026)
//   N <- 120                                     # >> #hyperparams: rich signal
//   x <- runif(N, -3, 3)                         # 1D inputs on [-3, 3]
//   f_true <- 1.6 * sin(1.3 * x)                 # smooth latent GP-like signal
//   p_true <- 1 / (1 + exp(-f_true))             # Bernoulli success prob
//   y <- as.numeric(runif(N) < p_true)           # 0/1 labels
//   X <- matrix(x, ncol = 1)                     # N x 1 design matrix
//   X_test <- matrix(runif(5, -3, 3), ncol = 1)  # 5 held-out rows
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(GPClassification, X = X, y = y, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, list(X = X_test), pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]                               # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(GPClassification, X = X, y = y, rng_seed = 7L, keep_history = TRUE)
//   m$step(2500); str(m$get_current())           # amplitude / lengthscale / z / f
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(2026)
//   N = 120
//   x = rng.uniform(-3.0, 3.0, N)                 # 1D inputs on [-3, 3]
//   f_true = 1.6 * np.sin(1.3 * x)                 # smooth latent GP-like signal
//   p_true = 1.0 / (1.0 + np.exp(-f_true))         # Bernoulli success prob
//   y = (rng.uniform(size=N) < p_true).astype(float)   # 0/1 labels
//   X = x.reshape(N, 1)                            # N x 1 design matrix
//   X_test = rng.uniform(-3.0, 3.0, (5, 1))        # 5 held-out rows
//   Mod = AI4BayesCode.example("GPClassification")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.GPClassification(X=X, y=y, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, {"X": X_test}, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                                            # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.GPClassification(X=X, y=y, rng_seed=7, keep_history=True)
//   m.step(2500); print(m.get_current())          # dict: amplitude, lengthscale, z, f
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
#include "AI4BayesCode/rcpp_predict_guard.hpp"
#include "AI4BayesCode/constraints.hpp"
#include "AI4BayesCode/rcpp_wrap.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

// Vendored libgp kernel subsystem (BSD-3).
#include "libgp_kernels_unity.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <vector>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::joint_nuts_block;
using AI4BayesCode::joint_nuts_block_config;
using AI4BayesCode::joint_nuts_sub_param;
using AI4BayesCode::joint_constraint;
namespace constraints = AI4BayesCode::constraints;

namespace {

// Numerically stable softplus: log(1 + exp(x))
inline double stable_softplus(double x) {
    if (x > 0.0)  return x + std::log1p(std::exp(-x));
    else          return std::log1p(std::exp(x));
}

// Numerically stable sigmoid: 1 / (1 + exp(-x))
inline double stable_sigmoid(double x) {
    if (x >= 0.0) {
        const double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        const double e = std::exp(x);
        return e / (1.0 + e);
    }
}

// Pairwise-distance helper for InvGamma scale heuristic.
double median_pairwise_distance(const arma::mat& X) {
    const std::size_t N = X.n_rows;
    if (N < 2) return 1.0;
    std::vector<double> dists;
    dists.reserve(N * (N - 1) / 2);
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = i + 1; j < N; ++j) {
            dists.push_back(arma::norm(X.row(i) - X.row(j), 2));
        }
    }
    std::sort(dists.begin(), dists.end());
    const std::size_t m = dists.size() / 2;
    return (dists.size() % 2 == 1) ? dists[m]
                                   : 0.5 * (dists[m - 1] + dists[m]);
}

// n for a key holding an n x n matrix flattened column-major.
std::size_t side_of(const arma::vec& flat, const char* key) {
    const std::size_t n = static_cast<std::size_t>(
        std::llround(std::sqrt(static_cast<double>(flat.n_elem))));
    if (n * n != flat.n_elem)
        ai4b::stop("GPClassification: '%s' has %d entries, not the square of "
                   "an integer", key, static_cast<int>(flat.n_elem));
    return n;
}

// Pairwise squared distances ||x_i - x_j||^2 of the rows of the N x p design
// X_flat (flattened column-major), as an N x N matrix flattened column-major.
arma::vec sq_dist_flat(const arma::vec& X_flat, std::size_t p) {
    const std::size_t N = X_flat.n_elem / p;
    const arma::mat X = arma::reshape(X_flat, N, p);
    arma::mat R2(N, N, arma::fill::zeros);
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = i + 1; j < N; ++j) {
            const double d2 = arma::accu(arma::square(X.row(i) - X.row(j)));
            R2(i, j) = d2;
            R2(j, i) = d2;
        }
    return arma::vectorise(R2);
}

// The rows of the N x p design X_flat (flattened column-major) as
// Eigen::VectorXd, the input type of the libgp kernel.
std::vector<Eigen::VectorXd> rows_of(const arma::vec& X_flat, std::size_t p) {
    const std::size_t N = X_flat.n_elem / p;
    std::vector<Eigen::VectorXd> rows(N, Eigen::VectorXd(p));
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < p; ++j) rows[i][j] = X_flat[i + j * N];
    return rows;
}

// ----------------------------------------------------------------------------
//  Full natural-scale joint log-posterior over (amplitude, lengthscale, z).
//
//  Layout of theta_cat (must match sub_params order in the config):
//      theta_cat[0]         = amplitude    (POSITIVE)
//      theta_cat[1]         = lengthscale  (POSITIVE)
//      theta_cat[2 : 2+N-1] = z            (REAL x N)
//
//  Reads from ctx: "y", "X_sqdist", "amp_prior_sd", "ell_prior_shape",
//  "ell_prior_scale".
//
//  K is rebuilt HERE, at the PROPOSED hyperparameters: the K_matrix refresher
//  fires only at block boundaries, never inside a NUTS trajectory. It is built
//  analytically from the cached squared distances rather than through the libgp
//  object, whose CovSEiso is stateful (set_loghyper) and would desynchronise
//  from the refresher if mutated mid-trajectory. The two agree by construction:
//  CovSEiso is sf2 * exp(-0.5 ||dx/ell||^2) with sf2 = amplitude^2.
//
//  See the file header for the derivation of every term and gradient.
// ----------------------------------------------------------------------------

// Relative jitter, applied INSIDE the amplitude^2 factor so that
// L = amplitude * chol(R + GP_REL_JITTER * I) is exact. R has a unit diagonal,
// so this is a well-scaled perturbation whatever the amplitude.
constexpr double GP_REL_JITTER = 1e-8;

// Phi(A) = lower triangle of A with the diagonal halved (Cholesky derivative).
inline void phi_in_place(arma::mat& A) {
    const std::size_t n = A.n_rows;
    for (std::size_t j = 0; j < n; ++j) {
        A(j, j) *= 0.5;
        for (std::size_t i = 0; i < j; ++i) A(i, j) = 0.0;
    }
}

double amp_ell_joint_log_density(const arma::vec& theta_cat,
                                 const block_context& ctx,
                                 arma::vec* grad_nat) {
    const double neg_inf = -std::numeric_limits<double>::infinity();

    const arma::vec& y       = ctx.at("y");
    const arma::vec& d2_flat = ctx.at("X_sqdist");
    const std::size_t N = y.n_elem;
    if (theta_cat.n_elem != 2 + N || d2_flat.n_elem != N * N) return neg_inf;

    const double amp = theta_cat[0];
    const double ell = theta_cat[1];
    if (!(amp > 0.0) || !(ell > 0.0) ||
        !std::isfinite(amp) || !std::isfinite(ell)) return neg_inf;

    const arma::vec z = theta_cat.subvec(2, 2 + N - 1);
    const arma::mat R2(const_cast<double*>(d2_flat.memptr()), N, N,
                       /*copy_aux_mem=*/false, /*strict=*/true);

    // R = correlation matrix; K = amplitude^2 (R + eps I).
    arma::mat Reps = arma::exp(R2 / (-2.0 * ell * ell));
    const arma::mat R_bare = Reps;                 // keep the un-jittered copy
    Reps.diag() += GP_REL_JITTER;

    arma::mat L_R;
    if (!arma::chol(L_R, Reps, "lower")) return neg_inf;
    if (!std::isfinite(L_R.diag().min()) || L_R.diag().min() < 1e-8) {
        return neg_inf;   // too ill-conditioned to trust; a valid NUTS reject
    }
    const arma::mat L = amp * L_R;                 // exact: K = amp^2 (R + eps I)

    const arma::vec f = L * z;
    double llik = 0.0;
    for (std::size_t i = 0; i < N; ++i) llik += y[i] * f[i] - stable_softplus(f[i]);

    const double s     = ctx.at("amp_prior_sd")[0];
    const double s2    = s * s;
    const double shape = ctx.at("ell_prior_shape")[0];
    const double scale = ctx.at("ell_prior_scale")[0];

    const double lp = llik - 0.5 * arma::dot(z, z)
        + (-0.5 * amp * amp / s2)
        + (-(shape + 1.0) * std::log(ell) - scale / ell);
    if (!std::isfinite(lp)) return neg_inf;

    if (grad_nat) {
        grad_nat->set_size(2 + N);

        arma::vec r(N);
        for (std::size_t i = 0; i < N; ++i) r[i] = y[i] - stable_sigmoid(f[i]);

        // amplitude: L = amp * L_R, so df/d amp = f / amp exactly.
        (*grad_nat)[0] = arma::dot(r, f) / amp - amp / s2;

        // lengthscale: Cholesky derivative dL = L Phi(L^-1 dK L^-T).
        // The eps on R's diagonal does not depend on the lengthscale, so
        // dK/d ell = amplitude^2 * R .* R2 / ell^3 uses the UN-jittered R.
        const arma::mat dK_dell = (amp * amp) * (R_bare % R2) / (ell * ell * ell);
        arma::mat A = arma::solve(arma::trimatl(L), dK_dell);
        A = arma::solve(arma::trimatl(L), A.t()).t();      // L^-1 dK L^-T
        phi_in_place(A);
        (*grad_nat)[1] = arma::dot(r, L * (A * z))
                       + (-(shape + 1.0) / ell + scale / (ell * ell));

        // z: likelihood + whitened unit-Normal prior.
        grad_nat->subvec(2, 2 + N - 1) = L.t() * r - z;
    }
    return lp;
}

}  // anonymous namespace

// ============================================================================
// User-facing class
// ============================================================================

class GPClassification : public AI4BayesCode::kernel_control_mixin<GPClassification> {
    friend class AI4BayesCode::kernel_control_mixin<GPClassification>;
public:
    GPClassification(const arma::mat& X,
                          const arma::vec& y,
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
          impl_(std::make_unique<composite_block>("GPClassification")),
          keep_history_(keep_history)
    {
        if (X.n_rows != y.n_elem)
            ai4b::stop("GPClassification: X and y row/length mismatch");
        if (X.n_rows < 2)
            ai4b::stop("GPClassification: N must be >= 2");

        const std::size_t N = static_cast<std::size_t>(X.n_rows);
        const std::size_t p = static_cast<std::size_t>(X.n_cols);
        N_ = N;
        p_ = p;

        // Validate y in {0, 1}
        arma::vec y_arma(N);
        for (std::size_t i = 0; i < N; ++i) {
            const double yi = y[i];
            if (yi != 0.0 && yi != 1.0)
                ai4b::stop("GPClassification: y must contain only 0/1 values");
            y_arma[i] = yi;
        }
        impl_->data().set("y", y_arma);

        // Cache X as arma::mat + per-row Eigen::VectorXd for libgp.
        X_arma_ = arma::mat(N, p);
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < p; ++j)
                X_arma_(i, j) = X(i, j);
        const arma::vec x_flat = arma::vectorise(X_arma_);
        X_rows_ = rows_of(x_flat, p);
        impl_->data().set("X", x_flat);

        // Pairwise squared distances, built once per design (here and in
        // set_current). The joint log-density rebuilds K from these at every
        // proposed (amplitude, lengthscale), so this O(N^2 p) loop must not
        // sit inside a NUTS trajectory.
        impl_->data().set("X_sqdist", sq_dist_flat(x_flat, p));

        // Prior hyperparameters:
        //   amplitude: half-Normal(0, 1)   -- weakly-informative default
        //   lengthscale: InverseGamma(5, median_pair_dist)
        impl_->data().set("amp_prior_sd", arma::vec{1.0});
        const double ell_scale = median_pairwise_distance(X_arma_);
        impl_->data().set("ell_prior_shape", arma::vec{5.0});
        impl_->data().set("ell_prior_scale", arma::vec{ell_scale});

        // Initial hyperparameter values
        const double amp_init = 1.0;
        const double ell_init = ell_scale / 5.0;  // InvGamma mean ~ scale/(shape-1)
        impl_->data().set("amplitude",   arma::vec{amp_init});
        impl_->data().set("lengthscale", arma::vec{ell_init});

        // libgp kernel
        cf_ = std::make_unique<libgp::CovSEiso>();
        cf_->init(static_cast<int>(p));

        // Whitened latent z, started from a DRAW of its own prior N(0, I).
        // Starting at zero would make f = L z identically zero, so the
        // Bernoulli likelihood -- and with it the hyperparameters' share of
        // the gradient -- would vanish at the initial point, and the joint
        // block would begin its warmup on the prior geometry alone.
        arma::vec z_init(N);
        {
            std::mt19937_64 init_rng(
                rng_seed == 0 ? std::random_device{}()
                              : static_cast<std::uint64_t>(rng_seed)
                                ^ 0x94D049BB133111EBULL);
            std::normal_distribution<double> z_nd(0.0, 1.0);  // N(mean 0, SD 1), SD not variance; E[X] = 0
            for (std::size_t i = 0; i < N; ++i) z_init[i] = z_nd(init_rng);
        }
        impl_->data().set("z", z_init);
        // f is DERIVED: f = L_chol * z.
        impl_->data().set("f", arma::vec(N, arma::fill::zeros));

        // Seed K_matrix + L_chol buffers
        impl_->data().set("K_matrix", arma::vec(N * N, arma::fill::zeros));
        impl_->data().set("L_chol",   arma::vec(N * N, arma::fill::zeros));

        // ---- Gibbs dependencies -----------------------------------------
        // The joint block's dependencies are keyed under the JOINT BLOCK NAME
        // ("amp_ell_joint") and list only the true external data() inputs
        // (the union of what amplitude and lengthscale each read from data(),
        // minus the now-internal cross-reads of each other).
        impl_->data().declare_dependencies("amp_ell_joint",
            {"y", "X_sqdist",
             "amp_prior_sd", "ell_prior_shape", "ell_prior_scale"});
        
        // ---- Invalidation chain -----------------------------------------
        // Keyed under the JOINT BLOCK NAME (composite_block calls
        // refresh_derived_for(block_name) after the joint block steps); keying
        // under sub-param names would never fire -> stale K_matrix/L_chol.
        // One block writes amplitude, lengthscale AND z, so a single
        // invalidation under the block name covers the whole chain.
        impl_->data().declare_invalidates("amp_ell_joint",
            {"K_matrix", "L_chol", "f"});
        // set_current recomputes the three from the loaded values (also
        // while amp_ell_joint is frozen).
        impl_->data().declare_refreshed_after_set_current(
            {"K_matrix", "L_chol", "f"});

        // ---- K_matrix refresher (libgp CovSEiso) ------------------------
        // The rows come from the shared X on every call, so a design that
        // set_current writes is the one the kernel is evaluated on.
        const libgp::CovSEiso* cf_ptr = cf_.get();
        impl_->data().register_refresher("K_matrix",
            [cf_ptr, p](
                const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const double amp = d.get("amplitude")[0];
                const double ell = d.get("lengthscale")[0];
                const std::vector<Eigen::VectorXd> rows = rows_of(d.get("X"), p);
                const std::size_t N_cur = rows.size();
                Eigen::VectorXd hyper(2);
                hyper[0] = std::log(std::max(ell, 1e-10));
                hyper[1] = std::log(std::max(amp, 1e-10));
                auto* cf_mut = const_cast<libgp::CovSEiso*>(cf_ptr);
                cf_mut->set_loghyper(hyper);

                arma::mat K(N_cur, N_cur);
                for (std::size_t i = 0; i < N_cur; ++i) {
                    K(i, i) = cf_mut->get(rows[i], rows[i]);
                    for (std::size_t j = i + 1; j < N_cur; ++j) {
                        double k = cf_mut->get(rows[i], rows[j]);
                        K(i, j) = k;
                        K(j, i) = k;
                    }
                }
                return arma::vectorise(K);
            });

        // ---- L_chol refresher: chol(amplitude^2 (R + eps I)) -----------
        //      The jitter is MULTIPLICATIVE, exactly as in the joint
        //      log-density above, so the f published here is bit-comparable
        //      with the f the sampler actually scored.
        impl_->data().register_refresher("L_chol",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& K_flat = d.get("K_matrix");
                const double amp = d.get("amplitude")[0];
                const std::size_t N = side_of(K_flat, "K_matrix");
                arma::mat K(const_cast<double*>(K_flat.memptr()), N, N,
                             /*copy_aux_mem=*/false, /*strict=*/true);
                arma::mat M = K;
                M.diag() += amp * amp * GP_REL_JITTER;
                arma::mat L;
                if (!arma::chol(L, M, "lower")) {
                    M.diag() += amp * amp * 1e-4;
                    if (!arma::chol(L, M, "lower"))
                        ai4b::stop("GPClassification: the Cholesky "
                                   "factorisation of K + amplitude^2 jitter I "
                                   "failed, also with amplitude^2 1e-4 added "
                                   "to the diagonal");
                }
                return arma::vectorise(L);
            });

        // ---- f refresher: the whitened latent, f = L z ------------------
        impl_->data().register_refresher("f",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& L_flat = d.get("L_chol");
                const arma::vec& z_vec  = d.get("z");
                const std::size_t N = z_vec.n_elem;
                if (L_flat.n_elem != N * N)
                    ai4b::stop("GPClassification: L_chol must have N * N "
                               "entries, N = %d (the length of z)",
                               static_cast<int>(N));
                arma::mat L(const_cast<double*>(L_flat.memptr()), N, N,
                             /*copy_aux_mem=*/false, /*strict=*/true);
                return L * z_vec;
            });

        impl_->data().refresh_all();

        // ---- Predict DAG (for predict_at) ------------------------------
        // The nodes predict_at returns. f_mean and f_sd, the mean and sd of
        // the latent at the new (or the training) X given f, and f_star, one
        // joint draw of it (mean f_mean, marginal sds f_sd), are kernel
        // nodes: predict_at computes them per row from the row's amplitude,
        // lengthscale and latent f at the training X, and installs them in
        // the predict context. At the training X, f_mean = f_star = f and
        // f_sd = 0. prob = sigmoid(f_star) and y_rep ~ Bernoulli(prob) come
        // from the two refreshers below.
        impl_->data().declare_data_input("X");
        for (const char* parent : {"X", "amplitude", "lengthscale"})
            impl_->data().declare_predict_edges(parent, {"f_mean", "f_sd"});
        impl_->data().declare_predict_edges("f",      {"f_mean"});
        impl_->data().declare_predict_edges("f_mean", {"f_star"});
        impl_->data().declare_predict_edges("f_sd",   {"f_star"});
        impl_->data().declare_predict_edges("f_star", {"prob"});
        impl_->data().declare_predict_edges("prob",   {"y_rep"});
        for (const char* key : {"f_mean", "f_sd", "f_star", "prob", "y_rep"})
            impl_->data().set(key, arma::vec(N, arma::fill::zeros));
        impl_->data().register_refresher("prob",
            [](const AI4BayesCode::shared_data_t& d) -> arma::vec {
                const arma::vec& f_star = d.get("f_star");
                arma::vec prob(f_star.n_elem);
                for (std::size_t i = 0; i < f_star.n_elem; ++i)
                    prob[i] = stable_sigmoid(f_star[i]);
                return prob;
            });
        // y_rep_i = 1(u_i < prob_i), u_i ~ U(0, 1): a Bernoulli(prob_i) draw.
        impl_->data().register_stochastic_refresher("y_rep",
            [](const AI4BayesCode::shared_data_t& d, std::mt19937_64& rng) {
                const arma::vec& prob = d.get("prob");
                std::uniform_real_distribution<double> ud(0.0, 1.0);  // U(0, 1); E[X] = 0.5
                arma::vec y_rep(prob.n_elem);
                for (std::size_t i = 0; i < prob.n_elem; ++i)
                    y_rep[i] = (ud(rng) < prob[i]) ? 1.0 : 0.0;
                return y_rep;
            });

        // ---- Generative-DAG context (VIZ-ONLY; predict_at BFS never
        //      reads context_edges_): the priors, and the training-input
        //      kernel K_matrix and its Cholesky factor L_chol, refreshed
        //      after each sweep, which give f = L_chol z.
        impl_->data().declare_context_edges("amp_prior_sd",   {"amplitude"});
        impl_->data().declare_context_edges("ell_prior_shape",{"lengthscale"});
        impl_->data().declare_context_edges("ell_prior_scale",{"lengthscale"});
        impl_->data().declare_context_edges("amplitude",      {"K_matrix"});
        impl_->data().declare_context_edges("lengthscale",    {"K_matrix"});
        impl_->data().declare_context_edges("X",              {"K_matrix"});
        impl_->data().declare_context_edges("K_matrix",       {"L_chol"});
        impl_->data().declare_context_edges("L_chol",         {"f"});
        impl_->data().declare_context_edges("z",              {"f"});

        // ---- Child blocks in Gibbs order --------------------------------
        //   child(0) amp_ell_joint -- the ONLY block: one joint_nuts_block
        //            over (amplitude, lengthscale, z[N]).
        {
            joint_nuts_block_config cfg;
            cfg.name = "amp_ell_joint";
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "amplitude",   1,
                                      joint_constraint::POSITIVE });
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "lengthscale", 1,
                                      joint_constraint::POSITIVE });
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "z", N, joint_constraint::REAL });
            // initial_cat is NATURAL-scale: [amp_init, ell_init, z_init].
            cfg.initial_cat = arma::vec(2 + N);
            cfg.initial_cat[0] = amp_init;
            cfg.initial_cat[1] = ell_init;
            cfg.initial_cat.subvec(2, 2 + N - 1) = z_init;
            cfg.log_density_grad = &amp_ell_joint_log_density;
            // amplitude and lengthscale operate on very different scales
            // (amp ~ O(1), ell ~ O(median pairwise dist)); diagonal metric
            // is required for faithful sampling of heterogeneous scales.
            // Diagonal metric: (amplitude, lengthscale, z[N]) is N+2
            // dimensional, so a dense metric would be an (N+2)^2 covariance
            // to estimate and invert. n_warmup_first_call is left at its
            // default because a single-pilot metric block floors the
            // first-call warmup at 2500 regardless (the step-size dual
            // averaging needs that many iterations to settle against a
            // freshly installed metric), so a smaller number here would only
            // mislead the reader.
            cfg.use_diagonal_metric = true;
            impl_->add_child(std::make_unique<joint_nuts_block>(std::move(cfg)));
        }
        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        // sub-params are written back to data() under sub-param names by
        // joint_nuts_block; read directly from data(). Each output is an
        // arma::vec; the frontend converts state_map -> R list / Python dict.
        // z is the sampled latent; f = L z is derived but is the interpretable
        // one, so both are reported. set_current takes z and treats f as
        // read-only, so round-tripping set_current(get_current()) restores the
        // chain exactly from z (f is recomputed from it).
        AI4BayesCode::state_map out;
        out["amplitude"]   = impl_->data().get("amplitude");         // length 1
        out["lengthscale"] = impl_->data().get("lengthscale");       // length 1
        out["z"]           = impl_->data().get("z");                 // length N
        out["f"]           = impl_->data().get("f");                 // length N, derived
        return out;
    }

    // include_data = true adds the DATA keys X (N x p, flattened
    // column-major) and y (length N, 0/1), as set_current takes them.
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["X"] = impl_->data().get("X");
            out["y"] = impl_->data().get("y");
        }
        return out;
    }

    // set_current: parameters amplitude, lengthscale (length 1 each, finite
    // and positive) and the whitened latent z (length N, finite); the
    // read-only key f (f = L z is recomputed from z, amplitude, lengthscale
    // and X; to set the latent, pass z = L^-1 f); the DATA X (N x p,
    // flattened column-major) and y (length N, 0/1). N is fixed: z, a slot
    // of the joint block, has N entries. The prior scale ell_prior_scale
    // (median pairwise distance of X) keeps its construction value. Any
    // other key is ignored with one warning.
    void set_current(const AI4BayesCode::state_map& params) {
        // 1. Keys outside this list are ignored, with one warning.
        ai4b::warn_ignored_set_current_keys("GPClassification::set_current", params,
            {"amplitude", "lengthscale", "z",   // parameters
             "f",                               // read-only: f = L z
             "X", "y"});                        // DATA, constructor names
        const auto end  = params.end();
        const auto it_z = params.find("z"), it_X = params.find("X"),
                   it_y = params.find("y");

        // 2. Validate every key; nothing is written before this block ends.
        //    The joint block takes its current concatenated vector with the
        //    supplied slices overwritten.
        auto& jblk = dynamic_cast<joint_nuts_block&>(impl_->child(0));
        arma::vec cat_new = jblk.current();   // [amplitude, lengthscale, z(N)]
        bool touched = false;
        const char* const pos_keys[2] = {"amplitude", "lengthscale"};
        for (std::size_t k = 0; k < 2; ++k) {
            const auto it = params.find(pos_keys[k]);
            if (it == end) continue;
            if (it->second.n_elem != 1)
                ai4b::stop("GPClassification::set_current: %s has length %d, "
                           "expected 1", pos_keys[k],
                           static_cast<int>(it->second.n_elem));
            const double v = it->second[0];
            if (!(v > 0.0) || !std::isfinite(v))
                ai4b::stop("GPClassification::set_current: %s is %g, expected "
                           "a finite positive value", pos_keys[k], v);
            cat_new[k] = v;
            touched = true;
        }
        if (it_z != end) {
            if (static_cast<std::size_t>(it_z->second.n_elem) != N_)
                ai4b::stop("GPClassification::set_current: z has length %d, "
                           "expected N = %d", static_cast<int>(it_z->second.n_elem),
                           static_cast<int>(N_));
            if (!it_z->second.is_finite())
                ai4b::stop("GPClassification::set_current: z has a non-finite "
                           "entry");
            cat_new.subvec(2, 2 + N_ - 1) = it_z->second;
            touched = true;
        }
        if (it_X != end) {
            if (static_cast<std::size_t>(it_X->second.n_elem) != N_ * p_)
                ai4b::stop("GPClassification::set_current: X has %d elements, "
                           "expected N x p = %d x %d. This model fixes N = %d "
                           "at construction because the whitened latent z, a "
                           "slot of the joint block, has N entries; p is fixed "
                           "as well. To change N or p, construct a new model.",
                           static_cast<int>(it_X->second.n_elem),
                           static_cast<int>(N_), static_cast<int>(p_),
                           static_cast<int>(N_));
            if (!it_X->second.is_finite())
                ai4b::stop("GPClassification::set_current: X has a non-finite "
                           "entry");
        }
        if (it_y != end) {
            if (static_cast<std::size_t>(it_y->second.n_elem) != N_)
                ai4b::stop("GPClassification::set_current: y has length %d, "
                           "expected N = %d. This model fixes N at "
                           "construction because the whitened latent z has N "
                           "entries; to change N, construct a new model.",
                           static_cast<int>(it_y->second.n_elem),
                           static_cast<int>(N_));
            for (const double yi : it_y->second)
                if (yi != 0.0 && yi != 1.0)
                    ai4b::stop("GPClassification::set_current: y must contain "
                               "only 0/1 values, got %g", yi);
        }
        // K_matrix, L_chol and f at the loaded values, computed on a copy of
        // the shared data before anything is written, so a call for which
        // the Cholesky factorisation fails leaves the model unchanged.
        const bool refresh = touched || it_X != end;
        AI4BayesCode::shared_data_t trial = impl_->data();
        if (touched) {
            trial.set("amplitude",   arma::vec{cat_new[0]});
            trial.set("lengthscale", arma::vec{cat_new[1]});
            trial.set("z", arma::vec(cat_new.subvec(2, 2 + N_ - 1)));
        }
        if (it_X != end) {
            trial.set("X", it_X->second);
            trial.set("X_sqdist", sq_dist_flat(it_X->second, p_));
        }
        if (refresh) {
            try {
                trial.refresh_derived_for("amp_ell_joint");
            } catch (const std::exception& e) {
                ai4b::stop("GPClassification::set_current: K_matrix, L_chol "
                           "and f at the loaded values could not be computed "
                           "(%s)", e.what());
            }
        }

        // 3. Write every copy step() and predict_at use.
        if (touched) {
            jblk.set_current(cat_new);
            // shared keys = the values the block publishes: a constrained slot round-trips
            // through its transform (exp(log v) can differ from v in the last bit)
            for (const auto& kv : jblk.current_named_outputs()) impl_->data().set(kv.first, kv.second);
        }
        if (it_X != end) {
            impl_->data().set("X", it_X->second);
            impl_->data().set("X_sqdist", trial.get("X_sqdist"));
            X_arma_ = arma::reshape(it_X->second, N_, p_);
            X_rows_ = rows_of(it_X->second, p_);
        }
        if (it_y != end) impl_->data().set("y", it_y->second);
        if (refresh)
            for (const char* key : {"K_matrix", "L_chol", "f"})
                impl_->data().set(key, trial.get(key));
    }

    // predict_at: state_map{"X" = X_new} -> posterior p(f_star | X_new) of
    // each row, samples f_star, returns f_mean, f_sd, f_star, prob =
    // sigmoid(f_star) and y_rep ~ Bernoulli(prob). Empty map -> posterior
    // predictive at training X from the row's f (f_mean = f_star = f,
    // f_sd = 0). f_mean, f_sd and f_star are kernel nodes computed here per
    // row; they are installed in the predict context with X and the row's
    // amplitude, lengthscale and f, and composite_block::predict_at computes
    // prob and draws y_rep from them.
    //
    // Backend-neutral I/O (frontend converts state_map <-> R list / Python
    // dict and history_map <-> R list-of-matrices / Python dict-of-arrays):
    //   * INPUT  : new_data["X"] is a VECTORISED N_new*p arma::vec, column
    //              major (so element (i,j) is at index i + j*N_new), matching
    //              how X is stored in data() (arma::vectorise of the N x p
    //              design). R/Python callers pass as.vector(X_new) / X_new
    //              flattened column-major. Any other key is ignored with one
    //              warning.
    //   * OUTPUT : every key is an arma::mat. keep_history = FALSE returns
    //              1-row matrices (single predict at the current draw);
    //              keep_history = TRUE returns n_draws-row matrices (posterior
    //              predictive over all draws).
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
        // A key that is not a declared data input is ignored, with one
        // warning that names it and the declared data inputs.
        ai4b::warn_ignored_predict_keys("GPClassification::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());

        // ---- The data input X: the supplied value, else the training X ----
        const auto it_X = new_data.find("X");
        const bool has_X = it_X != new_data.end();
        const arma::vec x_flat = has_X ? it_X->second : impl_->data().get("X");
        if (x_flat.n_elem == 0 || x_flat.n_elem % p_ != 0)
            ai4b::stop("GPClassification::predict_at: X has %d elements, not a "
                       "positive multiple of p = %d (X is N_new x p, "
                       "flattened column-major)",
                       static_cast<int>(x_flat.n_elem), static_cast<int>(p_));
        // x_flat is column-major N_new x p: X_new(i,j) = x_flat[i + j*N_new].
        const std::vector<Eigen::VectorXd> X_new_rows =
            has_X ? rows_of(x_flat, p_) : std::vector<Eigen::VectorXd>();

        // ---- amplitude, lengthscale and the latent f of each row: the
        //      stored draws (history path; this->get_history() adds the
        //      derived f_d = L(amplitude_d, lengthscale_d) z_d) or the
        //      current state (single-draw path) ---------------------------
        arma::mat amp_m, ell_m, f_m;
        if (use_history) {
            const AI4BayesCode::history_map hist = get_history();
            amp_m = hist.at("amplitude");
            ell_m = hist.at("lengthscale");
            f_m   = hist.at("f");                    // n_draws x N
        } else {
            amp_m = arma::mat(1, 1, arma::fill::value(impl_->data().get("amplitude")[0]));
            ell_m = arma::mat(1, 1, arma::fill::value(impl_->data().get("lengthscale")[0]));
            f_m   = arma::mat(impl_->data().get("f").t());   // 1 x N
        }
        const std::size_t n_rows = amp_m.n_rows;

        AI4BayesCode::history_map out;
        std::normal_distribution<double> nd(0.0, 1.0);  // N(mean 0, SD 1), SD not variance; E[X] = 0
        arma::vec f_mean, f_sd, f_star;
        for (std::size_t d = 0; d < n_rows; ++d) {
            const arma::vec f_d = f_m.row(d).t();
            if (!has_X) {
                // At the training X the latent of row d is f_d itself:
                // f_star = f_mean = f_d and f_sd = 0.
                f_mean = f_d;
                f_star = f_d;
                f_sd   = arma::vec(f_d.n_elem, arma::fill::zeros);
            } else {
                latent_at_(amp_m(d, 0), ell_m(d, 0), f_d, X_new_rows,
                           /*current_L=*/!use_history, nd, f_mean, f_sd, f_star);
            }
            block_context replaced;
            replaced["X"]           = x_flat;
            replaced["amplitude"]   = arma::vec{amp_m(d, 0)};
            replaced["lengthscale"] = arma::vec{ell_m(d, 0)};
            replaced["f"]           = f_d;
            replaced["f_mean"]      = f_mean;
            replaced["f_sd"]        = f_sd;
            replaced["f_star"]      = f_star;
            block_context row = impl_->predict_at(replaced, predict_rng_);   // prob, y_rep
            // impl_->predict_at returns no key of `replaced`.
            row["f_mean"] = f_mean;
            row["f_sd"]   = f_sd;
            row["f_star"] = f_star;
            for (const auto& kv : row) {
                auto it = out.find(kv.first);
                if (it == out.end())
                    it = out.emplace(kv.first, arma::mat(n_rows, kv.second.n_elem)).first;
                it->second.row(d) = kv.second.t();
            }
        }
        return out;
    }
#ifdef AI4BAYESCODE_RCPP_MODULE
    // R-facing predict_at. An R matrix loses its dim crossing into state_map
    // (Rcpp flattens it column-major), so the column count is checked HERE,
    // while the SEXP still has it. See rcpp_predict_guard.hpp.
    AI4BayesCode::history_map predict_at_r(Rcpp::List new_data) const {
        return predict_at(ai4b::predict_input(new_data, "X", p_));
    }

    /// Same trailing switch as predict_at, for the R entry point.
    AI4BayesCode::history_map predict_at_r(Rcpp::List new_data,
                                           bool last_draw_only) const {
        return predict_at(ai4b::predict_input(new_data, "X", p_), last_draw_only);
    }
#endif
#ifdef AI4BAYESCODE_PYBIND_MODULE
    // Python-facing predict_at: the column count of a 2-D new_data["X"] is
    // checked against the training p before it is flattened column-major,
    // as predict_at_r does for an R matrix. See rcpp_predict_guard.hpp.
    AI4BayesCode::history_map predict_at_py(const AI4BayesCode::py_new_data& new_data,
                                            bool last_draw_only) const {
        return predict_at(ai4b::predict_input(new_data, "X", p_), last_draw_only);
    }
#endif


    AI4BayesCode::dag_info get_dag() const { return impl_->get_dag(); }

    /// History of the sampled state (z, amplitude, lengthscale) plus the
    /// derived latent f, rebuilt per draw as f_d = L(amplitude_d,
    /// lengthscale_d) z_d. f is what the model is about, so diagnostics and
    /// predict_at read it rather than the whitened z.
    AI4BayesCode::history_map get_history() const {
        AI4BayesCode::history_map hist = impl_->get_history();
        auto it_z = hist.find("z");
        auto it_a = hist.find("amplitude");
        auto it_e = hist.find("lengthscale");
        if (it_z == hist.end() || it_a == hist.end() || it_e == hist.end())
            return hist;

        const arma::mat& z_hist = it_z->second;      // n_draws x N
        const arma::mat& a_hist = it_a->second;
        const arma::mat& e_hist = it_e->second;
        const std::size_t n_draws = z_hist.n_rows;

        arma::mat f_hist(n_draws, N_);
        for (std::size_t d = 0; d < n_draws; ++d) {
            const arma::mat L = cholesky_at_(a_hist(d, 0), e_hist(d, 0));
            f_hist.row(d) = (arma::trimatl(L) * z_hist.row(d).t()).t();
        }
        hist.emplace("f", std::move(f_hist));
        return hist;
    }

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
    /// chol(amplitude^2 (R + GP_REL_JITTER I)), the SAME covariance the joint
    /// log-density scores. Every place that maps between z and f goes through
    /// here so the two can never drift apart.
    arma::mat cholesky_at_(double amp, double ell) const {
        const arma::vec& d2_flat = impl_->data().get("X_sqdist");
        const arma::mat R2(const_cast<double*>(d2_flat.memptr()), N_, N_,
                           /*copy_aux_mem=*/false, /*strict=*/true);
        arma::mat Reps = arma::exp(R2 / (-2.0 * ell * ell));
        Reps.diag() += GP_REL_JITTER;
        arma::mat L_R;
        if (!arma::chol(L_R, Reps, "lower")) {
            Reps.diag() += 1e-4;
            arma::chol(L_R, Reps, "lower");
        }
        return amp * L_R;
    }

    /// The latent at the rows X_new of a new design given the latent f at the
    /// training X, for (amp, ell): mean mu = K_*X K^-1 f, marginal sds
    /// f_sd = sqrt(diag(S)) and one joint draw f_star from N(mu, S + 1e-8 I),
    /// S = K_** - K_*X K^-1 K_X* (marginal draws when S + 1e-8 I has no
    /// Cholesky factor), with N_new standard normals nd(predict_rng_).
    /// K = libgp K(X, X) + amp^2 GP_REL_JITTER I, the covariance f was drawn
    /// under; its Cholesky factor is the shared L_chol when current_L
    /// (amp, ell are the current values), else it is factorised here.
    void latent_at_(double amp, double ell, const arma::vec& f,
                    const std::vector<Eigen::VectorXd>& X_new_rows,
                    bool current_L, std::normal_distribution<double>& nd,
                    arma::vec& mu, arma::vec& f_sd, arma::vec& f_star) const {
        const std::size_t N_new = X_new_rows.size();
        auto* cf_mut = const_cast<libgp::CovSEiso*>(cf_.get());
        Eigen::VectorXd hyper(2);
        hyper[0] = std::log(std::max(ell, 1e-10));
        hyper[1] = std::log(std::max(amp, 1e-10));
        cf_mut->set_loghyper(hyper);

        arma::mat L;
        if (current_L) {
            L = arma::reshape(impl_->data().get("L_chol"), N_, N_);
        } else {
            arma::mat K_train(N_, N_);
            for (std::size_t i = 0; i < N_; ++i) {
                for (std::size_t j = i; j < N_; ++j) {
                    const double k = cf_mut->get(X_rows_[i], X_rows_[j]);
                    K_train(i, j) = k;
                    K_train(j, i) = k;
                }
            }
            // Same MULTIPLICATIVE jitter as the log-density, so the K this
            // conditions on is the one f was drawn under.
            K_train.diag() += amp * amp * GP_REL_JITTER;
            arma::chol(L, K_train, "lower");
        }

        arma::mat K_star_X(N_new, N_);
        arma::mat K_star_star(N_new, N_new);
        for (std::size_t i = 0; i < N_new; ++i) {
            for (std::size_t j = 0; j < N_; ++j)
                K_star_X(i, j) = cf_mut->get(X_new_rows[i], X_rows_[j]);
            K_star_star(i, i) = cf_mut->get(X_new_rows[i], X_new_rows[i]);
            for (std::size_t j = i + 1; j < N_new; ++j) {
                const double k = cf_mut->get(X_new_rows[i], X_new_rows[j]);
                K_star_star(i, j) = k;
                K_star_star(j, i) = k;
            }
        }

        // mu = K_star_X (L L')^-1 f;  S = K_star_star - K_star_X (L L')^-1 K_star_X'
        const arma::vec alpha = arma::solve(arma::trimatu(L.t()),
                                  arma::solve(arma::trimatl(L), f));
        mu = K_star_X * alpha;
        const arma::mat V = arma::solve(arma::trimatl(L), K_star_X.t());
        arma::mat Sigma_star = K_star_star - V.t() * V;
        f_sd.set_size(N_new);
        for (std::size_t i = 0; i < N_new; ++i)
            f_sd[i] = std::sqrt(std::max(Sigma_star(i, i), 0.0));

        Sigma_star.diag() += 1e-8;
        arma::mat L_star;
        f_star.set_size(N_new);
        if (arma::chol(L_star, Sigma_star, "lower")) {
            arma::vec z(N_new);
            for (std::size_t i = 0; i < N_new; ++i) z[i] = nd(predict_rng_);
            f_star = mu + L_star * z;
        } else {
            for (std::size_t i = 0; i < N_new; ++i)
                f_star[i] = mu[i] + f_sd[i] * nd(predict_rng_);
        }
    }

    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    mutable std::mt19937_64          readapt_rng_;
    std::unique_ptr<composite_block> impl_;
    std::size_t                      N_ = 0;
    std::size_t                      p_ = 0;
    bool                             keep_history_ = false;

    // libgp kernel object
    std::unique_ptr<libgp::CovSEiso> cf_;
    arma::mat                        X_arma_;
    std::vector<Eigen::VectorXd>     X_rows_;
};

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(GPClassification_module) {
    Rcpp::class_<GPClassification>("GPClassification")
        .constructor<arma::mat, arma::vec, int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::mat, arma::vec, int, bool>(
            "Whitened GP classification: (amplitude, lengthscale, z) in ONE "
            "joint_nuts_block, f = L z, Bernoulli-logit likelihood. "
            "Inputs: X (N x p), y in {0,1} length N, rng_seed, keep_history.")
        .method("step", (void (GPClassification::*)())    &GPClassification::step, "Run one sweep.")
        .method("step", (void (GPClassification::*)(int)) &GPClassification::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(GPClassification)
        .method("set_current",  &GPClassification::set_current,
                "set_current(params): any subset of these keys, in any order. "
                "Parameters: amplitude, lengthscale (length 1 each, finite and "
                "positive) and the whitened latent z (length N, finite). "
                "Read-only: f, accepted and ignored (f = L z is recomputed "
                "from z, amplitude, lengthscale and X; to set the latent, pass "
                "z = L^-1 f). DATA: X, the N x p design (an R matrix, or "
                "flattened column-major), and y, the 0/1 response (length N). "
                "N is fixed at construction (z has N entries): a length other "
                "than N raises; construct a new model to change N or p. The "
                "prior scale ell_prior_scale keeps its construction value. No "
                "STRUCTURE arguments. Any other key is ignored with one "
                "warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (GPClassification::*)(Rcpp::List) const)
                    &GPClassification::predict_at_r,
                "predict_at(new_data): new_data = list(X = <N_new x p>), or "
                "list() for the training X; any other key is ignored with one "
                "warning. Returns f_mean, f_sd, f_star, prob and y_rep; one row "
                "per stored draw with keep_history = TRUE, one row otherwise.")
        .method("predict_at",
                (AI4BayesCode::history_map (GPClassification::*)(Rcpp::List, bool) const)
                    &GPClassification::predict_at_r,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",      &GPClassification::get_dag)
        .method("get_history",  &GPClassification::get_history)
        AI4BAYESCODE_BIND_READAPT_NUTS(GPClassification)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(GPClassification);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(GPClassification, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<GPClassification>(m, "GPClassification")
        .def(pybind11::init<arma::mat, arma::vec, int, bool>(),
             pybind11::arg("X"),
             pybind11::arg("y"),
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (GPClassification::*)())    &GPClassification::step, "Run one sweep.")
        .def("step", (void (GPClassification::*)(int)) &GPClassification::step,  pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(GPClassification)
        .def("set_current",  &GPClassification::set_current, pybind11::arg("params"))
        .def("predict_at",
             &GPClassification::predict_at_py,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",      &GPClassification::get_dag)
        .def("get_history",  &GPClassification::get_history)
        AI4BAYESCODE_PYBIND_READAPT_NUTS(GPClassification)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(GPClassification);
}
#endif

//==============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (pure C++; no Rcpp, no pybind).
//
//  Simulates a 1D GP-classification dataset from a KNOWN latent function:
//      x_i      ~ Uniform(-3, 3)
//      f_true_i = 1.6 * sin(1.3 * x_i)          (a smooth latent signal)
//      p_true_i = sigmoid(f_true_i)
//      y_i      ~ Bernoulli(p_true_i)
//
//  Fits the model (ONE joint NUTS block over amplitude, lengthscale and the
//  whitened latent z, Bernoulli-logit likelihood), averages the posterior latent f -> posterior
//  class probability at each training point, and checks that:
//    (a) the posterior probabilities track the TRUE probabilities better than
//        a naive constant-rate baseline (mean(y)) -- i.e. lower mean abs error;
//    (b) the recovered probabilities are accurate in absolute terms;
//    (c) the covariance hyperparameters are actually INFORMED BY THE DATA.
//
//  Check (c) is the one that discriminates. A GP sampler whose hyperparameter
//  log-density omits the likelihood at the proposed (amplitude, lengthscale)
//  still passes (a) and (b) -- the latent fit still tracks the labels, just
//  worse -- while the hyperparameters are silently drawn from their priors.
//
//  Measured on this exact dataset, priors-only against correct:
//      MAE(post prob vs true)      0.1340   vs   0.0733
//      amplitude posterior SD      0.5883   vs   0.2645   (prior SD 0.6028)
//      lengthscale mean displaced  0.05     vs   0.26     prior SDs
//  so the first two separate cleanly and the third does not; only the first
//  two are asserted on. The lengthscale is left unasserted because binary
//  observations carry much less information about a covariance function than
//  Gaussian ones, and because these priors are centred close to the truth for
//  this design -- returning the prior already looks about right.
//
//  The amplitude check is a BAND, not a one-sided bound: a chain that locks
//  up reports a posterior SD of ZERO and would otherwise sail through a
//  "posterior is tighter than the prior" test. The lower edge rejects that.
//
//  The demo takes the state from get_current() (keys amplitude,
//  lengthscale, z, f; it uses f, amplitude and lengthscale), matching the
//  dual-module get_current() implementation.
//==============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
int main() {
    const std::size_t N = 120;

    std::mt19937_64 sim_rng(20260621ULL);
    std::uniform_real_distribution<double> xdist(-3.0, 3.0);  // U(-3, 3); E[X] = 0
    std::uniform_real_distribution<double> udist(0.0, 1.0);   // U(0, 1); E[X] = 0.5

    // Stable sigmoid for the simulation side.
    auto sig = [](double z) {
        if (z >= 0.0) { const double e = std::exp(-z); return 1.0 / (1.0 + e); }
        const double e = std::exp(z); return e / (1.0 + e);
    };

    arma::mat X(N, 1);
    arma::vec y(N);
    arma::vec p_true(N);
    double y_mean = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        const double x = xdist(sim_rng);
        X(i, 0) = x;
        const double f_true = 1.6 * std::sin(1.3 * x);
        const double pi = sig(f_true);
        p_true[i] = pi;
        y[i] = (udist(sim_rng) < pi) ? 1.0 : 0.0;
        y_mean += y[i];
    }
    y_mean /= static_cast<double>(N);

    GPClassification model(X, y, /*rng_seed=*/11, /*keep_history=*/false);
    model.step(300);   // warmup (joint block also self-warms n_warmup_first_call)

    // Posterior mean of sigmoid(f) at each training point, and the first two
    // moments of the two covariance hyperparameters.
    arma::vec prob_bar(N, arma::fill::zeros);
    const int M = 1500;
    double amp_bar = 0.0, ell_bar = 0.0, amp_sq = 0.0, ell_sq = 0.0;
    for (int s = 0; s < M; ++s) {
        model.step(1);
        const auto gc = model.get_current();        // copy (avoids dangling ref)
        const arma::vec& f = gc.at("f");
        for (std::size_t i = 0; i < N; ++i) {
            const double fi = f[i];
            const double pi = (fi >= 0.0)
                ? 1.0 / (1.0 + std::exp(-fi))
                : std::exp(fi) / (1.0 + std::exp(fi));
            prob_bar[i] += pi;
        }
        const double a = gc.at("amplitude")[0], e = gc.at("lengthscale")[0];
        amp_bar += a; amp_sq += a * a;
        ell_bar += e; ell_sq += e * e;
    }
    prob_bar /= static_cast<double>(M);
    const double Md = static_cast<double>(M);
    amp_bar /= Md; ell_bar /= Md;
    const double amp_sd_post = std::sqrt(std::max(amp_sq / Md - amp_bar * amp_bar, 0.0));
    const double ell_sd_post = std::sqrt(std::max(ell_sq / Md - ell_bar * ell_bar, 0.0));

    // ---- Analytic PRIOR moments (the discriminating baseline) ------------
    const double amp_sd_prior = 1.0 * std::sqrt(1.0 - 2.0 / M_PI);  // half-Normal(0,1)
    double ell_scale = 0.0;                                          // median pairwise dist
    {
        std::vector<double> d;
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = i + 1; j < N; ++j)
                d.push_back(std::abs(X(i, 0) - X(j, 0)));
        std::sort(d.begin(), d.end());
        ell_scale = (d.size() % 2 == 1) ? d[d.size() / 2]
                                        : 0.5 * (d[d.size() / 2 - 1] + d[d.size() / 2]);
    }
    const double ig_a = 5.0, ig_b = ell_scale;
    const double ell_sd_prior   = ig_b / ((ig_a - 1.0) * std::sqrt(ig_a - 2.0));
    const double ell_mean_prior = ig_b / (ig_a - 1.0);
    const double amp_mean_prior = 1.0 * std::sqrt(2.0 / M_PI);   // half-Normal(0,1)

    // Mean absolute error of posterior prob vs TRUE prob, and of the naive
    // constant-rate baseline mean(y) vs TRUE prob.
    double mae_model = 0.0, mae_naive = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        mae_model += std::abs(prob_bar[i] - p_true[i]);
        mae_naive += std::abs(y_mean     - p_true[i]);
    }
    mae_model /= static_cast<double>(N);
    mae_naive /= static_cast<double>(N);

    const double ell_shift    = std::abs(ell_bar - ell_mean_prior) / ell_sd_prior;
    const double amp_sd_ratio = amp_sd_post / amp_sd_prior;

    std::printf("GPClassification demo (N=%zu, 1D GP-logit, whitened joint NUTS):\n", N);
    std::printf("  MAE(post prob vs true) = %.4f\n", mae_model);
    std::printf("  MAE(naive mean(y)=%.3f vs true) = %.4f\n", y_mean, mae_naive);
    std::printf("  amplitude   post %.4f +- %.4f   prior %.4f +- %.4f  (SD ratio %.3f)\n",
                amp_bar, amp_sd_post, amp_mean_prior, amp_sd_prior, amp_sd_ratio);
    std::printf("  lengthscale post %.4f +- %.4f   prior %.4f +- %.4f"
                "  (mean displaced %.2f prior SD)\n",
                ell_bar, ell_sd_post, ell_mean_prior, ell_sd_prior, ell_shift);

    const bool recovers = (mae_model < mae_naive) && (mae_model < 0.11);
    const bool amp_informed = amp_sd_ratio > 0.05 && amp_sd_ratio < 0.80;
    const bool ok = recovers && amp_informed;

    if (!recovers)
        std::printf("  [FAIL] posterior probabilities did not recover the latent surface\n");
    if (amp_sd_ratio >= 0.80)
        std::printf("  [FAIL] amplitude posterior is as wide as its prior\n");
    if (amp_sd_ratio <= 0.05)
        std::printf("  [FAIL] amplitude chain barely moved\n");

    std::printf("%s\n", ok
        ? "[demo PASS] GP-logit recovers latent class probabilities; "
          "hyperparameters informed by the data"
        : "[demo FAIL] latent surface / hyperparameters not recovered");
    return ok ? 0 : 1;
}
#endif
