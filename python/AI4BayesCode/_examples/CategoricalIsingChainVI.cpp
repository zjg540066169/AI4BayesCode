// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  CategoricalIsingChainVI.cpp
//
//  Mean-field variational inference for a discrete Potts / Ising chain
//  (mean_field_categorical_vi_block).
//
//  Model
//  -----
//  Discrete Potts / Ising chain on n nodes with K states per node and
//  optional per-node external field h_i (length n):
//
//      log p~(z_1,...,z_n) = beta * sum_{(i,i+1)} I[z_i = z_{i+1}]
//                          + sum_i h_i * I[z_i = 1]
//
//  Mean-field VI factorises q(z) = prod_i Categorical(z_i ; phi_i) and
//  optimises the variational marginals phi_i in (K-1)-simplex via
//  RAABBVI on the ELBO. For small n*K (state space prod_i K_i <=
//  exact_state_cap), gradients are EXACT; otherwise Monte Carlo with
//  configurable S.
//
//  This is a PURE-VI demo: no observation model. predict_at() returns
//  "z_samples" (matrix of integer indices). With keep_history = TRUE its
//  rows are the stored per-sweep q-draws, one per kept sweep;
//  predict_at(list(n_draws=N), last_draw_only = TRUE), or predict_at with
//  keep_history = FALSE, returns N new samples from the current q (N = 1
//  without n_draws).
//
//  Validation
//  ----------
//  Validated against 81-state exact enumeration on symmetric and asymmetric
//  chains (KL / TV, plus the PSIS k-hat diagnostic).
//
//  Sampling note: Discrete latents with strong local
//  dependence -- system_design.md Sec.11.2(b). Per-site Gibbs mixes
//  catastrophically near critical coupling; categorical mean-field VI
//  gives a deterministic approximation that converges
//  cleanly to a (biased) joint with correct marginals in many regimes,
//  validated by V1-V8. The textbook MF underestimate-of-joint-variance
//  caveat (Bishop Sec.10.1.2) is correctly diagnosed by PSIS-k̂.
//
//  Reference: Bishop PRML Sec.10.1, Jaakkola-Jordan 1999 (QMR-DT), Welandawe
//  et al. 2022 (RAABBVI).
//
//  BACKEND-NEUTRAL STATE (state_map / history_map)
//  -----------------------------------------------
//  get_current() returns a backend-neutral state_map (dict[str, np.ndarray]
//  in Python; named list in R). Because state_map values are arma::vec, the
//  n×K variational marginal matrix phi is flattened COLUMN-MAJOR into a flat
//  length-(n*K) vector under key "phi" (reshape with R matrix(phi, n, K) /
//  numpy phi.reshape(n, K, order="F")). Scalars (elbo, converged, epoch) are
//  returned as length-1 vectors; before the first step() elbo is the ELBO of
//  the current q in closed form. set_current() takes phi as the flat
//  length-(n*K) column-major vector (an R n×K matrix is flattened
//  column-major on the way in) and z; beta, h, elbo, converged and epoch are
//  read-only (accepted, no effect), and any other key, n_nodes and K included,
//  is ignored with one warning. predict_at() returns a history_map with key
//  "z_samples", an integer-valued matrix with n columns: (n_kept × n), the
//  stored q-draws, when keep_history = TRUE and last_draw_only = FALSE;
//  (n_draws × n) samples from the current q otherwise (n_draws = 1 unless
//  given).
//
// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("CategoricalIsingChainVI")
//   n <- 4L                                  # chain length (>= 2)
//   K <- 3L                                  # states per node (K^n = 81 <= 4096 -> EXACT gradients)
//   beta <- 0.8                              # ferromagnetic coupling (>= 0)
//   h <- rep(2.0, n)                         # strong external field on state 1 -> identifies a non-uniform q
//   m <- new(CategoricalIsingChainVI, n_nodes = n, K = K, beta = beta, h = h,
//            exact_enumeration = TRUE, rng_seed = 20260621L, keep_history = TRUE)
//   m$step(6000L)                            # run RAABBVI to convergence (no-op once converged)
//   cur <- m$get_current()                   # list(phi (flat n*K col-major), z, beta, h, elbo, converged, epoch)
//   matrix(cur$phi, n, K)                     # reshape phi back to n x K
// @example:python
//   import numpy as np, AI4BayesCode
//   n, K = 4, 3                              # chain length (>= 2), states per node (K^n = 81 <= 4096 -> EXACT)
//   beta = 0.8                               # ferromagnetic coupling (>= 0)
//   h = np.full(n, 2.0)                      # strong field on state 1 -> identifies a non-uniform q
//   Mod = AI4BayesCode.example("CategoricalIsingChainVI")
//   m = Mod.CategoricalIsingChainVI(n_nodes=n, K=K, beta=beta, h=h, exact_enumeration=True,
//                                   rng_seed=20260621, keep_history=True)
//   m.step(6000)                             # run RAABBVI to convergence
//   cur = m.get_current()                    # dict: phi (flat n*K col-major), z, beta, h, elbo, converged, epoch
//   phi = np.asarray(cur["phi"]).reshape(n, K, order="F")  # back to n x K
//   print(phi)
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
#include "AI4BayesCode/rcpp_wrap.hpp"
#include "AI4BayesCode/mean_field_categorical_vi_block.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::mean_field_categorical_vi_block;
using AI4BayesCode::mean_field_categorical_vi_block_config;

// ============================================================================
//  User-facing class. Defined backend-neutrally (NO Rcpp/pybind types in the
//  class body) so it can be bound by BOTH the Rcpp module and the pybind
//  module below.
// ============================================================================

class CategoricalIsingChainVI : public AI4BayesCode::kernel_control_mixin<CategoricalIsingChainVI> {
    friend class AI4BayesCode::kernel_control_mixin<CategoricalIsingChainVI>;
public:
    // n_nodes and K are STRUCTURE (fixed at construction); the other
    // arguments are SETTINGS. h = arma::vec() (empty, the default) stands for
    // 2.0 at every node.
    CategoricalIsingChainVI(int n_nodes, int K, double beta = 0.8,
                              const arma::vec& h = arma::vec(),
                              bool exact_enumeration = true,
                              int rng_seed = 1,
                              bool keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>("CategoricalIsingChainVI")),
          keep_history_(keep_history),
          n_(static_cast<std::size_t>(n_nodes)),
          K_(static_cast<std::size_t>(K)),
          beta_(beta)
    {
        if (n_nodes < 2)         ai4b::stop("n_nodes must be >= 2");
        if (K < 2)               ai4b::stop("K must be >= 2");
        if (!(beta >= 0.0))      ai4b::stop("beta must be >= 0");

        // External field h: empty = 2.0 at every node; otherwise padded to
        // length n with zeros, or truncated.
        h_.assign(n_, h.n_elem == 0 ? 2.0 : 0.0);
        const std::size_t h_len = static_cast<std::size_t>(h.n_elem);
        for (std::size_t i = 0; i < std::min(n_, h_len); ++i) {
            h_[i] = h[i];
        }

        // Cardinalities: uniform K across all nodes.
        arma::uvec cards(n_);
        for (std::size_t i = 0; i < n_; ++i) cards[i] = K_;

        // log-density closure: captures beta, h by value.
        const double beta_cap = beta_;
        const std::vector<double> h_cap = h_;
        auto lp_fn = [beta_cap, h_cap](const arma::uvec& z,
                                        const block_context&) -> double {
            double v = 0.0;
            for (std::size_t i = 0; i + 1 < z.n_elem; ++i) {
                if (z[i] == z[i + 1]) v += beta_cap;
            }
            for (std::size_t i = 0; i < z.n_elem; ++i) {
                if (z[i] == 1u) v += h_cap[i];
            }
            return v;
        };

        // ---- VI block config ------------------------------------------------
        mean_field_categorical_vi_block_config cfg;
        cfg.name              = "z";
        cfg.cardinalities     = cards;
        cfg.log_density       = lp_fn;
        cfg.exact_enumeration = exact_enumeration;
        cfg.exact_state_cap   = 4096;
        cfg.n_mc_samples      = 32;
        cfg.optimizer.gamma_0              = 0.1;
        cfg.optimizer.rho                  = 0.5;
        cfg.optimizer.tau                  = 0.01;
        cfg.optimizer.inner_iter_per_epoch = 200;
        cfg.optimizer.max_epochs           = 25;
        cfg.optimizer.S_khat               = 1000;
        cfg.init_random_eps                = 0.1;
        cfg.init_rng_seed                  = static_cast<std::uint64_t>(rng_seed);

        // ---- shared_data setup ---------------------------------------------
        impl_->data().set("beta", arma::vec{beta_});
        arma::vec h_arma(n_);
        for (std::size_t i = 0; i < n_; ++i) h_arma[i] = h_[i];
        impl_->data().set("h", h_arma);

        // Initial z sample (uniform random).
        arma::vec z_init(n_);
        std::uniform_int_distribution<std::size_t> Ud(0, K_ - 1);  // discrete Uniform{0, ..., K-1}; E[X] = (K - 1) / 2
        for (std::size_t i = 0; i < n_; ++i) {
            z_init[i] = static_cast<double>(Ud(rng_));
        }
        impl_->data().set("z", z_init);

        // Gibbs DAG: z reads beta and h.
        impl_->data().declare_dependencies("z", {"beta", "h"});

        // Generative-DAG context edges (VIZ-ONLY): beta and h are
        // hyperparameters generating z.
        impl_->data().declare_context_edges("beta", {"z"});
        impl_->data().declare_context_edges("h",    {"z"});

        // Predict DAG: phi -> z_samples (the draws from q, which phi
        // parameterises). No stochastic refresher: predict_at copies the
        // stored q-draws (history path) or samples the current q via
        // current_sample (single-draw path); no graph traversal.
        impl_->data().declare_predict_edges("phi", {"z_samples"});

        impl_->add_child(std::make_unique<mean_field_categorical_vi_block>(
            std::move(cfg)));

        if (keep_history_) impl_->set_keep_history(true);
    }

    // ---- Canonical 6-method interface (backend-neutral) -----------------

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        if (n_steps < 0) ai4b::stop("n_steps must be >= 0");
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        // phi flattened COLUMN-MAJOR to a flat length-(n*K) arma::vec.
        const auto* vi = dynamic_cast<const mean_field_categorical_vi_block*>(
            &impl_->child(0));
        if (!vi) ai4b::stop("internal: child 0 is not mean_field_categorical_vi_block");
        const arma::vec phi_flat_block = vi->current();   // row-major n*K layout
        arma::vec phi_colmajor(n_ * K_);
        for (std::size_t i = 0; i < n_; ++i) {
            for (std::size_t k = 0; k < K_; ++k) {
                // column-major position of (i, k) in an n×K matrix is k*n + i
                phi_colmajor[k * n_ + i] = phi_flat_block[i * K_ + k];
            }
        }

        AI4BayesCode::state_map out;
        out["phi"]       = phi_colmajor;
        out["z"]         = impl_->data().get("z");
        out["beta"]      = impl_->data().get("beta");
        out["h"]         = impl_->data().get("h");
        // Before the first step() the block's ELBO is NaN, and elbo is the
        // ELBO of the current q in closed form (elbo_of_q_).
        const double elbo_blk = vi->current_elbo();
        out["elbo"]      = arma::vec{ std::isfinite(elbo_blk)
                                          ? elbo_blk : elbo_of_q_(phi_flat_block) };
        out["converged"] = arma::vec{ vi->converged() ? 1.0 : 0.0 };
        out["epoch"]     = arma::vec{ static_cast<double>(vi->epoch()) };
        return out;
    }

    // The model has no DATA argument, so get_current(true) equals
    // get_current().
    AI4BayesCode::state_map get_current(bool include_data) const {
        (void)include_data;
        return get_current();
    }

    void set_current(const AI4BayesCode::state_map& params) {
        // Keys outside this list (n_nodes and K among them) are ignored, with
        // one warning.
        ai4b::warn_ignored_set_current_keys("CategoricalIsingChainVI::set_current", params,
            {"phi", "z",                                    // parameters
             "beta", "h", "elbo", "converged", "epoch"});   // read-only keys of get_current()
        auto* vi = dynamic_cast<mean_field_categorical_vi_block*>(
            &impl_->child(0));
        if (!vi) ai4b::stop("internal: child 0 is not mean_field_categorical_vi_block");

        // beta and h are fixed at construction (the log_density closure of
        // the VI block holds the construction values), and step() sets
        // elbo, converged and epoch: these keys change nothing, whatever
        // their values. z and phi are checked before anything is written.
        auto it_z = params.find("z");
        if (it_z != params.end()) {
            const arma::vec& z_new = it_z->second;
            if (z_new.n_elem != n_) {
                ai4b::stop("CategoricalIsingChainVI::set_current: z has length %d, "
                           "expected n_nodes = %d", (int)z_new.n_elem, (int)n_);
            }
            for (std::size_t i = 0; i < n_; ++i) {
                const double zi = z_new[i];
                if (zi < 0.0 || zi >= static_cast<double>(K_) ||
                    std::floor(zi) != zi) {
                    ai4b::stop("CategoricalIsingChainVI::set_current: z[%d] = %g, "
                               "expected an integer in 0..K-1 = 0..%d",
                               (int)i + 1, zi, (int)K_ - 1);
                }
            }
        }

        // phi arrives as the flat COLUMN-MAJOR length-(n*K) vector (matrices
        // are vectorised column-major under the backend-neutral convention).
        // The VI block takes a ROW-MAJOR (i*K + k) layout, so transpose.
        auto it_phi = params.find("phi");
        arma::vec phi_block;                // row-major layout for the block
        if (it_phi != params.end()) {
            const arma::vec& phi_in = it_phi->second;
            if (phi_in.n_elem != n_ * K_) {
                ai4b::stop("CategoricalIsingChainVI::set_current: phi has length %d, "
                           "expected n_nodes * K = %d (flat column-major n x K)",
                           (int)phi_in.n_elem, (int)(n_ * K_));
            }
            phi_block.set_size(n_ * K_);
            for (std::size_t i = 0; i < n_; ++i) {
                double sum = 0.0;
                for (std::size_t k = 0; k < K_; ++k) {
                    const double v = phi_in[k * n_ + i];
                    if (!(v >= 0.0) || !std::isfinite(v))
                        ai4b::stop("CategoricalIsingChainVI::set_current: phi[%d, %d] = "
                                   "%g, expected a finite value >= 0",
                                   (int)i + 1, (int)k + 1, v);
                    phi_block[i * K_ + k] = v;
                    sum += v;
                }
                if (std::abs(sum - 1.0) > 1e-6)
                    ai4b::stop("CategoricalIsingChainVI::set_current: row %d of phi "
                               "sums to %f, expected 1", (int)i + 1, sum);
            }
        }

        // An unchanged phi is not reloaded: the block's reload recomputes phi
        // from log-ratios, which can change its last bits.
        if (it_phi != params.end() &&
            !AI4BayesCode::detail::vi_same_bytes(phi_block, vi->current()))
            vi->set_current(phi_block);
        if (it_z != params.end()) {
            impl_->data().set("z", it_z->second);
        }
    }

    /// predict_at(new_data) is predict_at(new_data, /*last_draw_only=*/false).
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    /// Returns history_map{"z_samples"}: integer state indices 0..K-1, one
    /// column per node.
    ///
    /// History path (keep_history = true, last_draw_only = false): row t is
    /// the q-draw of kept sweep t, the value current_sample() returned in
    /// that sweep and the composite wrote to the shared value "z"
    /// (vi_block::q_draw_history(); get_history()["z"] has the same rows
    /// while at least one sweep is stored). One row per kept sweep, zero
    /// rows when no sweep is stored. Nothing is sampled and predict_rng_ is
    /// not advanced. The model has no data input: every key of new_data,
    /// n_draws included, is ignored with one warning.
    ///
    /// Single-draw path (last_draw_only = true, or keep_history = false):
    /// n_draws rows (optional control key "n_draws", length 1, default 1;
    /// not a data input of the predict DAG), each
    /// an independent sample from the current q (phi at the current
    /// iterate) drawn with predict_rng_. These rows are q-samples at the
    /// current state, not stored draws. Any other key is ignored with one
    /// warning.
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data,
            bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        // A key that is not a declared data input is ignored, with one
        // warning that names it; n_draws is a control key of the
        // single-draw path only.
        ai4b::warn_ignored_predict_keys("CategoricalIsingChainVI::predict_at", new_data,
                                        impl_->data().valid_predict_inputs(),
                                        use_history ? std::vector<std::string>{}
                                                    : std::vector<std::string>{"n_draws"});
        if (use_history) {
            const auto* vi = dynamic_cast<const mean_field_categorical_vi_block*>(
                &impl_->child(0));
            if (!vi) ai4b::stop("internal: child 0 is not mean_field_categorical_vi_block");
            const std::vector<arma::vec>& qd = vi->q_draw_history();
            arma::mat z_samples(qd.size(), n_);   // (n_kept × n) integer-valued
            for (std::size_t t = 0; t < qd.size(); ++t) {
                if (qd[t].n_elem != n_)
                    ai4b::stop("internal: a stored q-draw does not have length n");
                for (std::size_t i = 0; i < n_; ++i) z_samples(t, i) = qd[t][i];
            }
            AI4BayesCode::history_map out;
            out.emplace("z_samples", std::move(z_samples));
            return out;
        }

        // Single-draw path: N samples from the current q (default N = 1, the
        // one row of the current state). Optional control key "n_draws"
        // (length-1 vector) overrides N.
        std::size_t n_draws = 1;
        auto it_nd = new_data.find("n_draws");
        if (it_nd != new_data.end()) {
            if (it_nd->second.n_elem != 1)
                ai4b::stop("predict_at: n_draws must be length 1");
            const double Nd = it_nd->second[0];
            if (Nd < 0.0) ai4b::stop("predict_at: n_draws must be >= 0");
            n_draws = static_cast<std::size_t>(Nd);
        }
        const auto* vi = dynamic_cast<const mean_field_categorical_vi_block*>(
            &impl_->child(0));
        if (!vi) ai4b::stop("internal: child 0 is not mean_field_categorical_vi_block");

        arma::mat samples(n_draws, n_);   // (n_draws × n) integer-valued matrix
        for (std::size_t s = 0; s < n_draws; ++s) {
            const arma::vec z_s = vi->current_sample(predict_rng_);
            for (std::size_t i = 0; i < n_; ++i) {
                samples(s, i) = static_cast<double>(z_s[i]);
            }
        }
        AI4BayesCode::history_map out;
        out.emplace("z_samples", std::move(samples));
        return out;
    }

    AI4BayesCode::dag_info     get_dag()     const { return impl_->get_dag();     }
    AI4BayesCode::history_map  get_history() const { return impl_->get_history(); }

private:
    // ELBO of the mean-field q with marginals phi (row-major, entry i*K + k):
    // E_q[log p~(z)] + H(q), where E_q[log p~(z)] = beta * sum_i sum_k
    // phi_ik phi_(i+1)k + sum_i h_i phi_i1 and H(q) = -sum_ik phi_ik log phi_ik.
    // With exact enumeration the block's ELBO at the same phi is this value.
    double elbo_of_q_(const arma::vec& phi) const {
        double e_log_p = 0.0, entropy = 0.0;
        for (std::size_t i = 0; i < n_; ++i) {
            for (std::size_t k = 0; k < K_; ++k) {
                const double p = phi[i * K_ + k];
                if (i + 1 < n_) e_log_p += beta_ * p * phi[(i + 1) * K_ + k];
                if (p > 0.0) entropy -= p * std::log(p);
            }
            e_log_p += h_[i] * phi[i * K_ + 1];
        }
        return e_log_p + entropy;
    }

    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    std::size_t                      n_  = 0;
    std::size_t                      K_  = 0;
    double                           beta_ = 0.0;
    std::vector<double>              h_;
};

// ============================================================================
//  Rcpp module
// ============================================================================

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(CategoricalIsingChainVI_module) {
    Rcpp::class_<CategoricalIsingChainVI>("CategoricalIsingChainVI")
        .constructor<int, int, double, arma::vec, bool, int>(
            "Legacy constructor; keep_history defaults to FALSE. Args: "
            "n_nodes, K, beta, h (length n_nodes, numeric vector), "
            "exact_enumeration, rng_seed.")
        .constructor<int, int, double, arma::vec, bool, int, bool>(
            "Construct with n_nodes (chain length, >= 2), K (per-node "
            "state count, >= 2), beta (coupling, >= 0; default 0.8), h "
            "(per-node external field on state 1, length n_nodes; 0 = "
            "symmetric chain; default numeric(0) = 2.0 at every node), "
            "exact_enumeration (use full enumeration for gradient if "
            "K^n_nodes <= 4096; otherwise MC), rng_seed, keep_history. "
            "Discrete Potts chain mean-field VI via Bishop §10.1 + "
            "RAABBVI.")
        .method("step", (void (CategoricalIsingChainVI::*)())    &CategoricalIsingChainVI::step, "Run one sweep.")
        .method("step", (void (CategoricalIsingChainVI::*)(int)) &CategoricalIsingChainVI::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(CategoricalIsingChainVI)
        .method("set_current", &CategoricalIsingChainVI::set_current,
                "Parameters: phi (flat length n*K column-major vector, each "
                "node's K entries >= 0 and summing to 1; an unchanged phi is "
                "not reloaded) and z (length n integer indices 0..K-1, the "
                "q-draw of get_current(); the next step() replaces it). No "
                "DATA key. Read-only keys, accepted and changing nothing: "
                "beta and h (the construction values held by the VI "
                "log-density; construct a new model for another value), "
                "elbo, converged and epoch (set by step()). STRUCTURE "
                "arguments n_nodes and K are fixed at construction; they and "
                "any other key are ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (CategoricalIsingChainVI::*)(const AI4BayesCode::state_map&) const)
                    &CategoricalIsingChainVI::predict_at,
                "predict_at(new_data) = predict_at(new_data, FALSE). Returns "
                "list(z_samples = integer matrix, n columns). keep_history = "
                "TRUE: the stored q-draws, one row per kept sweep (no data "
                "input: every key is ignored with one warning). keep_history "
                "= FALSE: n_draws samples from the current q (control key "
                "list(n_draws = N), default N = 1).")
        .method("predict_at",
                (AI4BayesCode::history_map (CategoricalIsingChainVI::*)(const AI4BayesCode::state_map&, bool) const)
                    &CategoricalIsingChainVI::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history: n_draws "
                "samples from the current q (default 1), not stored draws.")
        .method("get_dag",     &CategoricalIsingChainVI::get_dag)
        .method("get_history", &CategoricalIsingChainVI::get_history)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(CategoricalIsingChainVI);
}
#endif // AI4BAYESCODE_RCPP_MODULE

// ============================================================================
//  pybind11 module
// ============================================================================

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(CategoricalIsingChainVI, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<CategoricalIsingChainVI>(m, "CategoricalIsingChainVI")
        .def(pybind11::init<int, int, double, arma::vec, bool, int, bool>(),
             pybind11::arg("n_nodes"),
             pybind11::arg("K"),
             pybind11::arg("beta") = 0.8,
             pybind11::arg("h") = arma::vec(),
             pybind11::arg("exact_enumeration") = true,
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (CategoricalIsingChainVI::*)())    &CategoricalIsingChainVI::step, "Run one sweep.")
        .def("step", (void (CategoricalIsingChainVI::*)(int)) &CategoricalIsingChainVI::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(CategoricalIsingChainVI)
        .def("set_current", &CategoricalIsingChainVI::set_current, pybind11::arg("params"))
        .def("predict_at",
             (AI4BayesCode::history_map (CategoricalIsingChainVI::*)(const AI4BayesCode::state_map&, bool) const)
                 &CategoricalIsingChainVI::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false,
             "Returns {'z_samples': integer matrix, n columns}. keep_history="
             "True and last_draw_only=False: the stored q-draws, one row per "
             "kept sweep (no data input: every key is ignored with one "
             "warning). Otherwise n_draws samples from the current q "
             "({'n_draws': N}, default N = 1), not stored draws.")
        .def("get_dag",     &CategoricalIsingChainVI::get_dag)
        .def("get_history", &CategoricalIsingChainVI::get_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(CategoricalIsingChainVI);
}
#endif // AI4BAYESCODE_PYBIND_MODULE

// ============================================================================
//  STANDALONE DEMO (int main)
//  ---------------------------------------------------------------------------
//  Compiled ONLY when neither binding module macro is defined. Drives the
//  full-contract class directly: DGP + recovery check, with the state taken
//  from get_current() (key "phi", stored COLUMN-MAJOR: phi(i,k) ==
//  phi_flat[k*n + i]).
//
//  Validation strategy (a prior-only VI sampler has NO likelihood, so we
//  check the variational marginals against the KNOWN exact joint marginals
//  obtained by brute-force enumeration of the small chain):
//
//    (1) Symmetric chain (h = 0): by the state-permutation symmetry of the
//        Potts energy the exact node marginal is uniform (1/K per state).
//        VI must recover phi_i ~ uniform.
//
//    (2) Asymmetric chain (strong positive field h on state 1): enumerate the
//        true joint p~(z) over all K^n states, normalise, marginalise to get
//        the exact node marginals. VI marginals must (a) be close to exact in
//        total-variation distance, and (b) be a large improvement over the
//        uniform baseline.
// ============================================================================

#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)

#include <cstdio>
#include <limits>

namespace {

// Extract VI marginals phi as an n x K matrix via the FULL contract
// (get_current()["phi"], stored column-major).
arma::mat get_phi(const CategoricalIsingChainVI& model,
                  std::size_t n, std::size_t K) {
    const auto gc = model.get_current();
    const arma::vec& phi_flat = gc.at("phi");   // column-major: (i,k) at k*n + i
    arma::mat phi_mat(n, K);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t k = 0; k < K; ++k)
            phi_mat(i, k) = phi_flat[k * n + i];
    return phi_mat;
}

// Brute-force EXACT node marginals of the true joint p~(z) by enumerating
// all K^n states. Returns an n x K matrix of marginal probabilities.
arma::mat exact_marginals(std::size_t n, std::size_t K, double beta,
                          const std::vector<double>& h) {
    std::size_t total = 1;
    for (std::size_t i = 0; i < n; ++i) total *= K;

    auto log_density = [&](const std::vector<std::size_t>& z) -> double {
        double v = 0.0;
        for (std::size_t i = 0; i + 1 < n; ++i)
            if (z[i] == z[i + 1]) v += beta;
        for (std::size_t i = 0; i < n; ++i)
            if (z[i] == 1u) v += h[i];
        return v;
    };

    // First pass: max log-density for numerical stability.
    std::vector<std::size_t> z(n, 0);
    double max_lp = -std::numeric_limits<double>::infinity();
    for (std::size_t s = 0; s < total; ++s) {
        std::size_t r = s;
        for (std::size_t i = 0; i < n; ++i) { z[i] = r % K; r /= K; }
        const double lp = log_density(z);
        if (lp > max_lp) max_lp = lp;
    }

    arma::mat marg(n, K, arma::fill::zeros);
    double Z = 0.0;
    for (std::size_t s = 0; s < total; ++s) {
        std::size_t r = s;
        for (std::size_t i = 0; i < n; ++i) { z[i] = r % K; r /= K; }
        const double w = std::exp(log_density(z) - max_lp);
        Z += w;
        for (std::size_t i = 0; i < n; ++i) marg(i, z[i]) += w;
    }
    marg /= Z;
    return marg;
}

// Mean total-variation distance between two n x K marginal matrices.
double mean_tv(const arma::mat& a, const arma::mat& b) {
    const std::size_t n = a.n_rows, K = a.n_cols;
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double tv = 0.0;
        for (std::size_t k = 0; k < K; ++k)
            tv += std::abs(a(i, k) - b(i, k));
        acc += 0.5 * tv;
    }
    return acc / static_cast<double>(n);
}

} // namespace

int main() {
    std::printf("=== CategoricalIsingChainVI standalone demo ===\n");
    std::printf("Mean-field VI on a discrete Potts/Ising chain.\n");
    std::printf("(prior-only sampler: validate VI marginals vs EXACT "
                "enumerated marginals)\n\n");

    const std::size_t n = 4;     // chain length
    const std::size_t K = 3;     // states per node (K^n = 81 states: exact)
    const double      beta = 0.8;
    const int         seed = 20260621;

    bool ok = true;

    // ---- Test 1: symmetric chain (h = 0) -> exact marginal is uniform ----
    {
        std::vector<double> h(n, 0.0);
        arma::vec h_arma(n);
        for (std::size_t i = 0; i < n; ++i) h_arma[i] = h[i];
        CategoricalIsingChainVI model(static_cast<int>(n), static_cast<int>(K),
                                      beta, h_arma, /*exact=*/true, seed);
        // Run enough steps for RAABBVI to converge (inner_iter_per_epoch=200,
        // up to max_epochs=25). step() is a no-op once converged.
        model.step(6000);

        const arma::mat phi   = get_phi(model, n, K);
        const arma::mat exact = exact_marginals(n, K, beta, h);

        const double tv = mean_tv(phi, exact);
        // Exact marginal here is uniform 1/K; max deviation from uniform:
        double max_dev = 0.0;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t k = 0; k < K; ++k)
                max_dev = std::max(max_dev,
                                   std::abs(phi(i, k) - 1.0 / K));

        const bool t1_ok = (tv < 0.02) && (max_dev < 0.03);
        ok = ok && t1_ok;
        std::printf("[Test 1] symmetric chain  beta=%.2f  h=0\n", beta);
        std::printf("  VI phi[node0]   = [%.4f %.4f %.4f]\n",
                    phi(0, 0), phi(0, 1), phi(0, 2));
        std::printf("  exact (uniform) = [%.4f %.4f %.4f]\n",
                    exact(0, 0), exact(0, 1), exact(0, 2));
        std::printf("  mean TV(VI,exact)=%.5f   max|phi-1/K|=%.5f   -> %s\n\n",
                    tv, max_dev, t1_ok ? "OK" : "FAIL");
    }

    // ---- Test 2: asymmetric chain (strong field on state 1) -------------
    {
        std::vector<double> h(n, 2.0);   // strong positive field on state 1
        arma::vec h_arma(n);
        for (std::size_t i = 0; i < n; ++i) h_arma[i] = h[i];
        CategoricalIsingChainVI model(static_cast<int>(n), static_cast<int>(K),
                                      beta, h_arma, /*exact=*/true, seed);
        model.step(6000);

        const arma::mat phi   = get_phi(model, n, K);
        const arma::mat exact = exact_marginals(n, K, beta, h);

        const double tv_vi = mean_tv(phi, exact);

        // Uniform baseline marginals (what you'd report with NO inference).
        arma::mat uniform(n, K);
        uniform.fill(1.0 / K);
        const double tv_base = mean_tv(uniform, exact);

        // VI must (a) track exact closely and (b) beat the uniform baseline,
        // confirming it actually learned the field-induced concentration.
        const bool t2_ok = (tv_vi < 0.05) && (tv_vi < 0.5 * tv_base);
        ok = ok && t2_ok;

        std::printf("[Test 2] asymmetric chain  beta=%.2f  h=2.0 (state 1)\n",
                    beta);
        std::printf("  VI phi[node0]    = [%.4f %.4f %.4f]\n",
                    phi(0, 0), phi(0, 1), phi(0, 2));
        std::printf("  exact[node0]     = [%.4f %.4f %.4f]\n",
                    exact(0, 0), exact(0, 1), exact(0, 2));
        std::printf("  mean TV(VI,   exact)=%.5f\n", tv_vi);
        std::printf("  mean TV(unif, exact)=%.5f  (naive baseline)\n",
                    tv_base);
        std::printf("  VI improvement over baseline: %.1fx   -> %s\n\n",
                    tv_base / std::max(tv_vi, 1e-12),
                    t2_ok ? "OK" : "FAIL");
    }

    std::printf("=== %s ===\n", ok ? "[demo PASS]" : "[demo FAIL]");
    return ok ? 0 : 1;
}

#endif // standalone demo
