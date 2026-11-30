// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  LdaCollapsedGibbs.cpp
//
//  REFERENCE TEMPLATE for fixed-K Latent Dirichlet Allocation sampled by
//  collapsed Gibbs (Griffiths & Steyvers 2004 PNAS). Wraps the new
//  `lda_collapsed_gibbs_block` (shipped in v0.7) which samples
//  z token-level topic assignments via the marginalized
//  Dirichlet-multinomial posterior, AND produces simplex draws of theta
//  (per-doc topic distribution, M x K) and phi (per-topic word
//  distribution, K x V) via Dirichlet conjugate posteriors using the
//  z-induced count tables.
//
//  Model
//  -----
//      theta_d   ~ Dirichlet(alpha)               d = 1..M  (length-K simplex)
//      phi_k     ~ Dirichlet(beta)                k = 1..K  (length-V simplex)
//      z_n | doc_n = d ~ Categorical(theta_d)     n = 1..N
//      w_n | z_n   = k ~ Categorical(phi_k)       n = 1..N
//
//      alpha and beta are FIXED at construction (length K and V).
//      Default values are alpha = (1, ..., 1) and beta = (1, ..., 1)
//      (uniform Dirichlets): the constructor default, an empty vector,
//      stands for them.
//
//  Block decomposition (Gibbs sweep order)
//  ---------------------------------------
//      child(0) lda  lda_collapsed_gibbs_block
//                    -- samples z (length-N), theta (M*K col-major),
//                       phi (K*V col-major) jointly per sweep.
//
//  This wrapper has ONLY ONE child. The collapsed-Gibbs block is
//  inherently joint (it samples z, theta, phi together using
//  Dirichlet-multinomial conjugacy with theta, phi marginalized at
//  the z-update step and re-sampled afterwards). Splitting it back
//  into separate categorical_gibbs + dirichlet_gibbs siblings would
//  recreate the slow-mixing problem this block was created to solve
//  (system_design.md Sec.11.2(b)).
//
//  Refreshers
//  ----------
//      y_rep   register_stochastic_refresher (predict-time only)
//              Posterior predictive: for each token n,
//                  z_rep_n ~ Categorical(theta_{doc_n})
//                  y_rep_n ~ Categorical(phi_{z_rep_n})
//              Output has one entry per entry of doc (1-indexed word
//              ids): length N at the training doc.
//
//  Predict DAG
//  -----------
//      theta -> y_rep
//      phi   -> y_rep
//      doc   -> y_rep        (data input, declared via
//                              declare_data_input + declare_predict_edges)
//
//  LABEL SWITCHING
//  ---------------
//  Topics k = 1, ..., K are exchangeable in the LDA posterior. The block
//  does NOT permute topics internally (per system_design.md
//  invariant: keep block output deterministic for a given seed +
//  z init). Cross-implementation alignment uses Stephens 2000 in
//  R-level sim1 alignment code. See `skills/label_switching.md`.
//
//  Sampling note:
//  - z is DISCRETE (Exception 1 from codegen_priors.md Sec.2b). NUTS
//    cannot target a discrete measure. Collapsed Gibbs is the
//    specialized sampler called for in system_design.md Sec.11.2(b).
//  - theta, phi posteriors are EXACTLY Dirichlet given z (Exception 1
//    pattern, applied to multiple Dirichlets per sweep). The same
//    gamma-normalization mechanism as `dirichlet_gibbs_block` is used
//    inside `lda_collapsed_gibbs_block`; correctness inherits from the
//    block's own parity test.
//
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("LdaCollapsedGibbs")
//   set.seed(2024)
//   M <- 40L; V <- 6L; K <- 2L; Ld <- 30L           # docs / vocab / topics / tokens-per-doc
//   phi_true <- rbind(c(.40,.35,.15,.05,.03,.02),    # topic 1: mass on first vocab half
//                     c(.02,.03,.05,.15,.35,.40))    # topic 2: mass on second vocab half
//   w <- integer(0); doc <- integer(0)
//   for (d in 1:M) {                                 # each doc dominated by one topic (lead in [.7,.95])
//     lead <- 0.7 + 0.25 * runif(1); w0 <- if (d <= M/2) lead else 1 - lead
//     z <- ifelse(runif(Ld) < w0, 1L, 2L)            # z_n ~ Cat(theta_d) over {1,2}
//     wd <- vapply(z, function(k) sample.int(V, 1L, prob = phi_true[k, ]), 1L)  # w_n ~ Cat(phi_{z_n})
//     w <- c(w, wd); doc <- c(doc, rep(d, Ld))
//   }
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(LdaCollapsedGibbs, w, doc, M = M, V = V, K = K,
//                          alpha = rep(1, K), beta = rep(1, V),
//                          rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run, keys = c("theta", "phi"), order_components = TRUE))  # label-invariant (sorted per draw)
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(LdaCollapsedGibbs, w, doc, M = M, V = V, K = K,  # w/doc length-N (1-indexed) tokens & doc ids
//            alpha = rep(1, K), beta = rep(1, V),             # alpha (len K), beta (len V)
//            rng_seed = 7L, keep_history = TRUE)
//   m$step(2500); str(m$get_current())                        # z, theta (M*K), phi (K*V)
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(2024)
//   M, V, K, Ld = 40, 6, 2, 30                       # docs / vocab / topics / tokens-per-doc
//   phi_true = np.array([[.40,.35,.15,.05,.03,.02],  # topic 1: mass on first vocab half
//                        [.02,.03,.05,.15,.35,.40]]) # topic 2: mass on second vocab half
//   w = []; doc = []
//   for d in range(1, M + 1):                        # each doc dominated by one topic
//       lead = 0.7 + 0.25 * rng.random(); w0 = lead if d <= M // 2 else 1 - lead
//       z = np.where(rng.random(Ld) < w0, 1, 2)      # z_n ~ Cat(theta_d) over {1,2}
//       wd = [int(rng.choice(np.arange(1, V + 1), p=phi_true[k - 1])) for k in z]
//       w.extend(wd); doc.extend([d] * Ld)
//   w = np.asarray(w, float); doc = np.asarray(doc, float)
//   Mod = AI4BayesCode.example("LdaCollapsedGibbs")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.LdaCollapsedGibbs(w, doc, M=M, V=V, K=K,
//                                          alpha=np.ones(K), beta=np.ones(V),
//                                          rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains, keys=["theta", "phi"], order_components=True))  # label-invariant (sorted per draw)
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.LdaCollapsedGibbs(w, doc, M=M, V=V, K=K,  # w/doc length-N (1-indexed) tokens & doc ids
//                             alpha=np.ones(K), beta=np.ones(V),
//                             rng_seed=7, keep_history=True)
//   m.step(2500); print(m.get_current())              # z, theta (M*K), phi (K*V)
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
#include "AI4BayesCode/lda_collapsed_gibbs_block.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::lda_collapsed_gibbs_block;
using AI4BayesCode::lda_collapsed_gibbs_block_config;

// ============================================================================
//  Wrapper class
// ============================================================================

class LdaCollapsedGibbs : public AI4BayesCode::kernel_control_mixin<LdaCollapsedGibbs> {
    friend class AI4BayesCode::kernel_control_mixin<LdaCollapsedGibbs>;
public:
    /// @param w        length-N integer-encoded word ids (1..V)      (DATA)
    /// @param doc      length-N integer-encoded doc ids (1..M)       (DATA)
    /// @param M        number of documents (>= 1)                    (STRUCTURE)
    /// @param V        vocabulary size (>= 2)                        (STRUCTURE)
    /// @param K        number of topics (>= 2)                       (STRUCTURE)
    /// @param alpha    length-K Dirichlet hyperparameter on theta_d;
    ///                 empty (the default) = (1, ..., 1)
    /// @param beta     length-V Dirichlet hyperparameter on phi_k;
    ///                 empty (the default) = (1, ..., 1)
    /// @param rng_seed RNG seed (0 = std::random_device)
    /// @param keep_history  store every draw if true
    LdaCollapsedGibbs(const arma::vec& w,
                      const arma::vec& doc,
                      int M,
                      int V,
                      int K,
                      const arma::vec& alpha = arma::vec(),
                      const arma::vec& beta = arma::vec(),
                      int rng_seed = 1,
                      bool keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>("LdaCollapsedGibbs")),
          keep_history_(keep_history)
    {
        if (w.n_elem < 1)             ai4b::stop("LdaCollapsedGibbs: at least one token required");
        if (doc.n_elem != w.n_elem)   ai4b::stop("LdaCollapsedGibbs: w and doc must have equal length");
        if (M < 1)                    ai4b::stop("LdaCollapsedGibbs: M must be >= 1");
        if (V < 2)                    ai4b::stop("LdaCollapsedGibbs: V must be >= 2");
        if (K < 2)                    ai4b::stop("LdaCollapsedGibbs: K must be >= 2");
        // An empty alpha / beta (the default) stands for (1, ..., 1).
        const arma::vec alpha_in = alpha.n_elem ? alpha : arma::vec(K, arma::fill::ones);
        const arma::vec beta_in  = beta.n_elem  ? beta  : arma::vec(V, arma::fill::ones);
        if (alpha_in.n_elem != static_cast<std::size_t>(K))
            ai4b::stop("LdaCollapsedGibbs: alpha length must equal K");
        if (beta_in.n_elem  != static_cast<std::size_t>(V))
            ai4b::stop("LdaCollapsedGibbs: beta length must equal V");

        N_ = static_cast<std::size_t>(w.n_elem);
        M_ = static_cast<std::size_t>(M);
        V_ = static_cast<std::size_t>(V);
        K_ = static_cast<std::size_t>(K);

        // ---- Validate token data ----------------------------------
        // w / doc arrive as (possibly non-integer-typed) arma::vec; entries
        // must be positive integers in {1..V} / {1..M} respectively.
        arma::vec w_arma(N_);
        arma::vec doc_arma(N_);
        for (std::size_t t = 0; t < N_; ++t) {
            const long wt = std::lround(w[t]);
            const long dt = std::lround(doc[t]);
            if (wt < 1 || static_cast<std::size_t>(wt) > V_) {
                ai4b::stop("LdaCollapsedGibbs: w[%d] = %d not in {1, ..., V}",
                           static_cast<int>(t + 1), static_cast<int>(wt));
            }
            if (dt < 1 || static_cast<std::size_t>(dt) > M_) {
                ai4b::stop("LdaCollapsedGibbs: doc[%d] = %d not in {1, ..., M}",
                           static_cast<int>(t + 1), static_cast<int>(dt));
            }
            w_arma[t]   = static_cast<double>(wt);
            doc_arma[t] = static_cast<double>(dt);
        }
        impl_->data().set("w",   w_arma);
        impl_->data().set("doc", doc_arma);

        // ---- Hyperparameters --------------------------------------
        arma::vec alpha_arma(K_);
        for (std::size_t k = 0; k < K_; ++k) {
            const double a = alpha_in[k];
            if (!(a > 0.0)) ai4b::stop("LdaCollapsedGibbs: alpha entries must be > 0");
            alpha_arma[k] = a;
        }
        arma::vec beta_arma(V_);
        for (std::size_t v = 0; v < V_; ++v) {
            const double b = beta_in[v];
            if (!(b > 0.0)) ai4b::stop("LdaCollapsedGibbs: beta entries must be > 0");
            beta_arma[v] = b;
        }
        // Stored in shared_data for the context edges of get_dag() only
        // (the block holds its own copy; get_current() does not return
        // them).
        impl_->data().set("alpha", alpha_arma);
        impl_->data().set("beta",  beta_arma);

        // ---- Initial sampler state --------------------------------
        // z, theta, phi are written from the block after its first
        // set_context (end of the constructor). Until then shared_data
        // holds placeholder zeros under these keys.
        impl_->data().set("z",     arma::vec(N_, arma::fill::zeros));
        impl_->data().set("theta", arma::vec(M_ * K_, arma::fill::zeros));
        impl_->data().set("phi",   arma::vec(K_ * V_, arma::fill::zeros));

        // ---- Gibbs DAG dependencies / invalidations ---------------
        // The lda block reads w and doc; its (z, theta, phi) outputs
        // are exposed via current_named_outputs and the composite
        // routes them back into shared_data after each sweep.
        impl_->data().declare_dependencies("lda", {"w", "doc"});

        // ---- Predict DAG + y_rep stochastic refresher -------------
        // y_rep is drawn from its direct parents theta, phi and doc. doc
        // is the one data input: predict_at(list(doc = d_new)) with every
        // entry in 1..M draws y_rep for new tokens of the training
        // documents d_new, one entry per entry of d_new. A document
        // outside 1..M would need a held-out-document routine (Heinrich
        // 2009 Sec.3.2); predict_at raises an error for it.
        impl_->data().declare_predict_edges("theta", {"y_rep"});
        impl_->data().declare_predict_edges("phi",   {"y_rep"});
        impl_->data().declare_predict_edges("doc",   {"y_rep"});
        impl_->data().declare_data_input("doc");

        // ---- Generative-DAG context (VIZ-ONLY; predict_at BFS never
        //      reads context_edges_). theta_d ~ Dirichlet(alpha);
        //      phi_k ~ Dirichlet(beta): the Dirichlet hyperparameters
        //      are the per-document / per-topic prior parents. Drawn
        //      faded by ai4bayescode_plot_dag.
        impl_->data().declare_context_edges("alpha", {"theta"});
        impl_->data().declare_context_edges("beta",  {"phi"});

        impl_->data().set("y_rep", arma::vec(N_, arma::fill::zeros));
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [M = M_, K = K_, V = V_](
                const AI4BayesCode::shared_data_t& dat,
                std::mt19937_64& rng) -> arma::vec {
                const arma::vec& theta = dat.get("theta");
                const arma::vec& phi   = dat.get("phi");
                const arma::vec& doc   = dat.get("doc");
                const std::size_t N    = doc.n_elem;    // tokens to draw
                std::uniform_real_distribution<double> uniform(0.0, 1.0);  // U[0, 1); E[X] = 0.5
                arma::vec out(N);
                for (std::size_t t = 0; t < N; ++t) {
                    const std::size_t d = static_cast<std::size_t>(
                        std::lround(doc[t])) - 1;
                    // 1) Sample z_rep ~ Cat(theta_d).
                    const double u1 = uniform(rng);
                    double cum = 0.0;
                    std::size_t z_rep = K - 1;  // safe fallback
                    for (std::size_t k = 0; k < K; ++k) {
                        cum += theta[d + k * M];
                        if (u1 < cum) { z_rep = k; break; }
                    }
                    // 2) Sample w_rep ~ Cat(phi_{z_rep}).
                    const double u2 = uniform(rng);
                    double cum2 = 0.0;
                    std::size_t w_rep = V - 1;
                    for (std::size_t v = 0; v < V; ++v) {
                        cum2 += phi[z_rep + v * K];
                        if (u2 < cum2) { w_rep = v; break; }
                    }
                    out[t] = static_cast<double>(w_rep + 1);
                }
                return out;
            });

        impl_->data().refresh_all();

        // ---- Children ---------------------------------------------
        // child(0) lda (lda_collapsed_gibbs_block)
        {
            lda_collapsed_gibbs_block_config cfg;
            cfg.name           = "lda";
            cfg.M              = M_;
            cfg.V              = V_;
            cfg.K              = K_;
            cfg.alpha          = alpha_arma;
            cfg.beta           = beta_arma;
            cfg.w_key          = "w";
            cfg.doc_key        = "doc";
            cfg.z_out_key      = "z";
            cfg.theta_out_key  = "theta";
            cfg.phi_out_key    = "phi";
            // cfg.z_init left empty -> deterministic (i mod K) init
            // inside the block.
            impl_->add_child(
                std::make_unique<lda_collapsed_gibbs_block>(std::move(cfg)));
        }

        // The block sets up z, its count tables and its initial theta, phi
        // from w and doc at its first set_context. That is done here, and the
        // shared z, theta and phi are written from the block, so get_current,
        // predict_at and set_current(z) before the first sweep use the
        // initial state. The first sweep passes the same w and doc again,
        // which leaves the block unchanged.
        impl_->child(0).set_context(impl_->data().build_context_for("lda"));
        impl_->sync_child(0);

        if (keep_history_) impl_->set_keep_history(true);
    }

    // ---- Six-method R interface ------------------------------------------

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        if (n_steps < 0) ai4b::stop("n_steps must be >= 0");
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    // Backend-neutral get_current(). Returns a state_map (string -> arma::vec)
    // exposed to R as a named list and to Python as a dict[str, np.ndarray].
    //   z     : length-N (1-indexed topic assignments, stored as doubles)
    //   theta : length M*K, COLUMN-MAJOR flattening of the M x K matrix
    //           (theta[d + k*M] = theta_{d,k})
    //   phi   : length K*V, COLUMN-MAJOR flattening of the K x V matrix
    //           (phi[k + v*K] = phi_{k,v})
    // A KxD matrix is intentionally returned FLAT (not reshaped) so the same
    // representation crosses both backends; reshape on the R/Python side using
    // the constructor's M, V, K (e.g. matrix(theta, M, K) in R;
    // theta.reshape(K, M).T in numpy). M, V, K (STRUCTURE) and alpha, beta
    // (fixed hyperparameters) are constructor arguments, not returned.
    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["z"]     = impl_->data().get("z");        // length-N flat
        out["theta"] = impl_->data().get("theta");    // length M*K, col-major
        out["phi"]   = impl_->data().get("phi");      // length K*V, col-major
        return out;
    }

    // include_data = true: also the DATA keys w and doc (length N, 1-based
    // ids, as set_current takes them).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) {
            out["w"]   = impl_->data().get("w");
            out["doc"] = impl_->data().get("doc");
        }
        return out;
    }

    // Accepted keys, any subset: z (parameter); theta and phi (read-only:
    // each sweep draws them from their Dirichlet posteriors given z, and
    // the block has no setter for them, so they change nothing); w and doc
    // (DATA, each alone or both). Any other key -- M, V, K included -- is
    // ignored with one warning. Every key is checked before anything is
    // written, so a call that raises changes nothing. N is fixed. No
    // history row is added.
    void set_current(const AI4BayesCode::state_map& params) {
        ai4b::warn_ignored_set_current_keys("LdaCollapsedGibbs::set_current", params,
            {"z",                  // parameter
             "theta", "phi",       // read-only keys of get_current()
             "w", "doc"});         // DATA, constructor names
        const auto end    = params.end();
        const auto it_z   = params.find("z");
        const auto it_w   = params.find("w");
        const auto it_doc = params.find("doc");

        // Length N and integer ids in 1..n_max, rounded as the constructor
        // rounds them.
        const auto ids = [this](const char* key, const arma::vec& v,
                                std::size_t n_max, const char* range) {
            if (v.n_elem != N_)
                ai4b::stop("LdaCollapsedGibbs::set_current: %s has length %d; "
                           "N = %d is fixed (z and the count tables of the "
                           "collapsed sampler have one entry per token): "
                           "construct a new model to change N",
                           key, static_cast<int>(v.n_elem), static_cast<int>(N_));
            arma::vec out(N_);
            for (std::size_t t = 0; t < N_; ++t) {
                const long id = std::isfinite(v[t]) ? std::lround(v[t]) : 0L;
                if (id < 1 || static_cast<std::size_t>(id) > n_max)
                    ai4b::stop("LdaCollapsedGibbs::set_current: %s[%d] = %g "
                               "does not round to an integer in %s", key,
                               static_cast<int>(t + 1), v[t], range);
                out[t] = static_cast<double>(id);
            }
            return out;
        };
        arma::vec z_new, w_new, doc_new;
        if (it_z   != end) z_new   = ids("z",   it_z->second,   K_, "{1, ..., K}");
        if (it_w   != end) w_new   = ids("w",   it_w->second,   V_, "{1, ..., V}");
        if (it_doc != end) doc_new = ids("doc", it_doc->second, M_, "{1, ..., M}");

        if (it_w != end)   impl_->data().set("w",   w_new);
        if (it_doc != end) impl_->data().set("doc", doc_new);
        if (it_w != end || it_doc != end) {
            // The block's own copy: set_context reloads w and doc when they
            // differ from the loaded ones and rebuilds the count tables from
            // the current z (the context of every later sweep is the same).
            impl_->child(0).set_context(impl_->data().build_context_for("lda"));
        }
        if (it_z != end) {
            dynamic_cast<lda_collapsed_gibbs_block&>(impl_->child(0))
                .set_current(z_new);
            impl_->data().set("z", z_new);
        }
    }

    // Backend-neutral predict_at(). Returns a history_map (string -> arma::mat)
    // exposed to R as a named list of matrices and to Python as a dict of 2-D
    // numpy arrays. y_rep holds 1-indexed word ids (as doubles), one entry
    // per entry of doc: the training doc, or the doc of new_data (ids in
    // 1..M; new tokens of the training documents).
    //   - history mode    : y_rep has one row per stored draw, drawn from the
    //                        theta and phi of that draw.
    //   - no-history mode  : one row, from the current theta and phi.
    // Any key of new_data other than doc is ignored with one warning.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data,
            bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        const auto& inputs = impl_->data().valid_predict_inputs();
        ai4b::warn_ignored_predict_keys("LdaCollapsedGibbs::predict_at", new_data,
                                        inputs);

        // Data input doc: the supplied value, else the training value.
        block_context data_in;
        data_in["doc"] = impl_->data().get("doc");
        const auto it_doc = new_data.find("doc");
        if (it_doc != new_data.end()) {
            const arma::vec& d_new = it_doc->second;
            if (d_new.n_elem == 0)
                ai4b::stop("LdaCollapsedGibbs::predict_at: doc is empty; "
                           "expected at least one document id in {1, ..., M}");
            arma::vec d_ids(d_new.n_elem);
            for (std::size_t t = 0; t < d_new.n_elem; ++t) {
                const long id = std::isfinite(d_new[t]) ? std::lround(d_new[t]) : 0L;
                if (id < 1 || static_cast<std::size_t>(id) > M_)
                    ai4b::stop("LdaCollapsedGibbs::predict_at: doc[%d] = %g "
                               "does not round to a training document id in "
                               "{1, ..., M = %d} (a held-out document needs a separate "
                               "predictive density routine, Heinrich 2009 "
                               "Sec.3.2)", static_cast<int>(t + 1), d_new[t],
                               static_cast<int>(M_));
                d_ids[t] = static_cast<double>(id);
            }
            data_in["doc"] = d_ids;
        }

        AI4BayesCode::history_map out;
        if (!use_history) {
            // The current theta and phi, the keys the history loop installs
            // per draw.
            block_context replaced = data_in;
            replaced["theta"] = impl_->data().get("theta");
            replaced["phi"]   = impl_->data().get("phi");
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History mode: theta and phi (sub-outputs of the "lda" block) of
        // each stored draw are installed as predict-DAG sources.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& theta_hist = hist.at("theta");  // n_draws x (M*K)
        const arma::mat& phi_hist   = hist.at("phi");    // n_draws x (K*V)
        const arma::uword n_draws   = theta_hist.n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced = data_in;
            replaced["theta"] = theta_hist.row(d).t();
            replaced["phi"]   = phi_hist.row(d).t();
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

    AI4BayesCode::dag_info     get_dag()     const { return impl_->get_dag(); }
    AI4BayesCode::history_map  get_history() const { return impl_->get_history(); }

private:
    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    std::size_t                      N_ = 0;
    std::size_t                      M_ = 0;
    std::size_t                      V_ = 0;
    std::size_t                      K_ = 0;
};

// ============================================================================
//  Rcpp module
// ============================================================================

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(LdaCollapsedGibbs_module) {
    Rcpp::class_<LdaCollapsedGibbs>("LdaCollapsedGibbs")
        .constructor<arma::vec, arma::vec, int, int, int,
                     arma::vec, arma::vec, int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::vec, arma::vec, int, int, int,
                     arma::vec, arma::vec, int, bool>(
            "Construct LdaCollapsedGibbs(w, doc, M, V, K, alpha, beta, "
            "rng_seed, keep_history). w / doc (DATA) are length-N integer "
            "vectors with entries in {1..V} and {1..M}. M, V and K are "
            "STRUCTURE, FIXED at construction. alpha (length K) and beta "
            "(length V) are the Dirichlet hyperparameters for theta and "
            "phi; the default, an empty vector, stands for (1, ..., 1). "
            "rng_seed = 1, keep_history = FALSE. Sampler: Griffiths & "
            "Steyvers 2004 collapsed Gibbs over z, then conjugate "
            "Dirichlet draws of theta and phi from z-induced counts.")
        .method("step", (void (LdaCollapsedGibbs::*)())    &LdaCollapsedGibbs::step, "Run one sweep.")
        .method("step", (void (LdaCollapsedGibbs::*)(int)) &LdaCollapsedGibbs::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(LdaCollapsedGibbs)
        .method("set_current", &LdaCollapsedGibbs::set_current,
                "set_current(list(...)), any subset of the accepted keys. "
                "Parameter: z (length N topic labels in {1..K}, rounded to "
                "integers). DATA, under the constructor names: w (length N "
                "word ids in {1..V}) and doc (length N document ids in "
                "{1..M}), 1-based, each can be written alone; the block "
                "reloads the tokens and rebuilds its count tables from the "
                "current z. N is fixed: a w or doc of another length raises "
                "an error (z and the count tables have one entry per token; "
                "construct a new model to change N). Read-only keys: theta "
                "(M*K, col-major) and phi (K*V, col-major), the Dirichlet "
                "draws given z of every sweep; they are accepted and change "
                "nothing (write z and call step()). M, V and K are "
                "STRUCTURE, fixed at construction: these names, like any "
                "other key, are ignored with one warning. Every key is "
                "checked before anything is written; no history row is "
                "added.")
        .method("predict_at",
                (AI4BayesCode::history_map (LdaCollapsedGibbs::*)(const AI4BayesCode::state_map&) const)
                    &LdaCollapsedGibbs::predict_at,
                "Posterior predictive y_rep (word ids), one entry per entry "
                "of doc: predict_at(list()) at the training tokens; "
                "predict_at(list(doc = d)) for new tokens of the training "
                "documents d (ids in {1..M}). keep_history = TRUE: one row "
                "per stored draw of theta and phi; else one row from the "
                "current ones. Any other key is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (LdaCollapsedGibbs::*)(const AI4BayesCode::state_map&, bool) const)
                    &LdaCollapsedGibbs::predict_at,
                "predict_at(new_data, last_draw_only): TRUE returns one row, "
                "from the current theta and phi, without discarding the "
                "history.")
        .method("get_dag",     &LdaCollapsedGibbs::get_dag)
        .method("get_history", &LdaCollapsedGibbs::get_history)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(LdaCollapsedGibbs);
}
#endif

// ============================================================================
//  pybind11 module (Python backend). Mirrors the Rcpp module above: same
//  constructor arg types (arma::vec / int / bool) and the same six-method
//  interface. The module name MUST equal the class name so `import
//  LdaCollapsedGibbs` resolves. state_map / history_map / dag_info crossings
//  are handled by the casters in pybind_casters.hpp.
// ============================================================================
#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(LdaCollapsedGibbs, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<LdaCollapsedGibbs>(m, "LdaCollapsedGibbs")
        .def(pybind11::init<arma::vec, arma::vec, int, int, int,
                            arma::vec, arma::vec, int, bool>(),
             pybind11::arg("w"),
             pybind11::arg("doc"),
             pybind11::arg("M"),
             pybind11::arg("V"),
             pybind11::arg("K"),
             pybind11::arg("alpha") = arma::vec(),
             pybind11::arg("beta") = arma::vec(),
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (LdaCollapsedGibbs::*)())    &LdaCollapsedGibbs::step, "Run one sweep.")
        .def("step", (void (LdaCollapsedGibbs::*)(int)) &LdaCollapsedGibbs::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(LdaCollapsedGibbs)
        .def("set_current", &LdaCollapsedGibbs::set_current, pybind11::arg("params"))
        .def("predict_at",
             (AI4BayesCode::history_map (LdaCollapsedGibbs::*)(const AI4BayesCode::state_map&, bool) const)
                 &LdaCollapsedGibbs::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",     &LdaCollapsedGibbs::get_dag)
        .def("get_history", &LdaCollapsedGibbs::get_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(LdaCollapsedGibbs);
}
#endif

// ============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (pure C++; no Rcpp, no pybind).
//
//  Simulates a 2-topic corpus from a KNOWN phi truth where each topic emits
//  a mostly-disjoint half of the vocabulary, constructs the FULL-contract
//  LdaCollapsedGibbs wrapper, runs warmup + sampling, and checks that the
//  posterior-mean per-topic word distributions phi recover the truth after
//  aligning topic labels (label switching) and beat the naive uniform
//  baseline. State is read back through the six-method contract
//  (model.get_current().at("phi")).
// ============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
int main() {
    // ---- Ground-truth LDA generative model -------------------------------
    const std::size_t M = 40;   // documents
    const std::size_t V = 6;    // vocabulary
    const std::size_t K = 2;    // topics
    const std::size_t Ld = 30;  // tokens per document

    // True per-topic word distributions (K x V). Topic 0 puts mass on the
    // first half of the vocab; topic 1 on the second half. Some leakage so
    // the inference is non-trivial but still recoverable.
    arma::mat phi_true(K, V, arma::fill::zeros);
    //                v: 0     1     2     3     4     5
    phi_true.row(0) = arma::rowvec{0.40, 0.35, 0.15, 0.05, 0.03, 0.02};
    phi_true.row(1) = arma::rowvec{0.02, 0.03, 0.05, 0.15, 0.35, 0.40};

    std::mt19937_64 sim_rng(2024);
    std::uniform_real_distribution<double> unif(0.0, 1.0);  // U[0, 1); E[X] = 0.5

    // Per-document topic mixing weight (theta_d over the 2 topics). Each doc
    // is dominated by one topic, drawn at random, with some mixing.
    std::vector<double> doc_w0(M);
    for (std::size_t d = 0; d < M; ++d) {
        // dominant topic 0 for the first half of docs, topic 1 for the rest,
        // each with mixing weight in [0.7, 0.95] on its dominant topic.
        const double lead = 0.7 + 0.25 * unif(sim_rng);
        doc_w0[d] = (d < M / 2) ? lead : (1.0 - lead);
    }

    auto cat_draw = [&](const arma::rowvec& p) -> std::size_t {
        const double u = unif(sim_rng);
        double cum = 0.0;
        for (std::size_t j = 0; j < p.n_elem; ++j) {
            cum += p[j];
            if (u < cum) return j;
        }
        return p.n_elem - 1;
    };

    std::vector<int> w_tokens;
    std::vector<int> doc_tokens;
    w_tokens.reserve(M * Ld);
    doc_tokens.reserve(M * Ld);
    for (std::size_t d = 0; d < M; ++d) {
        for (std::size_t n = 0; n < Ld; ++n) {
            // z ~ Cat(theta_d) over {0, 1}
            const std::size_t z = (unif(sim_rng) < doc_w0[d]) ? 0u : 1u;
            // w ~ Cat(phi_z)
            const std::size_t v = cat_draw(phi_true.row(z));
            w_tokens.push_back(static_cast<int>(v + 1));   // 1-indexed
            doc_tokens.push_back(static_cast<int>(d + 1)); // 1-indexed
        }
    }
    const std::size_t N = w_tokens.size();

    // ---- Pack tokens into arma vecs and build the full-contract wrapper --
    arma::vec w_arma(N), doc_arma(N);
    for (std::size_t t = 0; t < N; ++t) {
        w_arma[t]   = static_cast<double>(w_tokens[t]);
        doc_arma[t] = static_cast<double>(doc_tokens[t]);
    }

    // Uniform Dirichlet hyperparameters (the example default).
    arma::vec alpha(K, arma::fill::ones);
    arma::vec beta(V, arma::fill::ones);

    LdaCollapsedGibbs model(w_arma, doc_arma,
                            static_cast<int>(M), static_cast<int>(V),
                            static_cast<int>(K), alpha, beta,
                            /*rng_seed=*/7, /*keep_history=*/false);

    // ---- Run warmup + sampling -------------------------------------------
    const int n_warmup = 500;
    const int n_keep   = 2000;
    model.step(n_warmup);

    // Accumulate posterior-mean phi (K x V col-major flat, entry [k + v*K]).
    arma::vec phi_acc(K * V, arma::fill::zeros);
    for (int s = 0; s < n_keep; ++s) {
        model.step(1);
        const auto gc = model.get_current();
        const arma::vec& phi = gc.at("phi");   // length K*V, col-major
        phi_acc += phi;
    }
    phi_acc /= static_cast<double>(n_keep);

    // Reshape posterior-mean phi to a K x V matrix.
    arma::mat phi_hat(K, V, arma::fill::zeros);
    for (std::size_t v = 0; v < V; ++v)
        for (std::size_t k = 0; k < K; ++k)
            phi_hat(k, v) = phi_acc[k + v * K];

    // ---- Align topic labels to truth (label switching) -------------------
    // K = 2: try both permutations, pick the one minimizing total L1 distance
    // to phi_true; report that aligned distance.
    auto l1_dist = [&](const arma::mat& A, const arma::mat& B,
                       const std::vector<std::size_t>& perm) -> double {
        double d = 0.0;
        for (std::size_t k = 0; k < K; ++k)
            for (std::size_t v = 0; v < V; ++v)
                d += std::abs(A(perm[k], v) - B(k, v));
        return d;
    };
    std::vector<std::size_t> id_perm  = {0, 1};
    std::vector<std::size_t> swp_perm = {1, 0};
    const double d_id  = l1_dist(phi_hat, phi_true, id_perm);
    const double d_swp = l1_dist(phi_hat, phi_true, swp_perm);
    const std::vector<std::size_t>& best =
        (d_id <= d_swp) ? id_perm : swp_perm;
    const double aligned_l1 = std::min(d_id, d_swp);

    // Naive baseline: uniform phi (1/V) for every topic.
    arma::mat phi_unif(K, V, arma::fill::value(1.0 / static_cast<double>(V)));
    const double baseline_l1 = l1_dist(phi_unif, phi_true, id_perm);

    // ---- Report ----------------------------------------------------------
    std::printf("LdaCollapsedGibbs demo: N=%zu tokens, M=%zu docs, "
                "V=%zu vocab, K=%zu topics\n", N, M, V, K);
    std::printf("recovered phi (topic-aligned to truth):\n");
    for (std::size_t k = 0; k < K; ++k) {
        std::printf("  topic %zu  hat: [", k);
        for (std::size_t v = 0; v < V; ++v)
            std::printf("%.3f%s", phi_hat(best[k], v), (v + 1 < V) ? " " : "");
        std::printf("]\n");
        std::printf("           true: [");
        for (std::size_t v = 0; v < V; ++v)
            std::printf("%.3f%s", phi_true(k, v), (v + 1 < V) ? " " : "");
        std::printf("]\n");
    }
    std::printf("aligned L1(phi_hat, phi_true) = %.4f  "
                "(uniform baseline = %.4f)\n", aligned_l1, baseline_l1);

    // PASS criterion: aligned recovery error is small in absolute terms AND
    // beats the naive uniform baseline by a wide margin.
    // 0.40, not 0.30: with ~600 tokens per topic the sampling noise of the
    // simulated corpus alone puts L1 near 0.3, and the realised value moves
    // with the standard library's distribution code (libc++ gives 0.296,
    // libstdc++ 0.301 on the same seeds).
    const bool ok = (aligned_l1 < 0.40) && (aligned_l1 < 0.5 * baseline_l1);
    std::printf("%s\n", ok
        ? "[demo PASS] collapsed Gibbs recovers per-topic word distributions"
        : "[demo FAIL] phi recovery off");
    return ok ? 0 : 1;
}
#endif
