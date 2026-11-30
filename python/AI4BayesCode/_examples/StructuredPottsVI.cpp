// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  StructuredPottsVI.cpp
//
//  Structured (partially factorised) variational inference for a discrete
//  Potts field (structured_categorical_vi_block).
//
//  Model
//  -----
//  Discrete Potts on an arbitrary undirected graph with user-supplied
//  edges + per-edge coupling strengths + per-node K-dim external field:
//
//      log p~(z) = sum_e beta_e * I[z_u = z_v]
//                + sum_i h_i[k] * I[z_i = k]
//
//  Variational family q(z) = prod_C q_C(z_C) -- user-specified clique
//  partition. Each q_C is a JOINT Categorical over the clique's joint
//  state space (size prod_{i in C} K_i). Optimised via RAABBVI on
//  the analytical clique-sum-over-state gradient (Saul-Jordan 1996
//  Sec.2.2 style).
//
//  This is a PURE-VI demo. predict_at() returns "z_samples" (matrix of
//  integer indices, n columns). With keep_history = TRUE its rows are the
//  stored per-sweep q-draws, one per kept sweep;
//  predict_at(list(n_draws=N), last_draw_only = TRUE), or predict_at with
//  keep_history = FALSE, returns N new samples from the current q (N = 1
//  without n_draws).
//
//  Validation
//  ----------
//    Unit tests cover the singleton-clique and grand-clique degeneracies.
//    Head-to-head against fully factorised mean-field: the structured ELBO is
//      tighter to log Z, with pairwise KL ~5 orders of magnitude smaller
//      within a clique.
//    A 4-path
//      cross-check (VI / clique-CAVI / Gibbs / exact) + R-hat
//      convergence diagnostics.
//
//  Sampling note: discrete latents with strong local
//  dependence (system_design.md Sec.11.2(b)). Structured MF refines Block
//  4 by preserving intra-clique correlation exactly while factorising
//  ACROSS cliques (Saul-Jordan 1996). Gives demonstrably tighter
//  approximations than a fully factorised mean field when you can identify
//  strong-coupling clusters; degenerates to mean field with singleton
//  cliques, to exact inference with a single all-encompassing clique.
//
//  Reference: Saul-Jordan 1996 (NIPS); Bishop PRML Sec.10.1.
//
//  Backend-neutral I/O (DUAL R + Python)
//  -------------------------------------
//  This example is exposed to BOTH R (RCPP_MODULE) and Python
//  (PYBIND11_MODULE). get_current()/set_current()/predict_at() use the
//  neutral AI4BayesCode::state_map / history_map API (map<string,
//  arma::vec/mat>) so the SAME class compiles under either backend:
//    - get_current() returns a state_map. The per-clique joint-state
//      probabilities are returned as ONE flat concatenation under
//      "clique_phi" (length total_S = sum_C S_C; slice by clique state
//      counts, available via "clique_state_counts"). The clique node
//      membership is flattened to "clique_nodes_flat" with offsets in
//      "clique_nodes_offsets" (both 1-based / start-offsets). The
//      n × K per-node marginal matrix is flattened COLUMN-MAJOR under
//      "marginals" (reshape to (n, K) column-major). Scalars elbo /
//      converged / epoch are length-1 vectors; before the first step()
//      elbo is the ELBO of the current q in closed form.
//    - set_current(const state_map&) sets "clique_phi" (flat, length
//      total_S) and/or "z" (length n); the other keys of get_current() are
//      read-only (accepted, no effect), and any other key, the constructor
//      arguments included, is ignored with one warning.
//    - predict_at(const state_map& new_data, bool last_draw_only = false)
//      returns history_map{"z_samples"}, a matrix of integer state indices
//      with n columns. keep_history = TRUE and last_draw_only = FALSE: the
//      stored q-draws, n_kept × n (no data input: every key of new_data is
//      ignored with one warning). Otherwise it uses the optional control key
//      "n_draws" (length 1, default 1, not a data input) and returns
//      n_draws × n samples from the current q.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("StructuredPottsVI")
//   # Two K=2 triangles {1,2,3},{4,5,6} bridged weakly by edge 3--6 (Potts MRF).
//   edges <- rbind(c(1,2),c(2,3),c(1,3), c(4,5),c(5,6),c(4,6), c(3,6))  # n_edges x 2, 1-based
//   beta  <- c(1.5,1.5,1.5, 1.5,1.5,1.5, 0.2)                           # per-edge coupling
//   h     <- rbind(c(0,0.6),c(0,0.4),c(0,0.2), c(0,-0.3),c(0,-0.5),c(0,-0.7))  # 6 x K field
//   cliques <- list(c(1L,2L,3L), c(4L,5L,6L))                           # clique partition = triangles
//   m <- new(StructuredPottsVI, n_nodes = 6L, K = 2L, edges = edges, clique_list = cliques,
//            edge_strengths = beta, h = h, exact_enumeration = TRUE, rng_seed = 7L, keep_history = TRUE)
//   m$step(5000L)  # one step = one avgAdam iter; block self-terminates at convergence (<= 25 epochs x 200)
//   cur <- m$get_current(); str(cur[c("marginals","elbo","converged","epoch")])
// @example:python
//   import numpy as np, AI4BayesCode
//   # Two K=2 triangles {1,2,3},{4,5,6} bridged weakly by edge 3--6 (Potts MRF).
//   edges = np.array([[1,2],[2,3],[1,3], [4,5],[5,6],[4,6], [3,6]], dtype=np.int64)  # 1-based
//   beta  = np.array([1.5,1.5,1.5, 1.5,1.5,1.5, 0.2])
//   h     = np.array([[0,0.6],[0,0.4],[0,0.2], [0,-0.3],[0,-0.5],[0,-0.7]])  # 6 x K field
//   cliques = [[1,2,3], [4,5,6]]   # clique partition = triangles (1-based)
//   Mod = AI4BayesCode.example("StructuredPottsVI")
//   m = Mod.StructuredPottsVI(n_nodes=6, K=2, edges=edges, clique_list=cliques, edge_strengths=beta,
//                             h=h, exact_enumeration=True, rng_seed=7, keep_history=True)
//   m.step(5000)
//   cur = m.get_current()
//   print("elbo", float(np.asarray(cur["elbo"]).ravel()[0]),
//         "converged", float(np.asarray(cur["converged"]).ravel()[0]))
//   # (Pure VI: NO chains / R-hat -- check ELBO finite + converged.)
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
#include "AI4BayesCode/structured_categorical_vi_block.hpp"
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
using AI4BayesCode::structured_categorical_vi_block;
using AI4BayesCode::structured_categorical_vi_block_config;

// ============================================================================
//  User-facing class exposed to BOTH R and Python.
//
//  Constructor argument types are backend-neutral (arma + std::vector), so the
//  SAME class definition serves both the RCPP_MODULE and PYBIND11_MODULE.
//    - edges        : arma::mat,   n_edges × 2, 1-based (u, v) integers
//    - clique_list      : std::vector<std::vector<int>>, 1-based node indices
//    - edge_strengths: arma::vec,   length n_edges; empty (the default) =
//                      1.0 on every edge
//    - h             : arma::mat,   n_nodes × K external field; empty (the
//                      default) = 0 (no external field)
//  n_nodes, K, edges and clique_list are STRUCTURE (fixed at construction);
//  the other arguments are SETTINGS. clique_list precedes edge_strengths: in
//  C++ every parameter after a defaulted one has a default.
// ============================================================================
class StructuredPottsVI : public AI4BayesCode::kernel_control_mixin<StructuredPottsVI> {
    friend class AI4BayesCode::kernel_control_mixin<StructuredPottsVI>;
public:
    StructuredPottsVI(int n_nodes, int K,
                       const arma::mat& edges,
                       const std::vector<std::vector<int>>& clique_list,
                       const arma::vec& edge_strengths = arma::vec(),
                       const arma::mat& h = arma::mat(),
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
          impl_(std::make_unique<composite_block>("StructuredPottsVI")),
          keep_history_(keep_history),
          n_(static_cast<std::size_t>(n_nodes)),
          K_(static_cast<std::size_t>(K))
    {
        if (n_nodes < 2) ai4b::stop("n_nodes must be >= 2");
        if (K < 2)       ai4b::stop("K must be >= 2");

        // ---- Edges (1-based in R/Python -> 0-based internal) --------
        if (edges.n_cols != 2) ai4b::stop("edges must be a (n_edges × 2) matrix");
        const std::size_t E = edges.n_rows;
        if (!edge_strengths.is_empty() && edge_strengths.n_elem != E)
            ai4b::stop("edge_strengths length must equal nrow(edges)");
        edges_.resize(E);
        edge_strengths_.resize(E);
        for (std::size_t e = 0; e < E; ++e) {
            // edges arrive as a double matrix (no integer caster); round to int.
            const long ui = std::lround(edges(e, 0)) - 1;
            const long vi = std::lround(edges(e, 1)) - 1;
            if (ui < 0 || vi < 0)
                ai4b::stop("edge index out of range");
            const std::size_t u = static_cast<std::size_t>(ui);
            const std::size_t v = static_cast<std::size_t>(vi);
            if (u >= n_ || v >= n_)
                ai4b::stop("edge index out of range");
            edges_[e] = {u, v};
            edge_strengths_[e] = edge_strengths.is_empty() ? 1.0 : edge_strengths[e];
        }

        // ---- External field h (n × K matrix; empty = 0) ------------
        if (h.is_empty()) {
            h_.zeros(n_, K_);
        } else {
            if (h.n_rows != n_ || h.n_cols != K_)
                ai4b::stop("h must be (n_nodes × K) matrix");
            h_ = h;
        }

        // ---- Clique partition (list of integer vectors, 1-based) ---
        if (clique_list.empty())
            ai4b::stop("clique_list must be a non-empty list of integer vectors");
        clique_partition_.resize(clique_list.size());
        for (std::size_t c = 0; c < clique_list.size(); ++c) {
            const std::vector<int>& C = clique_list[c];
            if (C.empty()) ai4b::stop("empty clique in clique_list");
            clique_partition_[c].resize(C.size());
            for (std::size_t p = 0; p < C.size(); ++p) {
                const int idx = C[p] - 1;
                if (idx < 0 || static_cast<std::size_t>(idx) >= n_)
                    ai4b::stop("clique index out of range (1..n)");
                clique_partition_[c][p] = static_cast<std::size_t>(idx);
            }
        }

        // ---- VI block config ---------------------------------------
        arma::uvec cards(n_); cards.fill(K_);
        const auto edges_cap          = edges_;
        const auto edge_strengths_cap = edge_strengths_;
        const arma::mat h_cap         = h_;
        auto lp_fn = [edges_cap, edge_strengths_cap, h_cap]
                      (const arma::uvec& z, const block_context&) -> double {
            double v = 0.0;
            for (std::size_t e = 0; e < edges_cap.size(); ++e) {
                if (z[edges_cap[e].first] == z[edges_cap[e].second])
                    v += edge_strengths_cap[e];
            }
            for (std::size_t i = 0; i < z.n_elem; ++i)
                v += h_cap(i, z[i]);
            return v;
        };

        structured_categorical_vi_block_config cfg;
        cfg.name              = "z";
        cfg.cardinalities     = cards;
        cfg.clique_partition  = clique_partition_;
        cfg.log_density       = lp_fn;
        cfg.exact_enumeration = exact_enumeration;
        cfg.exact_state_cap   = 4096;
        cfg.n_mc_samples      = 32;
        cfg.optimizer.gamma_0              = 0.1;
        cfg.optimizer.rho                  = 0.5;
        cfg.optimizer.tau                  = 0.005;
        cfg.optimizer.inner_iter_per_epoch = 200;
        cfg.optimizer.max_epochs           = 25;
        cfg.optimizer.S_khat               = 1000;
        cfg.init_random_eps                = 0.1;
        cfg.init_rng_seed                  = static_cast<std::uint64_t>(rng_seed);

        // ---- shared_data ------------------------------------------
        // Store edges as a flat 2×E matrix for downstream observability.
        impl_->data().set("h", arma::vectorise(h_));

        arma::vec z_init(n_);
        std::uniform_int_distribution<std::size_t> Ud(0, K_ - 1);  // discrete Uniform{0, ..., K-1}; E[X] = (K - 1) / 2
        for (std::size_t i = 0; i < n_; ++i)
            z_init[i] = static_cast<double>(Ud(rng_));
        impl_->data().set("z", z_init);

        impl_->data().declare_dependencies("z", {"h"});
        impl_->data().declare_context_edges("h", {"z"});

        // Predict DAG: clique_phi -> z_samples (the draws from q, which clique_phi
        // parameterises). No stochastic refresher: predict_at copies the
        // stored q-draws (history path) or samples the current q via
        // current_sample (single-draw path); no graph traversal.
        impl_->data().declare_predict_edges("clique_phi", {"z_samples"});

        impl_->add_child(std::make_unique<structured_categorical_vi_block>(
            std::move(cfg)));

        if (keep_history_) impl_->set_keep_history(true);
    }

    // ---- backend-neutral interface ---------------------------------

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        if (n_steps < 0) ai4b::stop("n_steps must be >= 0");
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    // get_current(): neutral state_map.
    //   "clique_phi"            : flat concat of per-clique joint-state probs
    //                             (length total_S = sum_C S_C).
    //   "clique_state_counts"   : S_C per clique (length n_cliques).
    //   "clique_nodes_flat"     : 1-based node indices of all cliques,
    //                             concatenated.
    //   "clique_nodes_offsets"  : start offset of each clique inside
    //                             clique_nodes_flat (length n_cliques).
    //   "marginals"             : n × K per-node marginals, flattened
    //                             COLUMN-MAJOR (length n*K).
    //   "marginals_shape"       : (n, K) for reshape.
    //   "z"                     : current q-sample (length n).
    //   "elbo", "converged", "epoch" : length-1 scalars.
    AI4BayesCode::state_map get_current() const {
        const auto* vi = dynamic_cast<const structured_categorical_vi_block*>(
            &impl_->child(0));
        if (!vi) ai4b::stop("internal: child 0 not structured_categorical_vi_block");

        AI4BayesCode::state_map out;

        // Per-clique φ_C as ONE flat concatenation (length total_S).
        out["clique_phi"] = vi->current();

        // Per-clique state counts + node membership (flattened, 1-based).
        const std::size_t M = clique_partition_.size();
        arma::vec counts(M);
        arma::vec offsets(M);
        std::size_t total_nodes = 0;
        for (std::size_t c = 0; c < M; ++c) {
            counts[c]  = static_cast<double>(vi->clique_state_count(c));
            offsets[c] = static_cast<double>(total_nodes);
            total_nodes += clique_partition_[c].size();
        }
        arma::vec nodes_flat(total_nodes);
        std::size_t off = 0;
        for (std::size_t c = 0; c < M; ++c)
            for (std::size_t p = 0; p < clique_partition_[c].size(); ++p)
                nodes_flat[off++] =
                    static_cast<double>(clique_partition_[c][p]) + 1.0; // 1-based
        out["clique_state_counts"]  = counts;
        out["clique_nodes_flat"]    = nodes_flat;
        out["clique_nodes_offsets"] = offsets;

        // Per-node marginals as n × K matrix, flattened COLUMN-MAJOR.
        arma::mat marg = vi->per_node_marginals().head_cols(K_);
        out["marginals"]       = arma::vectorise(marg);              // column-major
        out["marginals_shape"] = arma::vec{ static_cast<double>(n_),
                                            static_cast<double>(K_) };

        out["z"]         = impl_->data().get("z");
        // Before the first step() the block's ELBO is NaN, and elbo is the
        // ELBO of the current q in closed form (elbo_of_q_).
        const double elbo_blk = vi->current_elbo();
        out["elbo"]      = arma::vec{ std::isfinite(elbo_blk) ? elbo_blk : elbo_of_q_(*vi) };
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

    // set_current(): sets "clique_phi" (flat, length total_S) and/or "z".
    void set_current(const AI4BayesCode::state_map& params) {
        // Keys outside this list (the constructor arguments among them) are
        // ignored, with one warning.
        ai4b::warn_ignored_set_current_keys("StructuredPottsVI::set_current", params,
            {"clique_phi", "z",                                     // parameters
             "clique_state_counts", "clique_nodes_flat",            // read-only keys
             "clique_nodes_offsets", "marginals", "marginals_shape",
             "elbo", "converged", "epoch"});
        auto* vi = dynamic_cast<structured_categorical_vi_block*>(
            &impl_->child(0));
        if (!vi) ai4b::stop("internal: child 0 not structured_categorical_vi_block");

        // The read-only keys (the clique layout, the marginals derived from
        // clique_phi, and elbo / converged / epoch set by step()) change
        // nothing, whatever their values. z and clique_phi are checked
        // before anything is written, so a call that throws leaves the state
        // unchanged.
        auto it_z = params.find("z");
        if (it_z != params.end()) {
            const arma::vec& z_new = it_z->second;
            if (z_new.n_elem != n_)
                ai4b::stop("StructuredPottsVI::set_current: z has length %d, expected "
                           "n_nodes = %d", (int)z_new.n_elem, (int)n_);
            for (std::size_t i = 0; i < n_; ++i) {
                const double zi = z_new[i];
                if (zi < 0.0 || zi >= static_cast<double>(K_) ||
                    std::floor(zi) != zi) {
                    ai4b::stop("StructuredPottsVI::set_current: z[%d] = %g, expected "
                               "an integer in 0..K-1 = 0..%d", (int)i + 1, zi, (int)K_ - 1);
                }
            }
        }

        auto it_phi = params.find("clique_phi");
        if (it_phi != params.end()) {
            const arma::vec& phi_flat = it_phi->second;
            if (phi_flat.n_elem != vi->total_S())
                ai4b::stop("StructuredPottsVI::set_current: clique_phi has length %d, "
                           "expected total_S = sum_C S_C = %d",
                           (int)phi_flat.n_elem, (int)vi->total_S());
            std::size_t off = 0;
            for (std::size_t c = 0; c < vi->n_cliques(); ++c) {
                double sum = 0.0;
                for (std::size_t s = 0; s < vi->clique_state_count(c); ++s) {
                    const double v = phi_flat[off + s];
                    if (!(v >= 0.0) || !std::isfinite(v))
                        ai4b::stop("StructuredPottsVI::set_current: clique_phi[%d] = %g, "
                                   "expected a finite value >= 0", (int)(off + s) + 1, v);
                    sum += v;
                }
                if (std::abs(sum - 1.0) > 1e-6)
                    ai4b::stop("StructuredPottsVI::set_current: the clique_phi entries of "
                               "clique %d sum to %f, expected 1", (int)c + 1, sum);
                off += vi->clique_state_count(c);
            }
        }

        // An unchanged clique_phi is not reloaded: the block's reload
        // recomputes it from log-ratios, which can change its last bits.
        if (it_phi != params.end() &&
            !AI4BayesCode::detail::vi_same_bytes(it_phi->second, vi->current()))
            vi->set_current(it_phi->second);

        if (it_z != params.end()) impl_->data().set("z", it_z->second);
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
    /// that sweep (one joint state per clique, decoded to the nodes) and the
    /// composite wrote to the shared value "z" (vi_block::q_draw_history();
    /// get_history()["z"] has the same rows while at least one sweep is
    /// stored). One row per kept sweep, zero rows when no sweep is stored.
    /// Nothing is sampled and predict_rng_ is not advanced. The model has no
    /// data input: every key of new_data, n_draws included, is ignored with
    /// one warning.
    ///
    /// Single-draw path (last_draw_only = true, or keep_history = false):
    /// n_draws rows (optional control key "n_draws", length 1, default 1;
    /// not a data input of the predict DAG), each
    /// an independent sample from the current q (clique_phi at the current
    /// iterate) drawn with predict_rng_. These rows are q-samples at the
    /// current state, not stored draws. Any other key is ignored with one
    /// warning.
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data,
            bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        // A key that is not a declared data input is ignored, with one
        // warning that names it; n_draws is a control key of the
        // single-draw path only.
        ai4b::warn_ignored_predict_keys("StructuredPottsVI::predict_at", new_data,
                                        impl_->data().valid_predict_inputs(),
                                        use_history ? std::vector<std::string>{}
                                                    : std::vector<std::string>{"n_draws"});
        if (use_history) {
            const auto* vi = dynamic_cast<const structured_categorical_vi_block*>(
                &impl_->child(0));
            if (!vi) ai4b::stop("internal: child 0 not structured_categorical_vi_block");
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

        // Single-draw path: n_draws samples from the current q (default 1,
        // the one row of the current state).
        std::size_t n_draws = 1;
        auto it = new_data.find("n_draws");
        if (it != new_data.end()) {
            if (it->second.n_elem < 1) ai4b::stop("n_draws must be a length-1 value");
            const double N = it->second[0];
            if (N < 0.0) ai4b::stop("n_draws must be >= 0");
            n_draws = static_cast<std::size_t>(N);
        }
        const auto* vi = dynamic_cast<const structured_categorical_vi_block*>(
            &impl_->child(0));
        if (!vi) ai4b::stop("internal: child 0 not structured_categorical_vi_block");

        arma::mat samples(n_draws, n_);
        for (std::size_t s = 0; s < n_draws; ++s) {
            const arma::vec z_s = vi->current_sample(predict_rng_);
            for (std::size_t i = 0; i < n_; ++i)
                samples(s, i) = static_cast<double>(z_s[i]);
        }
        AI4BayesCode::history_map out;
        out.emplace("z_samples", std::move(samples));
        return out;
    }

    AI4BayesCode::dag_info     get_dag()     const { return impl_->get_dag();     }
    AI4BayesCode::history_map  get_history() const { return impl_->get_history(); }

private:
    // ELBO of the structured q: E_q[log p~(z)] + sum_C H(q_C), where
    // E_q[log p~(z)] = sum_e beta_e P_q(z_u = z_v) + sum_i sum_k h_ik q_i(k),
    // q_i the per-node marginals. P_q(z_u = z_v) sums the clique joint phi_C
    // over the states with z_u = z_v when u and v are in one clique C, and is
    // sum_k q_u(k) q_v(k) otherwise. With exact enumeration the block's ELBO
    // at the same clique_phi is this value.
    double elbo_of_q_(const structured_categorical_vi_block& vi) const {
        const arma::vec& phi  = vi.current();
        const arma::mat  marg = vi.per_node_marginals();
        // Clique of each node, the stride of the node in the clique's joint
        // state index (state of the node = (s / stride) % K), and the offset
        // of each clique in phi.
        std::vector<std::size_t> clique_of(n_), stride(n_), off(clique_partition_.size(), 0);
        std::size_t total = 0;
        for (std::size_t c = 0; c < clique_partition_.size(); ++c) {
            std::size_t mult = 1;
            for (std::size_t node : clique_partition_[c]) {
                clique_of[node] = c;
                stride[node] = mult;
                mult *= K_;
            }
            off[c] = total;
            total += vi.clique_state_count(c);
        }
        double e_log_p = 0.0;
        for (std::size_t e = 0; e < edges_.size(); ++e) {
            const std::size_t u = edges_[e].first, v = edges_[e].second;
            double p_equal = 0.0;
            if (clique_of[u] == clique_of[v]) {
                const std::size_t c = clique_of[u];
                for (std::size_t s = 0; s < vi.clique_state_count(c); ++s)
                    if ((s / stride[u]) % K_ == (s / stride[v]) % K_) p_equal += phi[off[c] + s];
            } else {
                for (std::size_t k = 0; k < K_; ++k) p_equal += marg(u, k) * marg(v, k);
            }
            e_log_p += edge_strengths_[e] * p_equal;
        }
        for (std::size_t i = 0; i < n_; ++i)
            for (std::size_t k = 0; k < K_; ++k) e_log_p += h_(i, k) * marg(i, k);
        double entropy = 0.0;
        for (std::size_t s = 0; s < phi.n_elem; ++s)
            if (phi[s] > 0.0) entropy -= phi[s] * std::log(phi[s]);
        return e_log_p + entropy;
    }

    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    std::size_t                      n_ = 0;
    std::size_t                      K_ = 0;
    std::vector<std::pair<std::size_t, std::size_t>> edges_;
    std::vector<double>              edge_strengths_;
    arma::mat                        h_;
    std::vector<std::vector<std::size_t>> clique_partition_;
};

// ============================================================================
//  Rcpp module
// ============================================================================
#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(StructuredPottsVI_module) {
    Rcpp::class_<StructuredPottsVI>("StructuredPottsVI")
        .constructor<int, int, arma::mat, std::vector<std::vector<int>>,
                       arma::vec, arma::mat, bool, int>(
            "Legacy constructor; keep_history defaults to FALSE. Args: "
            "n_nodes, K, edges (n_edges × 2 matrix, 1-based), "
            "clique_list (list of 1-based integer vectors covering "
            "{1..n_nodes}), edge_strengths (length n_edges), h (n_nodes × "
            "K matrix), exact_enumeration, rng_seed.")
        .constructor<int, int, arma::mat, std::vector<std::vector<int>>,
                       arma::vec, arma::mat, bool, int, bool>(
            "Construct with n_nodes (>= 2), K (>= 2), edges (1-based "
            "(u,v) pairs as n_edges × 2 matrix), clique_list (a partition "
            "of 1..n into cliques, passed as a list of integer vectors), "
            "edge_strengths (same length as nrow(edges); default "
            "numeric(0) = 1.0 on every edge), h (n × K matrix of "
            "per-node-state external fields; default the empty matrix = "
            "0), exact_enumeration (use exact gradient if prod K_i <= "
            "exact_state_cap; else MC; default TRUE), rng_seed, "
            "keep_history. Structured (clique-level) mean-field VI per "
            "Saul-Jordan 1996.")
        .method("step", (void (StructuredPottsVI::*)())    &StructuredPottsVI::step, "Run one sweep.")
        .method("step", (void (StructuredPottsVI::*)(int)) &StructuredPottsVI::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(StructuredPottsVI)
        .method("set_current", &StructuredPottsVI::set_current,
                "Parameters: clique_phi (flat vector of length total_S, the "
                "per-clique joint probabilities, each clique's entries >= 0 "
                "and summing to 1; an unchanged clique_phi is not reloaded) "
                "and z (length n integer indices 0..K-1, the q-draw of "
                "get_current(); the next step() replaces it). No DATA key. "
                "Read-only keys, accepted and changing nothing: "
                "clique_state_counts, clique_nodes_flat, "
                "clique_nodes_offsets (the clique layout, fixed by "
                "clique_list), marginals and marginals_shape (computed from "
                "clique_phi), elbo, converged and epoch (set by step()). "
                "STRUCTURE arguments n_nodes, K, edges and clique_list are "
                "fixed at construction; they and any other key are ignored "
                "with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (StructuredPottsVI::*)(const AI4BayesCode::state_map&) const)
                    &StructuredPottsVI::predict_at,
                "predict_at(new_data) = predict_at(new_data, FALSE). Returns "
                "list(z_samples = integer matrix, n columns). keep_history = "
                "TRUE: the stored q-draws, one row per kept sweep (no data "
                "input: every key is ignored with one warning). keep_history "
                "= FALSE: n_draws samples from the current q (control key "
                "list(n_draws = N), default N = 1).")
        .method("predict_at",
                (AI4BayesCode::history_map (StructuredPottsVI::*)(const AI4BayesCode::state_map&, bool) const)
                    &StructuredPottsVI::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history: n_draws "
                "samples from the current q (default 1), not stored draws.")
        .method("get_dag",     &StructuredPottsVI::get_dag)
        .method("get_history", &StructuredPottsVI::get_history)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(StructuredPottsVI);
}
#endif // AI4BAYESCODE_RCPP_MODULE

// ============================================================================
//  pybind11 module (same class, same methods, neutral I/O)
// ============================================================================
#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(StructuredPottsVI, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<StructuredPottsVI>(m, "StructuredPottsVI")
        .def(pybind11::init<int, int, arma::mat, std::vector<std::vector<int>>,
                            arma::vec, arma::mat, bool, int, bool>(),
             pybind11::arg("n_nodes"),
             pybind11::arg("K"),
             pybind11::arg("edges"),
             pybind11::arg("clique_list"),
             pybind11::arg("edge_strengths") = arma::vec(),
             pybind11::arg("h") = arma::mat(),
             pybind11::arg("exact_enumeration") = true,
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (StructuredPottsVI::*)())    &StructuredPottsVI::step, "Run one sweep.")
        .def("step", (void (StructuredPottsVI::*)(int)) &StructuredPottsVI::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(StructuredPottsVI)
        .def("set_current",  &StructuredPottsVI::set_current, pybind11::arg("params"))
        .def("predict_at",
             (AI4BayesCode::history_map (StructuredPottsVI::*)(const AI4BayesCode::state_map&, bool) const)
                 &StructuredPottsVI::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false,
             "Returns {'z_samples': integer matrix, n columns}. keep_history="
             "True and last_draw_only=False: the stored q-draws, one row per "
             "kept sweep (no data input: every key is ignored with one "
             "warning). Otherwise n_draws samples from the current q "
             "({'n_draws': N}, default N = 1), not stored draws.")
        .def("get_dag",      &StructuredPottsVI::get_dag)
        .def("get_history",  &StructuredPottsVI::get_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(StructuredPottsVI);
}
#endif // AI4BAYESCODE_PYBIND_MODULE

// ============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (pure C++; no Rcpp, no pybind).
//
//  Built ONLY when NEITHER binding macro is defined. It constructs the SAME
//  StructuredPottsVI class above with a small discrete Potts MRF whose
//  unnormalised log-density is
//
//      log p~(z) = sum_e beta_e * I[z_u = z_v] + sum_i h_i[z_i],
//
//  with K = 2 states per node and 6 nodes arranged as TWO triangles:
//
//        1---2        4---5
//         \ /          \ /
//          3            6            (1-based node labels)
//
//  Strong intra-triangle coupling (beta = 1.5) + a single weak bridge edge
//  (3--6, beta = 0.2) + a small external field that breaks the label
//  symmetry. The clique partition is {1,2,3} and {4,5,6} -- exactly the two
//  triangles -- so the structured mean field captures all the strong coupling
//  exactly and only mean-fields the weak bridge.
//
//  GROUND TRUTH is computed in main() by full enumeration of all 2^6 = 64
//  joint states (same log-density), giving exact per-node marginals
//  q*_i(z_i = 1). We then fit the VI class (exact-enumeration gradient mode,
//  since 64 <= exact_state_cap) and check that the recovered per-node
//  marginals (read via the FULL get_current() contract, key "marginals",
//  flattened column-major) match the exact ones, and beat a naive uniform-0.5
//  baseline.
// ============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>

namespace {

// Edge list (0-based) and per-edge coupling strengths -- used ONLY by the
// exact-enumeration ground truth below. The StructuredPottsVI class receives
// the SAME edges 1-based.
struct DemoEdge { std::size_t u, v; double beta; };

const std::vector<DemoEdge> kEdges = {
    {0, 1, 1.5}, {1, 2, 1.5}, {0, 2, 1.5},   // triangle A (nodes 1,2,3)
    {3, 4, 1.5}, {4, 5, 1.5}, {3, 5, 1.5},   // triangle B (nodes 4,5,6)
    {2, 3, 0.2},                             // weak bridge (3--6)
};

constexpr std::size_t kN = 6;
constexpr std::size_t kK = 2;

// Per-node external field h_i[k]; a mild field that breaks the global
// label-flip symmetry so the marginals are non-trivially != 0.5.
const double kH[kN][kK] = {
    { 0.0,  0.6}, { 0.0,  0.4}, { 0.0,  0.2},
    { 0.0, -0.3}, { 0.0, -0.5}, { 0.0, -0.7},
};

// Unnormalised log-density log p~(z) for exact-enumeration ground truth.
double potts_log_density(const arma::uvec& z) {
    double v = 0.0;
    for (const auto& e : kEdges)
        if (z[e.u] == z[e.v]) v += e.beta;
    for (std::size_t i = 0; i < kN; ++i)
        v += kH[i][z[i]];
    return v;
}

}  // namespace

int main() {
    // ---- 1. EXACT per-node marginals by full enumeration of 2^6 states ----
    arma::vec exact_marg1(kN, arma::fill::zeros);   // q*_i(z_i = 1)
    double    Z = 0.0;
    arma::uvec z(kN);
    const std::size_t total = static_cast<std::size_t>(1) << kN;  // 2^6
    for (std::size_t s = 0; s < total; ++s) {
        for (std::size_t i = 0; i < kN; ++i)
            z[i] = (s >> i) & 1u;
        const double w = std::exp(potts_log_density(z));
        Z += w;
        for (std::size_t i = 0; i < kN; ++i)
            if (z[i] == 1u) exact_marg1[i] += w;
    }
    exact_marg1 /= Z;

    // ---- 2. Build the SAME StructuredPottsVI class the frontends use ------
    // edges as (n_edges × 2) 1-based matrix; edge strengths; h; cliques.
    arma::mat edges(kEdges.size(), 2);
    arma::vec edge_strengths(kEdges.size());
    for (std::size_t e = 0; e < kEdges.size(); ++e) {
        edges(e, 0) = static_cast<double>(kEdges[e].u) + 1.0; // 1-based
        edges(e, 1) = static_cast<double>(kEdges[e].v) + 1.0;
        edge_strengths[e] = kEdges[e].beta;
    }
    arma::mat h_mat(kN, kK);
    for (std::size_t i = 0; i < kN; ++i)
        for (std::size_t k = 0; k < kK; ++k)
            h_mat(i, k) = kH[i][k];

    std::vector<std::vector<int>> cliques = { {1, 2, 3}, {4, 5, 6} };  // 1-based

    StructuredPottsVI model(
        static_cast<int>(kN), static_cast<int>(kK),
        edges, cliques, edge_strengths, h_mat,
        /*exact_enumeration=*/true, /*rng_seed=*/7, /*keep_history=*/false);

    // ---- 3. Run VI to convergence (block self-terminates) -----------------
    model.step(20000);

    // ---- 4. Recover per-node VI marginals via the FULL contract -----------
    const auto gc = model.get_current();
    const arma::vec& marg_flat = gc.at("marginals");   // column-major (n × K)
    const arma::vec& elbo_v    = gc.at("elbo");
    const arma::vec& conv_v    = gc.at("converged");
    const arma::vec& epoch_v   = gc.at("epoch");
    // Column-major (n × K): q(z_i = 1) is column index 1 -> offset kN + i.
    arma::vec vi_marg1(kN);
    for (std::size_t i = 0; i < kN; ++i)
        vi_marg1[i] = marg_flat[kN + i];

    const bool converged = (conv_v[0] != 0.0);

    // ---- 5. Compare to exact truth + naive uniform baseline ---------------
    double max_abs_err_vi = 0.0;
    double max_abs_err_naive = 0.0;
    for (std::size_t i = 0; i < kN; ++i) {
        max_abs_err_vi    = std::max(max_abs_err_vi,
                                     std::abs(vi_marg1[i] - exact_marg1[i]));
        max_abs_err_naive = std::max(max_abs_err_naive,
                                     std::abs(0.5 - exact_marg1[i]));
    }

    std::printf("StructuredPottsVI demo  (2 triangles, K=2, exact-grad VI)\n");
    std::printf("  converged=%s, epoch=%d, ELBO=%.4f\n",
                converged ? "yes" : "no",
                static_cast<int>(epoch_v[0]), elbo_v[0]);
    std::printf("  node   exact q(z=1)   VI q(z=1)   |err|\n");
    for (std::size_t i = 0; i < kN; ++i)
        std::printf("   %2zu     %8.4f     %8.4f   %7.4f\n",
                    i, exact_marg1[i], vi_marg1[i],
                    std::abs(vi_marg1[i] - exact_marg1[i]));
    std::printf("  max |err|: VI=%.4f   naive-uniform=%.4f\n",
                max_abs_err_vi, max_abs_err_naive);

    // VI on the true cliques should track the exact marginals tightly (the
    // only approximation is the single weak bridge edge), and must clearly
    // beat the naive 0.5 baseline.
    const bool ok = converged
                 && max_abs_err_vi < 0.03
                 && max_abs_err_vi < 0.5 * max_abs_err_naive;
    std::printf("%s\n", ok
        ? "[demo PASS] structured VI recovers Potts marginals (beats naive)"
        : "[demo FAIL] VI marginals did not match exact within tolerance");
    return ok ? 0 : 1;
}
#endif  // standalone demo
