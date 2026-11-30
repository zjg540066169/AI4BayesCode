// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  GMRFPrior.cpp
//
//  Pure-prior 2D ICAR sampler. Wires gmrf_precision_block (Rue 2001 sparse-
//  Cholesky direct sampling) through composite_block + a DUAL frontend
//  (RCPP_MODULE for R, PYBIND11_MODULE for Python).
//
//  Model
//  -----
//      x ~ N(0, (κ R)^{-1}),   with sum(x) = 0     (ICAR / IGMRF)
//
//  where R is the (improper) graph Laplacian of an L_x × L_y rectangular
//  lattice (4-NN or 8-NN, open or periodic). Specifically:
//      R[i, i] = deg(i)              (degree of vertex i in the graph)
//      R[i, j] = -1   if i ~ j       (adjacent in the lattice)
//      R[i, j] =  0   otherwise
//  R has a 1-dim null space spanned by the constant vector 1, hence
//  "intrinsic" GMRF (Rue & Held 2005 Sec.3.3.2). Identifiability is
//  restored by the sum-to-zero constraint, enforced inside
//  gmrf_precision_block via Rue 2001 Sec.3.1.3 (simplified single-
//  constraint case).
//
//  Parameters
//  ----------
//      x        latent field (length L_x * L_y) -- sampled by
//               gmrf_precision_block
//      kappa    precision scale (scalar, > 0; default 2.0) -- set at
//               construction; can be overwritten via set_current("kappa")
//
//  No observation likelihood -- pure prior demo. predict_at returns an
//  empty history_map. Documented exception per system_design.md Sec.5.
//
//  Sampling note: Fixed-dim continuous Gaussian with sparse
//  precision (system_design.md Sec.11.1 class 1, specialised efficiency
//  path). gmrf_precision_block is the library-blessed sparse-Cholesky
//  direct sampler (Rue 2001 Sec.2 + Sec.3.1.2 + Sec.3.1.3 simplified). Check
//  #15 parity tests:
//    5 sub-tests cover diagonal Q sanity, AR(1) Cov vs dense inverse,
//      b != 0 mean shift,
//      IGMRF sum-to-zero (exact constraint + projected-Cov match),
//      two-init R-hat across 4 chains on n=50.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("GMRFPrior")
//   # Pure-prior 2D ICAR: x ~ N(0, (kappa R)^{-1}) with sum(x)=0 on a
//   # 4x4 lattice. No data -- x is drawn directly (Rue 2001 sparse-Cholesky),
//   # so each step is an exact i.i.d. prior draw (no observation likelihood).
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(GMRFPrior, L_x = 4L, L_y = 4L, kappa = 2.0, periodic = FALSE,
//                          eight_nn = FALSE, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(GMRFPrior,
//            L_x = 4L,          # lattice width
//            L_y = 4L,          # lattice height (N = L_x*L_y = 16 latent nodes)
//            kappa = 2.0,       # precision scale (> 0)
//            periodic = FALSE,  # open boundary (no edge wrap)
//            eight_nn = FALSE,  # 4-nearest-neighbour adjacency
//            rng_seed = 7L,
//            keep_history = TRUE)
//   m$step(2500); str(m$get_current())  # x is mean ~0, sum(x) ~ 0 (constraint)
// @example:python
//   import numpy as np, AI4BayesCode
//   # Pure-prior 2D ICAR: x ~ N(0, (kappa R)^{-1}) with sum(x)=0 on a 4x4
//   # lattice. No data -- x is an exact sparse-Cholesky prior draw each step.
//   Mod = AI4BayesCode.example("GMRFPrior")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.GMRFPrior(L_x=4, L_y=4, kappa=2.0, periodic=False, eight_nn=False,
//                                  rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.GMRFPrior(L_x=4, L_y=4, kappa=2.0, periodic=False, eight_nn=False,
//                     rng_seed=7, keep_history=True)
//   m.step(2500)
//   cur = m.get_current()
//   x = np.asarray(cur["x"]).ravel()
//   print("mean(x)=", x.mean(), " sum(x)=", x.sum())  # ~0, ~0 (sum-to-zero)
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
#include "AI4BayesCode/gmrf_precision_block.hpp"
#include "AI4BayesCode/kernel_control_mixin.hpp"
#include "AI4BayesCode/ising_cluster_block.hpp"  // reuse make_2d_lattice_edges

#include <cmath>
#include <cstdint>
#include <memory>
#include <random>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::gmrf_precision_block;
using AI4BayesCode::gmrf_precision_block_config;
using AI4BayesCode::make_2d_lattice_edges;

// ----------------------------------------------------------------------------
//  Build the (improper) graph Laplacian R = D - W from an undirected
//  edge list. R is symmetric, sparse, with R[i,i] = degree(i),
//  R[i,j] = -1 for i ~ j, 0 otherwise. R has a 1-dim null space (the
//  constant vector); samples must be sum-to-zero-projected.
// ----------------------------------------------------------------------------
static arma::sp_mat
build_graph_laplacian(std::size_t n, const arma::umat& edges) {
    arma::sp_mat L(n, n);
    arma::vec    deg(n, arma::fill::zeros);
    for (std::size_t e = 0; e < edges.n_cols; ++e) {
        const std::size_t i = static_cast<std::size_t>(edges(0, e));
        const std::size_t j = static_cast<std::size_t>(edges(1, e));
        L(i, j) = -1.0;
        L(j, i) = -1.0;
        deg[i] += 1.0;
        deg[j] += 1.0;
    }
    for (std::size_t k = 0; k < n; ++k) L(k, k) = deg[k];
    return L;
}

class GMRFPrior : public AI4BayesCode::kernel_control_mixin<GMRFPrior> {
    friend class AI4BayesCode::kernel_control_mixin<GMRFPrior>;
public:
    GMRFPrior(int L_x, int L_y, double kappa = 2.0,
              bool periodic = false, bool eight_nn = false,
              int rng_seed = 1,
              bool keep_history = false)
        : rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)}),
          predict_rng_(rng_seed == 0
                   ? std::mt19937_64{std::random_device{}()}
                   : std::mt19937_64{static_cast<std::uint64_t>(rng_seed)
                                     ^ 0x9E3779B97F4A7C15ULL}),
          impl_(std::make_unique<composite_block>("GMRFPrior")),
          keep_history_(keep_history),
          L_x_(L_x), L_y_(L_y)
    {
        if (L_x_ < 1)        ai4b::stop("L_x must be >= 1");
        if (L_y_ < 1)        ai4b::stop("L_y must be >= 1");
        if (!(kappa > 0.0))  ai4b::stop("kappa must be > 0");

        N_ = static_cast<std::size_t>(L_x_) *
              static_cast<std::size_t>(L_y_);

        // ---- shared_data setup ----------------------------------------------
        impl_->data().set("kappa", arma::vec{kappa});
        impl_->data().set("x",     arma::vec(N_, arma::fill::zeros));

        // Gibbs DAG: x reads kappa each sweep.
        impl_->data().declare_dependencies("x", {"kappa"});

        // Generative-DAG context edge (VIZ-ONLY).
        impl_->data().declare_context_edges("kappa", {"x"});

        // No observation model / predict DAG.

        // ---- Build the graph Laplacian once (sparsity pattern fixed) -------
        arma::umat edges = make_2d_lattice_edges(
            static_cast<std::size_t>(L_x_),
            static_cast<std::size_t>(L_y_),
            periodic, eight_nn);
        arma::sp_mat R = build_graph_laplacian(N_, edges);

        // ---- gmrf_precision_block child ------------------------------------
        gmrf_precision_block_config cfg;
        cfg.name        = "x";
        cfg.n           = N_;
        cfg.Q_fn        = [R](const block_context& ctx) -> arma::sp_mat {
            const double k = ctx.at("kappa")[0];
            return k * R;
        };
        // b_fn left unset -- pure prior, zero mean.
        cfg.sum_to_zero = true;
        // ridge_epsilon auto-set to 1e-8 in block constructor.
        impl_->add_child(std::make_unique<gmrf_precision_block>(std::move(cfg)));

        if (keep_history_) impl_->set_keep_history(true);
    }

    // ---- Canonical backend-neutral interface ----------------------------

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        if (n_steps < 0) ai4b::stop("n_steps must be >= 0");
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["x"]     = impl_->data().get("x");      // length N flat arma::vec
        out["kappa"] = impl_->data().get("kappa");  // length-1 arma::vec
        return out;
    }

    // get_current(include_data): the model has no DATA argument, so TRUE
    // and FALSE both return get_current().
    AI4BayesCode::state_map get_current(bool include_data) const {
        static_cast<void>(include_data);
        return get_current();
    }

    void set_current(const AI4BayesCode::state_map& params) {
        // A key outside this list (a typo, the STRUCTURE arguments L_x and
        // L_y, a SETTINGS argument) changes nothing and gives one warning.
        ai4b::warn_ignored_set_current_keys("GMRFPrior::set_current", params,
                                            {"x", "kappa"});
        // x and kappa are checked before anything is written, so a call
        // that raises leaves the state unchanged.
        auto it_x = params.find("x");
        auto* x_blk = dynamic_cast<gmrf_precision_block*>(&impl_->child(0));
        if (it_x != params.end()) {
            if (!x_blk) {
                ai4b::stop("internal: child 0 is not gmrf_precision_block");
            }
            const arma::vec& x_new = it_x->second;
            if (x_new.n_elem != N_) {
                ai4b::stop("GMRFPrior::set_current: x has length %d, expected "
                           "L_x * L_y = %d", static_cast<int>(x_new.n_elem),
                           static_cast<int>(N_));
            }
        }
        auto it_kappa = params.find("kappa");
        if (it_kappa != params.end()) {
            const arma::vec& kappa_new = it_kappa->second;
            if (kappa_new.n_elem != 1) {
                ai4b::stop("GMRFPrior::set_current: kappa has length %d, "
                           "expected 1", static_cast<int>(kappa_new.n_elem));
            }
            if (!(kappa_new[0] > 0.0)) {
                ai4b::stop("GMRFPrior::set_current: kappa must be > 0");
            }
        }
        if (it_x != params.end()) {
            x_blk->set_current(it_x->second);
            impl_->data().set("x", it_x->second);
        }
        if (it_kappa != params.end())
            impl_->data().set("kappa", it_kappa->second);
    }

    // GMRFPrior has no observation model -- no y_rep, no data inputs, no
    // predict-DAG node. predict_at therefore returns an empty history_map
    // (documented exception per system_design.md Sec.5). A key of new_data
    // is not a declared data input: it is ignored, with one warning.
    /// One-argument form: predict_at(new_data, false).
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data) const {
        return predict_at(new_data, /*last_draw_only=*/false);
    }

    /// keep_history = true and last_draw_only = false: impl_->predict_at once
    /// per stored draw of x; otherwise once at the current state. Both paths
    /// return the keys the predict DAG computes, here none.
    AI4BayesCode::history_map predict_at(
            const AI4BayesCode::state_map& new_data,
            bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        ai4b::warn_ignored_predict_keys("GMRFPrior::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());
        AI4BayesCode::history_map out;
        if (!use_history) {
            block_context replaced;
            replaced["x"] = impl_->data().get("x");   // the sampled key
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& x_hist = hist.at("x");     // n_draws x N
        const arma::uword n_draws = x_hist.n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced;
            replaced["x"] = x_hist.row(d).t();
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

    AI4BayesCode::dag_info     get_dag()     const { return impl_->get_dag();     }
    AI4BayesCode::history_map  get_history() const { return impl_->get_history(); }

private:
    std::mt19937_64                  rng_;
    mutable std::mt19937_64          predict_rng_;
    std::unique_ptr<composite_block> impl_;
    bool                             keep_history_ = false;
    int                              L_x_ = 0, L_y_ = 0;
    std::size_t                      N_   = 0;
};

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(GMRFPrior_module) {
    Rcpp::class_<GMRFPrior>("GMRFPrior")
        .constructor<int, int, double, bool, bool, int>(
            "Legacy constructor; keep_history defaults to FALSE. Args: "
            "L_x, L_y, kappa, periodic, eight_nn, rng_seed.")
        .constructor<int, int, double, bool, bool, int, bool>(
            "Construct with L_x, L_y (lattice dims, STRUCTURE), kappa "
            "(precision scale, > 0, default 2.0), periodic (bool, wrap "
            "edges, default FALSE), eight_nn (bool, include diagonals, "
            "default FALSE), rng_seed (default 1), keep_history (default "
            "FALSE). Pure-prior 2D ICAR via gmrf_precision_block "
            "sparse-Cholesky direct sampling (Rue 2001). Sum-to-zero "
            "constraint enforced.")
        .method("step", (void (GMRFPrior::*)())    &GMRFPrior::step, "Run one sweep.")
        .method("step", (void (GMRFPrior::*)(int)) &GMRFPrior::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(GMRFPrior)
        .method("set_current", &GMRFPrior::set_current,
                "set_current(list(...)): any subset of the parameter keys "
                "x (length L_x*L_y, the field) and kappa (length 1, > 0, the "
                "precision scale). No DATA keys and no read-only keys. "
                "L_x, L_y, periodic and eight_nn are fixed at construction. "
                "Any other key is ignored, with one warning; a value of the "
                "wrong length or sign raises and changes nothing.")
        .method("predict_at",
                (AI4BayesCode::history_map (GMRFPrior::*)(const AI4BayesCode::state_map&) const)
                    &GMRFPrior::predict_at,
                "predict_at(list()) returns an empty list: GMRFPrior has no "
                "observation model and no data inputs. A key of new_data is "
                "ignored, with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (GMRFPrior::*)(const AI4BayesCode::state_map&, bool) const)
                    &GMRFPrior::predict_at,
                "predict_at(new_data, last_draw_only): the same empty list on "
                "the single-draw path (TRUE) and the history path (FALSE).")
        .method("get_dag",     &GMRFPrior::get_dag)
        .method("get_history", &GMRFPrior::get_history)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(GMRFPrior);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(GMRFPrior, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<GMRFPrior>(m, "GMRFPrior")
        .def(pybind11::init<int, int, double, bool, bool, int, bool>(),
             pybind11::arg("L_x"),
             pybind11::arg("L_y"),
             pybind11::arg("kappa") = 2.0,
             pybind11::arg("periodic") = false,
             pybind11::arg("eight_nn") = false,
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (GMRFPrior::*)())    &GMRFPrior::step, "Run one sweep.")
        .def("step", (void (GMRFPrior::*)(int)) &GMRFPrior::step, pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(GMRFPrior)
        .def("set_current", &GMRFPrior::set_current, pybind11::arg("params"),
             "set_current(params): any subset of the parameter keys x "
             "(length L_x*L_y) and kappa (length 1, > 0). L_x, L_y, periodic "
             "and eight_nn are fixed at construction. Any other key is "
             "ignored, with one warning.")
        .def("predict_at",
             (AI4BayesCode::history_map (GMRFPrior::*)(const AI4BayesCode::state_map&, bool) const)
                 &GMRFPrior::predict_at,
             pybind11::arg("new_data"), pybind11::arg("last_draw_only") = false,
             "predict_at({}, last_draw_only=False) returns an empty dict: no "
             "observation model and no data inputs. A key of new_data is "
             "ignored, with one warning.")
        .def("get_dag",     &GMRFPrior::get_dag)
        .def("get_history", &GMRFPrior::get_history)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(GMRFPrior);
}
#endif

//==============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (pure C++; no Rcpp, no pybind).
//
//  Active only when NEITHER binding macro is defined, so this same file is a
//  valid dual-module (R/Python) source AND a runnable standalone demo.
//
//  GMRFPrior is a PURE-PRIOR sampler -- there is no observation likelihood, so
//  "recovery" means: the draws must reproduce the prior's KNOWN moments.
//
//  For the ICAR prior  x ~ N(0, (κ R)^{-1})  with the sum-to-zero constraint,
//  the constrained draws are supported on the orthogonal complement of the
//  constant vector 1, and their covariance equals the scaled Moore-Penrose
//  pseudo-inverse of the (rank-deficient) graph Laplacian:
//
//        Cov(x) = (1/κ) · R^+ ,
//
//  where R^+ is the pseudo-inverse of R restricted to range(R) = 1^⊥
//  (Rue & Held 2005 Sec.3.3.2 / Sec.3.4.2). We check three things against this
//  closed form:
//    (1) every draw is exactly sum-to-zero (constraint honoured);
//    (2) the empirical mean is ≈ 0;
//    (3) the empirical covariance ≈ (1/κ) R^+ in relative Frobenius norm.
//
//  State is read via the full contract get_current() (key "x"), matching the
//  dual-module accessor.
//==============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
int main() {
    // ---- small lattice so we can form R^+ densely -------------------------
    const int    L_x   = 4;
    const int    L_y   = 4;
    const double kappa = 2.0;
    const std::size_t N = static_cast<std::size_t>(L_x) *
                          static_cast<std::size_t>(L_y);   // 16 nodes

    GMRFPrior model(L_x, L_y, kappa,
                    /*periodic=*/false, /*eight_nn=*/false,
                    /*rng_seed=*/123, /*keep_history=*/false);

    // ---- closed-form target covariance:  Cov(x) = (1/κ) R^+ ---------------
    // Rebuild R densely here (same lattice/edges as the model) and form its
    // pseudo-inverse. R^+ already lives on 1^⊥, matching the constrained draw.
    arma::umat edges = make_2d_lattice_edges(
        static_cast<std::size_t>(L_x), static_cast<std::size_t>(L_y),
        /*periodic=*/false, /*eight_nn=*/false);
    arma::sp_mat R_sp = build_graph_laplacian(N, edges);
    arma::mat    R    = arma::mat(R_sp);
    arma::mat    Rplus = arma::pinv(R);              // R^+ on range(R) = 1^⊥
    arma::mat    Cov_true = Rplus / kappa;

    // ---- warmup (direct sampler: not strictly needed, but harmless) -------
    model.step(50);

    // ---- collect draws ----------------------------------------------------
    const int    M = 200000;
    arma::vec    mean_acc(N, arma::fill::zeros);
    arma::mat    cov_acc(N, N, arma::fill::zeros);
    double       max_abs_sum = 0.0;   // worst per-draw |sum(x)| -> constraint

    for (int s = 0; s < M; ++s) {
        model.step(1);
        const auto gc = model.get_current();          // copy (avoids dangling ref)
        const arma::vec& x = gc.at("x");              // key from package get_current()
        max_abs_sum = std::max(max_abs_sum, std::abs(arma::accu(x)));
        mean_acc += x;
        cov_acc  += x * x.t();
    }
    mean_acc /= static_cast<double>(M);
    cov_acc  /= static_cast<double>(M);
    // E[x]≈0 so the empirical second moment ≈ covariance; subtract mean outer
    // product for the unbiased-ish estimate.
    arma::mat Cov_emp = cov_acc - mean_acc * mean_acc.t();

    // ---- compare ----------------------------------------------------------
    const double mean_max   = arma::abs(mean_acc).max();
    const double cov_relerr =
        arma::norm(Cov_emp - Cov_true, "fro") /
        arma::norm(Cov_true, "fro");

    std::printf("GMRFPrior demo: ICAR on %dx%d lattice (N=%zu), kappa=%.1f, "
                "M=%d draws\n", L_x, L_y, N, kappa, M);
    std::printf("  max |sum(x)| over all draws = %.3e   (constraint, want ~0)\n",
                max_abs_sum);
    std::printf("  max |empirical mean|        = %.4f   (want ~0)\n", mean_max);
    std::printf("  Cov relative Frobenius err  = %.4f   (emp vs (1/kappa) R^+)\n",
                cov_relerr);

    // Diagonal spot-check (a couple of marginal variances).
    std::printf("  diag var: node0 emp=%.4f true=%.4f | node5 emp=%.4f "
                "true=%.4f\n",
                Cov_emp(0, 0), Cov_true(0, 0),
                Cov_emp(5, 5), Cov_true(5, 5));

    const bool ok =
        (max_abs_sum < 1e-8) &&     // sum-to-zero is exact per draw
        (mean_max    < 0.02) &&     // Monte-Carlo mean ~ 0
        (cov_relerr  < 0.03);       // covariance matches (1/kappa) R^+

    std::printf("%s\n", ok
        ? "[demo PASS] ICAR draws match prior moments (1/kappa) R^+"
        : "[demo FAIL] sampled moments do not match the ICAR prior");
    return ok ? 0 : 1;
}
#endif
