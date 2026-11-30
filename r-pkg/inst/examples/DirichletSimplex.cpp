// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  DirichletSimplex.cpp
//
//  Dirichlet model on the probability simplex. theta is sampled by a
//  joint_nuts_block holding a single SIMPLEX sub-param, which keeps NUTS on an
//  unconstrained space of width P-1 while theta itself stays on the simplex.
//
//  Model (identical to DirichletSimplex.cpp)
//  -----------------------------------------
//      theta       ~ Dirichlet(alpha)                  (on the K-simplex)
//      y_i | theta ~ Categorical(theta),   i = 1..N
//
//  (Equivalently, y_counts | theta ~ Multinomial(N, theta).)
//
//  Conjugate posterior:
//      theta | y_counts ~ Dirichlet(alpha + y_counts)
//
//  JOINT natural-scale log-density over theta (length K, simplex):
//
//    log p(theta | y_counts, alpha) = sum_k (alpha_k + y_k - 1) * log(theta_k)
//    grad_k = (alpha_k + y_k - 1) / theta_k
//
//  joint_nuts_block adds the SIMPLEX stick-breaking Jacobian internally;
//  this function operates on the NATURAL simplex scale. Do NOT include
//  Jacobians here.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("DirichletSimplex")
//   set.seed(2026)
//   K <- 4L; N <- 500L                          # 4 categories, 500 obs
//   theta_true <- c(0.50, 0.25, 0.15, 0.10)     # known simplex point
//   cats  <- sample.int(K, N, replace = TRUE, prob = theta_true)
//   y     <- tabulate(cats, nbins = K)          # category counts (length K)
//   alpha <- rep(1, K)                          # flat Dirichlet prior (the default)
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(DirichletSimplex, y, alpha = alpha, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(DirichletSimplex, y, alpha = alpha, rng_seed = 7L, keep_history = TRUE)  # y = y_counts
//   m$step(2500); str(m$get_current())
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(2026)
//   K, N = 4, 500
//   theta_true = np.array([0.50, 0.25, 0.15, 0.10])
//   cats = rng.choice(K, size=N, p=theta_true)
//   y = np.bincount(cats, minlength=K).astype(float)   # category counts
//   alpha = np.ones(K)                                  # flat Dirichlet prior (the default)
//   Mod = AI4BayesCode.example("DirichletSimplex")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.DirichletSimplex(y, alpha=alpha, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.DirichletSimplex(y, alpha=alpha, rng_seed=7, keep_history=True)  # y = y_counts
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

// ============================================================================
//  Joint natural-scale log-density for theta on the simplex.
//
//  theta_cat = [ theta (K entries, simplex) ].
//
//  log p(theta | y_counts, alpha) = sum_k (alpha_k + y_k - 1) * log(theta_k)
//  grad_k = (alpha_k + y_k - 1) / theta_k
//
//  joint_nuts_block adds the SIMPLEX stick-breaking Jacobian internally;
//  this function stays on the NATURAL scale. Do NOT include Jacobians here.
// ============================================================================

namespace {

double dirichlet_joint_log_density(const arma::vec& theta_cat,
                                   const block_context& ctx,
                                   arma::vec* grad_nat) {
    const arma::vec& y     = ctx.at("y");      // counts, length K
    const arma::vec& alpha = ctx.at("alpha");  // prior, length K
    const std::size_t K    = theta_cat.n_elem;

    double lp = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
        const double tk = theta_cat[k];
        if (tk <= 0.0) {
            if (grad_nat) grad_nat->set_size(K);
            return -std::numeric_limits<double>::infinity();
        }
        lp += (alpha[k] + y[k] - 1.0) * std::log(tk);
    }

    if (grad_nat) {
        grad_nat->set_size(K);
        for (std::size_t k = 0; k < K; ++k) {
            (*grad_nat)[k] = (alpha[k] + y[k] - 1.0) / theta_cat[k];
        }
    }
    return lp;
}

} // anonymous namespace

// ============================================================================
//  User-facing class exposed to R.
// ============================================================================

class DirichletSimplex : public AI4BayesCode::kernel_control_mixin<DirichletSimplex> {
    friend class AI4BayesCode::kernel_control_mixin<DirichletSimplex>;
public:
    DirichletSimplex(const arma::vec& y_counts,
                       const arma::vec& alpha = arma::vec(),  // empty: flat prior alpha_k = 1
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
          impl_(std::make_unique<composite_block>("DirichletSimplex")),
          keep_history_(keep_history)
    {
        // alpha empty (the default): the flat prior alpha_k = 1, k = 1..K.
        const arma::vec alpha_use = alpha.n_elem == 0
            ? arma::vec(y_counts.n_elem, arma::fill::ones) : alpha;
        if (y_counts.n_elem != alpha_use.n_elem) {
            ai4b::stop("y_counts and alpha must have the same length K");
        }
        if (y_counts.n_elem < 2) {
            ai4b::stop("simplex requires K >= 2 categories");
        }

        const std::size_t K = y_counts.n_elem;

        // ---- Install fixed data and initial theta --------------------------
        impl_->data().set("y",     y_counts);   // DATA y_counts (shared key "y")
        impl_->data().set("alpha", alpha_use);

        // Start at the prior mean (= uniform when alpha is flat).
        const arma::vec theta_init = alpha_use / arma::sum(alpha_use);
        impl_->data().set("theta", theta_init);

        // ---- Declare the dependency DAG ------------------------------------
        // Joint block's dependencies are keyed under the JOINT BLOCK NAME
        // ("theta_joint"), not the sub-param name "theta". The composite
        // builds the block's context by looking up dependencies under the
        // block name. Data inputs are the true external shared_data entries:
        // y and alpha (theta comes from the block's own concatenated draw).
        impl_->data().declare_dependencies("theta_joint", {"y", "alpha"});

        // ---- Predict DAG: keyed by SUB-PARAM name "theta" (not block name).
        impl_->data().declare_predict_edges("theta", {"y_rep"});

        // ---- Generative-DAG context (VIZ-ONLY; predict_at BFS never reads).
        // alpha -> theta represents theta's Dirichlet prior parent.
        impl_->data().declare_context_edges("alpha", {"theta"});

        impl_->data().set("y_rep", arma::vec(K, arma::fill::zeros));
        // The number of trials N = sum(y_counts) of the current counts,
        // computed on every call (never captured): after set_current writes
        // y_counts, y_rep has the new N.
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d,
               std::mt19937_64& rng) {
                const arma::vec& th = d.get("theta");
                const int N_total = static_cast<int>(arma::accu(d.get("y")));
                const std::size_t Kk = th.n_elem;
                // Categorical(th_k / sum(th)) on 0..Kk-1; E[1{X = k}] = th_k / sum(th)
                std::discrete_distribution<int> cat(th.begin(), th.end());
                arma::vec counts(Kk, arma::fill::zeros);
                for (int n = 0; n < N_total; ++n)
                    counts[static_cast<std::size_t>(cat(rng))] += 1.0;
                return counts;
            });

        // ---- ONE joint_nuts_block over theta (SIMPLEX) --------------------
        {
            joint_nuts_block_config cfg;
            cfg.name = "theta_joint";
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "theta", K, joint_constraint::SIMPLEX });
            // initial_cat is NATURAL-scale: theta_init (K entries, sums to 1).
            cfg.initial_cat = theta_init;
            cfg.log_density_grad = &dirichlet_joint_log_density;
            // Tight-constraint tuning: diagonal mass + extra warmup runway.
            cfg.use_diagonal_metric = true;
            cfg.n_warmup_first_call = 800;
            impl_->add_child(std::make_unique<joint_nuts_block>(std::move(cfg)));
        }
        // Shared theta = the block's natural-scale value (theta_init mapped to
        // the unconstrained scale and back), so a slot frozen before the first
        // step() has after step() the value get_current() reported before it,
        // bit for bit.
        impl_->sync_child(0);

        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["theta"] = impl_->data().get("theta");
        return out;
    }

    /// get_current(true): get_current() plus the DATA key y_counts (the counts
    /// last passed to the constructor or to set_current).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) out["y_counts"] = impl_->data().get("y");   // DATA, constructor name
        return out;
    }

    /// Keys: theta (parameter) and y_counts (DATA). A key outside
    /// {theta, y_counts} is ignored with one warning. Every key is validated
    /// before anything is written.
    void set_current(const AI4BayesCode::state_map& params) {
        ai4b::warn_ignored_set_current_keys("DirichletSimplex::set_current", params,
                                            {"theta",       // parameter
                                             "y_counts"});  // DATA, constructor name
        auto& jblk = dynamic_cast<joint_nuts_block&>(impl_->child(0));
        const std::size_t K = jblk.sub_param_dim("theta");
        const auto end  = params.end();
        const auto it_t = params.find("theta");
        const auto it_y = params.find("y_counts");

        // Validate every key; nothing is written before this block ends.
        if (it_t != end) {
            const arma::vec& th = it_t->second;
            if (th.n_elem != K)
                ai4b::stop("DirichletSimplex::set_current: theta has length %d, expected K = %d",
                           static_cast<int>(th.n_elem), static_cast<int>(K));
            for (arma::uword k = 0; k < K; ++k)
                if (!(th[k] > 0.0 && std::isfinite(th[k])))
                    ai4b::stop("DirichletSimplex::set_current: theta[%d] = %g, expected a finite value > 0",
                               static_cast<int>(k) + 1, th[k]);
            if (std::abs(arma::accu(th) - 1.0) > 1e-6)
                ai4b::stop("DirichletSimplex::set_current: theta sums to %g, expected 1",
                           arma::accu(th));
        }
        if (it_y != end) {
            const arma::vec& yc = it_y->second;
            if (yc.n_elem != K)
                ai4b::stop("DirichletSimplex::set_current: y_counts has length %d; the number of "
                           "categories K = %d is fixed by theta, construct a new model to change it",
                           static_cast<int>(yc.n_elem), static_cast<int>(K));
            for (arma::uword k = 0; k < K; ++k)
                if (!(yc[k] >= 0.0 && std::isfinite(yc[k])))
                    ai4b::stop("DirichletSimplex::set_current: y_counts[%d] = %g, expected a finite count >= 0",
                               static_cast<int>(k) + 1, yc[k]);
        }

        // Write every copy step() uses.
        if (it_t != end) {
            // An unchanged value is not reloaded, so set_current(get_current())
            // leaves the block's unconstrained state bit-identical. sync_child
            // writes the block's natural-scale theta to the shared key.
            if (!same_bits_(it_t->second, jblk.current())) jblk.set_current(it_t->second);
            impl_->sync_child(0);
        }
        // y_counts: the shared key "y" is the context of theta_joint and the
        // source of N = sum(y_counts) in the y_rep refresher.
        if (it_y != end) impl_->data().set("y", it_y->second);
    }

    // Posterior-predictive: y_rep ~ Multinomial(sum(y_counts), theta), with the
    // current y_counts. No data inputs are declared: every key of new_data is
    // ignored, with one warning. Single-draw path -> 1 x K arma::mat; history
    // path -> n_draws x K arma::mat.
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
        ai4b::warn_ignored_predict_keys("DirichletSimplex::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());
        AI4BayesCode::history_map out;

        if (!use_history) {
            // One row from the current state; theta is installed as the
            // history path installs it per draw.
            block_context replaced;
            replaced["theta"] = impl_->data().get("theta");
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History path: theta is a joint sub-output keyed by sub-param name
        // "theta", a declared predict-DAG source; draw d's theta goes in a
        // fresh replaced context.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& th_hist  = hist.at("theta");
        const arma::uword n_draws = th_hist.n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced;
            replaced["theta"] = th_hist.row(d).t();
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_)) {
                auto it = out.find(kv.first);
                if (it == out.end())
                    it = out.emplace(kv.first, arma::mat(n_draws, kv.second.n_elem)).first;
                it->second.row(d) = kv.second.t();
            }
        }
        return out;
    }

    // Full model DAG (gibbs_reads + gibbs_invalidates + predict_edges +
    // data_inputs). See composite_block::get_dag().
    AI4BayesCode::dag_info get_dag() const { return impl_->get_dag(); }

    // ---- History access ----------------------------------------------------
    AI4BayesCode::history_map get_history() const { return impl_->get_history(); }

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
//  Host-language modules (R + Python)
// ============================================================================

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(DirichletSimplex_module) {
    Rcpp::class_<DirichletSimplex>("DirichletSimplex")
        .constructor<arma::vec, arma::vec, int>(
            "Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::vec, arma::vec, int, bool>(
            "Joint-NUTS DirichletSimplex: theta on K-simplex in one "
            "joint_nuts_block. Construct with category counts y_counts (length K), "
            "Dirichlet prior alpha (length K; default empty = flat prior, alpha_k = 1), "
            "RNG seed (0 = random), "
            "and keep_history (record every draw; default FALSE).")
        .method("step", (void (DirichletSimplex::*)())    &DirichletSimplex::step, "Run one sweep.")
        .method("step", (void (DirichletSimplex::*)(int)) &DirichletSimplex::step, "Run n sweeps.")
        AI4BAYESCODE_BIND_GET_CURRENT(DirichletSimplex)
        .method("set_current",  &DirichletSimplex::set_current,
                "set_current(params), params a named list of any subset of: theta (parameter; length K, entries > 0 summing to 1); y_counts (DATA; length-K category counts, entries >= 0; K is fixed by theta, so another length raises; the total sum(y_counts) may change and is the number of trials of y_rep). A key outside {theta, y_counts} is ignored with one warning. No read-only keys; no STRUCTURE arguments (alpha is a setting fixed at construction). set_current does not re-tune NUTS; call readapt_NUTS(n, FALSE, -1L) after a y_counts write to re-tune the step size for the new data.")
        .method("predict_at",
                (AI4BayesCode::history_map (DirichletSimplex::*)(const AI4BayesCode::state_map&) const)
                    &DirichletSimplex::predict_at,
                "predict_at(new_data): y_rep ~ Multinomial(sum(y_counts), theta), one row per stored draw (keep_history = TRUE) or one row from the current theta. No data inputs: every key of new_data is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (DirichletSimplex::*)(const AI4BayesCode::state_map&, bool) const)
                    &DirichletSimplex::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",      &DirichletSimplex::get_dag)
        .method("get_history",  &DirichletSimplex::get_history)
        AI4BAYESCODE_BIND_READAPT_NUTS(DirichletSimplex)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(DirichletSimplex);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(DirichletSimplex, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<DirichletSimplex>(m, "DirichletSimplex")
        .def(pybind11::init<arma::vec, arma::vec, int, bool>(),
             pybind11::arg("y_counts"), pybind11::arg("alpha") = arma::vec(),
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false,
             "Joint-NUTS Dirichlet(alpha) prior on the simplex with multinomial "
             "likelihood. Uses joint_nuts_block on stick-breaking unconstraining. "
             "alpha empty (the default): flat prior, alpha_k = 1.")
        .def("step", (void (DirichletSimplex::*)())    &DirichletSimplex::step, "Run one sweep.")
        .def("step", (void (DirichletSimplex::*)(int)) &DirichletSimplex::step,        pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(DirichletSimplex)
        .def("set_current",  &DirichletSimplex::set_current, pybind11::arg("params"))
        .def("predict_at",
             (AI4BayesCode::history_map (DirichletSimplex::*)(const AI4BayesCode::state_map&, bool) const)
                 &DirichletSimplex::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",      &DirichletSimplex::get_dag)
        .def("get_history",  &DirichletSimplex::get_history)
        AI4BAYESCODE_PYBIND_READAPT_NUTS(DirichletSimplex)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(DirichletSimplex);
}
#endif

// ============================================================================
//  Standalone demo (frontend-independent)
//
//  Simulate N categorical draws from a known theta_true on the K-simplex, fit
//  the joint_nuts_block, and check that the posterior mean of theta recovers
//  the EXACT conjugate Dirichlet posterior mean:
//
//      theta | y_counts ~ Dirichlet(alpha + y_counts)
//      E[theta_k | y]   = (alpha_k + y_k) / sum_j(alpha_j + y_j)
//
//  We compare the sampled posterior mean against this closed form (the exact
//  truth for this model) and, as a sanity floor, against theta_true.
// ============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
int main() {
    const std::size_t K = 4;
    const int         N = 500;   // number of categorical observations

    // Known truth on the simplex.
    arma::vec theta_true = { 0.50, 0.25, 0.15, 0.10 };

    // Simulate category counts y ~ Multinomial(N, theta_true).
    std::mt19937_64 sim_rng(123);
    // Categorical(theta_true_k / sum(theta_true)) on 0..K-1; E[1{X = k}] = theta_true_k
    std::discrete_distribution<int> cat(theta_true.begin(), theta_true.end());
    arma::vec y_counts(K, arma::fill::zeros);
    for (int n = 0; n < N; ++n)
        y_counts[static_cast<std::size_t>(cat(sim_rng))] += 1.0;

    // Flat Dirichlet prior (alpha = 1).
    arma::vec alpha(K, arma::fill::ones);

    // Closed-form conjugate posterior mean = the exact target.
    arma::vec post_mean_exact = (alpha + y_counts) / arma::sum(alpha + y_counts);

    // Fit with the joint_nuts_block sampler.
    DirichletSimplex model(y_counts, alpha, /*rng_seed=*/7, /*keep_history=*/false);
    model.step(500);   // extra warmup beyond the block's own runway

    arma::vec theta_bar(K, arma::fill::zeros);
    const int M = 3000;
    for (int s = 0; s < M; ++s) {
        model.step(1);
        const auto cur = model.get_current();
        theta_bar += cur.at("theta");
    }
    theta_bar /= static_cast<double>(M);

    // Compare sampled posterior mean to the exact conjugate posterior mean.
    double max_err_post = 0.0, max_err_true = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
        max_err_post = std::max(max_err_post,
                                std::abs(theta_bar[k] - post_mean_exact[k]));
        max_err_true = std::max(max_err_true,
                                std::abs(theta_bar[k] - theta_true[k]));
    }

    std::printf("DirichletSimplex demo (K=%zu, N=%d):\n", K, N);
    std::printf("  %-10s %-10s %-12s %-10s\n",
                "k", "truth", "post_exact", "sampled");
    for (std::size_t k = 0; k < K; ++k)
        std::printf("  %-10zu %-10.4f %-12.4f %-10.4f\n",
                    k, theta_true[k], post_mean_exact[k], theta_bar[k]);
    std::printf("  max|sampled - post_exact| = %.4f\n", max_err_post);
    std::printf("  max|sampled - truth|      = %.4f\n", max_err_true);

    // The sampler must match the EXACT conjugate posterior mean closely; the
    // looser truth check is a secondary sanity floor.
    const bool ok = (max_err_post < 0.02) && (max_err_true < 0.05);
    std::printf("%s\n",
                ok ? "[demo PASS] joint-NUTS recovers Dirichlet posterior mean"
                   : "[demo FAIL] posterior mean off");
    return ok ? 0 : 1;
}
#endif
