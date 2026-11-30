// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v3.0 or later
// (GPL-3.0-or-later). See COPYING / LICENSE at the repo root.
// ============================================================================
//  DirichletSparse.cpp
//
//  Sparse Dirichlet model. (s, theta) are sampled together by one
//  joint_nuts_block (sub-params SIMPLEX + POSITIVE): they are tightly coupled
//  through alpha = theta/P, so a single joint NUTS trajectory mixes the
//  dependence directly. The SIMPLEX sub-param is dimension-changing --
//  unconstrained width P-1, natural width P.
//
//  Model (identical to DirichletSparse.cpp)
//  ----------------------------------------
//      y      ~ Multinomial(N, s)                       (P categories)
//      s      ~ Dirichlet(theta/P, ..., theta/P)
//      theta / (theta + P) ~ Beta(0.5, 1)
//
//  JOINT natural-scale log-density over x = [s (P), theta (1)] (each model term
//  exactly ONCE; the shared Dirichlet-prior kernel (theta/P-1)*sum_i log s_i is
//  counted ONCE, NOT once per conditional):
//
//    log p(s, theta | y) =
//        sum_i y_i * log s_i                         # Multinomial likelihood
//      + lgamma(theta) - P*lgamma(theta/P)           # Dirichlet normalizer
//      + (theta/P - 1) * sum_i log s_i               # Dirichlet prior kernel (ONCE)
//      - 0.5*log(theta) - 1.5*log(theta + P)         # Beta(0.5,1) hyperprior
//
//    grad_{s_i}  = (y_i + theta/P - 1) / s_i
//    grad_theta  = psi(theta) - psi(theta/P) + (1/P)*sum_i log s_i
//                  - 0.5/theta - 1.5/(theta + P)
//
//  joint_nuts_block adds the per-slice Jacobians (simplex stick-breaking on s,
//  log on theta) internally; this function stays on the NATURAL scale.
// ============================================================================

// @example:R
//   library(AI4BayesCode)
//   ai4bayescode_example("DirichletSparse")
//   set.seed(2026)
//   s_true <- c(0.50, 0.25, 0.15, 0.05, 0.03, 0.02)  # sparse P=6 simplex
//   N      <- 1000L                                   # multinomial trials (N >> P)
//   y      <- as.numeric(rmultinom(1, N, s_true))     # observed category counts
//   # ---- Parallel chains + convergence diagnosis (default) ----
//   run <- ai4bayescode_run_chains(
//       function(seed) new(DirichletSparse, y, rng_seed = seed, keep_history = TRUE),
//       n_chains = 4, n_burn = 1000, n_keep = 2000)
//   print(ai4bayescode_rhat_summary(run))          # CROSS-chain R-hat / ESS
//   ai4bayescode_diagnose(run$histories[[1]])      # chain 1: summary + plots
//   pred <- predict(run, pool = FALSE)   # predict for all chains
//   pred_chain1 <- pred[[1]]             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m <- new(DirichletSparse, y, rng_seed = 7L, keep_history = TRUE)  # y = y_counts
//   m$step(2500); str(m$get_current())                # s (P-simplex) + theta (>0)
// @example:python
//   import numpy as np, AI4BayesCode
//   rng = np.random.default_rng(2026)
//   s_true = np.array([0.50, 0.25, 0.15, 0.05, 0.03, 0.02])  # sparse P=6 simplex
//   N = 1000                                                 # multinomial trials (N >> P)
//   y = rng.multinomial(N, s_true).astype(float)             # observed category counts
//   Mod = AI4BayesCode.example("DirichletSparse")
//   # ---- Parallel chains + diagnosis (default) ----
//   chains = AI4BayesCode.run_chains(
//       lambda seed: Mod.DirichletSparse(y, rng_seed=seed, keep_history=True),
//       seeds=[101, 202, 303, 404], n_burn=1000, n_keep=2000, n_cores=1)
//   print(AI4BayesCode.rhat_summary(chains))   # CROSS-chain R-hat / ESS
//   AI4BayesCode.diagnose(chains[0]["hist"])   # chain 1: summary + plots
//   pred = AI4BayesCode.predict(chains, pool=False)   # predict for all chains
//   pred_chain1 = pred[0]                             # prediction in the first chain
//   # ---- Advanced: stateful single-chain control ----
//   m = Mod.DirichletSparse(y, rng_seed=7, keep_history=True)  # y = y_counts
//   m.step(2500); print(m.get_current())                     # s (P-simplex) + theta (>0)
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
#include <stdexcept>

using AI4BayesCode::block_context;
using AI4BayesCode::composite_block;
using AI4BayesCode::joint_nuts_block;
using AI4BayesCode::joint_nuts_block_config;
using AI4BayesCode::joint_nuts_sub_param;
using AI4BayesCode::joint_constraint;

namespace constraints = AI4BayesCode::constraints;

namespace {

// ----------------------------------------------------------------------------
//  Joint natural-scale log-density of (s, theta) given y.
//  x = [ s (P entries, simplex), theta (1, positive) ], length P+1.
// ----------------------------------------------------------------------------
double s_theta_joint_log_density(const arma::vec& x,
                                 const block_context& ctx,
                                 arma::vec* grad_nat) {
    const arma::vec& y  = ctx.at("y");          // counts, length P
    const std::size_t P = y.n_elem;
    const double theta  = x[P];
    if (theta <= 0.0) return -std::numeric_limits<double>::infinity();
    const double Pd     = static_cast<double>(P);
    const double alpha  = theta / Pd;

    double sum_log_s = 0.0;
    double like_s    = 0.0;   // sum_i y_i log s_i
    for (std::size_t i = 0; i < P; ++i) {
        const double si = x[i];
        if (si <= 0.0) return -std::numeric_limits<double>::infinity();
        const double ls = std::log(si);
        sum_log_s += ls;
        like_s    += y[i] * ls;
    }

    const double lp =
          like_s                                            // Multinomial likelihood
        + ai4b::lgammafn(theta) - Pd * ai4b::lgammafn(alpha)// Dirichlet normalizer
        + (alpha - 1.0) * sum_log_s                         // Dirichlet prior kernel (ONCE)
        - 0.5 * std::log(theta) - 1.5 * std::log(theta + Pd); // Beta(0.5,1) hyperprior

    if (grad_nat) {
        grad_nat->set_size(P + 1);
        for (std::size_t i = 0; i < P; ++i)
            (*grad_nat)[i] = (y[i] + alpha - 1.0) / x[i];   // d/d s_i
        (*grad_nat)[P] =                                     // d/d theta
              ai4b::digamma(theta) - ai4b::digamma(alpha)
            + sum_log_s / Pd
            - 0.5 / theta - 1.5 / (theta + Pd);
    }
    return lp;
}

} // anonymous namespace

class DirichletSparse : public AI4BayesCode::kernel_control_mixin<DirichletSparse> {
    friend class AI4BayesCode::kernel_control_mixin<DirichletSparse>;
public:
    DirichletSparse(const arma::vec& y_counts,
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
          impl_(std::make_unique<composite_block>("DirichletSparse")),
          keep_history_(keep_history)
    {
        const int P = static_cast<int>(y_counts.n_elem);
        if (P < 2) ai4b::stop("y_counts must have length P >= 2");
        if (arma::any(y_counts < 0.0)) ai4b::stop("y_counts entries must be non-negative");

        const double theta_init = 1.0;
        impl_->data().set("y", y_counts);   // DATA y_counts (shared key "y")

        arma::vec s_init = y_counts + 1.0;
        s_init /= arma::sum(s_init);
        impl_->data().set("s",     s_init);
        impl_->data().set("theta", arma::vec{theta_init});

        // Joint block's dependencies are keyed under the JOINT BLOCK NAME and
        // are only the true external data() inputs (s<->theta are now INTERNAL
        // to the joint block, not data() cross-reads).
        impl_->data().declare_dependencies("s_theta", {"y"});

        // predict edges + viz context keyed by SUB-PARAM name (unchanged).
        impl_->data().declare_predict_edges("s", {"y_rep"});
        impl_->data().declare_context_edges("theta", {"s"});

        impl_->data().set("y_rep", arma::vec(y_counts.n_elem, arma::fill::zeros));
        // The number of trials N = sum(y_counts) of the current counts,
        // computed on every call (never captured): after set_current writes
        // y_counts, y_rep has the new N on both predict_at paths.
        impl_->data().register_stochastic_refresher(
            "y_rep",
            [](const AI4BayesCode::shared_data_t& d,
               std::mt19937_64& rng) {
                const arma::vec& s = d.get("s");
                const int N_total = static_cast<int>(arma::accu(d.get("y")));
                const std::size_t K = s.n_elem;
                // Categorical(s_k / sum(s)) on 0..K-1; E[1{X = k}] = s_k / sum(s)
                std::discrete_distribution<int> cat(s.begin(), s.end());
                arma::vec counts(K, arma::fill::zeros);
                for (int n = 0; n < N_total; ++n)
                    counts[static_cast<std::size_t>(cat(rng))] += 1.0;
                return counts;
            });

        // ---- ONE joint_nuts_block over (s SIMPLEX, theta POSITIVE) -------
        {
            joint_nuts_block_config cfg;
            cfg.name = "s_theta";
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "s", static_cast<std::size_t>(P),
                                      joint_constraint::SIMPLEX });
            cfg.sub_params.push_back(
                joint_nuts_sub_param{ "theta", 1, joint_constraint::POSITIVE });
            // initial_cat is NATURAL-scale: [s_init (P), theta_init].
            arma::vec init_cat(P + 1);
            for (int i = 0; i < P; ++i) init_cat[i] = s_init[i];
            init_cat[P] = theta_init;
            cfg.initial_cat = init_cat;
            cfg.log_density_grad = &s_theta_joint_log_density;
            // s and theta are tightly coupled (alpha = theta/P) + the simplex
            // geometry is the harder slice; give the joint warmup runway.
            cfg.n_warmup_first_call = 600;
            cfg.use_diagonal_metric = true;  // s super-concentrated, theta heavy-tail: very different scales
            impl_->add_child(std::make_unique<joint_nuts_block>(std::move(cfg)));
        }
        // Shared s and theta = the block's natural-scale values (the initial
        // values mapped to the unconstrained scale and back), so a slot frozen
        // before the first step() has after step() the value get_current()
        // reported before it, bit for bit.
        impl_->sync_child(0);

        if (keep_history_) impl_->set_keep_history(true);
    }

    void step() { step(1); }              // no-arg convenience: one sweep
    void step(int n_steps) {
        for (int i = 0; i < n_steps; ++i) impl_->step(rng_);
    }

    AI4BayesCode::state_map get_current() const {
        AI4BayesCode::state_map out;
        out["s"]     = impl_->data().get("s");      // length-P simplex vector
        out["theta"] = impl_->data().get("theta");  // length-1 arma::vec
        return out;
    }

    /// get_current(true): get_current() plus the DATA key y_counts (the counts
    /// last passed to the constructor or to set_current).
    AI4BayesCode::state_map get_current(bool include_data) const {
        AI4BayesCode::state_map out = get_current();
        if (include_data) out["y_counts"] = impl_->data().get("y");   // DATA, constructor name
        return out;
    }

    /// Keys: s, theta (parameters) and y_counts (DATA). A key outside
    /// {s, theta, y_counts} is ignored with one warning. Every key is
    /// validated before anything is written.
    void set_current(const AI4BayesCode::state_map& params) {
        ai4b::warn_ignored_set_current_keys("DirichletSparse::set_current", params,
                                            {"s", "theta",   // parameters
                                             "y_counts"});   // DATA, constructor name
        auto& jblk = dynamic_cast<joint_nuts_block&>(impl_->child(0));
        const std::size_t P = jblk.sub_param_dim("s");
        const auto end      = params.end();
        const auto it_s     = params.find("s");
        const auto it_theta = params.find("theta");
        const auto it_y     = params.find("y_counts");

        // Validate every key; nothing is written before this block ends.
        arma::vec cat_new = jblk.current();    // [s (P), theta]
        if (it_s != end) {
            arma::vec s_new = it_s->second;
            if (s_new.n_elem != P)
                ai4b::stop("DirichletSparse::set_current: s has length %d, expected P = %d",
                           static_cast<int>(s_new.n_elem), static_cast<int>(P));
            for (arma::uword i = 0; i < P; ++i)
                if (!(s_new[i] > 0.0 && std::isfinite(s_new[i])))
                    ai4b::stop("DirichletSparse::set_current: s[%d] = %g, expected a finite value > 0",
                               static_cast<int>(i) + 1, s_new[i]);
            const double ssum = arma::sum(s_new);
            if (std::abs(ssum - 1.0) > 1e-8) s_new /= ssum;   // rescaled onto the simplex
            cat_new.subvec(0, P - 1) = s_new;
        }
        if (it_theta != end) {
            if (it_theta->second.n_elem != 1)
                ai4b::stop("DirichletSparse::set_current: theta has length %d, expected 1",
                           static_cast<int>(it_theta->second.n_elem));
            const double th_new = it_theta->second[0];
            if (!(th_new > 0.0 && std::isfinite(th_new)))
                ai4b::stop("DirichletSparse::set_current: theta = %g, expected a finite value > 0",
                           th_new);
            cat_new[P] = th_new;
        }
        if (it_y != end) {
            const arma::vec& yc = it_y->second;
            if (yc.n_elem != P)
                ai4b::stop("DirichletSparse::set_current: y_counts has length %d; the number of "
                           "categories P = %d is fixed by s, construct a new model to change it",
                           static_cast<int>(yc.n_elem), static_cast<int>(P));
            for (arma::uword i = 0; i < P; ++i)
                if (!(yc[i] >= 0.0 && std::isfinite(yc[i])))
                    ai4b::stop("DirichletSparse::set_current: y_counts[%d] = %g, expected a finite count >= 0",
                               static_cast<int>(i) + 1, yc[i]);
        }

        // Write every copy step() uses.
        if (it_s != end || it_theta != end) {
            // An unchanged value is not reloaded, so set_current(get_current())
            // leaves the block's unconstrained state bit-identical. sync_child
            // writes the block's natural-scale s and theta to the shared keys.
            if (!same_bits_(cat_new, jblk.current())) jblk.set_current(cat_new);
            impl_->sync_child(0);
        }
        // y_counts: the shared key "y" is the context of s_theta and the
        // source of N = sum(y_counts) in the y_rep refresher.
        if (it_y != end) impl_->data().set("y", it_y->second);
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
    AI4BayesCode::history_map predict_at(const AI4BayesCode::state_map& new_data,
            bool last_draw_only) const {
        const bool use_history = keep_history_ && !last_draw_only;
        // No data inputs are declared: every key of new_data is ignored, with
        // one warning.
        ai4b::warn_ignored_predict_keys("DirichletSparse::predict_at", new_data,
                                        impl_->data().valid_predict_inputs());
        AI4BayesCode::history_map out;

        if (!use_history) {
            // One row from the current state; s is installed as the history
            // path installs it per draw.
            block_context replaced;
            replaced["s"] = impl_->data().get("s");
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_))
                out.emplace(kv.first, arma::mat(kv.second.t()));
            return out;
        }

        // History path: s is a joint sub-output keyed by sub-param name "s", a
        // declared predict-DAG source; draw d's s goes in a fresh replaced
        // context and the y_rep refresher draws y_rep ~ Multinomial(N, s_d),
        // N = sum(y_counts), reported as category counts.
        const AI4BayesCode::history_map hist = impl_->get_history();
        const arma::mat& s_hist   = hist.at("s");      // n_draws x P
        const arma::uword n_draws = s_hist.n_rows;
        for (arma::uword d = 0; d < n_draws; ++d) {
            block_context replaced;
            replaced["s"] = s_hist.row(d).t();
            for (const auto& kv : impl_->predict_at(replaced, predict_rng_)) {
                auto it = out.find(kv.first);
                if (it == out.end())
                    it = out.emplace(kv.first, arma::mat(n_draws, kv.second.n_elem)).first;
                it->second.row(d) = kv.second.t();
            }
        }
        return out;
    }

    AI4BayesCode::dag_info      get_dag()     const { return impl_->get_dag(); }
    AI4BayesCode::history_map   get_history() const { return impl_->get_history(); }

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

#ifdef AI4BAYESCODE_RCPP_MODULE
RCPP_MODULE(DirichletSparse_module) {
    Rcpp::class_<DirichletSparse>("DirichletSparse")
        .constructor<arma::vec, int>("Legacy constructor; keep_history defaults to FALSE.")
        .constructor<arma::vec, int, bool>(
            "Joint-NUTS DirichletSparse: (s, theta) in one joint_nuts_block.")
        .method("step", (void (DirichletSparse::*)())    &DirichletSparse::step, "Run one sweep.")
        .method("step", (void (DirichletSparse::*)(int)) &DirichletSparse::step,
                "Run n sweeps (each: one JOINT NUTS update of (s, theta)).")
        AI4BAYESCODE_BIND_GET_CURRENT(DirichletSparse)
        .method("set_current", &DirichletSparse::set_current,
                "set_current(params), params a named list of any subset of: s (parameter; length P, entries > 0, rescaled to sum 1); theta (parameter; one value > 0); y_counts (DATA; length-P category counts, entries >= 0; P is fixed by s, so another length raises; the total sum(y_counts) may change and is the number of trials of y_rep). A key outside {s, theta, y_counts} is ignored with one warning. No read-only keys; no STRUCTURE arguments. set_current does not re-tune NUTS; call readapt_NUTS(n, FALSE, -1L) after a y_counts write to re-tune the step size for the new data.")
        .method("predict_at",
                (AI4BayesCode::history_map (DirichletSparse::*)(const AI4BayesCode::state_map&) const)
                    &DirichletSparse::predict_at,
                "predict_at(new_data): y_rep ~ Multinomial(sum(y_counts), s), one row per stored draw (keep_history = TRUE) or one row from the current s. No data inputs: every key of new_data is ignored with one warning.")
        .method("predict_at",
                (AI4BayesCode::history_map (DirichletSparse::*)(const AI4BayesCode::state_map&, bool) const)
                    &DirichletSparse::predict_at,
                "predict_at(new_data, last_draw_only): TRUE takes the "
                "single-draw path without discarding the history.")
        .method("get_dag",     &DirichletSparse::get_dag)
        .method("get_history", &DirichletSparse::get_history)
        AI4BAYESCODE_BIND_READAPT_NUTS(DirichletSparse)
        AI4BAYESCODE_BIND_KERNEL_CONTROL(DirichletSparse);
}
#endif

#ifdef AI4BAYESCODE_PYBIND_MODULE
#include "AI4BayesCode/pybind_casters.hpp"
PYBIND11_MODULE(DirichletSparse, m) {
    AI4BayesCode::register_ai4bayescode_types(m);
    pybind11::class_<DirichletSparse>(m, "DirichletSparse")
        .def(pybind11::init<arma::vec, int, bool>(),
             pybind11::arg("y_counts"),
             pybind11::arg("rng_seed") = 1,
             pybind11::arg("keep_history") = false)
        .def("step", (void (DirichletSparse::*)())    &DirichletSparse::step, "Run one sweep.")
        .def("step", (void (DirichletSparse::*)(int)) &DirichletSparse::step,    pybind11::arg("n_steps"))
        AI4BAYESCODE_PYBIND_GET_CURRENT(DirichletSparse)
        .def("set_current",  &DirichletSparse::set_current, pybind11::arg("params"))
        .def("predict_at",
             (AI4BayesCode::history_map (DirichletSparse::*)(const AI4BayesCode::state_map&, bool) const)
                 &DirichletSparse::predict_at,
             pybind11::arg("new_data"),
             pybind11::arg("last_draw_only") = false)
        .def("get_dag",      &DirichletSparse::get_dag)
        .def("get_history",  &DirichletSparse::get_history)
        AI4BAYESCODE_PYBIND_READAPT_NUTS(DirichletSparse)
        AI4BAYESCODE_PYBIND_KERNEL_CONTROL(DirichletSparse);
}
#endif

//==============================================================================
//  Standalone FRONTEND-INDEPENDENT demo (active only when NO binding macro is
//  defined). Simulates multinomial counts from a known sparse probability
//  vector s_true, fits via the joint-NUTS block (s SIMPLEX, theta POSITIVE),
//  and checks that the posterior-mean of s recovers s_true. State is read via
//  the full contract get_current() (keys "s", "theta"). PASS is derived from a
//  real computed error vs the truth, never hard-coded.
//==============================================================================
#if !defined(AI4BAYESCODE_RCPP_MODULE) && !defined(AI4BAYESCODE_PYBIND_MODULE)
#include <cstdio>
int main() {
    // Sparse truth: most mass on a few categories.
    const arma::vec s_true = arma::vec{0.50, 0.25, 0.15, 0.05, 0.03, 0.02};
    const std::size_t P = s_true.n_elem;
    const int N = 500;   // multinomial trials

    // Simulate y ~ Multinomial(N, s_true).
    std::mt19937_64 sim_rng(2026);
    // Categorical(s_true_k / sum(s_true)) on 0..P-1; E[1{X = k}] = s_true_k
    std::discrete_distribution<int> cat(s_true.begin(), s_true.end());
    arma::vec y(P, arma::fill::zeros);
    for (int n = 0; n < N; ++n) y[static_cast<std::size_t>(cat(sim_rng))] += 1.0;

    // Fit.
    DirichletSparse model(y, /*rng_seed=*/7, /*keep_history=*/false);
    model.step(800);   // warmup sweeps (block also self-warms n_warmup_first_call)

    arma::vec s_bar(P, arma::fill::zeros);
    double theta_bar = 0.0;
    const int M = 3000;
    for (int it = 0; it < M; ++it) {
        model.step(1);
        const auto gc = model.get_current();          // copy (avoids dangling ref)
        const arma::vec& s_cur     = gc.at("s");
        const arma::vec& theta_cur = gc.at("theta");
        s_bar     += s_cur;
        theta_bar += theta_cur[0];
    }
    s_bar     /= static_cast<double>(M);
    theta_bar /= static_cast<double>(M);

    // Posterior mean of s should recover s_true. Naive frequency baseline = y/N.
    const arma::vec s_freq = y / static_cast<double>(N);
    const double err_post = arma::norm(s_bar  - s_true, 2);
    const double err_freq = arma::norm(s_freq - s_true, 2);

    std::printf("DirichletSparse demo (P=%zu, N=%d):\n", P, N);
    std::printf("  s_true = ");
    for (std::size_t i = 0; i < P; ++i) std::printf("%.3f ", s_true[i]);
    std::printf("\n  s_hat  = ");
    for (std::size_t i = 0; i < P; ++i) std::printf("%.3f ", s_bar[i]);
    std::printf("\n  s_freq = ");
    for (std::size_t i = 0; i < P; ++i) std::printf("%.3f ", s_freq[i]);
    std::printf("\n  L2(post - truth) = %.4f   L2(freq - truth) = %.4f\n",
                err_post, err_freq);
    std::printf("  theta_hat = %.3f\n", theta_bar);

    // PASS criterion: posterior mean is close to truth in an absolute sense AND
    // is at least as good as the naive frequency estimate (within slack).
    const bool ok = (err_post < 0.05) && (err_post <= err_freq + 0.01);
    std::printf("%s\n", ok ? "[demo PASS] joint-NUTS recovers sparse s"
                           : "[demo FAIL]");
    return ok ? 0 : 1;
}
#endif
