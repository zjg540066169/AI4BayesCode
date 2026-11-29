/*================================================================================
 *  AI4BayesCode: stateful modular Bayesian sampler for composable Gibbs samplers
 *  Copyright (C) 2026 AI4BayesCode.
 *  Licensed under the GNU General Public License v2.0 or later
 *  (GPL-2.0-or-later). See COPYING / LICENSE at the repo root.
 *================================================================================
 *
 *  vi_block.hpp  --  abstract base class for variational-inference blocks.
 *
 *  See system_design.md §18 for the full VI architectural backing.
 *  Two concrete subclasses ship in v1:
 *    - mean_field_gaussian_vi_block  (primary; q = prod_i N(mu_i, sigma_i^2))
 *    - full_rank_gaussian_vi_block   (opt-in; q = N(mu, LL^T))
 *
 *  KEY CONTRACT differences from a generic block_sampler (§18.3):
 *
 *  - engine_kind() returns engine_kind_t::VI. composite_block uses this
 *    to route post-step writes through current_sample(rng), preserving
 *    the VI block's uncertainty for any MCMC sibling that reads it in
 *    hybrid mode.
 *
 *  - step(rng) runs ONE RAABBVI optimizer step (Welandawe 2022),
 *    NOT a sampling step. The rng is used inside step() for the
 *    reparameterization draw eps ~ N(0, I).
 *
 *  - current() returns the q-mean E_q[theta] = constrain(mu) — a
 *    deterministic point estimate. R-level get_current() returns this
 *    for VI children.
 *
 *  - current_sample(rng) is the NEW method specific to vi_block.
 *    It draws eta ~ q(eta; lambda), then theta = constrain(eta), and
 *    returns theta. composite_block calls this (via the rng overload
 *    of current_named_outputs) after each step() to seed shared_data
 *    with a fresh q-sample.
 *
 *  - set_current(mu) overwrites the variational mean ONLY; log_sd is
 *    left intact. To overwrite both, call
 *    set_variational_state(mu, log_sd) directly. A load of values
 *    other than the current ones starts a new iterate-averaging epoch
 *    at the loaded values (the step size and epoch count are kept).
 *    In a converged block a load replaces q (current_sample draws from
 *    the loaded q) and step() stays a no-op; final_khat and
 *    current_elbo() keep the values computed before the load.
 *
 *  - get_history() (via the Tier A wrapper) returns per-step
 *    (elbo, mu, log_sd, gamma, epoch) PLUS a scalar final_khat filled
 *    at SKL termination. NOT posterior draws — q is changing during
 *    optimization, so iterates are NOT samples from the same
 *    distribution. See vi_history_t below.
 *
 *  HYBRID-CORRECTNESS INVARIANT
 *  ----------------------------
 *  In hybrid mode (composite has a mix of MCMC and VI children), the
 *  post-step write of a VI child's value into shared_data must be a
 *  q-SAMPLE (current_sample(rng)), NEVER the q-mean (current()).
 *  Writing q-mean silently underestimates the downstream MCMC
 *  sibling's posterior variance — the MCMC block conditions on a
 *  point estimate of the VI'd parameter instead of integrating over
 *  q. See system_design.md §18.4.
 *
 *  This invariant is enforced by overriding current_named_outputs(rng)
 *  here to route through current_sample(rng); composite_block always
 *  calls the rng overload during step(). Subclasses that override
 *  current_named_outputs(rng) themselves MUST preserve the q-sample
 *  semantics — see Check #21(b) in validator.md.
 *================================================================================*/

#ifndef AI4BAYESCODE_VI_BLOCK_HPP
#define AI4BAYESCODE_VI_BLOCK_HPP

#include "block_sampler.hpp"

#include <cmath>     // std::isnan
#include <cstring>   // std::memcmp
#include <limits>    // std::numeric_limits
#include <random>
#include <string>
#include <vector>

#ifndef MCMC_USE_RCPP_ARMADILLO
# include <armadillo>
#else
# include <RcppArmadillo.h>
#endif

namespace AI4BayesCode {

namespace detail {

/// True if a and b have the same length and the same bytes.
inline bool vi_same_bytes(const arma::vec& a, const arma::vec& b) {
    return a.n_elem == b.n_elem &&
           (a.n_elem == 0 ||
            std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0);
}

/// set_context of the VI blocks: sets dst to the entries of ctx named in
/// keys, writing into dst's existing storage (no reallocation when a length
/// is unchanged) and erasing the keys absent from ctx. With skip_equal, an
/// entry whose bytes already match is not rewritten. Returns true if dst
/// changed.
inline bool vi_copy_dependencies(const std::vector<std::string>& keys,
                                 const block_context& ctx,
                                 block_context& dst, bool skip_equal) {
    bool changed = false;
    for (const auto& key : keys) {
        const auto it = ctx.find(key);
        const auto jt = dst.find(key);
        if (it == ctx.end()) {
            if (jt != dst.end()) { dst.erase(jt); changed = true; }
        } else if (jt == dst.end()) {
            dst.emplace(key, it->second);
            changed = true;
        } else if (!(skip_equal && vi_same_bytes(jt->second, it->second))) {
            jt->second = it->second;
            changed = true;
        }
    }
    return changed;
}

} // namespace detail

/**
 * @brief Per-step VI optimization-history record.
 *
 * One entry per optimizer step when keep_history is enabled.
 * final_khat is filled (only at the SKL-termination step) with the
 * joint PSIS-k̂ computed from S samples drawn from q at the
 * converged lambda. Used by validator Layer-3 R2-VI (Check #23).
 * NaN before termination.
 *
 * Fields:
 *   elbo[t]    -- ELBO at step t (negative free energy)
 *   mu[t]      -- variational mean at step t (length K, unconstrained scale)
 *   log_sd[t]  -- variational log standard deviation at step t
 *                 (length K for mean-field; vec_lower(L) for full-rank
 *                  packed with log-diag at the diagonal positions)
 *   gamma[t]   -- avgAdam learning rate at step t
 *   epoch[t]   -- which fixed-gamma epoch step t belongs to
 *                 (RAABBVI shrinks gamma between epochs; this tracks
 *                  which iterate-averaging window the step falls in)
 *   final_khat -- joint PSIS-k̂ at the SKL-termination step; NaN
 *                 until terminate fires
 *
 * NOTE: this history is NOT a posterior draw. q is changing as the
 * optimizer iterates. Iterates are samples from a SEQUENCE of
 * distributions, not from one fixed distribution; concatenating them
 * is not a valid Monte Carlo sample. For posterior expectations,
 * use predict_at + current_sample at the CONVERGED lambda (and
 * PSIS-reweight per Dhaka 2021).
 */
struct vi_history_t {
    std::vector<double>    elbo;
    std::vector<arma::vec> mu;
    std::vector<arma::vec> log_sd;
    std::vector<double>    gamma;
    std::vector<int>       epoch;
    double                 final_khat = std::numeric_limits<double>::quiet_NaN();
};

/**
 * @brief Abstract base class for variational-inference blocks.
 *
 * v1 ships two concrete subclasses (Phase 3, Phase 4):
 *   - mean_field_gaussian_vi_block  -- primary; q = prod_i N(mu_i, sigma_i^2)
 *   - full_rank_gaussian_vi_block   -- opt-in;  q = N(mu, LL^T)
 *
 * Both maintain variational parameters on the UNCONSTRAINED scale
 * (eta = constraints::unconstrain(theta)) and reconstruct theta via
 * constraints::constrain in current() and current_sample(). The
 * user's log-density lambda is identical to what nuts_block expects:
 * natural-scale log p, natural-scale gradient, with no hand-written
 * Jacobian (constraints::*::wrap handles |J|).
 *
 * Composite_block uses engine_kind() == VI to write q-samples (not
 * q-means) into shared_data after each step. The mechanism is the
 * overridden current_named_outputs(std::mt19937_64&) below, which
 * routes through current_sample(rng). The hybrid-correctness
 * invariant is enforced at this single location.
 */
class vi_block : public block_sampler {
public:
    // ---- engine_kind override --------------------------------------------

    /**
     * VI blocks announce themselves as VI engine. composite_block uses
     * this for dispatch decisions (currently informational —
     * current_named_outputs(rng) is the actual hot-path dispatch).
     */
    engine_kind_t engine_kind() const noexcept override {
        return engine_kind_t::VI;
    }

    // Kernel-control freeze BLACKLIST (families.md): Sec.18.4
    // invariant -- the composite writes current_sample(rng) (a fresh
    // q-draw) to shared_data each step, NOT current() (q-mean). Freezing
    // a VI block (skipping step()) means shared_data keeps ONE q-sample
    // forever, so MCMC siblings in hybrid mode condition on a fixed draw
    // and silently underestimate posterior variance. Reject upfront.
    bool supports_freeze() const noexcept override { return false; }
    std::string freeze_not_supported_reason() const override {
        return "freezing VI blocks not supported: a frozen VI block "
               "would hand the same single draw to every other sampler, "
               "biasing their results.";
    }

    // ---- VI-specific public interface ------------------------------------

    /**
     * Draw theta ~ q. composite_block calls this (via the rng overload
     * of current_named_outputs) after each step() to write a fresh
     * q-sample into shared_data.
     *
     * Implementation contract:
     *   - MUST NOT mutate the block's variational parameters or
     *     optimizer state. const-correct on purpose.
     *   - MAY advance @p rng (that is the only side effect).
     *   - Returns the NATURAL-scale theta (post-constrain), the same
     *     scale as current().
     *
     * For mean-field: draw eps ~ N(0, I); eta = mu + sigma * eps;
     *                 theta = constrain(eta).
     * For full-rank:  draw eps ~ N(0, I); eta = mu + L * eps;
     *                 theta = constrain(eta).
     */
    virtual arma::vec current_sample(std::mt19937_64& rng) const = 0;

    /**
     * Current variational log standard deviation (mean-field) or
     * a packed representation of the lower-triangular Cholesky factor
     * (full-rank). Used for diagnostics, R-level get_history() shape,
     * and any PSIS computation that needs to evaluate log q(eta).
     *
     * The exact shape is subclass-specific:
     *   - mean-field: arma::vec of length K (log sigma per coordinate)
     *   - full-rank:  arma::vec of length K(K+1)/2 packing the lower
     *                 triangle of L (log diagonal at the diagonal
     *                 positions; raw entries off-diagonal). The exact
     *                 packing layout is documented in the full-rank
     *                 block's header.
     */
    virtual arma::vec get_log_sd() const = 0;

    /**
     * Overwrite both variational mean AND log_sd at once. Tier A
     * dispatcher uses this when the user passes
     * list(<param>_mean = mu, <param>_log_sd = log_sd) to set_current.
     *
     * Dimensions must match the block's K (mean-field: log_sd is
     * length K; full-rank: log_sd is length K(K+1)/2). Mismatch
     * triggers an exception (subclass-specific message).
     */
    virtual void set_variational_state(const arma::vec& mu,
                                       const arma::vec& log_sd) = 0;

    /**
     * Last computed ELBO value (Welandawe 2022 §3). NaN before the
     * first step() call. Updated EVERY step() so users can monitor
     * convergence via current_elbo() in real time.
     */
    virtual double current_elbo() const = 0;

    /**
     * Full per-step optimization history. Empty when keep_history is
     * false; populated on every step() call when true. The final_khat
     * field is filled (once, at the SKL-termination step) by step()
     * itself; subclasses must compute joint PSIS-k̂ over S samples at
     * the converged lambda. See vi_optimizer.hpp / psis_diagnostic.hpp
     * for the helper utilities.
     */
    virtual const vi_history_t& vi_history() const = 0;

    // ---- override of current_named_outputs(rng) --------------------------

    /**
     * Override of the rng-aware variant. VI blocks write a q-SAMPLE
     * (not the q-mean) into shared_data after each step(). This is THE
     * hybrid-correctness invariant (system_design.md §18.4): an MCMC
     * sibling that reads this block's key during its own sweep must
     * see a fresh draw, not a point estimate.
     *
     * The rng-less variant (inherited default) still returns the
     * q-mean — kept for defensive use by code paths that haven't been
     * updated to call the rng-aware overload.
     */
    state_map current_named_outputs(std::mt19937_64& rng) const override {
        const std::string& nm = name();
        if (nm.empty()) return {};
        state_map out;
        arma::vec draw = current_sample(rng);
        // Record the draw the composite is about to publish. This -- not the
        // optimizer's mu path -- is what every sibling block conditioned on
        // this sweep, so it is the only series that can be lined up with
        // their draws. Subclasses emit it under the block's bare name in
        // get_history(); the mu / ELBO trajectory stays under
        // "<name>__vi_history", where vi_history_t's own note explains why it
        // is not a posterior sample.
        if (keep_history_) q_draw_hist_.push_back(draw);
        // The value stored in the composite's shared_data for this key until
        // the next step; record_held_history() appends it while no row is
        // stored or held.
        last_published_ = draw;
        out.emplace(nm, std::move(draw));
        return out;
    }

    /// The per-sweep q-draws handed to the composite, in sweep order.
    /// Empty unless keep_history is on.
    const std::vector<arma::vec>& q_draw_history() const noexcept {
        return q_draw_hist_;
    }

    // ---- history bookkeeping ---------------------------------------------

    /**
     * A frozen child is stepped over, so nothing appends to its buffers --
     * but the composite still takes one sweep, and predict_at() compares
     * history sizes across children. Repeat the last row so a frozen VI
     * child stays aligned with its siblings.
     *
     * Both buffers have to advance: q_draw_hist_ (the per-sweep draw the
     * composite published) and the vi_history_t trajectory. While a buffer
     * is empty after clear_history(), record_held_history() appends the row
     * that was last in that buffer before the call (held_q_draw_,
     * held_row_), which is the row it appends in a run without the call.
     * When a buffer has neither a stored nor a held row (the block was held
     * from before its first recorded sweep), the row comes from the current
     * state: the q-draw the composite last published for this block, or,
     * before any, the value add_child() seeded (current_named_outputs()),
     * and the trajectory row push_state_row_() appends. This case occurs in
     * the same state in a run with clear_history() and in the same run
     * without it.
     */
    void record_held_history() override {
        if (!keep_history_) return;
        if (!q_draw_hist_.empty()) q_draw_hist_.push_back(q_draw_hist_.back());
        else if (!held_q_draw_.is_empty()) q_draw_hist_.push_back(held_q_draw_);
        else q_draw_hist_.push_back(published_value_());
        if (vi_history_t* h = vi_history_buffer()) {
            const vi_history_t& src = h->elbo.empty() ? held_row_ : *h;
            if (src.elbo.empty()) {
                push_state_row_(*h);
            } else {
                h->elbo.push_back(src.elbo.back());
                if (!src.mu.empty())     h->mu.push_back(src.mu.back());
                if (!src.log_sd.empty()) h->log_sd.push_back(src.log_sd.back());
                if (!src.gamma.empty())  h->gamma.push_back(src.gamma.back());
                if (!src.epoch.empty())  h->epoch.push_back(src.epoch.back());
            }
        }
    }

    /**
     * Discards the stored rows: the q-draws and the vi_history_t trajectory.
     * final_khat is kept: terminate_() computes it once, from the converged
     * q, so it is not a per-sweep row, and in a run without the call the
     * history recorded after this point also contains it. The last row of
     * each buffer is kept for record_held_history().
     */
    void clear_history() override {
        if (!q_draw_hist_.empty()) held_q_draw_ = q_draw_hist_.back();
        q_draw_hist_.clear();
        if (vi_history_t* h = vi_history_buffer()) {
            if (!h->elbo.empty()) {
                held_row_ = vi_history_t{};
                held_row_.elbo.push_back(h->elbo.back());
                if (!h->mu.empty())     held_row_.mu.push_back(h->mu.back());
                if (!h->log_sd.empty()) held_row_.log_sd.push_back(h->log_sd.back());
                if (!h->gamma.empty())  held_row_.gamma.push_back(h->gamma.back());
                if (!h->epoch.empty())  held_row_.epoch.push_back(h->epoch.back());
            }
            const double khat = h->final_khat;
            *h = vi_history_t{};
            h->final_khat = khat;
        }
    }

protected:
    /**
     * The subclass's own vi_history_t, so the base class can hold a row for
     * a frozen block. Returning nullptr (the default, for a subclass that
     * keeps no trajectory) leaves record_held_history() to advance the
     * q-draw buffer alone.
     */
    virtual vi_history_t* vi_history_buffer() { return nullptr; }

    /**
     * Appends to h one trajectory row from the current state (ELBO, mean,
     * log-sd or its packing, gamma, epoch): the row a converged block appends
     * per sweep. record_held_history() calls it when there is no stored or
     * held row to repeat. The default (a subclass that stores no trajectory)
     * appends nothing.
     */
    virtual void push_state_row_(vi_history_t& /*h*/) const {}

    /// Filled by current_named_outputs(rng); mutable because that method is
    /// const by the block_sampler contract while still being the one place
    /// the published draw exists.
    mutable std::vector<arma::vec> q_draw_hist_;

private:
    /// The value stored in the composite's shared_data for this block: the
    /// last q-draw it published, or the value add_child() seeded before any
    /// (the no-rng current_named_outputs(), called through the base class so
    /// that a subclass override applies).
    arma::vec published_value_() const {
        if (!last_published_.is_empty()) return last_published_;
        const block_sampler& base = *this;
        const state_map seeded = base.current_named_outputs();
        const auto it = seeded.find(name());
        return it != seeded.end() ? it->second : current();
    }

    /// The last q-draw and the last trajectory row that clear_history()
    /// removed; record_held_history() appends them while the buffers are
    /// empty.
    arma::vec    held_q_draw_;
    vi_history_t held_row_;
    /// The last draw current_named_outputs(rng) returned, whether or not
    /// keep_history is on; mutable for the same reason as q_draw_hist_.
    mutable arma::vec last_published_;
};

} // namespace AI4BayesCode

#endif // AI4BAYESCODE_VI_BLOCK_HPP
