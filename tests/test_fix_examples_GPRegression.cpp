// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v2.0 or later.
// ============================================================================
//  test_fix_examples_GPRegression.cpp
//
//  examples/GPRegression.cpp: the derived keys K_matrix, L_chol and f_fit
//  (invalidated under the block name "hyper") and the K_matrix refresher.
//    C1  after one sweep and set_current of amplitude, lengthscale and
//        sigma, K_matrix equals the squared-exponential kernel
//        amp^2 exp(-|x_i - x_j|^2 / (2 ell^2)) at the loaded values, L_chol
//        is the Cholesky factor of K + (sigma^2 + 1e-8) I and f_fit equals
//        K (K + (sigma^2 + 1e-8) I)^-1 y (relative tolerance 1e-10);
//    C2  after one sweep, set_current(amplitude = 1e200) and
//        set_current(amplitude = +Inf), at which K + (sigma^2 + jitter) I has
//        no Cholesky factor: either the call throws and leaves every shared
//        value and the joint block's current value unchanged (bit for bit),
//        or K_matrix, L_chol and f_fit are the values at the loaded
//        hyperparameters (as in C1);
//    C3  the same for set_current(sigma = 1e200), at which the solve for
//        f_fit fails;
//    C4  a model moved into another object (move construction; the
//        moved-from source is not destroyed) gives the same draws over 3
//        sweeps as a twin with the same seed that is not moved;
//    C5  set_current with an empty amplitude, lengthscale or sigma throws and
//        leaves get_current() unchanged;
//    C6  set_current of the DATA X and y with the same N: get_current(true)
//        returns them, and X_sqdist, K_matrix, L_chol and f_fit are the
//        values at the new X and y (as in C1), also after step(1);
//    C7  set_current of X alone with a new N (30): step() and predict_at
//        throw an error naming X and y; then y with that N gives the derived
//        keys at the new data, a history of 1 row and 2 rows after step(2);
//        y with a length other than the rows of X throws;
//    C8  set_current and predict_at (both arities) with an unknown key
//        ignore it with one warning that names it; set_current(get_current())
//        gives no warning, the same get_current(true) and the same history.
// ============================================================================
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>
#if defined(_WIN32)
#  include <io.h>
#  define GPR_DUP   _dup
#  define GPR_DUP2  _dup2
#  define GPR_CLOSE _close
#  define GPR_FILENO _fileno
#else
#  include <unistd.h>
#  define GPR_DUP   dup
#  define GPR_DUP2  dup2
#  define GPR_CLOSE close
#  define GPR_FILENO fileno
#endif

#include "AI4BayesCode/composite_block.hpp"

#define main gp_regression_demo_main
#include "../examples/GPRegression.cpp"
#undef main

// An explicit instantiation may name a private member: this gives the test
// read access to the wrapper's composite_block.
template <typename Tag, typename Tag::type Member>
struct expose_member {
    friend typename Tag::type member_of(Tag) { return Member; }
};
struct impl_tag {
    using type = std::unique_ptr<AI4BayesCode::composite_block> GPRegression::*;
    friend type member_of(impl_tag);
};
template struct expose_member<impl_tag, &GPRegression::impl_>;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

bool same_bits(const arma::vec& a, const arma::vec& b) {
    return a.n_elem == b.n_elem &&
           std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0;
}

// The lines that start with "warning:" among the lines that f writes to
// stderr (file descriptor 2) while it runs; ai4b::warning writes one such
// line per warning in a build without R and Python. f must not throw.
// captured is false when no file for stderr could be opened (std::tmpfile,
// else a file in %TEMP% on Windows); the warning count is then not checked.
struct stderr_lines {
    bool captured = false;
    std::vector<std::string> lines;
};
template <class F>
stderr_lines warnings_of(F&& f) {
    stderr_lines out;
    std::fflush(stderr);
    std::string path;
    std::FILE* tmp = std::tmpfile();
#if defined(_WIN32)
    if (!tmp) {
        const char* dir = std::getenv("TEMP");
        if (dir) {
            static int k = 0;
            path = std::string(dir) + "\\GPR_stderr_" + std::to_string(++k) + ".txt";
            tmp = std::fopen(path.c_str(), "w+b");
        }
    }
#endif
    const int saved = tmp ? GPR_DUP(GPR_FILENO(stderr)) : -1;
    if (saved < 0) {
        if (tmp) std::fclose(tmp);
        if (!path.empty()) std::remove(path.c_str());
        f();
        return out;
    }
    GPR_DUP2(GPR_FILENO(tmp), GPR_FILENO(stderr));
    f();
    std::fflush(stderr);
    GPR_DUP2(saved, GPR_FILENO(stderr));
    GPR_CLOSE(saved);
    out.captured = true;
    std::rewind(tmp);
    std::string text;
    char buf[512];
    std::size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), tmp)) > 0) text.append(buf, n);
    std::fclose(tmp);
    if (!path.empty()) std::remove(path.c_str());
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        const std::string line = text.substr(pos, eol - pos);
        if (line.rfind("warning:", 0) == 0) out.lines.push_back(line);
        pos = eol + 1;
    }
    return out;
}

// Exactly one warning, which names 'key' (true when stderr was not captured).
bool one_warning_naming(const stderr_lines& w, const std::string& key) {
    return !w.captured ||
           (w.lines.size() == 1 && w.lines[0].find("'" + key + "'") != std::string::npos);
}

// No warning (true when stderr was not captured).
bool no_warning(const stderr_lines& w) { return !w.captured || w.lines.empty(); }

// The count, or "?" when stderr was not captured, and the first warning.
std::string describe(const stderr_lines& w) {
    if (!w.captured) return "? warning(s) (stderr not captured)";
    std::string s = std::to_string(w.lines.size()) + " warning(s)";
    if (!w.lines.empty()) s += ": " + w.lines[0];
    return s;
}

double max_rel(const arma::vec& a, const arma::vec& b) {
    if (a.n_elem != b.n_elem) return INFINITY;
    double e = 0.0;
    for (std::size_t i = 0; i < a.n_elem; ++i)
        e = std::max(e, std::abs(a[i] - b[i]) / std::max(1.0, std::abs(b[i])));
    return e;
}

// K_matrix, L_chol and f_fit of the model equal the values at (amp, ell,
// sig) within relative tolerance 1e-10; false when a reference value cannot be
// computed.
bool derived_at(const AI4BayesCode::shared_data_t& d, const arma::mat& X,
                const arma::vec& y, double amp, double ell, double sig) {
    const std::size_t N = X.n_rows;
    arma::mat K(N, N);
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j) {
            const double r = X(i, 0) - X(j, 0);
            K(i, j) = amp * amp * std::exp(-0.5 * r * r / (ell * ell));
        }
    arma::mat Ky = K;
    Ky.diag() += sig * sig + 1e-8;
    arma::mat L;
    if (!K.is_finite() || !arma::chol(L, Ky, "lower")) return false;
    arma::vec fm;
    if (!arma::solve(fm, Ky, y)) return false;
    fm = K * fm;
    return max_rel(d.get("K_matrix"), arma::vectorise(K)) <= 1e-10 &&
           max_rel(d.get("L_chol"), arma::vectorise(L)) <= 1e-10 &&
           max_rel(d.get("f_fit"), fm) <= 1e-10;
}

}  // namespace

int main() {
    // Unbuffered, so the lines printed before a crash of a moved model reach
    // the log.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== test_fix_examples_GPRegression ===\n");
    const std::size_t N = 40;
    std::mt19937_64 g(73u);
    std::normal_distribution<double> nd(0.0, 1.0);
    arma::mat X(N, 1);
    arma::vec y(N);
    for (std::size_t i = 0; i < N; ++i) {
        X(i, 0) = -3.0 + 6.0 * static_cast<double>(i) / (N - 1.0);
        y[i] = std::sin(X(i, 0)) + 0.2 * nd(g);
    }

    GPRegression m(X, y, 7, false);
    m.step(1);
    AI4BayesCode::state_map s;
    s["amplitude"] = arma::vec{1.7}; s["lengthscale"] = arma::vec{0.6}; s["sigma"] = arma::vec{0.3};
    m.set_current(s);
    const auto& d = (m.*member_of(impl_tag{}))->data();
    arma::mat K(N, N);
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j) {
            const double r = X(i, 0) - X(j, 0);
            K(i, j) = 1.7 * 1.7 * std::exp(-0.5 * r * r / (0.6 * 0.6));
        }
    arma::mat Ky = K;
    Ky.diag() += 0.3 * 0.3 + 1e-8;
    const arma::mat L = arma::chol(Ky, "lower");
    const arma::vec fm = K * arma::solve(Ky, y);
    const double eK = max_rel(d.get("K_matrix"), arma::vectorise(K));
    const double eL = max_rel(d.get("L_chol"), arma::vectorise(L));
    const double eF = max_rel(d.get("f_fit"), fm);
    std::printf("C1 set_current: max rel error K_matrix %.3g, L_chol %.3g, f_fit %.3g\n", eK, eL, eF);
    check(eK <= 1e-10 && eL <= 1e-10 && eF <= 1e-10,
          "C1 K_matrix, L_chol and f_fit follow the loaded hyperparameters");

    struct load_case { const char* label; const char* key; double value; };
    const load_case cases[] = {
        {"C2 set_current(amplitude = 1e200)", "amplitude", 1e200},
        {"C2 set_current(amplitude = Inf)", "amplitude", std::numeric_limits<double>::infinity()},
        {"C3 set_current(sigma = 1e200)", "sigma", 1e200}};
    for (const load_case& lc : cases) {
        GPRegression m2(X, y, 7, false);
        m2.step(1);
        const AI4BayesCode::composite_block& c = *(m2.*member_of(impl_tag{}));
        const auto values0 = c.data().values();
        const arma::vec block0 = c.child(0).current();
        AI4BayesCode::state_map s2;
        s2[lc.key] = arma::vec{lc.value};
        bool threw = false;
        try { m2.set_current(s2); } catch (const std::exception&) { threw = true; }
        bool ok = false;
        if (threw) {
            ok = c.data().values().size() == values0.size() &&
                 same_bits(block0, c.child(0).current());
            for (const auto& kv : values0)
                ok = ok && c.data().has(kv.first) &&
                     same_bits(kv.second, c.data().get(kv.first));
        } else {
            const auto cur = m2.get_current();
            ok = derived_at(c.data(), X, y, cur.at("amplitude")[0],
                            cur.at("lengthscale")[0], cur.at("sigma")[0]);
        }
        std::printf("%s: threw = %d, %s\n", lc.label, threw ? 1 : 0,
                    threw ? (ok ? "state unchanged" : "state changed")
                          : (ok ? "derived keys at the loaded values"
                                : "derived keys not at the loaded values"));
        check(ok, std::string(lc.label) +
                  ": unchanged after the error, or derived keys at the loaded values");
    }

    GPRegression twin(X, y, 9, false);
    GPRegression src(X, y, 9, false);
    GPRegression moved(std::move(src));
    twin.step(3);
    moved.step(3);
    const auto ct = twin.get_current(), cm = moved.get_current();
    check(same_bits(ct.at("amplitude"), cm.at("amplitude")) &&
          same_bits(ct.at("lengthscale"), cm.at("lengthscale")) &&
          same_bits(ct.at("sigma"), cm.at("sigma")) &&
          same_bits((moved.*member_of(impl_tag{}))->data().get("K_matrix"),
                    (twin.*member_of(impl_tag{}))->data().get("K_matrix")),
          "C4 a moved model gives the draws of a twin that is not moved");

    {
        GPRegression me(X, y, 17, false);
        me.step(1);
        bool ok = true;
        for (const char* key : {"amplitude", "lengthscale", "sigma"}) {
            const auto before = me.get_current();
            AI4BayesCode::state_map se;
            se[key] = arma::vec();
            bool threw = false;
            try { me.set_current(se); } catch (const std::exception&) { threw = true; }
            const auto after = me.get_current();
            ok = ok && threw && after.size() == before.size();
            for (const auto& kv : before)
                ok = ok && after.count(kv.first) && same_bits(kv.second, after.at(kv.first));
        }
        check(ok, "C5 set_current with an empty amplitude, lengthscale or sigma throws and leaves get_current() unchanged");
    }

    // X_sqdist of the model equals the pairwise squared distances of X.
    auto sqdist_ok = [](const AI4BayesCode::shared_data_t& dd, const arma::mat& XX) {
        const std::size_t n = XX.n_rows;
        arma::mat R2(n, n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                const double r = XX(i, 0) - XX(j, 0);
                R2(i, j) = r * r;
            }
        return max_rel(dd.get("X_sqdist"), arma::vectorise(R2)) <= 1e-12;
    };
    auto hist_rows = [](const GPRegression& mm) {
        std::set<std::pair<std::string, arma::uword>> r;
        for (const auto& kv : mm.get_history()) r.insert({kv.first, kv.second.n_rows});
        return r;
    };

    // C6: the DATA X and y with the same N.
    {
        GPRegression m6(X, y, 13, false);
        m6.step(1);
        const arma::mat X2 = 0.9 * X + 0.1;
        arma::vec y2 = y;
        for (std::size_t i = 0; i < N; ++i) y2[i] += 0.05 * std::cos(static_cast<double>(i));
        AI4BayesCode::state_map s6;
        s6["X"] = arma::vectorise(X2);
        s6["y"] = y2;
        m6.set_current(s6);
        const auto& d6 = (m6.*member_of(impl_tag{}))->data();
        auto cur = m6.get_current(true);
        const bool landed = max_rel(cur.at("X"), arma::vectorise(X2)) == 0.0 &&
                            max_rel(cur.at("y"), y2) == 0.0;
        const bool derived = sqdist_ok(d6, X2) &&
                             derived_at(d6, X2, y2, cur.at("amplitude")[0],
                                        cur.at("lengthscale")[0], cur.at("sigma")[0]);
        m6.step(1);
        cur = m6.get_current(true);
        const bool after = max_rel(cur.at("X"), arma::vectorise(X2)) == 0.0 &&
                           max_rel(cur.at("y"), y2) == 0.0 &&
                           derived_at(d6, X2, y2, cur.at("amplitude")[0],
                                      cur.at("lengthscale")[0], cur.at("sigma")[0]);
        std::printf("C6 set_current(X, y): landed %d, derived keys at the new data %d, after "
                    "step(1) %d\n", landed ? 1 : 0, derived ? 1 : 0, after ? 1 : 0);
        check(landed && derived && after,
              "C6 X and y land, and X_sqdist, K_matrix, L_chol and f_fit follow them");
    }

    // C7: a new N, X first.
    {
        GPRegression m7(X, y, 15, true);
        m7.step(3);
        const std::size_t N30 = 30;
        arma::mat X30(N30, 1);
        arma::vec y30(N30);
        for (std::size_t i = 0; i < N30; ++i) {
            X30(i, 0) = -2.5 + 5.0 * static_cast<double>(i) / (N30 - 1.0);
            y30[i] = std::cos(X30(i, 0)) + 0.2 * nd(g);
        }
        AI4BayesCode::state_map sx;
        sx["X"] = arma::vectorise(X30);
        m7.set_current(sx);
        std::string e_step, e_pred;
        try { m7.step(1); } catch (const std::exception& e) { e_step = e.what(); }
        try { (void)m7.predict_at(AI4BayesCode::state_map{}); } catch (const std::exception& e) { e_pred = e.what(); }
        const char* want = "X has 30 rows and y has length 40";
        const bool raised = e_step.find(want) != std::string::npos &&
                            e_pred.find(want) != std::string::npos;
        std::printf("C7 X alone with N = 30: step(): %s; predict_at: %s\n",
                    e_step.empty() ? "(no error)" : e_step.c_str(),
                    e_pred.empty() ? "(no error)" : e_pred.c_str());
        AI4BayesCode::state_map sy;
        sy["y"] = y30;
        m7.set_current(sy);
        const auto& d7 = (m7.*member_of(impl_tag{}))->data();
        const auto cur = m7.get_current();
        const bool derived = sqdist_ok(d7, X30) &&
                             derived_at(d7, X30, y30, cur.at("amplitude")[0],
                                        cur.at("lengthscale")[0], cur.at("sigma")[0]);
        bool rows1 = true, rows2 = true;
        for (const auto& kv : m7.get_history()) rows1 = rows1 && kv.second.n_rows == 1;
        m7.step(2);
        for (const auto& kv : m7.get_history()) rows2 = rows2 && kv.second.n_rows == 2;
        const auto p7 = m7.predict_at(AI4BayesCode::state_map{});
        const bool p_ok = p7.at("y_rep").n_rows == 2 && p7.at("y_rep").n_cols == N30 &&
                          p7.at("f_mean").n_cols == N30;
        AI4BayesCode::state_map sbad;
        sbad["y"] = arma::vec(N30 + 1, arma::fill::zeros);
        bool threw_len = false;
        try { m7.set_current(sbad); } catch (const std::exception&) { threw_len = true; }
        std::printf("C7 then y with N = 30: derived keys at the new data %d; history rows 1 = %d, "
                    "after step(2) 2 = %d; predict_at 2 x 30 = %d; y of length 31 throws = %d\n",
                    derived ? 1 : 0, rows1 ? 1 : 0, rows2 ? 1 : 0, p_ok ? 1 : 0, threw_len ? 1 : 0);
        check(raised && derived && rows1 && rows2 && p_ok && threw_len,
              "C7 a new N: step() and predict_at raise until y has the rows of X; then the derived "
              "keys at the new data, and the history restarts");
    }

    // C8: ignored keys and the round trip.
    {
        GPRegression m8(X, y, 19, true);
        m8.step(4);
        const auto g0 = m8.get_current(true);
        const auto rows0 = hist_rows(m8);
        auto same_state = [&](const AI4BayesCode::state_map& a) {
            bool ok = a.size() == g0.size();
            for (const auto& kv : g0) ok = ok && a.count(kv.first) && same_bits(kv.second, a.at(kv.first));
            return ok;
        };
        AI4BayesCode::state_map su;
        su["no_such_key_xyz"] = arma::vec{1.0};
        const auto w_s = warnings_of([&] { m8.set_current(su); });
        bool ok = one_warning_naming(w_s, "no_such_key_xyz") && same_state(m8.get_current(true));
        std::set<std::string> keys0;
        for (const auto& kv : m8.predict_at(AI4BayesCode::state_map{})) keys0.insert(kv.first);
        for (const bool last : {false, true}) {
            AI4BayesCode::history_map res;
            const auto w_p = warnings_of([&] { res = m8.predict_at(su, last); });
            std::set<std::string> keys;
            for (const auto& kv : res) keys.insert(kv.first);
            ok = ok && one_warning_naming(w_p, "no_such_key_xyz") && keys == keys0;
        }
        const auto w_r = warnings_of([&] { m8.set_current(m8.get_current()); });
        ok = ok && no_warning(w_r) && same_state(m8.get_current(true)) && hist_rows(m8) == rows0;
        std::printf("C8 unknown key: set_current %s; round trip %s\n",
                    describe(w_s).c_str(), describe(w_r).c_str());
        check(ok, "C8 an unknown key is ignored with one warning naming it (set_current, both "
                  "predict_at arities); set_current(get_current()) changes nothing");
    }

    std::printf("%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail,
                g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
