// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v2.0 or later.
// ============================================================================
//  test_fix_examples_GPClassification.cpp
//
//  examples/GPClassification.cpp: the K_matrix refresher (K_matrix ->
//  L_chol -> f = L z, reported by get_current() and used by predict_at)
//  after the wrapper is moved, and set_current at values for which
//  K + amplitude^2 jitter I has no Cholesky factor.
//    C1  a model moved into another object (move construction; the
//        moved-from source is not destroyed) gives the same f, amplitude and
//        lengthscale after 2 sweeps as a twin with the same seed that is not
//        moved;
//    C2  the same after move assignment into an existing model;
//    C3  after one sweep, set_current(amplitude = 1e200) and
//        set_current(amplitude = +Inf): either the call throws and leaves
//        every shared value and the joint block's current value unchanged
//        (bit for bit), or f equals L z for the Cholesky factor L of
//        K_matrix + amplitude^2 1e-8 I at the loaded values (relative
//        tolerance 1e-10);
//    C4  set_current with an empty amplitude, or an empty lengthscale, throws
//        and leaves get_current() unchanged;
//    C5  set_current of the DATA X and y (same N): get_current(true) returns
//        them, X_sqdist is the pairwise squared distance of the new X,
//        K_matrix the squared-exponential kernel amp^2 exp(-r^2 / (2 ell^2))
//        at the new X and f = L z for the Cholesky factor L of
//        K_matrix + amp^2 1e-8 I (relative tolerance 1e-10), also after
//        step(1);
//    C6  X or y with a length other than N (N is fixed: z has N entries),
//        and y with a value other than 0 and 1, throw and leave every shared
//        value unchanged;
//    C7  f is read-only: set_current(f = 0) changes nothing and gives no
//        warning; an unknown key is ignored with one warning that names it,
//        in set_current and in predict_at (both arities, which return the
//        keys of predict_at({})); set_current(get_current()) gives no
//        warning, the same get_current(true) and the same history.
//  C3 to C7 use the first 20 of the 40 inputs.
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
#  define GPC_DUP   _dup
#  define GPC_DUP2  _dup2
#  define GPC_CLOSE _close
#  define GPC_FILENO _fileno
#else
#  include <unistd.h>
#  define GPC_DUP   dup
#  define GPC_DUP2  dup2
#  define GPC_CLOSE close
#  define GPC_FILENO fileno
#endif

#include "AI4BayesCode/composite_block.hpp"

#define main gp_classification_demo_main
#include "../examples/GPClassification.cpp"
#undef main

// An explicit instantiation may name a private member: this gives the test
// read access to the wrapper's composite_block.
template <typename Tag, typename Tag::type Member>
struct expose_member {
    friend typename Tag::type member_of(Tag) { return Member; }
};
struct impl_tag {
    using type = std::unique_ptr<AI4BayesCode::composite_block> GPClassification::*;
    friend type member_of(impl_tag);
};
template struct expose_member<impl_tag, &GPClassification::impl_>;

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
            path = std::string(dir) + "\\GPC_stderr_" + std::to_string(++k) + ".txt";
            tmp = std::fopen(path.c_str(), "w+b");
        }
    }
#endif
    const int saved = tmp ? GPC_DUP(GPC_FILENO(stderr)) : -1;
    if (saved < 0) {
        if (tmp) std::fclose(tmp);
        if (!path.empty()) std::remove(path.c_str());
        f();
        return out;
    }
    GPC_DUP2(GPC_FILENO(tmp), GPC_FILENO(stderr));
    f();
    std::fflush(stderr);
    GPC_DUP2(saved, GPC_FILENO(stderr));
    GPC_CLOSE(saved);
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

// X_sqdist, K_matrix and f of the model at the design XX (N x 1) and the
// model's amplitude, lengthscale and z: relative tolerance 1e-12 for
// X_sqdist, 1e-10 for K_matrix (against amp^2 exp(-r^2 / (2 ell^2))) and for
// f = L z, L = chol(K_matrix + amp^2 1e-8 I) (as C3).
bool derived_at(const AI4BayesCode::shared_data_t& d, const arma::mat& XX) {
    const std::size_t n = XX.n_rows;
    const double amp = d.get("amplitude")[0], ell = d.get("lengthscale")[0];
    arma::mat R2(n, n), K(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            const double r = XX(i, 0) - XX(j, 0);
            R2(i, j) = r * r;
            K(i, j) = amp * amp * std::exp(-0.5 * r * r / (ell * ell));
        }
    arma::mat M = arma::reshape(d.get("K_matrix"), n, n);
    M.diag() += amp * amp * 1e-8;
    arma::mat L;
    if (!arma::chol(L, M, "lower")) return false;
    return max_rel(d.get("X_sqdist"), arma::vectorise(R2)) <= 1e-12 &&
           max_rel(d.get("K_matrix"), arma::vectorise(K)) <= 1e-10 &&
           max_rel(d.get("f"), L * d.get("z")) <= 1e-10;
}

bool same_state(const GPClassification& a, const GPClassification& b) {
    const auto ca = a.get_current(), cb = b.get_current();
    return same_bits(ca.at("f"), cb.at("f")) && same_bits(ca.at("amplitude"), cb.at("amplitude")) &&
           same_bits(ca.at("lengthscale"), cb.at("lengthscale"));
}

}  // namespace

int main() {
    // Unbuffered, so the lines printed before a crash of a moved model reach
    // the log.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== test_fix_examples_GPClassification ===\n");
    const std::size_t N = 40;
    arma::mat X(N, 1);
    arma::vec y(N);
    for (std::size_t i = 0; i < N; ++i) {
        X(i, 0) = -2.0 + 4.0 * static_cast<double>(i) / (N - 1.0);
        y[i] = (X(i, 0) + 0.3 * std::sin(7.0 * X(i, 0)) > 0.2) ? 1.0 : 0.0;
    }

    GPClassification twin(X, y, 7, false);
    GPClassification src(X, y, 7, false);
    GPClassification moved(std::move(src));
    twin.step(2);
    moved.step(2);
    check(same_state(twin, moved), "C1 a move-constructed model gives the draws of its twin");

    GPClassification twin2(X, y, 11, false);
    GPClassification src2(X, y, 11, false);
    GPClassification dst(X, y, 3, false);
    dst = std::move(src2);
    twin2.step(2);
    dst.step(2);
    check(same_state(twin2, dst), "C2 a move-assigned model gives the draws of its twin");

    // C3 and C4 use the first 20 inputs.
    const arma::mat X20 = X.rows(0, 19);
    const arma::vec y20 = y.subvec(0, 19);
    for (const double amp : {1e200, std::numeric_limits<double>::infinity()}) {
        GPClassification m(X20, y20, 5, false);
        m.step(1);
        const AI4BayesCode::composite_block& c = *(m.*member_of(impl_tag{}));
        const auto values0 = c.data().values();
        const arma::vec block0 = c.child(0).current();
        AI4BayesCode::state_map s;
        s["amplitude"] = arma::vec{amp};
        bool threw = false;
        try { m.set_current(s); } catch (const std::exception&) { threw = true; }
        bool ok = false;
        if (threw) {
            ok = c.data().values().size() == values0.size() &&
                 same_bits(block0, c.child(0).current());
            for (const auto& kv : values0)
                ok = ok && c.data().has(kv.first) &&
                     same_bits(kv.second, c.data().get(kv.first));
        } else {
            const std::size_t n = X20.n_rows;
            const arma::vec& K_flat = c.data().get("K_matrix");
            arma::mat M = arma::reshape(K_flat, n, n);
            M.diag() += amp * amp * 1e-8;
            arma::mat L;
            if (M.is_finite() && arma::chol(L, M, "lower")) {
                const arma::vec f_ref = L * c.data().get("z");
                const arma::vec& f = c.data().get("f");
                ok = f.n_elem == n;
                for (std::size_t i = 0; ok && i < n; ++i)
                    ok = std::abs(f[i] - f_ref[i]) <= 1e-10 * std::max(1.0, std::abs(f_ref[i]));
            }
        }
        std::printf("C3 set_current(amplitude = %g): threw = %d, %s\n", amp, threw ? 1 : 0,
                    threw ? (ok ? "state unchanged" : "state changed")
                          : (ok ? "f = L z at the loaded values" : "f not at the loaded values"));
        check(ok, std::string("C3 set_current(amplitude = ") + (std::isinf(amp) ? "Inf" : "1e200") +
                  "): unchanged after the error, or f at the loaded values");
    }

    {
        GPClassification me(X20, y20, 17, false);
        me.step(1);
        bool ok = true;
        for (const char* key : {"amplitude", "lengthscale"}) {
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
        check(ok, "C4 set_current with an empty amplitude or lengthscale throws and leaves get_current() unchanged");
    }

    auto hist_rows = [](const GPClassification& mm) {
        std::set<std::pair<std::string, arma::uword>> r;
        for (const auto& kv : mm.get_history()) r.insert({kv.first, kv.second.n_rows});
        return r;
    };

    // C5: the DATA X and y with the same N.
    {
        GPClassification m5(X20, y20, 21, false);
        m5.step(1);
        const arma::mat X2 = 1.1 * X20 - 0.05;
        const arma::vec y2 = 1.0 - y20;
        AI4BayesCode::state_map s5;
        s5["X"] = arma::vectorise(X2);
        s5["y"] = y2;
        m5.set_current(s5);
        const auto& d5 = (m5.*member_of(impl_tag{}))->data();
        auto cur = m5.get_current(true);
        const bool landed = same_bits(cur.at("X"), arma::vectorise(X2)) && same_bits(cur.at("y"), y2);
        const bool derived = derived_at(d5, X2);
        m5.step(1);
        cur = m5.get_current(true);
        const bool after = same_bits(cur.at("X"), arma::vectorise(X2)) &&
                           same_bits(cur.at("y"), y2) && derived_at(d5, X2);
        std::printf("C5 set_current(X, y): landed %d, derived keys at the new X %d, after step(1) %d\n",
                    landed ? 1 : 0, derived ? 1 : 0, after ? 1 : 0);
        check(landed && derived && after,
              "C5 X and y land, and X_sqdist, K_matrix and f = L z follow X");
    }

    // C6: N is fixed; y is 0/1.
    {
        GPClassification m6(X20, y20, 23, false);
        m6.step(1);
        const AI4BayesCode::composite_block& c = *(m6.*member_of(impl_tag{}));
        const auto values0 = c.data().values();
        AI4BayesCode::state_map bad_X, bad_y, bad_v;
        bad_X["X"] = arma::vec(21, arma::fill::zeros);
        bad_y["y"] = arma::vec(19, arma::fill::zeros);
        bad_v["y"] = y20;
        bad_v["y"][0] = 0.5;
        bool all_threw = true;
        std::string msg_X;
        for (const auto* bad : {&bad_X, &bad_y, &bad_v}) {
            bool threw = false;
            try { m6.set_current(*bad); } catch (const std::exception& e) {
                threw = true;
                if (bad == &bad_X) msg_X = e.what();
            }
            all_threw = all_threw && threw;
        }
        bool unchanged = c.data().values().size() == values0.size();
        for (const auto& kv : values0)
            unchanged = unchanged && c.data().has(kv.first) && same_bits(kv.second, c.data().get(kv.first));
        std::printf("C6 X of 21 rows: %s\n", msg_X.c_str());
        check(all_threw && unchanged && msg_X.find("N = 20") != std::string::npos,
              "C6 X or y with another N, or y not 0/1, throws and changes nothing");
    }

    // C7: the read-only f, ignored keys and the round trip.
    {
        GPClassification m7(X20, y20, 25, true);
        m7.step(2);
        const auto g0 = m7.get_current(true);
        const auto rows0 = hist_rows(m7);
        auto same_state7 = [&](const AI4BayesCode::state_map& a) {
            bool ok = a.size() == g0.size();
            for (const auto& kv : g0) ok = ok && a.count(kv.first) && same_bits(kv.second, a.at(kv.first));
            return ok;
        };
        AI4BayesCode::state_map sf;
        sf["f"] = arma::vec(20, arma::fill::zeros);
        const auto w_f = warnings_of([&] { m7.set_current(sf); });
        bool ok = no_warning(w_f) && same_state7(m7.get_current(true));
        AI4BayesCode::state_map su;
        su["no_such_key_xyz"] = arma::vec{1.0};
        const auto w_s = warnings_of([&] { m7.set_current(su); });
        ok = ok && one_warning_naming(w_s, "no_such_key_xyz") && same_state7(m7.get_current(true));
        std::set<std::string> keys0;
        for (const auto& kv : m7.predict_at(AI4BayesCode::state_map{})) keys0.insert(kv.first);
        for (const bool last : {false, true}) {
            AI4BayesCode::history_map res;
            const auto w_p = warnings_of([&] { res = m7.predict_at(su, last); });
            std::set<std::string> keys;
            for (const auto& kv : res) keys.insert(kv.first);
            ok = ok && one_warning_naming(w_p, "no_such_key_xyz") && keys == keys0;
        }
        const auto w_r = warnings_of([&] { m7.set_current(m7.get_current()); });
        ok = ok && no_warning(w_r) && same_state7(m7.get_current(true)) && hist_rows(m7) == rows0;
        std::printf("C7 f: %s; unknown key: %s; round trip: %s; predict_at keys %zu\n",
                    describe(w_f).c_str(), describe(w_s).c_str(), describe(w_r).c_str(),
                    keys0.size());
        check(ok, "C7 f is read-only; an unknown key is ignored with one warning naming it "
                  "(set_current, both predict_at arities); set_current(get_current()) changes nothing");
    }

    std::printf("%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail,
                g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
