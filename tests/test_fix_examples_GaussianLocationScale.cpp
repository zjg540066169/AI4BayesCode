// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v2.0 or later.
// ============================================================================
//  test_fix_examples_GaussianLocationScale.cpp
//
//  examples/GaussianLocationScale.cpp: set_current of the scalar keys mu and
//  sigma.
//    C1  set_current with an empty value for mu and for sigma throws and
//        leaves get_current() unchanged (bit for bit);
//    C2  set_current of mu = 2.5 and sigma = 1.5 is reported by
//        get_current() (relative tolerance 1e-12);
//    C3  set_current of the DATA key y with another length: get_current(true)
//        reports it, the history is cleared, and after step(3) predict_at({})
//        returns y_rep with 3 rows of the new length;
//    C4  a set_current key and a predict_at key that the model does not
//        accept are ignored (no throw); the accepted key of the same
//        set_current call is applied.
// ============================================================================
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>

#include "AI4BayesCode/composite_block.hpp"

#define main gaussian_location_scale_demo_main
#include "../examples/GaussianLocationScale.cpp"
#undef main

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

// set_current(s) throws, and get_current() is unchanged.
bool throws_unchanged(GaussianLocationScale& m, const AI4BayesCode::state_map& s) {
    const auto before = m.get_current();
    bool threw = false;
    try { m.set_current(s); } catch (const std::exception&) { threw = true; }
    const auto after = m.get_current();
    bool same = threw && before.size() == after.size();
    for (const auto& kv : before)
        same = same && after.count(kv.first) && same_bits(kv.second, after.at(kv.first));
    return same;
}

}  // namespace

int main() {
    // Unbuffered, so the lines printed before a crash reach the log.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== test_fix_examples_GaussianLocationScale ===\n");
    const std::size_t N = 80;
    std::mt19937_64 g(42u);
    std::normal_distribution<double> nd(3.0, 2.0);
    arma::vec y(N);
    for (std::size_t i = 0; i < N; ++i) y[i] = nd(g);
    GaussianLocationScale m(y, 7, false);
    m.step(2);
    for (const char* key : {"mu", "sigma"}) {
        AI4BayesCode::state_map s1;
        s1[key] = arma::vec();
        check(throws_unchanged(m, s1),
              std::string("C1 set_current(") + key + " = empty) throws and leaves the state unchanged");
    }

    AI4BayesCode::state_map s2;
    s2["mu"] = arma::vec{2.5};
    s2["sigma"] = arma::vec{1.5};
    m.set_current(s2);
    const auto cur = m.get_current();
    bool loaded = true;
    for (const auto& kv : s2) {
        const arma::vec& v = cur.at(kv.first);
        loaded = loaded && v.n_elem == kv.second.n_elem;
        for (std::size_t i = 0; loaded && i < v.n_elem; ++i)
            loaded = std::abs(v[i] - kv.second[i]) <= 1e-12 * std::max(1.0, std::abs(kv.second[i]));
    }
    check(loaded, "C2 the loaded values are reported by get_current()");

    GaussianLocationScale m3(y, 11, true);
    m3.step(4);
    const arma::vec y2 = y.subvec(0, 29) + 1.0;
    AI4BayesCode::state_map s3;
    s3["y"] = y2;
    m3.set_current(s3);
    bool ok3 = same_bits(m3.get_current(true).at("y"), y2) &&
               m3.get_history().at("mu").n_rows == 1;   // cleared: the current draw only
    m3.step(3);
    const arma::mat yr = m3.predict_at(AI4BayesCode::state_map{}).at("y_rep");
    std::printf("C3 set_current(y of length 30): y_rep %u x %u\n",
                static_cast<unsigned>(yr.n_rows), static_cast<unsigned>(yr.n_cols));
    check(ok3 && yr.n_rows == 3 && yr.n_cols == 30,
          "C3 y with a new length lands, clears the history and sizes y_rep");

    AI4BayesCode::state_map s4;
    s4["no_such_key"] = arma::vec{1.0};
    s4["mu"] = arma::vec{0.5};
    AI4BayesCode::state_map nd4;
    nd4["x"] = arma::vec{1.0, 2.0, 3.0};
    bool threw4 = false;
    AI4BayesCode::history_map pr4;
    try { m3.set_current(s4); pr4 = m3.predict_at(nd4, true); }
    catch (const std::exception&) { threw4 = true; }
    check(!threw4 && m3.get_current().at("mu")[0] == 0.5 && pr4.size() == 1 &&
          pr4.count("y_rep") && pr4.at("y_rep").n_rows == 1 && pr4.at("y_rep").n_cols == 30,
          "C4 unknown set_current / predict_at keys are ignored; mu of the same call is applied");

    std::printf("%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail,
                g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
