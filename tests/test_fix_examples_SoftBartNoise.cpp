// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v2.0 or later.
// ============================================================================
//  test_fix_examples_SoftBartNoise.cpp
//
//  examples/SoftBartNoise.cpp: the shared f_softbart (the forest's fit at
//  the training X, reported by get_current() and used by predict_at({}))
//  and the loader set_current.
//    C1  after construction, the shared f_softbart is the forest's fit;
//    C2  after 10 sweeps and set_current of a new X (same N), get_current()
//        reports the forest's fit at the new X (= predict_at({X: new X}) of
//        the same forest) and y_rep from predict_at({}) is drawn around it:
//        with w = fit(new X) - fit(old X), T = sum w (y_rep - fit(new X))
//        has |T| / sd(T) < 5 (a draw around the old fit gives
//        E[T] = -sum w^2);
//    C3  after set_current of y, the shared "y" and the working response
//        equal the loaded y and f_softbart is the forest's fit;
//    C4  set_current with a valid X and sigma = -1 throws and leaves X, y,
//        f_softbart and sigma unchanged;
//    C5  with keep_history on: 4 sweeps, set_current of X, set_current of
//        y, set_tree(get_tree()) and 2 sweeps give f_softbart and sigma
//        histories of 6 rows each (one per sweep), the last f_softbart row
//        is the forest's fit, and predict_at({}) returns 6 rows of y_rep;
//    C6  set_current with an empty sigma throws and leaves get_current()
//        unchanged;
//    C7  for y, y + 3 and y - 5 (keep_history, 400 sweeps, the last 200):
//        the mean of f_softbart and of y_rep from predict_at({}) is within
//        0.05 of mean(y) and the mean of sigma is in (0.4, 0.65) (true 0.5);
//    C8  keep_history = TRUE, keep_tree = FALSE: predict_at at new X returns
//        one row (f_softbart from the current forest) after 0 and after 1
//        sweep, as in 1.1.2; after 5 sweeps it throws an error that names
//        keep_tree = TRUE and last_draw_only = TRUE, and
//        predict_at(new X, true) returns one row. keep_tree = TRUE: 5 sweeps,
//        set_current of y + 1.5 and 5 sweeps; predict_at at the training X
//        gives f_softbart rows equal to the 10 history rows (to 1e-12), each
//        with the mean of the y of its own sweep, and 10 rows of y_rep;
//    C9  get_current(true) is get_current() plus X and y (the constructor
//        values); set_current(get_current()) with an ignored key added
//        throws nothing and leaves get_current() bit-identical; an ignored
//        key next to sigma: sigma is applied;
//    C10 N rule (fixed; the SoftBart kernel holds X and y with the N of
//        construction): X, y, and X and y together, with another N each
//        throw an error that names the fixed N, and leave get_current(true)
//        and the history row counts unchanged; the model still steps.
// ============================================================================
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>

#include "AI4BayesCode/composite_block.hpp"

#define main softbart_noise_demo_main
#include "../examples/SoftBartNoise.cpp"
#undef main

// An explicit instantiation may name a private member: this gives the test
// read access to the wrapper's composite_block.
template <typename Tag, typename Tag::type Member>
struct expose_member {
    friend typename Tag::type member_of(Tag) { return Member; }
};
struct impl_tag {
    using type = std::unique_ptr<AI4BayesCode::composite_block> SoftBartNoise::*;
    friend type member_of(impl_tag);
};
template struct expose_member<impl_tag, &SoftBartNoise::impl_>;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

AI4BayesCode::composite_block& impl(const SoftBartNoise& m) {
    return *(m.*member_of(impl_tag{}));
}

bool same_bits(const arma::vec& a, const arma::vec& b) {
    return a.n_elem == b.n_elem &&
           std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0;
}

SoftBartNoise make(const arma::mat& X, const arma::vec& y, int seed) {
    return SoftBartNoise(X, y, 20, 2.0, 10.0, false, seed, 3.0, false, false);
}

}  // namespace

int main() {
    // Unbuffered, so the lines printed before a crash reach the log.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== test_fix_examples_SoftBartNoise ===\n");
    const std::size_t N = 300, p = 3;
    std::mt19937_64 gen(41u);
    std::uniform_real_distribution<double> unif(-1.0, 1.0);
    std::normal_distribution<double> nd(0.0, 0.5);
    arma::mat X(N, p), X2(N, p);
    arma::vec y(N);
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < p; ++j) { X(i, j) = unif(gen); X2(i, j) = unif(gen); }
        y[i] = 2.0 * std::max(X(i, 0), 0.0) + 0.5 * X(i, 1) * X(i, 1) - X(i, 2) + nd(gen);
    }

    SoftBartNoise m = make(X, y, 7);
    check(same_bits(impl(m).data().get("f_softbart"), impl(m).child(0).current()),
          "C1 f_softbart is the forest's fit after construction");

    m.step(10);
    const arma::vec f_old = m.get_current().at("f_softbart");
    AI4BayesCode::state_map s;
    s["X"] = arma::vec(arma::vectorise(X2));
    m.set_current(s);
    AI4BayesCode::state_map at_new;
    at_new["X"] = arma::vec(arma::vectorise(X2));
    const arma::vec f_new = arma::vectorise(m.predict_at(at_new).at("f_softbart"));
    const arma::vec f_cur = m.get_current().at("f_softbart");
    const arma::mat yr = m.predict_at(AI4BayesCode::state_map{}).at("y_rep");
    const double sg = m.get_current().at("sigma")[0];
    double T = 0.0, V = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        const double w = f_new[i] - f_old[i];
        T += w * (yr[i] - f_new[i]);
        V += w * w * sg * sg;
    }
    std::printf("C2 set_current(X): max |get_current f_softbart - fit at new X| = %.3g, "
                "y_rep T/sd = %.3f\n", arma::abs(f_cur - f_new).max(), T / std::sqrt(V));
    check(same_bits(f_cur, f_new) && same_bits(f_cur, impl(m).child(0).current()),
          "C2 get_current() reports the forest's fit at the new X");
    check(std::abs(T / std::sqrt(V)) < 5.0, "C2 predict_at({}) y_rep drawn around the new fit");

    SoftBartNoise m3 = make(X, y, 9);
    m3.step(10);
    const arma::vec y2 = y + 0.25;
    AI4BayesCode::state_map s3;
    s3["y"] = y2;
    m3.set_current(s3);
    const auto& d3 = impl(m3).data();
    check(same_bits(d3.get("y"), y2) && same_bits(d3.get("softbart_target"), y2) &&
          same_bits(d3.get("f_softbart"), impl(m3).child(0).current()),
          "C3 y and the working response hold the loaded y, f_softbart is the forest's fit");

    SoftBartNoise m5 = make(X, y, 11);
    m5.step(3);
    const auto& d5 = impl(m5).data();
    const arma::vec X0 = d5.get("X"), y0 = d5.get("y"), f0 = d5.get("f_softbart"), s0 = d5.get("sigma");
    AI4BayesCode::state_map bad;
    bad["X"] = arma::vec(arma::vectorise(X2));
    bad["sigma"] = arma::vec{-1.0};
    bool threw = false;
    try { m5.set_current(bad); } catch (const std::exception&) { threw = true; }
    check(threw && same_bits(X0, d5.get("X")) && same_bits(y0, d5.get("y")) &&
          same_bits(f0, d5.get("f_softbart")) && same_bits(f0, impl(m5).child(0).current()) &&
          same_bits(s0, d5.get("sigma")),
          "C4 a failing set_current leaves X, y, f_softbart and sigma unchanged");

    // C5
    SoftBartNoise m6(X, y, 20, 2.0, 10.0, false, 13, 3.0, false, true);
    m6.step(4);
    AI4BayesCode::state_map s6x, s6y;
    s6x["X"] = arma::vec(arma::vectorise(X2));
    s6y["y"] = arma::vec(y + 0.25);
    m6.set_current(s6x);
    m6.set_current(s6y);
    m6.set_tree(m6.get_tree());
    m6.step(2);
    const auto h6 = m6.get_history();
    const arma::mat F6 = h6.at("f_softbart");
    const arma::uword rows_s6 = h6.at("sigma").n_rows;
    arma::uword rows_y6 = 0;
    try {
        rows_y6 = m6.predict_at(AI4BayesCode::state_map{}).at("y_rep").n_rows;
    } catch (const std::exception& e) {
        std::printf("C5 predict_at({}) threw: %s\n", e.what());
    }
    std::printf("C5 keep_history: history rows f_softbart %u, sigma %u; y_rep rows %u\n",
                (unsigned)F6.n_rows, (unsigned)rows_s6, (unsigned)rows_y6);
    check(F6.n_rows == 6 && rows_s6 == 6 && rows_y6 == 6 &&
          same_bits(arma::vec(F6.row(F6.n_rows - 1).t()), impl(m6).child(0).current()),
          "C5 the loaders add no history row: one f_softbart row per sweep");

    {
        SoftBartNoise me = make(X, y, 17);
        me.step(2);
        bool ok = true;
        for (const char* key : {"sigma"}) {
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
        check(ok, "C6 set_current(sigma = empty) throws and leaves get_current() unchanged");
    }

    {
        bool ok = true;
        for (double shift : {0.0, 3.0, -5.0}) {
            const arma::vec ys = y + shift;
            SoftBartNoise mm(X, ys, 20, 2.0, 10.0, false, 19, 3.0, false, true);
            mm.step(400);
            const auto h = mm.get_history();
            const arma::mat F = h.at("f_softbart").rows(200, 399);
            const arma::mat S = h.at("sigma").rows(200, 399);
            const arma::mat YR =
                mm.predict_at(AI4BayesCode::state_map{}).at("y_rep").rows(200, 399);
            const double my = arma::mean(ys), mf = arma::accu(F) / F.n_elem,
                         ms = arma::accu(S) / S.n_elem, mr = arma::accu(YR) / YR.n_elem;
            std::printf("C7 y %+g: mean(y) %.4f, mean f_softbart %.4f, sigma %.4f, "
                        "mean y_rep %.4f\n", shift, my, mf, ms, mr);
            ok = ok && std::fabs(mf - my) < 0.05 && std::fabs(mr - my) < 0.05 &&
                 ms > 0.4 && ms < 0.65;
        }
        check(ok, "C7 f_softbart and y_rep centred at mean(y), sigma near 0.5, for y, y + 3, y - 5");
    }

    {
        SoftBartNoise mk(X, y, 20, 2.0, 10.0, false, 23, 3.0, false, true);
        AI4BayesCode::state_map at;
        at["X"] = arma::vec(arma::vectorise(X2));
        bool ok01 = true;
        for (int sweeps = 0; sweeps <= 1; ++sweeps) {
            if (sweeps == 1) mk.step(1);
            AI4BayesCode::history_map r;
            try { r = mk.predict_at(at); }
            catch (const std::exception& e) {
                std::printf("C8 keep_tree = FALSE, %d sweep(s): threw \"%s\"\n", sweeps, e.what());
                ok01 = false;
                continue;
            }
            const arma::mat F1 = r.at("f_softbart"), Y1 = r.at("y_rep");
            const arma::mat Fl = mk.predict_at(at, true).at("f_softbart");
            std::printf("C8 keep_tree = FALSE, %d sweep(s): f_softbart %u x %u, y_rep %u x %u\n",
                        sweeps, (unsigned)F1.n_rows, (unsigned)F1.n_cols,
                        (unsigned)Y1.n_rows, (unsigned)Y1.n_cols);
            ok01 = ok01 && F1.n_rows == 1 && Y1.n_rows == 1 && F1.n_cols == X2.n_rows &&
                   arma::approx_equal(F1, Fl, "absdiff", 0.0);
        }
        check(ok01, "C8 keep_tree = FALSE: 0 and 1 stored draws give one row at new X "
                    "(f_softbart from the current forest)");
        mk.step(4);
        std::string msg;
        try { mk.predict_at(at); } catch (const std::exception& e) { msg = e.what(); }
        std::printf("C8 keep_tree = FALSE, predict_at(new X): %s\n", msg.c_str());
        const arma::uword rows1 = mk.predict_at(at, true).at("f_softbart").n_rows;
        check(msg.find("keep_tree = TRUE") != std::string::npos &&
              msg.find("last_draw_only = TRUE") != std::string::npos && rows1 == 1,
              "C8 keep_tree = FALSE: the error names keep_tree = TRUE and last_draw_only = TRUE; "
              "last_draw_only gives 1 row");

        SoftBartNoise mt(X, y, 20, 2.0, 10.0, false, 29, 3.0, true, true);
        mt.step(5);
        AI4BayesCode::state_map sy;
        sy["y"] = arma::vec(y + 1.5);
        mt.set_current(sy);
        mt.step(5);
        AI4BayesCode::state_map atr;
        atr["X"] = arma::vec(arma::vectorise(X));
        const auto P = mt.predict_at(atr);
        const arma::mat& Fp = P.at("f_softbart");
        const arma::mat Fh = mt.get_history().at("f_softbart");
        const bool shape_ok = Fp.n_rows == 10 && Fh.n_rows == 10 && Fp.n_cols == Fh.n_cols &&
                              P.at("y_rep").n_rows == 10;
        const double gap = shape_ok ? arma::abs(Fp - Fh).max() : -1.0;
        const double jump = shape_ok ? arma::mean(Fh.row(5)) - arma::mean(Fh.row(4)) : 0.0;
        std::printf("C8 keep_tree = TRUE: max |predict_at f_softbart - history| = %.3g; "
                    "mean of history row 6 - row 5 = %.4f (set_current of y + 1.5)\n", gap, jump);
        check(shape_ok && gap >= 0.0 && gap < 1e-12,
              "C8 keep_tree = TRUE: predict_at(training X) rows = history rows, each with its own m");
    }

    {
        SoftBartNoise mc = make(X, y, 31);
        mc.step(3);
        const auto g0 = mc.get_current();
        const auto gT = mc.get_current(true);
        const auto gF = mc.get_current(false);
        bool keys = gT.size() == g0.size() + 2 && gT.count("X") && gT.count("y") &&
                    same_bits(gT.at("X"), arma::vec(arma::vectorise(X))) &&
                    same_bits(gT.at("y"), y) && gF.size() == g0.size();
        for (const auto& kv : g0)
            keys = keys && same_bits(kv.second, gF.at(kv.first)) &&
                   same_bits(kv.second, gT.at(kv.first));
        AI4BayesCode::state_map rt = mc.get_current();
        rt["no_such_key_xyz"] = arma::vec{1.0};
        bool threw = false;
        try { mc.set_current(rt); } catch (const std::exception&) { threw = true; }
        const auto g1 = mc.get_current();
        bool same = !threw && g1.size() == g0.size();
        for (const auto& kv : g0) same = same && same_bits(kv.second, g1.at(kv.first));
        AI4BayesCode::state_map s9;
        s9["no_such_key_xyz"] = arma::vec{1.0};
        s9["sigma"] = arma::vec{0.75};
        mc.set_current(s9);
        const bool applied = mc.get_current().at("sigma")[0] == 0.75;
        check(keys && same && applied,
              "C9 get_current(true) adds X and y; ignored keys change nothing; "
              "sigma next to an ignored key is applied");
    }

    {
        SoftBartNoise mn(X, y, 20, 2.0, 10.0, false, 37, 3.0, false, true);
        mn.step(3);
        const std::size_t N2 = 200;
        AI4BayesCode::state_map sx, sy, sxy;
        sx["X"]  = arma::vec(arma::vectorise(arma::mat(X2.rows(0, N2 - 1))));
        sy["y"]  = arma::vec(y.head(N2));
        sxy["X"] = sx.at("X");
        sxy["y"] = sy.at("y");
        const auto g0 = mn.get_current(true);
        const auto h0 = mn.get_history();
        bool ok = true;
        for (const auto* s : {&sx, &sy, &sxy}) {
            std::string msg;
            try { mn.set_current(*s); } catch (const std::exception& e) { msg = e.what(); }
            const auto g1 = mn.get_current(true);
            bool same = g1.size() == g0.size();
            for (const auto& kv : g0) same = same && same_bits(kv.second, g1.at(kv.first));
            std::printf("C10 set_current with N = %u: \"%s\"\n", (unsigned)N2, msg.c_str());
            ok = ok && msg.find("fixes N = 300") != std::string::npos && same;
        }
        const auto h1 = mn.get_history();
        for (const auto& kv : h0) ok = ok && h1.at(kv.first).n_rows == kv.second.n_rows;
        mn.step(1);
        ok = ok && mn.get_history().at("f_softbart").n_rows == h0.at("f_softbart").n_rows + 1;
        check(ok, "C10 another N is rejected naming the fixed N, and changes nothing");
    }

    std::printf("%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail,
                g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
