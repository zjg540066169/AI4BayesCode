// Copyright (C) 2026 AI4BayesCode.
// Licensed under the GNU General Public License v2.0 or later.
// ============================================================================
//  test_fix_examples_OrderMCMCBN.cpp
//
//  examples/OrderMCMCBN.cpp: set_current(list(data = ...)) (DATA, N x n codes
//  flattened column-major). The block builds its score cache from the data at
//  construction, so the wrapper builds a block from the new data, loads the
//  current partition into it and replaces the block; the stored sweeps of
//  the replaced block stay in get_history() and predict_at(list()).
//  n = 4 binary variables; D1 a chain X0 -> X1 -> X2 -> X3, D2 and D3
//  independent columns (D3 with another N).
//    D1  same N, D1 -> D2: get_current() equals that of a model built from D2
//        and loaded with the same partition; get_current(TRUE)$data is D2;
//        get_history() and predict_at(list()) keep the stored sweeps, and 10
//        more sweeps add 10 rows;
//    D2  step() uses the new data: the frequency of the edge 0~1 is above 0.9
//        under D1 and below 0.3 after the write of D2;
//    D3  writing the current data, and set_current(get_current(TRUE)),
//        change nothing;
//    D4  a code outside 0..r-1 and a length that is not a multiple of n are
//        errors that leave the state unchanged;
//    D5  data with (order, order_party) in one call loads that partition into
//        the block built from the new data;
//    D6  a new N clears the stored sweeps;
//    D7  a frozen block is frozen after a data write and its held sweeps are
//        rows; clear_history() also empties the sweeps of the replaced block.
//  Keys:
//    K1  the read-only keys sampled_DAG and log_score with other values, and
//        the ignored keys cardinalities and no_such_key, change nothing;
//    K2  predict_at with a key that is not a data input returns
//        predict_at(list()) (both forms).
// ============================================================================
#include <armadillo>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>

#include "AI4BayesCode/composite_block.hpp"

#define main ordermcmcbn_example_main
#include "../examples/OrderMCMCBN.cpp"
#undef main

// An explicit instantiation may name a private member: this gives the test
// access to the wrapper's composite_block (freeze, get_frozen).
template <typename Tag, typename Tag::type Member>
struct expose_member {
    friend typename Tag::type member_of(Tag) { return Member; }
};
struct impl_tag {
    using type = std::unique_ptr<AI4BayesCode::composite_block> OrderMCMCBN::*;
    friend type member_of(impl_tag);
};
template struct expose_member<impl_tag, &OrderMCMCBN::impl_>;

namespace {

using AI4BayesCode::state_map;

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

AI4BayesCode::composite_block& impl(OrderMCMCBN& m) { return *(m.*member_of(impl_tag{})); }

bool same_bits(const arma::vec& a, const arma::vec& b) {
    return a.n_elem == b.n_elem &&
           (a.n_elem == 0 || std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0);
}

bool same_bits(const arma::mat& a, const arma::mat& b) {
    return a.n_rows == b.n_rows && a.n_cols == b.n_cols &&
           (a.n_elem == 0 || std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0);
}

template <class Map>
bool same_maps(const Map& a, const Map& b) {
    if (a.size() != b.size()) return false;
    for (const auto& kv : a) {
        const auto it = b.find(kv.first);
        if (it == b.end() || !same_bits(kv.second, it->second)) return false;
    }
    return true;
}

// Binary chain X0 -> X1 -> ...: each node copies its parent w.p. 1 - flip.
arma::mat chain_data(std::size_t N, std::size_t n, double flip, std::uint64_t seed) {
    std::mt19937_64 g(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);   // U(0, 1), on [0, 1); E[X] = 0.5
    arma::mat X(N, n);
    for (std::size_t r = 0; r < N; ++r) {
        int prev = U(g) < 0.5 ? 1 : 0;
        X(r, 0) = prev;
        for (std::size_t j = 1; j < n; ++j) {
            const int v = U(g) < flip ? 1 - prev : prev;
            X(r, j) = v;
            prev = v;
        }
    }
    return X;
}

// Independent fair binary columns.
arma::mat indep_data(std::size_t N, std::size_t n, std::uint64_t seed) {
    std::mt19937_64 g(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);   // U(0, 1), on [0, 1); E[X] = 0.5
    arma::mat X(N, n);
    for (auto& x : X) x = U(g) < 0.5 ? 1.0 : 0.0;
    return X;
}

const std::size_t n = 4, N = 1500;

std::unique_ptr<OrderMCMCBN> make_model(const arma::mat& data, int seed, bool keep_history) {
    return std::make_unique<OrderMCMCBN>(data, arma::vec(n, arma::fill::value(2.0)), "fk_eq2",
                                         1.0, 3, 20, 4000, 10.0, 0.5, arma::vec(), seed,
                                         keep_history);
}

state_map one(const std::string& k, const arma::vec& v) { state_map m; m[k] = v; return m; }

// Fraction of `sweeps` sweeps whose sampled DAG has an edge between 0 and 1.
double edge01(OrderMCMCBN& m, int sweeps) {
    int hits = 0;
    for (int s = 0; s < sweeps; ++s) {
        m.step(1);
        const arma::vec A = m.get_current().at("sampled_DAG");   // A[i + j*n]: j parent of i
        if (A[0 + 1 * n] != 0.0 || A[1 + 0 * n] != 0.0) ++hits;
    }
    return static_cast<double>(hits) / sweeps;
}

}  // namespace

int main() {
    std::printf("=== test_fix_examples_OrderMCMCBN ===\n");
    const arma::mat D1 = chain_data(N, n, 0.1, 11), D2 = indep_data(N, n, 12),
                    D3 = indep_data(N + 300, n, 13);

    // D1
    auto A = make_model(D1, 5, true);
    A->step(300);
    const auto hA = A->get_history();
    const arma::mat pA = A->predict_at(state_map{}).at("sampled_DAG");
    A->set_current(one("data", arma::vectorise(D2)));
    const state_map curA = A->get_current();
    auto B = make_model(D2, 5, false);
    state_map part;
    part["order"] = curA.at("order");
    part["order_party"] = curA.at("order_party");
    B->set_current(part);
    const auto hA2 = A->get_history();
    check(same_maps(B->get_current(), curA) &&
          same_bits(A->get_current(true).at("data"), arma::vec(arma::vectorise(D2))),
          "D1 get_current() is that of a model built from D2 at the partition; data is D2");
    check(hA2.size() == 2 && same_bits(hA2.at("order"), hA.at("order")) &&
          same_bits(hA2.at("order_log_score"), hA.at("order_log_score")) &&
          same_bits(A->predict_at(state_map{}).at("sampled_DAG"), pA),
          "D1 same N: get_history() and predict_at(list()) keep the stored sweeps");
    A->step(10);
    const auto hA3 = A->get_history();
    check(hA3.at("order").n_rows == 310 && hA3.at("order_log_score").n_rows == 310 &&
          A->predict_at(state_map{}).at("sampled_DAG").n_rows == 310 &&
          same_bits(arma::mat(hA3.at("order").rows(0, 299)), hA.at("order")),
          "D1 10 more sweeps: 310 rows, the first 300 those before the write");

    // D2
    auto C = make_model(D1, 9, false);
    C->step(300);
    const double f1 = edge01(*C, 2000);
    C->set_current(one("data", arma::vectorise(D2)));
    C->step(300);
    const double f2 = edge01(*C, 2000);
    std::printf("D2 frequency of the edge 0~1: %.3f under D1, %.3f after the write of D2\n", f1, f2);
    check(f1 > 0.9 && f2 < 0.3, "D2 step() uses the new data");

    // D3
    const state_map c0 = A->get_current(true);
    const std::size_t rows0 = A->get_history().at("order").n_rows;
    A->set_current(one("data", c0.at("data")));
    const bool same1 = same_maps(A->get_current(true), c0);
    A->set_current(A->get_current(true));
    check(same1 && same_maps(A->get_current(true), c0) &&
          A->get_history().at("order").n_rows == rows0,
          "D3 the current data, and set_current(get_current(TRUE)), change nothing");

    // D4
    arma::vec bad = c0.at("data");
    bad[5] = 2.0;
    int errors = 0;
    for (const arma::vec& v : {bad, arma::vec(7, arma::fill::zeros)}) {
        try { A->set_current(one("data", v)); } catch (const std::exception&) { ++errors; }
    }
    check(errors == 2 && same_maps(A->get_current(true), c0) &&
          A->get_history().at("order").n_rows == rows0,
          "D4 a code outside 0..r-1, a length not a multiple of n: errors, state unchanged");

    // D5
    auto E = make_model(D1, 5, false);
    state_map both = part;
    both["data"] = arma::vectorise(D2);
    E->set_current(both);
    check(same_maps(E->get_current(), B->get_current()),
          "D5 data with (order, order_party): the partition in the block of the new data");

    // D6
    A->set_current(one("data", arma::vectorise(D3)));
    const auto h6 = A->get_history();
    const bool cleared = h6.size() == 1 && h6.at("order").n_rows == 1 &&
                         A->predict_at(state_map{}).at("sampled_DAG").n_rows == 1;
    A->step(5);
    check(cleared && A->get_history().at("order").n_rows == 5 &&
          A->predict_at(state_map{}).at("sampled_DAG").n_rows == 5 &&
          A->get_current(true).at("data").n_elem == (N + 300) * n,
          "D6 a new N clears the stored sweeps");

    // D7
    auto F = make_model(D1, 21, true);
    F->step(50);
    impl(*F).freeze({"order"});
    F->set_current(one("data", arma::vectorise(D2)));
    const auto frozen = impl(*F).get_frozen();
    const state_map cf = F->get_current();
    F->step(3);
    check(frozen.size() == 1 && frozen[0] == "order" && same_maps(F->get_current(), cf) &&
          F->get_history().at("order").n_rows == 53,
          "D7 frozen before a data write: frozen after it, 3 held sweeps are rows");
    F->clear_history();
    F->step(2);
    check(F->get_history().at("order").n_rows == 2 &&
          F->predict_at(state_map{}).at("sampled_DAG").n_rows == 2,
          "D7 clear_history() also empties the sweeps of the replaced block");

    // K1
    auto G = make_model(D1, 3, true);
    G->step(40);
    const state_map g0 = G->get_current(true);
    const std::size_t grows = G->get_history().at("order").n_rows;
    state_map ro;
    ro["sampled_DAG"] = arma::vec(n * n, arma::fill::zeros);
    ro["log_score"] = arma::vec{0.0};
    ro["cardinalities"] = arma::vec(n, arma::fill::value(3.0));
    ro["no_such_key"] = arma::vec{1.0};
    bool threw = false;
    try { G->set_current(ro); } catch (const std::exception&) { threw = true; }
    check(!threw && same_maps(G->get_current(true), g0) &&
          G->get_history().at("order").n_rows == grows,
          "K1 read-only and ignored keys change nothing");

    // K2
    const arma::mat p_all = G->predict_at(state_map{}).at("sampled_DAG");
    const arma::mat p_one = G->predict_at(state_map{}, true).at("sampled_DAG");
    bool k2 = false;
    try {
        k2 = same_bits(G->predict_at(one("X", arma::vec{1.0, 2.0})).at("sampled_DAG"), p_all) &&
             same_bits(G->predict_at(one("X", arma::vec{1.0, 2.0}), true).at("sampled_DAG"), p_one);
    } catch (const std::exception&) {
        k2 = false;
    }
    check(k2, "K2 a key that is not a data input is ignored (both forms)");

    std::printf("%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail,
                g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
