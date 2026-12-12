// SPDX-FileCopyrightText: 2026 Jeremy Martinon
// SPDX-License-Identifier: GPL-3.0-or-later
#include "boosters/B4TensorFilling.hpp"
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using Map = sl2cfoamxx::SimplicityConstraint;
const auto lf = LogFactTable(512);

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

void compare(double value, double reference, double relative, double absolute, const char* what) {
    if (!(std::abs(value - reference) <= absolute + relative * std::abs(reference))) {
        std::cerr << std::setprecision(17) << what << " input " << value << " expected " << reference
                  << '\n';
        throw std::runtime_error(what);
    }
}

void check_fold() {
    JobHybridZ a;
    a.rhos = {-1., 2., 1e-16, -2., 1.};
    a.quad_weights = {1., 3., 5., 7., 11.};
    require(b4block::fold_zero(a) == 2, "interleaved fold count");
    require(a.rhos == std::vector<double>{1e-16, 1., 2.} &&
                a.quad_weights == std::vector<double>{5., 12., 10.},
            "preserve near-zero center and full weights");
    a.rhos = {-1., 0., 1.};
    a.quad_weights = {1., 0., 3.};
    require(b4block::fold_zero(a) == 2 && a.quad_weights[0] == 4., "exact central zero");
    a.rhos = {-2., 1.};
    a.quad_weights = {7., 1.};
    auto b = a;
    require(!b4block::fold_zero(b) && a.rhos == b.rhos && a.quad_weights == b.quad_weights,
            "asymmetric grids must not fold");
    b.Dk12 = 2;
    require(!b4block::fold_zero(b), "nonzero sector");
}

template <int Fixed> void check_orientation(int dj, Map map) {
    constexpr std::array<int, 3> I{0, 2, 4};
    constexpr std::array<int, 1> K{0};
    Tensor<double, 5> full({1, 1, 1, 3, 1}, false);
    Tensor<double, 4> one({1, 1, 1, 1}, false);
    harvest_b4_impl<Fixed, 5, 4>(dj, dj, dj, dj, {1, 1, 1}, I, K, 3., lf, full, {0, 0, 0}, false, map,
                                 nullptr);
    harvest_b4_rank4_impl<Fixed, 4>(dj, dj, dj, dj, {1, 1, 1}, 4, K, 3., lf, one, {0, 0, 0}, false,
                                    map);
    require(one.data()[0] != 0.0 && full.data()[1] == 0.0, "i above k or forbidden exchange");
    compare(one.data()[0], full.data()[2], 2e-11, 2e-16, "rank-four versus rank-five, i above k");
}

void check_window() {
    // Different lift maxima and sectors; only equal grids may share tapes.
    constexpr std::array<int, 3> I{1, 3, 5};
    constexpr std::array<int, 5> K{1, 3, 5, 7, 9};
    Tensor<double, 5> full({3, 2, 3, I.size(), K.size()}, false);
    Tensor<double, 4> one({3, 2, 3, K.size()}, false);
    constexpr auto map = Map::gamma_j_p1;
    harvest_b4_impl<4, 5, 4>(2, 3, 3, 2, {3, 2, 3}, I, K, 1.2, lf, full, {0, 0, 0}, false, map,
                             nullptr);
    harvest_b4_rank4_impl<4, 4>(2, 3, 3, 2, {3, 2, 3}, 5, K, 1.2, lf, one, {0, 0, 0}, false, map);
    for (std::size_t k = 0; k < K.size(); ++k) {
        for (int u = 0; u < 18; ++u) {
            const auto x = one.data()[18 * k + u];
            compare(x, full.data()[18 * (3 * k + 2) + u], 1e-11, 1e-17,
                    "coalesced rank-four versus rank-five");
        }
    }
    Tensor<double, 4> alone({1, 1, 1, 1}, false);
    harvest_b4_rank4_impl<4, 4>(2, 3, 3, 2, {1, 1, 1}, 5, std::array{3}, 1.2, lf, alone, {1, 1, 1},
                                false, map);
    compare(alone.data()[0], one.data()[18 + 1 + 3 + 6], 2e-9, 1e-14, "singleton versus wider window");
}

void check_anchors() {
    Tensor<double, 4> value({1, 1, 1, 1}, false);
    constexpr auto map = Map::gamma_j;
    for (double gamma : {0., 3.}) {
        harvest_b4_rank4_impl<4, 4>(0, 0, 0, 0, {1, 1, 1}, 0, std::array{0}, gamma, lf, value,
                                    {0, 0, 0}, false, map);
        compare(value.data()[0], std::pow(std::numbers::pi, 3) / 120., 2e-12, 0., "zero anchor");
    }
    harvest_b4_rank4_impl<4, 4>(0, 4, 2, 4, {1, 1, 1}, 4, std::array{0}, 3., lf, value, {2, 0, 1},
                                false, map);
    compare(value.data()[0], -5.71855433945483735e-6, 1e-9, 0., "odd lift, external zero");
    harvest_b4_rank4_impl<2, 4>(4, 4, 4, 4, {1, 1, 1}, 0, std::array{4}, 3., lf, value, {1, 1, 1},
                                false, map);
    compare(value.data()[0], 1.22794746565801374e-4, 1e-9, 0., "odd lift, physical zero");

    // Low coupled spin and large unequal lifts. The former logarithmic
    // quadrature returned the wrong sign for this coefficient.
    harvest_b4_rank4_impl<4, 4>(4, 4, 4, 4, {1, 1, 1}, 4, std::array{4}, 3., lf, value, {64, 64, 2},
                                false, map);
    compare(value.data()[0], 3.1363804267566078561e-10, 2e-8, 0., "lift 64 at low k");
}
} // namespace

int main() try {
    check_fold();
    check_window();
    check_anchors();
    for (auto map : {Map::gamma_j, Map::gamma_j_p1})
        for (int dj : {2, 3}) {
            check_orientation<1>(dj, map);
            check_orientation<2>(dj, map);
            check_orientation<3>(dj, map);
            check_orientation<4>(dj, map);
        }
    bool refused = false;
    try {
        b4block::workspace_cells(1000000, 1000000, 1);
    } catch (const b4utils::ResourceLimitFailure&) {
        refused = true;
    }
    require(refused, "packed index overflow");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
