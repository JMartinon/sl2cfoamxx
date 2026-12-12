// SPDX-FileCopyrightText: 2026 Jeremy Martinon
// SPDX-License-Identifier: GPL-3.0-or-later
#include "boosters/ClosedKappaSeed.hpp"
#include "boosters/B4_function.hpp"

#include <cmath>
#include <iostream>

int main() {
    // Workspace magnitudes from an independent 100-decimal-digit evaluation
    // of the Gamma expression, including sqrt(dim j1 dim j2 dim J0). The cases
    // at rho = -r1-r2 exercise the removable singularity.
    struct Case {
        int a, b, dnu;
        double r1, r2, rho, expected;
    };
    constexpr Case cases[]{{0, 0, 0, 0., 0., 0., 2.221441469079183},
                           {0, 1, 1, 0., 0.05, -0.05, 0.8914022932248575},
                           {1, 2, 3, 0.05, 0.1, -0.15000000000000002, 0.34856587976035364},
                           {0, 100, 100, 0., 150., -150., 1.0723321422287795e-94},
                           {0, 99, 99, 0., 148.5, -148.5, 8.99267352919078e-94},
                           {1, 99, 0, 1.5, 148.5, 0.137, 1.6903001848965512e-72},
                           {100, 100, 2, 150., 150., -300., 3.7276025173977574e-35},
                           {100, 100, 100, 150., 150., -299.99999999, 4.324445545550263e-58},
                           {100, 100, 100, 150., 150., -300.00000001, 4.324445481077205e-58},
                           {99, 100, 1, 151.5, 153., 2.93, 0.017514169881053785},
                           {7, 16, 9, 10.5, 24., -13.5, 7.065052831332471e-08}};
    const auto factorials = LogFactTable(100);
    // A saturated pair needs the last factorial, (2 * 100 + 1)!.
    const auto edge = b4seed::make_plan(100, 100, 200, 0., factorials);
    if (!std::isfinite(edge.log_prefactor)) return 4;
    try {
        b4seed::make_plan(100, 100, 200, 0., std::span(factorials).first(201));
        return 5;
    } catch (const std::invalid_argument&) {
    }
    for (const auto& c : cases) {
        const auto external = b4seed::external_logabs(c.a, c.b, c.r1, c.r2);
        const auto plan = b4seed::make_plan(c.a, c.b, c.dnu, external, factorials);
        const double got = plan(c.r1, c.r2, c.rho);
        if (!(std::abs(got / c.expected - 1.) < 2e-11)) {
            std::cerr << "Seed mismatch at " << c.a << ' ' << c.b << ' ' << c.dnu << '\n';
            return 1;
        }
    }
    try {
        b4seed::make_plan(1, 2, 0, 0., factorials);
        return 2;
    } catch (const std::invalid_argument&) {
    }
    try {
        const auto plan = b4seed::make_plan(2, 2, 0, b4seed::external_logabs(2, 2, 0., 0.), factorials);
        plan(0., 0., 2000.);
        return 3;
    } catch (const b4utils::NumericalFailure&) {
    }
    return 0;
}
