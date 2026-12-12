// SPDX-FileCopyrightText: 2026 Jeremy Martinon
// SPDX-License-Identifier: GPL-3.0-or-later

#include "boosters/B4TensorFilling.hpp"

#include <array>
#include <cmath>
#include <iostream>

int main()
{
    // Doubled boundary spins and intertwiner channels; physical lift offsets.
    // The independent rapidity integral gives the same signed coefficient at
    // two quadrature densities. The old first-leg route gives +3.52e-4.
    const std::array<int, 1> boundary_i{48};
    const std::array<int, 1> lifted_k{176};
    Tensor<double, 5> output({1, 1, 1, 1, 1}, true);
    harvest_b4_impl<4, 5, 4>(
        48, 48, 47, 1, {1, 1, 1}, boundary_i, lifted_k, 0.1,
        LogFactTable(180), output, {64, 63, 64}, false,
        sl2cfoamxx::SimplicityConstraint::gamma_j, nullptr);

    constexpr double reference = -4.414242963715578e-8;
    const double value = output.data()[0];
    if (!std::isfinite(value) || std::abs(value - reference) > 1e-8 * std::abs(reference)) {
        std::cerr << "Unexpected signed booster coefficient: " << value
                  << " (expected " << reference << ")\n";
        return 1;
    }

    // Mixed-spin regression: keep the canonical (0,50)|(50,0) pairing and
    // every admissible spectral nu. The odd lift vanishes by exchange
    // symmetry. At lift 32 the old single-branch propagation gave the wrong
    // sign and a value about seventy times too large. These are stored
    // boosters, including the library's sqrt(d_i*d_k) normalization.
    const std::array<int, 1> mixed_i{100};
    for (const int lift : {31, 32}) {
        const std::array<int, 1> mixed_k{100 + 2 * lift};
        Tensor<double, 5> mixed_output({1, 1, 1, 1, 1}, true);
        harvest_b4_impl<4, 5, 16>(
            0, 100, 100, 0, {1, 1, 1}, mixed_i, mixed_k, 3.0,
            LogFactTable(1000), mixed_output,
            {static_cast<std::size_t>(lift),
             static_cast<std::size_t>(lift),
             static_cast<std::size_t>(lift)}, false,
            sl2cfoamxx::SimplicityConstraint::gamma_j, nullptr);
        const double mixed_reference = lift == 31
            ? 0.0 : -7.9410160425083816e-7;
        const double mixed_tolerance = lift == 31
            ? 5e-15 : 1e-8 * std::abs(mixed_reference);
        const double mixed_value = mixed_output.data()[0];
        if (!std::isfinite(mixed_value) ||
            std::abs(mixed_value - mixed_reference) > mixed_tolerance) {
            std::cerr << "Mixed-spin booster regression at lift " << lift
                      << ": " << mixed_value << " (expected "
                      << mixed_reference << ")\n";
            return 1;
        }
    }
    return 0;
}
