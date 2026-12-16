// SPDX-FileCopyrightText: 2026 Jeremy Martinon
// SPDX-License-Identifier: GPL-3.0-or-later

#include "boosters/B4TensorFilling.hpp"

#include <array>
#include <cmath>
#include <iostream>

// Make the three predictions distinct so the test detects a disabled weight,
// a missing branch mask or a spectral weight shared between lanes.
template <unsigned Mask>
static bool test_consensus(int npt)
{
    ThreadWorkspaceTileZ<4> ws;
    ws.init_dims(0, 0, 0);
    ws.resize(3, 3, 3);
    ws.resize_rho_lookups(4);
    const int ic = ws.get_idx(4, 4, 4);
    FusedOpZ op{};
    op.ic = ic;
    op.dj = 4;
    op.mask = Mask;
    for (auto& branch : op.c) branch[1] = 1.0;
    const TapeChunkZ chunk{Mask, 0, 1, {2.0, 3.0}};
    double rho[4]{}, sq[20]{}, inv[20]{}, sqinv[20]{};
    for (int l = 0; l < 4; ++l) {
        ws.cell_R(ic - ws.stride1)[l] = 2.0;
        ws.cell_R(ic - ws.stride2)[l] = -3.0;
        ws.cell_R(ic - 1)[l] = 7.0;
        ws.cell_R(ic)[l] = 42.0;
        inv[16 + l] = 1.0;
        if constexpr (b4_use_energy_weights)
            ws.rho_energy.aligned_data()[16 + l] = 4.0 + l;
    }
    execute_fused_tile<4, Mask>({op}, chunk, rho, npt, ws, sq, inv, sqinv);
    for (int l = 0; l < 4; ++l) {
        // Unit local gains give equal weights in the original rule.
        const double a = (Mask & 1) ? (b4_use_energy_weights ? 2.0 : 1.0) : 0.0;
        const double b = (Mask & 2) ? (b4_use_energy_weights ? 3.0 : 1.0) : 0.0;
        const double c = (Mask & 4) ? (b4_use_energy_weights ? 4.0 + l : 1.0) : 0.0;
        const double expected = l < npt ? (2*a - 3*b + 7*c)/(a + b + c) : 42.0;
        if (!(std::abs(ws.cell_R(ic)[l] - expected) < 3e-15)) return false;
    }
    return true;
}

int main()
{
    if (b4_energy_weight(0.0, 0.0, 0.0) != 0.0 ||
        b4_energy_weight(0.5, 0.5, 2.0) != 0.0 ||
        !(std::abs(b4_energy_weight(1.5, 0.5, -2.0) - 25.0/18.0) < 5e-16))
        return 1;
    for (int n : {3, 4}) {
        if (!test_consensus<1>(n) || !test_consensus<2>(n) ||
            !test_consensus<3>(n) || !test_consensus<4>(n) ||
            !test_consensus<5>(n) || !test_consensus<6>(n) ||
            !test_consensus<7>(n)) {
            std::cerr << "Unexpected recurrence consensus for tile length " << n << '\n';
            return 1;
        }
    }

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
