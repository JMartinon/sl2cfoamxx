// SPDX-FileCopyrightText: 2026 Jeremy Martinon
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "core/Failure.hpp"
#include "wigner/ln_gamma.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>

namespace b4seed {

// Shared by all sectors of an ordered pair. Spin arguments are doubled.
inline double external_logabs(int a, int b, double r1, double r2) {
    return ln_gamma_logabs(1.0 + 0.5 * a, std::abs(r1))
         + ln_gamma_logabs(1.0 + 0.5 * b, std::abs(r2));
}

// At the lowest coupled spin the magnetic sum reduces to a factorial ratio
// and four Gamma factors. Only the positive magnitude enters the real tape.
struct Plan {
    int dJ0;
    double log_prefactor;
    double log_dimension;
    std::array<double, 4> gamma_re;

    double operator()(double r1, double r2, double rho) const {
        const std::array<double, 4> gamma_im{
            0.5 * (rho - (r1 + r2)), 0.5 * (r1 - r2 + rho),
            0.5 * (rho - (r1 - r2)), 0.5 * (r1 + r2 + rho)
        };

        // Reflect the inverse Gamma and its normalization together. At
        // r1+r2+rho=0 each can vanish while their ratio remains finite.
        constexpr double log_pi_sqrt_two = 1.49130347612937282885204341208;
        double log_seed = log_prefactor
            - ln_gamma_logabs(1.0 + 0.5 * dJ0, std::abs(rho)) - log_pi_sqrt_two;
        for (int k = 0; k < 4; ++k)
            log_seed += ln_gamma_logabs(gamma_re[k], std::abs(gamma_im[k]));

        // F0 = sqrt(dim j1 dim j2 dim J0) * S0. A separate exp(log S0)
        // could underflow even when the workspace value is representable.
        const double f = std::exp(log_seed + log_dimension);
        if (!(f > 0.0) || !std::isfinite(f))
            throw b4utils::NumericalFailure("minimal booster seed outside binary64 range");
        return f;
    }
};

inline Plan make_plan(int a, int b, int dnu, double external,
                      std::span<const double> log_factorials) {
    if (a < 0 || b < 0 || dnu < 0 || dnu > a + b || ((a + b + dnu) & 1))
        throw std::invalid_argument("inadmissible booster seed sector");

    const int h = a + b;
    const int d = a - b;
    const int j = std::max(std::abs(d), dnu);
    const int last = (h + j) / 2 + 1;
    if (static_cast<std::size_t>(last) >= log_factorials.size())
        throw std::invalid_argument("incomplete booster seed factorial table");
    const auto lf = log_factorials;
    const double log_q = lf[j]
        - 0.5 * (lf[(j + d) / 2] + lf[(j - d) / 2]
               + lf[(j + dnu) / 2] + lf[(j - dnu) / 2])
        + 0.5 * (lf[a] + lf[b] - std::log(j + 1.0)
               - lf[(h - j) / 2] - lf[last]);
    return {j, log_q - external, 0.5 * std::log((a + 1.0) * (b + 1.0) * (j + 1.0)),
            {0.5 + 0.25 * (h - dnu), 0.5 + 0.25 * std::abs(d + dnu),
             0.5 + 0.25 * std::abs(d - dnu), 0.5 + 0.25 * (h + dnu)}};
}

} // namespace b4seed
