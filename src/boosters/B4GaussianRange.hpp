// SPDX-FileCopyrightText: 2026 Jeremy Martinon
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "boosters/B4GaussianTransform.hpp"
#include <algorithm>
#include <array>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace b4range
{

// Four independent Neumaier sums keep the dependency chains short for SIMD.
struct Sum {
    double value = 0, residual = 0;
    void add(double x)
    {
        const double next = value + x;
        residual += std::abs(value) >= std::abs(x) ? (value - next) + x : (x - next) + value;
        value = next;
    }
};

template <class Term> inline double sum(std::size_t n, Term term)
{
    std::array<Sum, 4> lane{};
    std::size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    // Two native NEON vectors avoid emulation of a single wide vector.
    using Pack = float64x2_t;
    Pack v[2]{}, r[2]{};
    for (; i + 4 <= n; i += 4) {
        const Pack x[2] = {{term(i), term(i + 1)}, {term(i + 2), term(i + 3)}};
        for (int j = 0; j < 2; ++j) {
            const Pack next = vaddq_f64(v[j], x[j]);
            const auto big = vcageq_f64(v[j], x[j]);
            r[j] = vaddq_f64(r[j], vbslq_f64(big, vaddq_f64(vsubq_f64(v[j], next), x[j]),
                                             vaddq_f64(vsubq_f64(x[j], next), v[j])));
            v[j] = next;
        }
    }
    for (int j = 0; j < 4; ++j)
        lane[j] = {v[j / 2][j % 2], r[j / 2][j % 2]};
#elif defined(__AVX__) && (defined(__clang__) || defined(__GNUC__))
    // Keep the same four compensated lanes on AVX.
    using Pack = double __attribute__((vector_size(32)));
    Pack v{}, r{};
    for (; i + 4 <= n; i += 4) {
        const Pack x = {term(i), term(i + 1), term(i + 2), term(i + 3)};
        Pack next = v + x;
        const Pack va = (v < 0) ? -v : v, xa = (x < 0) ? -x : x;
        r += (va >= xa) ? ((v - next) + x) : ((x - next) + v);
        v = next;
    }
    for (int j = 0; j < 4; ++j)
        lane[j] = {v[j], r[j]};
#else
    for (; i + 4 <= n; i += 4)
        for (std::size_t j = 0; j < 4; ++j)
            lane[j].add(term(i + j));
#endif
    for (; i < n; ++i)
        lane[0].add(term(i));
    for (int k = 1; k < 4; ++k) {
        lane[0].add(lane[k].value);
        lane[0].add(lane[k].residual);
    }
    return lane[0].value + lane[0].residual;
}

// Scales below normal range make negligible contributions to a unit norm.
// The local components survive and may contribute later. An exponent below
// -511 with |u| <= 2^100 can omit at most 2^-824 per u^2. With |x-a| <= 2,
// b <= 1, even 2,000,000 omitted v^2 terms total less than 2^-798. Recheck
// small norms with the full exponents before dividing by them.
inline double square_scale(int exponent)
{
    return exponent < -511 ? 0.0 : std::scalbn(1.0, 2 * exponent);
}

// In the scaled path u and prev at each mesh node share a base-2 exponent.
// Rescaling always moves both mantissas together.
template <bool scaled>
inline b4transform::Coefficients stieltjes(const std::vector<double>& x, const std::vector<double>& logs,
                                           int order, double logmass)
{
    const std::size_t m = x.size();
    std::vector<double> u(m), prev(m, 0);
    std::vector<int> exponent;
    std::vector<double> scale;
    if constexpr (scaled) {
        exponent.resize(m);
        scale.resize(m);
    }
    constexpr double ln2 = std::numbers::ln2;
    for (std::size_t i = 0; i < m; ++i) {
        const double log_u = 0.5 * (logs[i] - logmass);
        if constexpr (scaled) {
            if (log_u < -1e8 || log_u > 1)
                throw std::overflow_error("Stieltjes component outside supported exponent range");
            const int e = static_cast<int>(std::floor(log_u / ln2));
            exponent[i] = e;
            scale[i] = square_scale(e);
            u[i] = std::exp(std::fma(-static_cast<double>(e), ln2, log_u));
        } else {
            // Taking sqrt(exp(...)) would erase components well before -1300.
            u[i] = std::exp(log_u);
        }
    }
    b4transform::Coefficients out;
    out.logmass = logmass;
    out.a.resize(order);
    out.b.resize(order - 1);
    double b = 0;
    for (int k = 0; k < order; ++k) {
        const double a = sum(m, [&](std::size_t i) {
            const double t = x[i] * u[i] * u[i];
            if constexpr (scaled)
                return t * scale[i];
            else
                return t;
        });
        if (!std::isfinite(a)) throw std::runtime_error("nonfinite Stieltjes diagonal");
        out.a[k] = a;
        if (k + 1 == order) break;

        // prev holds v until the arrays are swapped, saving a temporary.
        double norm2 = sum(m, [&](std::size_t i) {
            const double v = (x[i] - a) * u[i] - b * prev[i];
            prev[i] = v;
            if constexpr (scaled)
                return (v * v) * scale[i];
            else
                return v * v;
        });
        if constexpr (scaled) {
            if (norm2 < 0x1p-700)
                norm2 = sum(
                    m, [&](std::size_t i) { return std::scalbn(prev[i] * prev[i], 2 * exponent[i]); });
        }
        if (!(norm2 > 0) || !std::isfinite(norm2))
            throw std::runtime_error("invalid Stieltjes norm at degree " + std::to_string(k));
        out.b[k] = b = std::sqrt(norm2);
        u.swap(prev);
        const double inv_b = 1 / b;
        for (std::size_t i = 0; i < m; ++i)
            u[i] *= inv_b;
        if constexpr (scaled) {
            for (std::size_t i = 0; i < m; ++i) {
                const double mag = std::max(std::abs(u[i]), std::abs(prev[i]));
                if (mag < 0x1p-100 || mag > 0x1p100) {
                    if (!(mag > 0) || !std::isfinite(mag))
                        throw std::runtime_error("Stieltjes local component range loss");
                    const int adjust = std::ilogb(mag);
                    exponent[i] += adjust;
                    u[i] = std::scalbn(u[i], -adjust);
                    prev[i] = std::scalbn(prev[i], -adjust);
                    scale[i] = square_scale(exponent[i]);
                }
            }
        }
    }
    return out;
}

inline b4transform::Coefficients construct(const std::vector<double>& x, const std::vector<double>& logs,
                                           int order)
{
    if (order < 1 || order > 2048 || x.size() < static_cast<std::size_t>(order) || x.size() > 2000000 ||
        x.size() != logs.size())
        throw std::invalid_argument("invalid Stieltjes order or mesh");
    for (std::size_t i = 0; i < x.size(); ++i)
        if (!(std::abs(x[i]) <= 1) || !std::isfinite(logs[i]))
            throw std::invalid_argument("invalid Stieltjes coordinate or log weight");
    const auto [lo, hi] = std::minmax_element(logs.begin(), logs.end());
    const double mass = sum(x.size(), [&](std::size_t i) { return std::exp(logs[i] - *hi); });
    const double logmass = *hi + std::log(mass);
    if (!(mass > 0) || !std::isfinite(logmass)) throw std::runtime_error("invalid Stieltjes mass");
    // Keep extra exponent storage off the ordinary path. When even the
    // half-log initialization approaches underflow, retain every component.
    const bool scaled = *lo - logmass < -1300;
    return scaled ? stieltjes<true>(x, logs, order, logmass) : stieltjes<false>(x, logs, order, logmass);
}

// For the normalized measure lambda(z) = 1/sum_k p_k(z)^2. Rescale the
// polynomials and their running norm together before the next square.
inline double log_christoffel_sum(double z, const b4transform::Coefficients& jacobi)
{
    double prev = 0, cur = 1, norm = 1;
    int exponent = 0;
    for (std::size_t k = 0; k < jacobi.b.size(); ++k) {
        double next = ((z - jacobi.a[k]) * cur - (k ? jacobi.b[k - 1] * prev : 0)) / jacobi.b[k];
        if (std::abs(next) >= 0x1p128 || norm >= 0x1p256) {
            if (!std::isfinite(next)) throw std::overflow_error("nonfinite Christoffel component");
            const int shift = std::max(128, next == 0 ? 0 : std::ilogb(std::abs(next)));
            exponent += shift;
            cur = std::scalbn(cur, -shift);
            next = std::scalbn(next, -shift);
            norm = std::scalbn(norm, -2 * shift);
        }
        norm += next * next;
        prev = cur;
        cur = next;
    }
    if (!(norm > 0) || !std::isfinite(norm)) throw std::overflow_error("nonfinite Christoffel sum");
    return std::log(norm) + 2 * exponent * std::numbers::ln2;
}
} // namespace b4range
