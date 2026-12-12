// SPDX-License-Identifier: BSD-3-Clause
// C++ adaptation of LAPACK DSTERF (Pal-Walker-Kahan QL/QR).
// https://netlib.org/lapack/double/dsterf.f
// Copyright (c) 1992-2023 The University of Tennessee and The University
// of Tennessee Research Foundation, 2000-2023 The University of California
// Berkeley, 2006-2023 The University of Colorado Denver.
// See third-party/lapack_eigen/LICENSE.txt for redistribution terms.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace b4tridiagonal
{

// A symmetric 2x2 block after range scaling. Recover the smaller eigenvalue
// by division of the determinant, avoiding cancellation in trace - gap.
inline void solve_two(double& a, double& d, double b)
{
    if (std::abs(a) < std::abs(d)) std::swap(a, d);
    const double trace = a + d;
    const double big = 0.5 * (trace + std::copysign(std::hypot(a - d, 2 * b), trace));
    d = big == 0 ? 0 : (a / big) * d - (b / big) * b;
    a = big;
}

// A zero off-diagonal splits the problem. Signed off-diagonals and repeated
// eigenvalues are allowed here. A Gaussian Jacobi matrix is stricter.
inline std::vector<double> eigenvalues(std::vector<double> d, std::vector<double> e)
{
    if (d.size() > 2048 || e.size() != (d.empty() ? 0 : d.size() - 1))
        throw std::invalid_argument("tridiagonal eigensolver shape/order");
    for (double x : d)
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite diagonal");
    for (double x : e)
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite off-diagonal");
    constexpr double eps = 0.5 * std::numeric_limits<double>::epsilon();
    const int n = static_cast<int>(d.size());
    int iterations = 0;
    for (int first = 0, last; first < n; first = last + 1) {
        last = first;
        double magnitude = std::abs(d[first]);
        while (last + 1 < n) {
            const double small = eps * std::sqrt(std::abs(d[last])) * std::sqrt(std::abs(d[last + 1]));
            if (std::abs(e[last]) <= small) break;
            magnitude = std::max({magnitude, std::abs(e[last]), std::abs(d[last + 1])});
            ++last;
        }
        if (last == first) continue;

        // Reversing both axes turns QR into QL. Put the smaller end first.
        if (std::abs(d[last]) < std::abs(d[first])) {
            std::reverse(d.begin() + first, d.begin() + last + 1);
            std::reverse(e.begin() + first, e.begin() + last);
        }
        const int shift = (magnitude < 0x1p-350 || magnitude > 0x1p350) ? -std::ilogb(magnitude) : 0;
        if (shift) {
            for (int i = first; i <= last; ++i)
                d[i] = std::scalbn(d[i], shift);
            for (int i = first; i < last; ++i)
                e[i] = std::scalbn(e[i], shift);
        }
        for (int i = first; i < last; ++i)
            e[i] *= e[i];

        for (int lo = first; lo < last;) {
            int hi = lo;
            while (hi < last && e[hi] > eps * eps * std::abs(d[hi] * d[hi + 1]))
                ++hi;
            if (hi == lo) {
                ++lo;
                continue;
            }
            if (hi == lo + 1) {
                solve_two(d[lo], d[hi], std::sqrt(e[lo]));
                lo += 2;
                continue;
            }
            if (iterations == 30 * n)
                throw std::runtime_error(
                    "tridiagonal eigensolver did not converge, n=" + std::to_string(n) + " iterations=" +
                    std::to_string(iterations) + " maxabs=" + std::to_string(magnitude));
            ++iterations;
            const double off = std::sqrt(e[lo]);
            const double t = (d[lo + 1] - d[lo]) / (2 * off);
            const double shift_value = d[lo] - off / (t + std::copysign(std::hypot(t, 1.), t));
            double c = 1, s = 0, g = d[hi] - shift_value, p = g * g;
            for (int i = hi - 1; i >= lo; --i) {
                const double b2 = e[i], r = p + b2;
                if (i + 1 < hi) e[i + 1] = s * r;
                const double prev_c = c, prev_g = g;
                c = p / r;
                s = b2 / r;
                g = c * (d[i] - shift_value) - s * prev_g;
                d[i + 1] = prev_g + (d[i] - g);
                p = c == 0 ? prev_c * b2 : g * g / c;
            }
            e[lo] = s * p;
            d[lo] = shift_value + g;
            if (!std::isfinite(d[lo]) || !std::isfinite(e[lo]))
                throw std::runtime_error("nonfinite PWK sweep");
        }
        for (int i = first; i <= last; ++i) {
            if (shift) d[i] = std::scalbn(d[i], -shift);
            if (!std::isfinite(d[i])) throw std::overflow_error("nonfinite PWK eigenvalue");
        }
    }
    std::sort(d.begin(), d.end());
    return d;
}

} // namespace b4tridiagonal
