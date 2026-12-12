// SPDX-FileCopyrightText: 2026 Jeremy Martinon
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace b4transform
{
struct Coefficients {
    std::vector<double> a, b;
    double logmass = 0;
};
struct Workspace {
    std::vector<double> diagonal, super;
};

// Change dmu(x) to constant*((x-t)^2+s^2)*dmu(x), s>0.
// The input contains N+1 diagonal coefficients and N off-diagonals;
// the output contains N and N-1 respectively. Mantissas remain binary64.
// QR of J-(t+i*s)I gives R^*R=(J-tI)^2+s^2I. Its positive-diagonal
// R is real in exact arithmetic. Complex Givens rotations compute R
// without subtracting squared Cholesky entries, which can lose positivity.
inline void quadratic(Coefficients& coefficients, double t, double s, double logconstant,
                      Workspace& workspace)
{
    auto& a = coefficients.a;
    auto& b = coefficients.b;
    const std::size_t m = a.size();
    if (m < 2 || b.size() + 1 != m || !(s > 0) || !std::isfinite(t) || !std::isfinite(s) ||
        !std::isfinite(logconstant))
        throw std::invalid_argument("invalid quadratic Gaussian transform");
    auto& d = workspace.diagonal;
    auto& e = workspace.super;
    d.resize(m - 1);
    e.resize(m - 1);
    double fr = a[0] - t, fi = -s, vr = b[0], vi = 0;
    for (std::size_t k = 0; k < m - 1; ++k) {
        if (!(b[k] > 0) || !std::isfinite(a[k]) || !std::isfinite(b[k]))
            throw std::runtime_error("invalid input Jacobi coefficient");
        const double r = std::hypot(fr, fi, b[k]);
        if (!(r > 0) || !std::isfinite(r))
            throw std::runtime_error("Gaussian quadratic QR diagonal is invalid");
        const double nd = a[k + 1] - t;
        d[k] = r;
        e[k] = (fr * vr + fi * vi + b[k] * nd) / r;
        const double nr = (fr * nd + fi * s - b[k] * vr) / r;
        const double ni = (fi * nd - fr * s - b[k] * vi) / r;
        if (k + 2 < m) {
            vr = fr * b[k + 1] / r;
            vi = fi * b[k + 1] / r;
        }
        fr = nr;
        fi = ni;
    }
    const double newmass = coefficients.logmass + logconstant + 2 * std::log(d[0]);
    if (!std::isfinite(newmass)) throw std::runtime_error("Gaussian transformed log mass is invalid");
    // J_new=R^{-T} J R^T. Only its tridiagonal entries are required.
    double previous = 0;
    for (std::size_t i = 0; i < m - 1; ++i) {
        const double term = b[i] * e[i] / d[i];
        a[i] += term - previous;
        previous = term;
        if (!std::isfinite(a[i])) throw std::runtime_error("Gaussian transformed diagonal is invalid");
        if (i + 2 < m) {
            b[i] *= d[i + 1] / d[i];
            if (!(b[i] > 0) || !std::isfinite(b[i]))
                throw std::runtime_error("Gaussian transformed off-diagonal is invalid");
        }
    }
    a.resize(m - 1);
    b.resize(m - 2);
    coefficients.logmass = newmass;
}
} // namespace b4transform
