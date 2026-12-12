// SPDX-FileCopyrightText: 2026 Jeremy Martinon
// SPDX-License-Identifier: GPL-3.0-or-later
#include "boosters/B4AdaptedGaussian.hpp"

#include <iostream>

namespace
{
using namespace b4gauss;

void require(bool ok, const char* message)
{
    if (!ok) throw std::runtime_error(message);
}

void check_shared_rules()
{
    // Compare both interlaced families to the Stieltjes rule built directly
    // from each leaf's own weight, including the half-integer cases.
    for (int parity : {0, 1}) {
        Parameters p{{12 + parity, 14, 9 + parity, 15}, parity, 20 + parity, 18 + parity, 8, 1.2, true};
        for (; p.dnu <= p.dk; p.dnu += 2) {
            const Weight weight(p);
            const auto shared = cached(p);
            const auto direct =
                finish_rule(weight, radius(p), construct_measure(weight, node_count(p), radius(p)));
            require(shared->rho.size() == direct.rho.size(), "incorrect child order");
            for (std::size_t i = 0; i < direct.rho.size(); ++i) {
                require(std::abs(shared->rho[i] - direct.rho[i]) < 1e-10, "incorrect QR node");
                require(std::abs(shared->jac[i] / direct.jac[i] - 1) < 1e-10, "incorrect QR weight");
            }
        }
    }
}

void check_large_lifts()
{
    // At j=0, i=0, k=256 the degree-1026 moment has an independent
    // elementary form, pi^6 * integral over the real line of
    // x^1024 sinh(pi*x)^2 / (cosh(pi*x/2)^8 prod_{m=1}^256(m^2+x^2)).
    // Reference computed in 55-digit decimal arithmetic on [-500,500],
    // with trapezoid spacings 1/2, 1/4 and 1/8. The moment exceeds DBL_MAX.
    constexpr double log_moment = 1511.7893856797149356169;
    const Parameters p{{0, 0, 0, 0}, 0, 0, 512, 512, 3., false};
    const Weight weight(p);
    const auto source = weight.factor_sources();
    const auto rule = cached(p);
    require(rule->rho.size() == 514, "incorrect high-degree order");
    double ratio = 0;
    for (std::size_t i = 0; i < rule->rho.size(); ++i) {
        const double x = rule->rho[i];
        ratio += rule->jac[i] *
                 std::exp(weight.log_weight(x, source) + 1026 * std::log(std::abs(x)) - log_moment);
    }
    require(std::abs(ratio - 1) < 1e-9, "lost high-degree moment");
}
} // namespace

int main()
{
    try {
        for (double scale : {0x1p-900, 1., 0x1p900}) {
            const auto z = b4tridiagonal::eigenvalues({2 * scale, 2 * scale, 2 * scale, -scale, -scale},
                                                      {-scale, scale, 0, 0});
            require(z[0] == -scale && z[1] == -scale, "incorrect tridiagonal split");
            for (int i = 0; i < 3; ++i)
                require(std::abs(z[i + 2] / scale - (2 + (i - 1) * std::numbers::sqrt2)) < 3e-14,
                        "inaccurate scaled eigenvalue");
        }
        check_shared_rules();
        check_large_lifts();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
