// SPDX-FileCopyrightText: 2026 Jeremy Martinon
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "boosters/B4GaussianParent.hpp"
#include "boosters/B4GaussianRange.hpp"
#include "boosters/B4Tridiagonal.hpp"
#include "wigner/ln_gamma.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace b4gauss
{

inline constexpr int auxiliary_order = 16;
inline constexpr double auxiliary_step = 2.0;

// Spins are doubled, lift increments are ordinary integers. di, dk and
// total_lift are upper bounds over the entire requested block.
struct Parameters {
    std::array<int, 4> dj{};
    int dnu = 0, di = 0, dk = 0, total_lift = 0;
    double gamma = 0;
    bool shifted = false;
};

struct Rule {
    std::vector<double> rho, jac;
};

// The common positive measure absorbs the Gamma factors. Its remaining
// polynomial degree bounds every intertwiner and lift in this sector.
inline int node_count(const Parameters& p)
{
    const int j12 = std::max(std::abs(p.dj[0] - p.dj[1]), p.dnu);
    const int j34 = std::max(std::abs(p.dj[2] - p.dj[3]), p.dnu);
    const auto degree = std::int64_t(2) + p.total_lift + p.di + p.dk - j12 - j34;
    if (degree < 0 || (degree + 2) / 2 > 1024)
        throw std::length_error("unsupported Gaussian quadrature order");
    return static_cast<int>((degree + 2) / 2);
}

inline void validate(const Parameters& p)
{
    if (p.dnu < 0 || p.di < p.dnu || p.dk < p.dnu || p.total_lift < 0 || !std::isfinite(p.gamma) ||
        p.gamma < 0 || ((p.di ^ p.dnu) & 1) || ((p.dk ^ p.dnu) & 1))
        throw std::invalid_argument("invalid Gaussian booster labels");
    for (int pair = 0; pair < 2; ++pair) {
        const int j1 = p.dj[2 * pair], j2 = p.dj[2 * pair + 1];
        const auto h = static_cast<std::int64_t>(j1) + j2;
        if (j1 < 0 || j2 < 0 || p.dnu > h || ((h + p.dnu) & 1))
            throw std::invalid_argument("inadmissible Gaussian seed sector");
        if (h > std::numeric_limits<int>::max())
            throw std::length_error("unsupported Gaussian spin sum");
    }
}

// The degree plus twice the minimum pair spins is sector independent.
// All sectors of a block therefore use the same finite support.
inline double radius(const Parameters& p)
{
    const double core =
        p.gamma * (0.5 * std::max(p.dj[0] + p.dj[1], p.dj[2] + p.dj[3]) + 2 * int(p.shifted));
    double degree_sum = 2.0 + p.total_lift + p.di + p.dk + 20;
    for (int j : p.dj)
        degree_sum += j;
    return core + std::max(40., 3 * degree_sum / (2 * std::numbers::pi));
}

// For small positive half-grid arguments use the exact recurrence from
// |Gamma(1/2+iy)|^2 = pi/cosh(pi*y) or |Gamma(1+iy)|^2 = pi*y/sinh(pi*y).
inline double loggamma_abs_squared(double a, double y)
{
    y = std::abs(y);
    if (a > 8) return 2 * ln_gamma_logabs(a, y);
    const bool half = (static_cast<int>(2 * a) & 1) != 0;
    const double t = std::numbers::pi * y;
    constexpr double logpi = 1.14472988584940017414342735135;
    double value = 0;
    if (half)
        value = logpi - t + std::numbers::ln2 - std::log1p(std::exp(-2 * t));
    else if (y != 0)
        value = std::log(t) - t + std::numbers::ln2 - std::log(-std::expm1(-2 * t));
    for (double s = half ? 0.5 : 1.; s < a; s += 1)
        value += std::log(s * s + y * y);
    return value;
}

struct Weight {
    b4parent::Shapes a{}, b{};
    double I, K;

    explicit Weight(const Parameters& p) : I(0.5 * p.di), K(0.5 * p.dk)
    {
        const double nu = 0.5 * p.dnu;
        for (int pair = 0; pair < 2; ++pair) {
            const double j1 = 0.5 * p.dj[2 * pair], j2 = 0.5 * p.dj[2 * pair + 1];
            const double h = j1 + j2, d = j1 - j2;
            const double r1 = p.gamma * (j1 + int(p.shifted)), r2 = p.gamma * (j2 + int(p.shifted));
            a[4 * pair] = (1 + h - nu) / 2;
            a[4 * pair + 1] = (1 + std::abs(d + nu)) / 2;
            a[4 * pair + 2] = (1 + std::abs(d - nu)) / 2;
            a[4 * pair + 3] = (1 + h + nu) / 2;
            b[4 * pair] = r1 + r2;
            b[4 * pair + 1] = r2 - r1;
            b[4 * pair + 2] = r1 - r2;
            b[4 * pair + 3] = -r1 - r2;
        }
    }

    // Reuse identical Gamma factors without changing the order of the sum.
    std::array<int, 8> factor_sources() const
    {
        std::array<int, 8> source;
        for (int j = 0; j < 8; ++j) {
            source[j] = j;
            for (int t = 0; t < j; ++t) {
                if (a[t] == a[j] && b[t] == b[j]) {
                    source[j] = t;
                    break;
                }
            }
        }
        return source;
    }

    double log_weight(double rho, const std::array<int, 8>& source) const
    {
        const double first = loggamma_abs_squared(1 + I, rho);
        double value = -first - (K == I ? first : loggamma_abs_squared(1 + K, rho));
        std::array<double, 8> factor;
        for (int j = 0; j < 8; ++j) {
            if (source[j] == j) factor[j] = loggamma_abs_squared(a[j], (rho - b[j]) / 2);
            value += factor[source[j]];
        }
        return value;
    }
};

// The same panel rule serves every measure. Build its positive half once.
struct Legendre {
    std::array<double, auxiliary_order> x, w;

    Legendre()
    {
        constexpr int n = auxiliary_order;
        auto evaluate = [](double z) {
            double p0 = 1, p1 = z;
            for (int k = 2; k <= n; ++k) {
                const double next = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k;
                p0 = p1;
                p1 = next;
            }
            return std::pair{p1, n * (z * p1 - p0) / (z * z - 1)};
        };
        for (int i = 0; i < (n + 1) / 2; ++i) {
            double z = std::cos(std::numbers::pi * (i + 0.75) / (n + 0.5));
            for (int it = 0; it < 100; ++it) {
                const auto [p, dp] = evaluate(z);
                const double dz = p / dp;
                z -= dz;
                if (std::abs(dz) <= 4 * std::numeric_limits<double>::epsilon()) break;
                if (it == 99) throw std::runtime_error("auxiliary Legendre root did not converge");
            }
            const double dp = evaluate(z).second;
            x[i] = -z;
            x[n - i - 1] = z;
            w[i] = w[n - i - 1] = 2 / ((1 - z * z) * dp * dp);
        }
    }
};

// Split at zero and Gamma centers before limiting each panel's width.
inline std::vector<double> panel_edges(const Weight& weight, double R)
{
    if (!(R > 0) || !std::isfinite(R)) throw std::invalid_argument("nonfinite Gaussian support");
    const double tol = 16 * std::numeric_limits<double>::epsilon() * std::max(1., R);
    std::vector<double> anchors{-R, 0, R};
    for (double center : weight.b)
        if (std::abs(center) > tol && std::abs(center) < R - tol) anchors.push_back(center);
    // The closest Gamma poles are one unit off the real axis. Limit the
    // first panel on either side of each center without refining the tails.
    const auto centers = anchors.size();
    for (std::size_t i = 1; i < centers; ++i) {
        const double b = anchors[i];
        if (std::abs(b) < R - 1) {
            anchors.push_back(b - 1);
            anchors.push_back(b + 1);
        }
    }
    std::sort(anchors.begin(), anchors.end());
    constexpr std::size_t limit = 2000000 / auxiliary_order;
    std::vector<double> edges{-R};
    for (double end : anchors) {
        const double begin = edges.back(), gap = end - begin;
        if (gap <= tol) continue;
        const double count = std::ceil(gap / auxiliary_step);
        if (!(count >= 1 && count <= limit + 1 - edges.size()))
            throw std::length_error("unsupported Gaussian auxiliary mesh size");
        const int n = static_cast<int>(count);
        for (int i = 1; i < n; ++i)
            edges.push_back(begin + i * (gap / n));
        edges.push_back(end);
    }
    return edges;
}

inline b4transform::Coefficients construct_measure(const Weight& weight, int order, double R)
{
    static const Legendre gl;
    const auto edges = panel_edges(weight, R);
    const auto m = (edges.size() - 1) * auxiliary_order;
    const auto source = weight.factor_sources();
    std::vector<double> x(m), logs(m);
    std::size_t index = 0;
    for (std::size_t p = 1; p < edges.size(); ++p) {
        const double half = 0.5 * (edges[p] - edges[p - 1]), center = edges[p - 1] + half;
        if (!(half > 0) || !std::isfinite(half))
            throw std::runtime_error("invalid Gaussian panel width");
        for (int k = 0; k < auxiliary_order; ++k) {
            const double rho = center + half * gl.x[k];
            x[index] = rho / R;
            logs[index++] = weight.log_weight(rho, source) + std::log(half * gl.w[k]);
        }
    }
    return b4range::construct(x, logs, order);
}

inline Rule finish_rule(const Weight& weight, double R, const b4transform::Coefficients& jacobi)
{
    for (double x : jacobi.b)
        if (!(x > 0) || !std::isfinite(x)) throw std::runtime_error("invalid Jacobi off-diagonal");
    const auto z = b4tridiagonal::eigenvalues(jacobi.a, jacobi.b);
    const auto source = weight.factor_sources();
    Rule out;
    out.rho.resize(z.size());
    out.jac.resize(z.size());
    for (std::size_t i = 0; i < z.size(); ++i) {
        if (i && !(z[i - 1] < z[i])) throw std::runtime_error("indistinct Gaussian nodes");
        out.rho[i] = R * z[i];
        // The recurrence already includes the envelope w, so pass lambda/w
        // to the contraction. logmass includes the physical panel widths.
        const double logsum = b4range::log_christoffel_sum(z[i], jacobi);
        out.jac[i] = std::exp(jacobi.logmass - logsum - weight.log_weight(out.rho[i], source));
        if (!std::isfinite(out.rho[i]) || !(out.jac[i] > 0) || !std::isfinite(out.jac[i]))
            throw std::overflow_error("nonrepresentable Gaussian integration factor");
    }
    return out;
}

inline auto key(const Parameters& p)
{
    return std::tuple{p.dj,     p.dnu, p.di, p.dk, p.total_lift, std::bit_cast<std::uint64_t>(p.gamma),
                      p.shifted};
}

using Key = decltype(key(Parameters{}));

struct Cache {
    std::mutex mutex;
    std::map<Key, std::shared_ptr<const Rule>> rules;
    std::map<Key, std::shared_ptr<const b4parent::Parent>> parents;
    std::size_t bytes = 0;

    Rule build(Parameters p)
    {
        const Weight weight(p);
        const double R = radius(p);
        const int n = node_count(p);
        const int top = std::min({p.dj[0] + p.dj[1], p.dj[2] + p.dj[3], p.di, p.dk});
        const int first = p.dnu % 4;
        const int count = (top - first) / 4 + 1;
        if (count == 1) return finish_rule(weight, R, construct_measure(weight, n, R));
        if (count > 4096) throw std::length_error("unsupported Gaussian chain size");

        const int index = (p.dnu - first) / 4;
        p.dnu = first;
        const auto family = key(p);
        std::shared_ptr<const b4parent::Parent> parent;
        if (auto it = parents.find(family); it != parents.end()) {
            parent = it->second;
        } else {
            std::vector<b4parent::Leaf> leaves;
            leaves.reserve(count);
            for (int i = 0; i < count; ++i) {
                p.dnu = first + 4 * i;
                leaves.push_back({Weight(p).a, node_count(p)});
            }
            parent = std::make_shared<b4parent::Parent>(leaves, weight.b, R,
                                                        [&](const auto& shape, int order) {
                                                            auto root = weight;
                                                            root.a = shape;
                                                            return construct_measure(root, order, R);
                                                        });
            constexpr std::size_t budget = 64u * 1024u * 1024u;
            const auto size = parent->bytes();
            if (size <= budget) {
                while (parents.size() >= 256 || bytes + size > budget) {
                    bytes -= parents.begin()->second->bytes();
                    parents.erase(parents.begin());
                }
                bytes += size;
                parents.emplace(family, parent);
            }
        }
        const auto& leaf = parent->children.at(index);
        if (leaf.a.size() != static_cast<std::size_t>(n))
            throw std::logic_error("wrong Gaussian child order");
        return finish_rule(weight, R, leaf);
    }
};

inline std::shared_ptr<const Rule> cached(Parameters p)
{
    validate(p);
    // Canonicalize only the positive measure. Neither the ordered physical
    // pair coefficients nor their phases are exchanged by the caller.
    if (p.dj[0] > p.dj[1]) std::swap(p.dj[0], p.dj[1]);
    if (p.dj[2] > p.dj[3]) std::swap(p.dj[2], p.dj[3]);
    if (std::pair{p.dj[0], p.dj[1]} > std::pair{p.dj[2], p.dj[3]}) {
        std::swap(p.dj[0], p.dj[2]);
        std::swap(p.dj[1], p.dj[3]);
    }
    static Cache cache;
    std::lock_guard lock(cache.mutex);
    const auto k = key(p);
    if (auto it = cache.rules.find(k); it != cache.rules.end()) return it->second;
    auto rule = std::make_shared<Rule>(cache.build(p));
    if (cache.rules.size() >= 4096) cache.rules.erase(cache.rules.begin());
    cache.rules.emplace(k, rule);
    return rule;
}
} // namespace b4gauss
