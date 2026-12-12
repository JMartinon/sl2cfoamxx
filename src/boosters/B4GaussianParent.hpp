// SPDX-FileCopyrightText: 2026 Jeremy Martinon
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "boosters/B4GaussianTransform.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace b4parent
{
using b4transform::Coefficients;
using Shapes = std::array<double, 8>;

struct Leaf {
    Shapes shape;
    int order;
};

// Within one dnu mod 4 chain all changes of Gamma arguments are integers.
// One positive quadratic per increment consumes one Jacobi coefficient.
inline int shifts(const Shapes& from, const Shapes& to)
{
    int count = 0;
    for (int r = 0; r < 8; ++r) {
        const double delta = to[r] - from[r];
        if (delta < 0 || delta != std::floor(delta))
            throw std::logic_error("noninteger Gaussian parent shift");
        if (delta > 2048 - count) throw std::length_error("unsupported Gaussian parent padding");
        count += static_cast<int>(delta);
    }
    return count;
}

// The componentwise minimum is the common weight for this subtree.
// Pad it just enough for every descendant to reach its target order.
struct Interval {
    Shapes shape;
    int order = 0;

    Interval(const std::vector<Leaf>& leaves, int begin, int end) : shape(leaves[begin].shape)
    {
        for (int i = begin + 1; i < end; ++i)
            for (int r = 0; r < 8; ++r)
                shape[r] = std::min(shape[r], leaves[i].shape[r]);
        for (int i = begin; i < end; ++i)
            order = std::max(order, leaves[i].order + shifts(shape, leaves[i].shape));
        if (order > 2048) throw std::length_error("unsupported Gaussian parent order");
    }
};

// Construct the Stieltjes recurrence only at the root. Share each prefix
// of quadratic modifications, retaining only the leaves for later requests.
struct Parent {
    std::vector<Coefficients> children;

    template <class BuildMeasure>
    Parent(const std::vector<Leaf>& leaves, const Shapes& centers, double radius,
           BuildMeasure build_measure)
    {
        if (leaves.size() < 2 || leaves.size() > 4096)
            throw std::length_error("invalid Gaussian parent chain size");
        const int count = static_cast<int>(leaves.size());
        const Interval root(leaves, 0, count);
        std::size_t retained = 0;
        for (const auto& leaf : leaves)
            retained += 2 * leaf.order - 1;
        if (count * root.order > 8000000 || retained > 8000000)
            throw std::length_error("unsupported Gaussian parent coefficient count");

        children.resize(count);
        const double logconstant = 2 * std::log(radius / 2);
        b4transform::Workspace scratch;
        auto descend = [&](auto&& self, int lo, int hi, const Shapes& from,
                           const Coefficients& above) -> void {
            const Interval target(leaves, lo, hi);
            const auto prefix = static_cast<std::size_t>(target.order + shifts(from, target.shape));
            if (prefix > above.a.size() || above.b.size() + 1 != above.a.size())
                throw std::logic_error("insufficient Gaussian QR padding");
            Coefficients coeff;
            coeff.logmass = above.logmass;
            coeff.a.assign(above.a.begin(), above.a.begin() + prefix);
            coeff.b.assign(above.b.begin(), above.b.begin() + (prefix - 1));
            for (int j = 0; j < 8; ++j) {
                const double t = centers[j] / radius;
                for (double a = from[j]; a < target.shape[j]; a += 1)
                    b4transform::quadratic(coeff, t, 2 * a / radius, logconstant, scratch);
            }
            if (static_cast<int>(coeff.a.size()) != target.order)
                throw std::logic_error("wrong transformed Jacobi order");
            if (hi - lo == 1) {
                children[lo] = std::move(coeff);
                return;
            }
            const int mid = (lo + hi) / 2;
            self(self, lo, mid, target.shape, coeff);
            self(self, mid, hi, target.shape, coeff);
        };
        const auto parent = build_measure(root.shape, root.order);
        descend(descend, 0, count / 2, root.shape, parent);
        descend(descend, count / 2, count, root.shape, parent);
    }

    std::size_t bytes() const
    {
        std::size_t size = sizeof(Parent) + children.capacity() * sizeof(Coefficients);
        for (const auto& child : children)
            size += sizeof(double) * (child.a.capacity() + child.b.capacity());
        return size;
    }
};
} // namespace b4parent
