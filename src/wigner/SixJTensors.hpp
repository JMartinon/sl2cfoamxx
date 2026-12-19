// SPDX-FileCopyrightText: 2026 Jeremy Martinon
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <boosters/B4_function.hpp>
#include "core/Ieee754.hpp"

#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <cmath>
#include <algorithm>

inline int pm1_from_even_Dsum(int Dsum) noexcept {
#ifndef NDEBUG
    if (Dsum & 1) {
        std::cerr << "Odd doubled-spin phase sum: " << Dsum << "\n";
        std::abort();
    }
#endif
    
    const int n = Dsum / 2;
    return (std::abs(n) & 1) ? -1 : 1;
}

// The five real 6j factors used below share the real phase of the first-kind
// 15j symbol.  For integer boundary spins that phase can be split between the
// five factors directly.  With half-integer spins, however, the phase assigned
// to an individual factor can be (-1)^(odd/2) = +/-i even though the product of
// all five phases is real.  Evaluating each odd doubled exponent with integer
// division loses those paired imaginary units and can flip the 15j symbol.
//
// Keep every stored tensor real by removing the fixed parity of the A, D and E
// exponents, then put the (necessarily real) product of the removed phases in
// E.  Triangle admissibility makes these parities independent of the summed
// intertwiner and lifted-spin values:
//
//   pA = parity(j14 + j15)
//   pD = parity(j23 + j24)
//   pE = parity(j12 - j35 - j34 - j24).
//
// SU(2) admissibility at the five four-valent nodes guarantees
// pA+pD+pE is even.
struct Wigner15jRealPhaseSplit {
    int a_parity = 0;
    int d_parity = 0;
    int e_parity = 0;
    int e_correction = 1;
};

inline int doubled_sum_parity(int Dsum) noexcept {
    const int remainder = Dsum % 2;
    return remainder < 0 ? -remainder : remainder;
}

inline Wigner15jRealPhaseSplit wigner15j_real_phase_split(
    const B4Spins& s) noexcept
{
    Wigner15jRealPhaseSplit split;
    split.a_parity = doubled_sum_parity(s.Dj14 + s.Dj15);
    split.d_parity = doubled_sum_parity(s.Dj23 + s.Dj24);
    split.e_parity = doubled_sum_parity(
        s.Dj12 - s.Dj35 - s.Dj34 - s.Dj24);
    split.e_correction = pm1_from_even_Dsum(
        split.a_parity + split.d_parity + split.e_parity);
    return split;
}



namespace sjrec_detail {

using b4utils::ieee754::double_bits;
using b4utils::ieee754::double_from_bits;
using b4utils::ieee754::finite_double;
using b4utils::ieee754::negative_double;
using b4utils::ieee754::preserve_zero_sign;
using b4utils::ieee754::zero_double;

// ============================================================================
// Stable recurrence helpers for
//
//      h(j) = { j  j2 j3
//               j4 j5 j6 }
//
// with j swept in unit steps. External code uses doubled spins Dj = 2*j.
//
// Complete 6j strings are not cached: every hit would still copy a vector.
// Instead, cache the reusable pair factors entering the Luscombe-Luban
// recurrence coefficients:
//
//      E(j) = G_{j2,j3}(j) * G_{j5,j6}(j)
//
// where
//
//      G_{a,b}(j) = sqrt(|(j^2 - (a-b)^2) (j^2 - (a+b+1)^2)|).
//
// For the packed amplitude fillers this is precisely the reusable structure:
// sjA, for example, sweeps k5 while looping over (l25,x), so many recurrence
// calls share G_{j15,l25}(k5) or G_{x,j14}(k5). Each cached factor is retained
// as a compensated high+correction pair. Two FMAs then form E(j) with the
// accuracy of a combined square root while preserving pair reuse.
// ============================================================================

#ifndef SJREC_VALIDATE_RECURRENCE
#define SJREC_VALIDATE_RECURRENCE 0
#endif

inline constexpr std::size_t pair_factor_cache_reserve = 4096u;

inline double half_spin(int Dj) noexcept {
    return 0.5 * static_cast<double>(Dj);
}

inline double multiply_preserving_zero_sign(double lhs, double rhs) noexcept {
    const double product = lhs * rhs;
    if (!zero_double(product)) {
        return product;
    }
    const bool negative = negative_double(lhs) != negative_double(rhs);
    return preserve_zero_sign(product, negative);
}

inline double t_of_j(double j) noexcept {
    return j * (j + 1.0);
}

inline int doubled_axis_value(int origin, std::size_t index) noexcept {
    return static_cast<int>(static_cast<std::int64_t>(origin) +
                            2 * static_cast<std::int64_t>(index));
}

inline bool valid_complete_wigner6j_x_range(int Dx_min,
                                            int Dx_max,
                                            int Dj2,
                                            int Dj3,
                                            int Dj5,
                                            int Dj6) noexcept
{
    if (Dx_min < 0 || Dx_max < Dx_min ||
        Dj2 < 0 || Dj3 < 0 || Dj5 < 0 || Dj6 < 0) {
        return false;
    }

    const std::int64_t j2 = Dj2;
    const std::int64_t j3 = Dj3;
    const std::int64_t j5 = Dj5;
    const std::int64_t j6 = Dj6;
    const std::int64_t sum23 = j2 + j3;
    const std::int64_t sum56 = j5 + j6;
    if ((sum23 & 1) != (sum56 & 1)) {
        return false;
    }

    const std::int64_t diff23 = j2 >= j3 ? j2 - j3 : j3 - j2;
    const std::int64_t diff56 = j5 >= j6 ? j5 - j6 : j6 - j5;
    const std::int64_t expected_min = std::max(diff23, diff56);
    const std::int64_t expected_max = std::min(sum23, sum56);
    return expected_min <= expected_max &&
           static_cast<std::int64_t>(Dx_min) == expected_min &&
           static_cast<std::int64_t>(Dx_max) == expected_max;
}

inline double sqrt_abs_long_double_product(long double p) noexcept {
    if (p == 0.0L) {
        return 0.0;
    }
    if (p < 0.0L) {
        p = -p;
    }
    return static_cast<double>(std::sqrt(p));
}

struct PairFactorValue {
    double high = 0.0;
    float correction = 0.0F;
};

struct PairFactorSeries {
    int Da = -1;
    int Db = -1;
    int Dmin = 0;
    int cached_Dmax = -2;
    std::vector<double> values;
    std::vector<float> corrections;
};

inline std::uint64_t pair_factor_key(int Da, int Db) noexcept {
    if (Db < Da) {
        const int tmp = Da;
        Da = Db;
        Db = tmp;
    }
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(Da)) << 32)
         |  static_cast<std::uint64_t>(static_cast<std::uint32_t>(Db));
}

inline std::unordered_map<std::uint64_t, PairFactorSeries>& pair_factor_cache_tls() {
    static thread_local std::unordered_map<std::uint64_t, PairFactorSeries> cache = [] {
        std::unordered_map<std::uint64_t, PairFactorSeries> m;
        m.reserve(pair_factor_cache_reserve);
        return m;
    }();
    return cache;
}

inline PairFactorValue compute_pair_factor_value(int Da,
                                                 int Db,
                                                 int Dvar) noexcept
{
    const long double D = static_cast<long double>(Dvar);
    const long double difference =
        static_cast<long double>(Da) - static_cast<long double>(Db);
    const long double sum =
        static_cast<long double>(Da) + static_cast<long double>(Db) + 2.0L;
    const long double low = (D - difference) * (D + difference);
    const long double high = (sum - D) * (sum + D);
    long double radicand = low * high;
    if (radicand < 0.0L) {
        radicand = -radicand;
    }

    const long double refined = 0.25L * std::sqrt(radicand);
    const double value = static_cast<double>(refined);
    double correction =
        static_cast<double>(refined - static_cast<long double>(value));

    // On platforms where long double has only double precision, recover the
    // unavailable low part from the square-root residual with one Newton step.
    if constexpr (std::numeric_limits<long double>::digits ==
                  std::numeric_limits<double>::digits) {
        if (!zero_double(value)) {
            const double scaled_radicand =
                static_cast<double>(0.0625L * radicand);
            correction = std::fma(-value, value, scaled_radicand) /
                         (2.0 * value);
        }
    }

    return {value, static_cast<float>(correction)};
}

inline double multiply_pair_factors(PairFactorValue lhs,
                                    PairFactorValue rhs) noexcept
{
    const double correction = std::fma(
        lhs.high, static_cast<double>(rhs.correction),
        static_cast<double>(lhs.correction) * rhs.high);
    return std::fma(lhs.high, rhs.high, correction);
}

inline double compute_zero_branch_coupling_value(int Dj2,
                                                 int Dj3,
                                                 int Dj5,
                                                 int Dj6,
                                                 int Dvar) noexcept
{
    const long double D = static_cast<long double>(Dvar);
    const long double sum23 =
        static_cast<long double>(Dj2) + static_cast<long double>(Dj3) + 2.0L;
    const long double sum56 =
        static_cast<long double>(Dj5) + static_cast<long double>(Dj6) + 2.0L;
    const long double first = (sum23 - D) * (sum23 + D);
    const long double second = (sum56 - D) * (sum56 + D);
    return 0.125 * static_cast<double>(D) *
           sqrt_abs_long_double_product(first * second);
}

inline void extend_pair_factor_series(PairFactorSeries& entry,
                                      int Da,
                                      int Db,
                                      int required_Dmax)
{
    if (Db < Da) {
        const int tmp = Da;
        Da = Db;
        Db = tmp;
    }

    const int Dmin = Db - Da;
    if (required_Dmax < Dmin) {
        required_Dmax = Dmin;
    }
    if ((required_Dmax & 1) != (Dmin & 1)) {
        --required_Dmax;
    }

    if (entry.Da != Da || entry.Db != Db || entry.Dmin != Dmin) {
        entry.Da = Da;
        entry.Db = Db;
        entry.Dmin = Dmin;
        entry.cached_Dmax = Dmin - 2;
        entry.values.clear();
        entry.corrections.clear();
    }

    const int old_max = entry.cached_Dmax;
    if (old_max >= required_Dmax) {
        return;
    }

    const std::size_t new_size =
        static_cast<std::size_t>((required_Dmax - Dmin) / 2 + 1);
    entry.values.resize(new_size);
    entry.corrections.resize(new_size);

    const int first = old_max + 2;
    for (int D = first; D <= required_Dmax; D += 2) {
        const std::size_t index =
            static_cast<std::size_t>((D - Dmin) / 2);
        const PairFactorValue value =
            compute_pair_factor_value(Da, Db, D);
        entry.values[index] = value.high;
        entry.corrections[index] = value.correction;
    }

    entry.cached_Dmax = required_Dmax;
}

inline const PairFactorSeries& get_pair_factor_values(int Da,
                                                      int Db,
                                                      int required_Dmax) {
    const std::uint64_t key = pair_factor_key(Da, Db);
    auto& cache = pair_factor_cache_tls();
    auto it = cache.find(key);

    if (it == cache.end()) {
        PairFactorSeries entry;
        extend_pair_factor_series(entry, Da, Db, required_Dmax);
        auto inserted = cache.emplace(key, std::move(entry));
        return inserted.first->second;
    }

    if (it->second.cached_Dmax < required_Dmax) {
        extend_pair_factor_series(it->second, Da, Db, required_Dmax);
    }
    return it->second;
}

struct Wigner6jXRecurrence {
    int Dj2 = 0;
    int Dj3 = 0;
    int Dj4 = 0;
    int Dj5 = 0;
    int Dj6 = 0;

    double j2 = 0.0;
    double j3 = 0.0;
    double j4 = 0.0;
    double j5 = 0.0;
    double j6 = 0.0;

    double f2 = 0.0;
    double f3 = 0.0;
    double f4 = 0.0;
    double f5 = 0.0;
    double f6 = 0.0;

    double Y1 = 0.0;
    double Y0 = 0.0;
    double Y0_zero = 0.0;

    bool jmin_is_zero = false;

    Wigner6jXRecurrence(int in_Dj2,
                        int in_Dj3,
                        int in_Dj4,
                        int in_Dj5,
                        int in_Dj6,
                        bool use_jmin_zero_branch)
    : Dj2(in_Dj2),
      Dj3(in_Dj3),
      Dj4(in_Dj4),
      Dj5(in_Dj5),
      Dj6(in_Dj6),
      j2(half_spin(in_Dj2)),
      j3(half_spin(in_Dj3)),
      j4(half_spin(in_Dj4)),
      j5(half_spin(in_Dj5)),
      j6(half_spin(in_Dj6)),
      f2(t_of_j(j2)),
      f3(t_of_j(j3)),
      f4(t_of_j(j4)),
      f5(t_of_j(j5)),
      f6(t_of_j(j6)),
      Y1(f2 + f3 - 2.0 * f4 + f5 + f6),
      Y0((f5 - f6) * (f2 - f3)),
      Y0_zero(2.0 * (f2 - f4 + f5)),
      jmin_is_zero(use_jmin_zero_branch)
    {}

    inline double Y_generic(double j) const noexcept {
        const double q = j * (j + 1.0);
        return (2.0 * j + 1.0) * std::fma(q, Y1 - q, Y0);
    }

    inline double Y_zero(double j) const noexcept {
        const double q = j * (j + 1.0);
        return (2.0 * j + 1.0) * (-q + Y0_zero);
    }

    inline double Z_zero_branch_from_D(int Dvar) const noexcept {
        // Keep the exact doubled-spin triangle boundaries until the product is
        // formed. This is the Dmin==0 analogue of the compact off-diagonal
        // coefficient used by WIGSGLL and by the CUDA recurrence.
        return compute_zero_branch_coupling_value(
            Dj2, Dj3, Dj5, Dj6, Dvar);
    }
};

struct Wigner6jRecurrenceWorkspace {
    std::vector<double> coupling;
    std::vector<double> Y;
};

inline void prepare_recurrence_coefficients(int Dj_min,
                                            int Dj_max,
                                            const Wigner6jXRecurrence& xyz,
                                            Wigner6jRecurrenceWorkspace& ws)
{
    const std::int64_t span =
        static_cast<std::int64_t>(Dj_max) - static_cast<std::int64_t>(Dj_min);
    const std::size_t n = static_cast<std::size_t>(span / 2 + 1);

    ws.coupling.resize(n);
    ws.Y.resize(n);

    if (n == 0) {
        return;
    }

    if (xyz.jmin_is_zero) {
        for (std::size_t i = 0; i < n; ++i) {
            const int D = doubled_axis_value(Dj_min, i);
            const double j = half_spin(D);
            ws.Y[i] = xyz.Y_zero(j);
            ws.coupling[i] = xyz.Z_zero_branch_from_D(D);
        }
        return;
    }

    // X(j_i) uses E(j_{i+1}); the last X is never consumed, so coupling only
    // needs to be prepared through the actual recurrence endpoint.
    const int required_Dmax = Dj_max;
    const PairFactorSeries& g23 =
        get_pair_factor_values(xyz.Dj2, xyz.Dj3, required_Dmax);
    const PairFactorSeries& g56 =
        get_pair_factor_values(xyz.Dj5, xyz.Dj6, required_Dmax);
    const std::size_t offset23 = static_cast<std::size_t>(
        (Dj_min - g23.Dmin) / 2);
    const std::size_t offset56 = static_cast<std::size_t>(
        (Dj_min - g56.Dmin) / 2);

#pragma omp simd
    for (std::size_t i = 0; i < n; ++i) {
        const int D = doubled_axis_value(Dj_min, i);
        const double j = half_spin(D);

        ws.Y[i] = xyz.Y_generic(j);
        ws.coupling[i] = multiply_pair_factors(
            {g23.values[offset23 + i], g23.corrections[offset23 + i]},
            {g56.values[offset56 + i], g56.corrections[offset56 + i]});
    }
}

template <typename XFn, typename YFn, typename ZFn>
inline bool reconstruct_luscombe_luban_6j(std::size_t n,
                                          std::vector<double>& out,
                                          XFn&& X,
                                          YFn&& Y,
                                          ZFn&& Z)
{
    if (n == 0) {
        return false;
    }
    if (n == 1) {
        out[0] = 1.0;
        return true;
    }

    constexpr double one = 1.0;
    const double tiny = std::sqrt(std::sqrt(std::numeric_limits<double>::min()));

    // Lower minimal-solution tail. Ratios are retained only while their
    // magnitude is at most one; lower_seed is anchored once at unity.
    std::size_t lower_seed = 0;
    const double ymin = Y(0);
    if (std::fabs(ymin) >= tiny) {
        double sn = -X(0) / ymin;
        std::size_t i = 0;
        while (finite_double(sn) && std::fabs(sn) <= one) {
            out[i] = sn;
            lower_seed = i + 1;
            if (lower_seed >= n - 1) {
                break;
            }
            i = lower_seed;
            const double den = std::fma(Z(i), sn, Y(i));
            if (std::fabs(den) < tiny) {
                break;
            }
            sn = -X(i) / den;
        }
    }

    // Upper minimal-solution tail. n is a sentinel meaning that the ordinary
    // recurrence will reach the endpoint without an attached ratio tail.
    std::size_t upper_ratio_begin = n;
    const std::size_t last = n - 1;
    const double ymax = Y(last);
    if (std::fabs(ymax) >= tiny) {
        double rn = -Z(last) / ymax;
        std::size_t i = last;
        while (finite_double(rn) && std::fabs(rn) <= one) {
            out[i] = rn;
            upper_ratio_begin = i;
            if (i == 0) {
                break;
            }
            --i;
            if (i < lower_seed || i == 0) {
                break;
            }
            const double den = std::fma(X(i), rn, Y(i));
            if (std::fabs(den) < tiny) {
                break;
            }
            rn = -Z(i) / den;
        }
    }

    // Reconstruct the lower tail, advance once through the classical region,
    // and attach the stored upper ratios directly. Unlike the former two-anchor
    // bridge, this has no potentially tiny bridge division and no rescale pass.
    out[lower_seed] = one;
    for (std::size_t k = lower_seed; k > 0; --k) {
        out[k - 1] *= out[k];
    }

    std::size_t k = lower_seed;
    if (k == 0) {
        const double X0 = X(0);
        if (std::fabs(X0) < tiny) {
            return false;
        }
        out[1] = (-Y(0) * out[0]) / X0;
        k = 1;
    }

    for (; k + 1 < upper_ratio_begin && k + 1 < n; ++k) {
        const double Xk = X(k);
        if (std::fabs(Xk) < tiny) {
            return false;
        }
        const double numerator = std::fma(Y(k), out[k], Z(k) * out[k - 1]);
        out[k + 1] = -numerator / Xk;
    }
    for (; k + 1 < n; ++k) {
        // This tail can underflow after many individually well-scaled ratios.
        // Preserve the mathematical zero sign because the upper endpoint fixes
        // the phase of the normalized 6j row, even under -ffast-math.
        out[k + 1] = multiply_preserving_zero_sign(out[k + 1], out[k]);
    }

#if SJREC_VALIDATE_RECURRENCE
    for (double v : out) {
        if (!finite_double(v)) {
            return false;
        }
    }
#endif

    return true;
}

inline bool rec_luscombe_luban_6j_fast(int Dj_min,
                                       int Dj_max,
                                       const Wigner6jXRecurrence& xyz,
                                       std::vector<double>& out,
                                       Wigner6jRecurrenceWorkspace& ws)
{
    if (!valid_complete_wigner6j_x_range(
            Dj_min, Dj_max, xyz.Dj2, xyz.Dj3, xyz.Dj5, xyz.Dj6)) {
        out.clear();
        return false;
    }

    const std::int64_t span =
        static_cast<std::int64_t>(Dj_max) - static_cast<std::int64_t>(Dj_min);
    const std::size_t n = static_cast<std::size_t>(span / 2 + 1);

    out.resize(n);

    if (n == 0) {
        return false;
    }

    if (n == 1) {
        out[0] = 1.0;
        return true;
    }

    prepare_recurrence_coefficients(Dj_min, Dj_max, xyz, ws);

    auto X = [Dj_min, &xyz, &ws](std::size_t i) noexcept -> double {
        if (xyz.jmin_is_zero) {
            return ws.coupling[i + 1];
        }
        const double j = half_spin(doubled_axis_value(Dj_min, i));
        return j * ws.coupling[i + 1];
    };
    auto Y = [&ws](std::size_t i) noexcept -> double { return ws.Y[i]; };
    auto Z = [Dj_min, &xyz, &ws](std::size_t i) noexcept -> double {
        if (xyz.jmin_is_zero) {
            return ws.coupling[i];
        }
        const double j = half_spin(doubled_axis_value(Dj_min, i));
        return (j + 1.0) * ws.coupling[i];
    };

    return reconstruct_luscombe_luban_6j(n, out, X, Y, Z);
}

inline bool rec_luscombe_luban_6j(int Dj_min,
                                  int Dj_max,
                                  const Wigner6jXRecurrence& xyz,
                                  std::vector<double>& out)
{
    static thread_local Wigner6jRecurrenceWorkspace ws;
    return rec_luscombe_luban_6j_fast(Dj_min, Dj_max, xyz, out, ws);
}

inline bool wigner6j_normalization_scale(int Dx_min,
                                         std::size_t n,
                                         int Dj2,
                                         int Dj3,
                                         int Dj4,
                                         int Dj5,
                                         int Dj6,
                                         const std::vector<double>& values,
                                         double& scale) noexcept
{
    if (n == 0 || values.size() < n) {
        return false;
    }

    double norm = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double value = values[i];
        if (!finite_double(value)) {
            return false;
        }
        const double weight =
            static_cast<double>(Dx_min) + 2.0 * static_cast<double>(i) + 1.0;
        norm = std::fma(weight, value * value, norm);
    }

    const double j4_dimension = static_cast<double>(Dj4) + 1.0;
    norm *= j4_dimension;
    if (!(norm > 0.0) || !finite_double(norm)) {
        return false;
    }

    const std::int64_t Dsum =
        static_cast<std::int64_t>(Dj2) + Dj3 + Dj5 + Dj6;
    if (Dsum & 1) {
        return false;
    }

    int parity = static_cast<int>((Dsum / 2) & 1);
    // A forbidden endpoint may underflow to -0; its sign still fixes the row.
    if (negative_double(values[n - 1])) {
        parity ^= 1;
    }

    scale = (parity != 0 ? -1.0 : 1.0) / std::sqrt(norm);
    return finite_double(scale);
}

inline bool compute_wigner6j_x_series(int Dx_min,
                                      int Dx_max,
                                      int Dj2,
                                      int Dj3,
                                      int Dj4,
                                      int Dj5,
                                      int Dj6,
                                      std::vector<double>& out)
{
    if (!valid_complete_wigner6j_x_range(
            Dx_min, Dx_max, Dj2, Dj3, Dj5, Dj6)) {
        out.clear();
        return false;
    }

    const std::int64_t span =
        static_cast<std::int64_t>(Dx_max) - static_cast<std::int64_t>(Dx_min);
    if (span < 0 || (span & 1)) {
        out.clear();
        return false;
    }

    const std::size_t n = static_cast<std::size_t>(span / 2 + 1);
    out.resize(n);

    if (n == 0) {
        return false;
    }

    if (n == 1) {
        out[0] = 1.0;
    } else {
        const bool use_zero_branch = (Dx_min == 0);
        Wigner6jXRecurrence xyz(Dj2, Dj3, Dj4, Dj5, Dj6, use_zero_branch);
        if (!rec_luscombe_luban_6j(Dx_min, Dx_max, xyz, out)) {
            return false;
        }
    }

    double scale = 0.0;
    if (!wigner6j_normalization_scale(
            Dx_min, n, Dj2, Dj3, Dj4, Dj5, Dj6, out, scale)) {
        return false;
    }

#pragma omp simd
    for (std::size_t i = 0; i < n; ++i) {
        out[i] *= scale;
    }

    return true;
}



// ============================================================================
// Prepared variable-j4 recurrence for repeated 6j sweeps.
//
// This is intended for hot loops such as sjC, where the recurrence variable and
// four of the six labels are fixed across an inner loop and only j4 changes:
//
//     { x  j2  j3
//       j4 j5  j6 }
//
// with recurrence over x.  The common off-diagonal coupling and the non-j4
// part of Y(x) are prepared once.  For each j4 we derive X/Z from adjacent
// coupling entries and form Y(x) = Y_base(x) + f4 * Y_f4(x), then run the
// same Luscombe-Luban ratio recurrence and normalization. This avoids repeated
// pair-factor cache lookups and coefficient-array construction in loops that
// sweep over j4 many times.
// ============================================================================

struct Wigner6jPreparedVariableJ4 {
    int Dx_min = 0;
    int Dx_max = -2;
    int Dj2 = 0;
    int Dj3 = 0;
    int Dj5 = 0;
    int Dj6 = 0;

    std::size_t n = 0;
    bool valid = false;
    bool jmin_is_zero = false;

    std::vector<double> coupling;
    std::vector<double> Y_base;
    std::vector<double> Y_f4;
};

struct Wigner6jPreparedVariableJ4Workspace {
    // Reused output buffer for direct-store prepared calls.
    std::vector<double> values;
};

inline bool prepare_wigner6j_x_series_variable_j4(int Dx_min,
                                                  int Dx_max,
                                                  int Dj2,
                                                  int Dj3,
                                                  int Dj5,
                                                  int Dj6,
                                                  Wigner6jPreparedVariableJ4& prep)
{
    prep.Dx_min = Dx_min;
    prep.Dx_max = Dx_max;
    prep.Dj2 = Dj2;
    prep.Dj3 = Dj3;
    prep.Dj5 = Dj5;
    prep.Dj6 = Dj6;
    prep.n = 0;
    prep.valid = false;
    prep.jmin_is_zero = false;

    if (!valid_complete_wigner6j_x_range(
            Dx_min, Dx_max, Dj2, Dj3, Dj5, Dj6)) {
        prep.coupling.clear();
        prep.Y_base.clear();
        prep.Y_f4.clear();
        return false;
    }

    const std::int64_t span =
        static_cast<std::int64_t>(Dx_max) - static_cast<std::int64_t>(Dx_min);
    if (span < 0 || (span & 1)) {
        prep.coupling.clear();
        prep.Y_base.clear();
        prep.Y_f4.clear();
        return false;
    }

    const std::size_t n = static_cast<std::size_t>(span / 2 + 1);
    prep.n = n;
    prep.coupling.resize(n);
    prep.Y_base.resize(n);
    prep.Y_f4.resize(n);

    if (n == 0) {
        return false;
    }

    // Single-value recurrences are handled directly in the compute call.  The
    // prepared arrays are intentionally left valid but not meaningful.
    if (n == 1) {
        prep.valid = true;
        prep.jmin_is_zero = (Dx_min == 0);
        return true;
    }

    const double j2 = half_spin(Dj2);
    const double j3 = half_spin(Dj3);
    const double j5 = half_spin(Dj5);
    const double j6 = half_spin(Dj6);

    const double f2 = t_of_j(j2);
    const double f3 = t_of_j(j3);
    const double f5 = t_of_j(j5);
    const double f6 = t_of_j(j6);

    prep.jmin_is_zero = (Dx_min == 0);

    if (prep.jmin_is_zero) {
        for (std::size_t i = 0; i < n; ++i) {
            const int D = doubled_axis_value(Dx_min, i);
            const double j = half_spin(D);
            const double q = j * (j + 1.0);
            const double twoj1 = 2.0 * j + 1.0;

            prep.Y_base[i] = twoj1 * (-q + 2.0 * (f2 + f5));
            prep.Y_f4[i]  = twoj1 * (-2.0);
            prep.coupling[i] = compute_zero_branch_coupling_value(
                Dj2, Dj3, Dj5, Dj6, D);
        }

        prep.valid = true;
        return true;
    }

    const double Y1_base = f2 + f3 + f5 + f6;
    const double Y0_base = (f5 - f6) * (f2 - f3);

    const int required_Dmax = Dx_max;
    const PairFactorSeries& g23 =
        get_pair_factor_values(Dj2, Dj3, required_Dmax);
    const PairFactorSeries& g56 =
        get_pair_factor_values(Dj5, Dj6, required_Dmax);
    const std::size_t offset23 = static_cast<std::size_t>(
        (Dx_min - g23.Dmin) / 2);
    const std::size_t offset56 = static_cast<std::size_t>(
        (Dx_min - g56.Dmin) / 2);

#pragma omp simd
    for (std::size_t i = 0; i < n; ++i) {
        const int D = doubled_axis_value(Dx_min, i);
        const double j = half_spin(D);
        const double q = j * (j + 1.0);
        const double twoj1 = 2.0 * j + 1.0;

        prep.Y_base[i] = twoj1 * std::fma(q, Y1_base - q, Y0_base);
        prep.Y_f4[i]  = twoj1 * (-2.0 * q);
        prep.coupling[i] = multiply_pair_factors(
            {g23.values[offset23 + i], g23.corrections[offset23 + i]},
            {g56.values[offset56 + i], g56.corrections[offset56 + i]});
    }

    prep.valid = true;
    return true;
}

inline bool rec_luscombe_luban_6j_prepared_j4(const Wigner6jPreparedVariableJ4& prep,
                                              int Dj4,
                                              std::vector<double>& out,
                                              Wigner6jPreparedVariableJ4Workspace& /*ws*/)
{
    if (!prep.valid || prep.n == 0) {
        out.clear();
        return false;
    }

    const std::size_t n = prep.n;
    out.resize(n);

    if (n == 1) {
        out[0] = 1.0;
        return true;
    }

    const double j4 = half_spin(Dj4);
    const double f4 = t_of_j(j4);

    auto X = [&prep](std::size_t i) noexcept -> double {
        if (prep.jmin_is_zero) {
            return prep.coupling[i + 1];
        }
        const double j = half_spin(doubled_axis_value(prep.Dx_min, i));
        return j * prep.coupling[i + 1];
    };
    auto Y = [&prep, f4](std::size_t i) noexcept -> double {
        return std::fma(f4, prep.Y_f4[i], prep.Y_base[i]);
    };
    auto Z = [&prep](std::size_t i) noexcept -> double {
        if (prep.jmin_is_zero) {
            return prep.coupling[i];
        }
        const double j = half_spin(doubled_axis_value(prep.Dx_min, i));
        return (j + 1.0) * prep.coupling[i];
    };

    return reconstruct_luscombe_luban_6j(n, out, X, Y, Z);
}

inline bool compute_wigner6j_x_series_prepared_j4_raw(
    const Wigner6jPreparedVariableJ4& prep,
    int Dj4,
    std::vector<double>& out,
    Wigner6jPreparedVariableJ4Workspace& ws,
    double& scale)
{
    if (!prep.valid || prep.n == 0) {
        out.clear();
        return false;
    }

    if (prep.n == 1) {
        out.resize(1);
        out[0] = 1.0;
    } else if (!rec_luscombe_luban_6j_prepared_j4(prep, Dj4, out, ws)) {
        return false;
    }

    return wigner6j_normalization_scale(
        prep.Dx_min, prep.n, prep.Dj2, prep.Dj3, Dj4,
        prep.Dj5, prep.Dj6, out, scale);
}

inline bool compute_wigner6j_x_series_prepared_j4(
    const Wigner6jPreparedVariableJ4& prep,
    int Dj4,
    std::vector<double>& out,
    Wigner6jPreparedVariableJ4Workspace& ws)
{
    double scale = 0.0;
    if (!compute_wigner6j_x_series_prepared_j4_raw(
            prep, Dj4, out, ws, scale)) {
        return false;
    }

#pragma omp simd
    for (std::size_t i = 0; i < prep.n; ++i) {
        out[i] *= scale;
    }

    return true;
}


inline bool compute_wigner6j_x_series_prepared_j4_store_scaled(
    const Wigner6jPreparedVariableJ4& prep,
    int Dj4,
    double pref,
    std::size_t rec_off0,
    std::size_t n_store,
    double* __restrict dst,
    Wigner6jPreparedVariableJ4Workspace& ws)
{
    if (n_store == 0u) {
        return true;
    }

    double scale = 0.0;
    if (!compute_wigner6j_x_series_prepared_j4_raw(
            prep, Dj4, ws.values, ws, scale)) {
        return false;
    }

    if (rec_off0 > ws.values.size() ||
        n_store > ws.values.size() - rec_off0) {
        return false;
    }

#pragma omp simd
    for (std::size_t t = 0; t < n_store; ++t) {
        dst[t] = (pref * scale) * ws.values[rec_off0 + t];
    }

    return true;
}

inline std::size_t x_offset_from_Dx(int Dx, int Dx_min) noexcept {
    return static_cast<std::size_t>((Dx - Dx_min) / 2);
}

} // namespace sjrec_detail
