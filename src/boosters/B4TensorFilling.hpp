// SPDX-FileCopyrightText: 2026 Jeremy Martinon
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#error "Booster evaluation requires IEEE finite-value checks"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/OpenMp.hpp"
#include "sl2cfoamxx/types.hpp"

#if defined(__APPLE__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

#include "boosters/B4_function.hpp"
#include "boosters/ClosedKappaSeed.hpp"
#include "boosters/B4AdaptedGaussian.hpp"
#include "core/Failure.hpp"
#include "core/LowLevelTuning.hpp"
#include "core/tensors.hpp"
#include "core/utils.hpp"

//===================
// Simplicity constraint
//===================

inline double simplicity_constraint(
    const double gamma,
    const int Dspin,
    const sl2cfoamxx::SimplicityConstraint prescription =
        sl2cfoamxx::SimplicityConstraint::gamma_j)
{
    switch (prescription) {
    case sl2cfoamxx::SimplicityConstraint::gamma_j:
        return gamma * (Dspin * 0.5);
    case sl2cfoamxx::SimplicityConstraint::gamma_j_p1:
        return gamma * (Dspin * 0.5 + 1.0);
    }
    throw std::invalid_argument("unknown simplicity-constraint prescription");
}

// ============================================================================
// OpenMP runtime policy
// ============================================================================
//
// Goal:
//   Do not force users to manually discover that "all logical CPUs" is often
//   slower than using a sane number of physical/performance cores.
//
// Logic:
//   1. If B4_NUM_THREADS is set, use it as an upper bound.
//   2. Else if OMP_NUM_THREADS is set, use the current OpenMP runtime ceiling.
//      Configuration or omp_set_num_threads may have replaced its initial value.
//   3. Else choose a conservative automatic thread count based on:
//        - estimated physical/performance cores
//        - number of independent jobs
//
// This avoids oversubscribing simultaneous-multithreading contexts when doing
// so would reduce cache locality and throughput.

inline int b4_parse_positive_env_int(const char* name) {
    const char* s = std::getenv(name);

    if (s == nullptr || *s == '\0') {
        return 0;
    }

    char* end = nullptr;
    long v = std::strtol(s, &end, 10);

    if (end == s || v <= 0 || v > 4096) {
        return 0;
    }

    return static_cast<int>(v);
}

#if defined(__linux__)

inline int b4_detect_physical_cores_linux() {
    std::ifstream in("/proc/cpuinfo");

    if (!in) {
        return 0;
    }

    std::set<std::pair<int, int>> cores;

    std::string line;
    int physical_id = 0;
    int core_id = -1;
    bool inside_cpu_block = false;

    auto flush_cpu = [&]() {
        if (inside_cpu_block && core_id >= 0) {
            cores.insert({physical_id, core_id});
        }

        physical_id = 0;
        core_id = -1;
        inside_cpu_block = false;
    };

    while (std::getline(in, line)) {
        if (line.rfind("processor", 0) == 0) {
            flush_cpu();
            inside_cpu_block = true;
        } else if (line.rfind("physical id", 0) == 0) {
            const std::size_t pos = line.find(':');
            if (pos != std::string::npos) {
                physical_id = std::atoi(line.c_str() + pos + 1);
            }
        } else if (line.rfind("core id", 0) == 0) {
            const std::size_t pos = line.find(':');
            if (pos != std::string::npos) {
                core_id = std::atoi(line.c_str() + pos + 1);
            }
        }
    }

    flush_cpu();

    return static_cast<int>(cores.size());
}

#else

inline int b4_detect_physical_cores_linux() {
    return 0;
}

#endif

#if defined(__APPLE__)

inline int b4_sysctl_int(const char* name) {
    int value = 0;
    std::size_t size = sizeof(value);

    if (sysctlbyname(name, &value, &size, nullptr, 0) == 0 && value > 0) {
        return value;
    }

    return 0;
}

inline int b4_detect_physical_cores_apple() {
    int physical_cores = b4_sysctl_int("hw.physicalcpu");
    if (physical_cores > 0) return physical_cores;
    return 0;
}

#else

inline int b4_detect_physical_cores_apple() {
    return 0;
}

#endif

inline int b4_detect_reasonable_core_count() {
#if defined(__APPLE__)
    const int apple_cores = b4_detect_physical_cores_apple();

    if (apple_cores > 0) {
        return apple_cores;
    }
#endif

#if defined(__linux__)
    const int linux_cores = b4_detect_physical_cores_linux();

    if (linux_cores > 0) {
        return linux_cores;
    }
#endif

    // Last fallback. This usually returns logical CPUs, not physical cores.
    // Better than returning zero, worse than civilization.
    const unsigned hc = std::thread::hardware_concurrency();

    if (hc > 0) {
        return static_cast<int>(hc);
    }

    return 1;
}

inline int b4_choose_num_threads_for_group_work(
    int group_count,
    std::size_t total_group_work)
{
    const int runtime_cap = std::max(1, omp_get_max_threads());

    // A user request is a cap, not permission to create threads that can never
    // receive a nonempty group.  Each worker owns a sizeable recurrence
    // workspace, so idle workers are particularly expensive here.
    if (const int t = b4_parse_positive_env_int("B4_NUM_THREADS"); t > 0) {
        return std::max(
            1, std::min({t, runtime_cap, std::max(1, group_count)}));
    }

    if (b4_parse_positive_env_int("OMP_NUM_THREADS") > 0) {
        // The environment initializes OpenMP; it is not a permanent cap after
        // the public configuration or the caller updates the runtime ceiling.
        return std::max(
            1, std::min(runtime_cap, std::max(1, group_count)));
    }

    const int cores =
        std::max(1, b4_detect_reasonable_core_count());

    // Conservative upper bound: no point using more threads than groups.
    //
    // Cap the thread count at the number of groups so every launched worker has
    // at least one schedulable unit.
    int tmax = std::min(
        {cores, runtime_cap, std::max(1, group_count)});

    // Work-based heuristic:
    // Require enough inner work per thread to amortize OpenMP scheduling,
    // DP workspace pressure, and cache disruption.
    //
    // This threshold is intentionally conservative. Tune this constant later
    // if a wider benchmark says otherwise.
    constexpr std::size_t work_per_thread_target = 15000;

    int t_work =
        static_cast<int>(
            (total_group_work + work_per_thread_target - 1) /
            work_per_thread_target
        );

    t_work = std::max(1, t_work);

    return std::max(1, std::min(tmax, t_work));
}

// -----------------------------------------------------------------------------
// The adapted Gaussian order varies by sector, so the last tile can be partial.
// -----------------------------------------------------------------------------

#ifndef B4_ENABLE_DIAGNOSTICS
#define B4_ENABLE_DIAGNOSTICS 0
#endif

constexpr double B4_PI = 3.141592653589793238462643383279502884;

inline int b4_resolve_rho_tile(std::uint32_t requested)
{
    if (!sl2cfoamxx::detail::is_supported_booster_rho_tile(requested)) {
        throw std::invalid_argument("booster rho tile must be 0, 4, 8, or 16");
    }
    return static_cast<int>(
        sl2cfoamxx::detail::effective_booster_rho_tile(requested));
}

template <int Rank>
inline std::size_t flat_tensor_index(
    std::array<std::size_t,3> Dim_ls,
    std::size_t a_size,
    int d1,
    int d2,
    int d3,
    std::size_t a_idx,
    std::size_t b_idx)
{
    if constexpr (Rank == 5) {
        return
            d1 +
        Dim_ls[0] *
            (
                d2 +
             Dim_ls[1] *
                (
                    d3 +
                 Dim_ls[2] *
                    (
                        a_idx +
                        a_size * b_idx
                    )
                )
            );
    } else {
        return
            d1 +
        Dim_ls[0] *
            (
                d2 +
             Dim_ls[1] *
                (
                    d3 +
                 Dim_ls[2] * b_idx
                )
            );
    }
}

inline double rup_val(int Dnu, double rho, int DJ) {
    if (DJ == 0) return 0.0;

    double J  = 0.5 * DJ;
    double nu = 0.5 * Dnu;

    double val = J * J - nu * nu;

    return (val > 0.0)
        ? (2.0 / J) * std::sqrt(val * (J * J + rho * rho))
        : 0.0;
}

inline int ws_flat_idx_precomputed(
    int DJ1,
    int DJ2,
    int DJ,
    int DJ1_min,
    int DJ2_min,
    int DJ_min,
    int stride1,
    int stride2) noexcept
{
    return
        ((DJ1 - DJ1_min) / 2 + 2) * stride1 +
        ((DJ2 - DJ2_min) / 2 + 2) * stride2 +
        ((DJ  - DJ_min ) / 2 + 2);
}

// ----------------------------------------------------------------------------
// GEOMETRY CACHE
// ----------------------------------------------------------------------------

namespace b4block {

// All workers still reach the worksharing barriers after a setup or
// evaluation failure. Only the first writer publishes an exception, which
// is consumed by the caller after the parallel region has joined.
struct ParallelFailure {
    std::atomic<bool> failed{false};
    std::exception_ptr error;
    void capture() noexcept {
        if (!failed.exchange(true)) error = std::current_exception();
    }
    void check() const {
        if (error) std::rethrow_exception(error);
    }
};

inline std::size_t product(std::initializer_list<std::size_t> factors) {
    std::size_t result = 1;
    for (auto n : factors) {
        if (n && result > std::numeric_limits<std::size_t>::max() / n)
            throw b4utils::ResourceLimitFailure("booster extent product overflows size_t");
        result *= n;
    }
    return result;
}

// Packed recurrence indices are signed int during geometry construction and
// use 16 bits for the doubled coupled spin on the tape. Check with both
// lower halo cells present before deriving any strides or allocating memory.
inline std::size_t workspace_cells(int n1, int n2, int nj) {
    if (n1 <= 0 || n2 <= 0 || nj <= 0 || nj > 32768)
        throw b4utils::ResourceLimitFailure("booster recurrence spin exceeds tape capacity");
    const auto n = product({std::size_t(n1)+2, std::size_t(n2)+2, std::size_t(nj)+2});
    if (n > std::numeric_limits<int>::max())
        throw b4utils::ResourceLimitFailure("booster recurrence workspace exceeds packed index range");
    return n;
}

inline std::size_t output_size(const std::array<int, 4>& spins,
                              const std::array<std::size_t, 3>& dim,
                              const std::array<std::size_t, 3>& origin,
                              std::span<const int> physical, std::span<const int> lifted,
                              std::size_t available) {
    if (physical.empty() || lifted.empty() || !dim[0] || !dim[1] || !dim[2]) return 0;
    const auto cells = product({dim[0], dim[1], dim[2]});
    const auto n = product({cells, physical.size(), lifted.size()});
    if (n > available || cells > std::numeric_limits<int>::max() ||
        physical.size() > std::numeric_limits<int>::max() || lifted.size() > std::numeric_limits<int>::max())
        throw b4utils::ResourceLimitFailure("booster output exceeds tensor or packed task capacity");
    // Leave room for the sum of all four doubled lifted spins.
    constexpr int bound = std::numeric_limits<int>::max() / 8;
    for (int j : spins)
        if (j < 0 || j > bound) throw std::invalid_argument("invalid booster boundary spin");
    for (int axis = 0; axis < 3; ++axis)
        if (origin[axis] > bound/2 || dim[axis]-1 > bound/2 - origin[axis])
            throw b4utils::ResourceLimitFailure("booster lift extent exceeds packed range");
    for (int i : physical) {
        if (i < 0 || i > 2*bound || !triangle_condition(spins[0], spins[1], i) ||
            !triangle_condition(spins[2], spins[3], i))
            throw std::invalid_argument("invalid physical booster intertwiner");
    }
    for (int k : lifted)
        if (k < 0 || k > 4*bound || ((k ^ physical.front()) & 1))
            throw std::invalid_argument("invalid lifted booster intertwiner");
    return n;
}

} // namespace b4block

struct PureGeomEntryZ {
    // The array slot identifies the branch. A zero inverse lhs marks an
    // unavailable identity, avoiding an otherwise padded byte per entry.
    double inv_lhs;
    double g_t1;
    double g_t2;
    double g_t3;
    double g_t4;
};
static_assert(sizeof(PureGeomEntryZ) == 5 * sizeof(double));

struct PureGeomCacheZ {
    std::vector<std::array<PureGeomEntryZ, 3>> entries;

    int dim1 = 0;
    int dim2 = 0;
    int dim3 = 0;

    int DJ1_min = 0;
    int DJ2_min = 0;
    int DJ_min  = 0;

    void init(int Dl1_max, int Dl2_max, int DmaxJ, int Dnu1, int Dnu2) {
        // J1 and J2 are physical only for J1 >= nu1 and J2 >= nu2.  Starting
        // these dense axes at parity (zero or one) used to retain a very large
        // unreachable prefix for high spins.  The recurrence workspace keeps
        // its own two-cell lower halo; the geometry table never needs entries
        // below the physical minima.
        DJ1_min = Dnu1;
        DJ2_min = Dnu2;
        DJ_min  = DmaxJ & 1;

        dim1 = (Dl1_max - DJ1_min) / 2 + 1;
        dim2 = (Dl2_max - DJ2_min) / 2 + 1;
        dim3 = (DmaxJ   - DJ_min ) / 2 + 1;

        b4block::workspace_cells(dim1, dim2, dim3);
        entries.assign(
            static_cast<std::size_t>(dim1) *
            static_cast<std::size_t>(dim2) *
            static_cast<std::size_t>(dim3),
            std::array<PureGeomEntryZ, 3>{}
        );

        const auto physical = [=](int d1, int d2, int d) {
            return d1 >= Dnu1 && d2 >= Dnu2 && d >= 0 &&
                   d >= iabs_int(d1 - d2) && d <= d1 + d2;
        };

#pragma omp parallel for schedule(static, 1) if(entries.size() >= 8192)
        for (int DJ1 = DJ1_min; DJ1 <= Dl1_max; DJ1 += 2) {
            double J1  = 0.5 * DJ1;
            double jj1 = J1 - 1.0;

            bool canJ1 = DJ1 > Dnu1;

            for (int DJ2 = DJ2_min; DJ2 <= Dl2_max; DJ2 += 2) {
                double J2  = 0.5 * DJ2;
                double jj2 = J2 - 1.0;

                bool canJ2 = DJ2 > Dnu2;

                int ow_idx =
                    ((DJ1 - DJ1_min) / 2) * dim2 +
                    ((DJ2 - DJ2_min) / 2);

                int start_DJ = std::max(0, iabs_int(DJ1 - DJ2));
                if ((start_DJ & 1) != DJ_min) ++start_DJ;

                for (int DJ = start_DJ; DJ <= std::min(DmaxJ, DJ1 + DJ2); DJ += 2) {
                    double J  = 0.5 * DJ;
                    double jj = J - 1.0;

                    int idx = ow_idx * dim3 + (DJ - DJ_min) / 2;

                    double common = (J + J1 + J2 + 1.0) * (J + J1 + J2);

                    double radJ1 =
                        common *
                        (-J + J1 + J2) *
                        ( J + J1 - J2);

                    double radJ2 =
                        common *
                        ( J - J1 + J2) *
                        (-J + J1 + J2);

                    double radJ =
                        common *
                        (J + J1 - J2) *
                        (J - J1 + J2);

                    const bool first_available = canJ1 && radJ1 > 0.0;
                    const bool second_available = canJ2 && radJ2 > 0.0;
                    for (int route = 1; route <= 3; ++route) {
                        PureGeomEntryZ e{};
                        if (route == 1 && first_available) {
                            e.inv_lhs =
                                std::sqrt((2.0 * jj1 + 1.0) * (2.0 * jj1 + 3.0)) /
                                std::sqrt(radJ1);

                            e.g_t1 =
                                std::sqrt((J - jj1 + J2) * (J + jj1 + J2 + 1.0));

                            e.g_t2 =
                                (physical(DJ1 - 2, DJ2, DJ - 2))
                                    ? ((jj1 + 1.0) / J) *
                                      std::sqrt((J + jj1 - J2) * (-J + jj1 + J2 + 1.0))
                                    : 0.0;

                            e.g_t3 =
                                (physical(DJ1 - 4, DJ2, DJ))
                                    ? ((jj1 + 1.0) / jj1) *
                                      std::sqrt(
                                          (-J + jj1 + J2) *
                                          ( J + jj1 - J2) *
                                          ( J - jj1 + J2) *
                                          ( J - jj1 + J2 + 1.0)
                                      ) /
                                      std::sqrt((2.0 * jj1 + 1.0) * (2.0 * jj1 - 1.0))
                                    : 0.0;

                            e.g_t4 =
                                (physical(DJ1 - 2, DJ2 - 2, DJ))
                                    ? -((jj1 + 1.0) / J2) *
                                      std::sqrt((2.0 * J2 + 1.0) / (2.0 * J2 - 1.0)) *
                                      std::sqrt((J + jj1 - J2 + 1.0) * (-J + jj1 + J2))
                                    : 0.0;
                        } else if (route == 2 && second_available) {
                            e.inv_lhs =
                                std::sqrt((2.0 * jj2 + 1.0) * (2.0 * jj2 + 3.0)) /
                                std::sqrt(radJ2);

                            e.g_t1 =
                                std::sqrt((J + J1 - jj2) * (J + J1 + jj2 + 1.0));

                            e.g_t2 =
                                (physical(DJ1, DJ2 - 2, DJ - 2))
                                    ? ((jj2 + 1.0) / J) *
                                      std::sqrt((J - J1 + jj2) * (-J + J1 + jj2 + 1.0))
                                    : 0.0;

                            e.g_t3 =
                                (physical(DJ1 - 2, DJ2 - 2, DJ))
                                    ? -((jj2 + 1.0) / J1) *
                                      std::sqrt((2.0 * J1 + 1.0) / (2.0 * J1 - 1.0)) *
                                      std::sqrt((J - J1 + jj2 + 1.0) * (-J + J1 + jj2))
                                    : 0.0;

                            e.g_t4 =
                                (physical(DJ1, DJ2 - 4, DJ))
                                    ? ((jj2 + 1.0) / jj2) *
                                      std::sqrt(
                                          (-J + J1 + jj2) *
                                          ( J + J1 - jj2) *
                                          ( J + J1 - jj2 + 1.0) *
                                          ( J - J1 + jj2)
                                      ) /
                                      std::sqrt((2.0 * jj2 + 1.0) * (2.0 * jj2 - 1.0))
                                    : 0.0;
                        } else if (route == 3 && radJ > 0.0) {
                            e.inv_lhs =
                                (2.0 * jj + 1.0) /
                                std::sqrt(radJ);

                            e.g_t1 =
                                std::sqrt((jj + J1 + J2 + 1.0) * (-jj + J1 + J2));

                            e.g_t2 =
                                (physical(DJ1, DJ2, DJ - 4))
                                    ? ((jj + 1.0) / (jj * (2.0 * jj + 1.0))) *
                                      std::sqrt(
                                          ( jj + J1 - J2) *
                                          ( jj - J1 + J2) *
                                          (-jj + J1 + J2) *
                                          (1.0 - jj + J1 + J2)
                                      )
                                    : 0.0;

                            e.g_t3 =
                                (physical(DJ1 - 2, DJ2, DJ - 2))
                                    ? ((jj + 1.0) / J1) *
                                      std::sqrt((2.0 * J1 + 1.0) / (2.0 * J1 - 1.0)) *
                                      std::sqrt((jj + J1 - J2) * (1.0 + jj - J1 + J2))
                                    : 0.0;

                            e.g_t4 =
                                (physical(DJ1, DJ2 - 2, DJ - 2))
                                    ? ((jj + 1.0) / J2) *
                                      std::sqrt((2.0 * J2 + 1.0) / (2.0 * J2 - 1.0)) *
                                      std::sqrt((1.0 + jj + J1 - J2) * (jj - J1 + J2))
                                    : 0.0;
                        }

                        entries[idx][route - 1] = e;
                    }
                }
            }
        }
    }
};

// ----------------------------------------------------------------------------
// SCALAR WORKSPACE USED ONLY DURING TAPE COMPILATION
// ----------------------------------------------------------------------------

struct ThreadWorkspaceZ {
    std::vector<uint8_t> protected_flag;

    int stride1 = 0;
    int stride2 = 0;

    int DJ1_min = 0;
    int DJ2_min = 0;
    int DJ_min  = 0;

    std::size_t active_size = 0;

    void init_dims(int min1, int min2, int min3) {
        DJ1_min = min1;
        DJ2_min = min2;
        DJ_min  = min3;
    }

    void resize(int max_dim1, int max_dim2, int max_dim3) {
        b4block::workspace_cells(max_dim1, max_dim2, max_dim3);
        stride2 = max_dim3 + 2;
        stride1 = (max_dim2 + 2) * stride2;

        active_size =
            static_cast<std::size_t>(max_dim1 + 2) *
            static_cast<std::size_t>(stride1);

        if (protected_flag.size() < active_size) {
            protected_flag.resize(active_size, 0);
        }
    }

    inline int get_idx(int DJ1, int DJ2, int DJ) const noexcept {
        return
            ((DJ1 - DJ1_min) / 2 + 2) * stride1 +
            ((DJ2 - DJ2_min) / 2 + 2) * stride2 +
            ((DJ  - DJ_min ) / 2 + 2);
    }
};

// ----------------------------------------------------------------------------
// TILED WORKSPACE USED DURING EXECUTION
// ----------------------------------------------------------------------------

// Weights use the physical target spin, never the center of the stencil.
// A representation minimum has no incoming branch on that axis.
inline double b4_energy_weight(double t, double nu, double rho) noexcept
{
    if (t <= nu) return 0.0;
    const double t2 = t * t;
    return ((t2 - nu * nu) / (t2 * (2.0 * t + 1.0))) * (t2 + rho * rho);
}

#if defined(SL2CFOAMXX_ENERGY_WEIGHTS) && SL2CFOAMXX_ENERGY_WEIGHTS
inline constexpr bool b4_use_energy_weights = true;
#else
inline constexpr bool b4_use_energy_weights = false;
#endif

template <int RhoTile>
struct ThreadWorkspaceTileZ {
    static_assert(RhoTile == 4 || RhoTile == 8 || RhoTile == 16);
    std::vector<double> z;

    // Per-DJ factors used by the taped recurrence.  Keep them in the
    // thread-local workspace so storage is allocated only when the required
    // DJ range grows, rather than on every quadrature tile.  Separate
    // cache-line-aligned buffers preserve the alignment assumptions of the
    // SIMD loops below without imposing a fixed spin cutoff.
    b4utils::AlignedBuffer<double> rho_sq_nrjj;
    b4utils::AlignedBuffer<double> rho_inv_sq_nrjj;
    b4utils::AlignedBuffer<double> rho_sq_nrj_inv;
    b4utils::AlignedBuffer<double> rho_energy; // empty in the original scheme

    int stride1 = 0;
    int stride2 = 0;
    int DJ1_min = 0;
    int DJ2_min = 0;
    int DJ_min  = 0;
    std::size_t active_size = 0;

    void init_dims(int min1, int min2, int min3) {
        DJ1_min = min1;
        DJ2_min = min2;
        DJ_min  = min3;
    }

    void resize(int max_dim1, int max_dim2, int max_dim3) {
        b4block::workspace_cells(max_dim1, max_dim2, max_dim3);
        stride2 = max_dim3 + 2;
        stride1 = (max_dim2 + 2) * stride2;
        active_size = static_cast<std::size_t>(max_dim1 + 2) * static_cast<std::size_t>(stride1);

        // Exact rephasing stores one real value per cell and spectral lane.
        const std::size_t n = b4block::product({active_size, RhoTile});
        if (z.size() < n) {
            z.resize(n, 0.0);
        }
    }

    void resize_rho_lookups(int max_DJ) {
        if (max_DJ < 0) {
            throw std::invalid_argument(
                "negative maximum doubled spin for rho lookup storage");
        }

        const std::size_t rows = static_cast<std::size_t>(max_DJ) + 1;
        if (rows > std::numeric_limits<std::size_t>::max() / RhoTile) {
            throw std::overflow_error("rho lookup storage size overflows size_t");
        }

        const std::size_t count = rows * RhoTile;
        rho_sq_nrjj.resize_discard(count);
        rho_inv_sq_nrjj.resize_discard(count);
        rho_sq_nrj_inv.resize_discard(count);
        if constexpr (b4_use_energy_weights) rho_energy.resize_discard(count);
    }

    inline int get_idx(int DJ1, int DJ2, int DJ) const noexcept {
        return ((DJ1 - DJ1_min) / 2 + 2) * stride1 + ((DJ2 - DJ2_min) / 2 + 2) * stride2 + ((DJ  - DJ_min ) / 2 + 2);
    }

    // The real F table is contiguous over spectral lanes.
    inline double* cell_R(int idx) noexcept {
        return z.data() + static_cast<std::size_t>(idx) * RhoTile;
    }

    inline const double* cell_R(int idx) const noexcept {
        return z.data() + static_cast<std::size_t>(idx) * RhoTile;
    }

};

// ----------------------------------------------------------------------------
// TAPE STRUCTURES
// ----------------------------------------------------------------------------

// One operation per target. Each branch uses an affine alpha(rho), one
// Q-dependent coefficient, and two constants. No temporary candidate tables.
struct FusedOpZ {
    uint32_t ic;
    uint16_t dj;
    uint8_t mask;
    uint8_t reserved = 0;
    double c[3][5]{};
};
static_assert(sizeof(FusedOpZ) == 128);

// Two external weights are shared by all coupled spins in a run. Keep
// them out of the 128-byte operation and the spectral lane loop.
struct ExternalWeightsZ {
#if defined(SL2CFOAMXX_ENERGY_WEIGHTS) && SL2CFOAMXX_ENERGY_WEIGHTS
    double first, second;
#else
    // Preserve the original chunk layout in gain-weighted builds.
    constexpr ExternalWeightsZ(double = 0.0, double = 0.0) noexcept {}
    static constexpr double first = 0.0, second = 0.0;
#endif
    bool operator==(const ExternalWeightsZ&) const = default;
};

struct TapeChunkZ {
    uint8_t kind;
    uint32_t begin;
    uint32_t end;
    [[no_unique_address]] ExternalWeightsZ weights{};
};

struct KappaTapeZ {
    b4seed::Plan seed{};
    // Buckets only specialize execution; chunks preserve the original DAG order.
    std::array<std::vector<FusedOpZ>, 8> ops;
    std::vector<TapeChunkZ> chunks;
    int max_DJ_needed = 0;
    double max_coefficient = 0.0;

    void clear_for_compile() {
        for (auto& bucket : ops) bucket.clear();
        chunks.clear();
        max_DJ_needed = 0;
        max_coefficient = 0.0;
    }

    inline void push_op(FusedOpZ& op, unsigned branch, uint32_t ic,
                        uint32_t dj, double t1A, double t1B,
                        double t2C, double t3C, double t4C) {
        op.ic = ic;
        op.dj = static_cast<uint16_t>(dj);
        op.mask |= static_cast<uint8_t>(1u << branch);
        // i*alpha*Z_center becomes +alpha*F_center. The three predecessors
        // whose total spin is two below the target acquire a minus sign.
        op.c[branch][0] = t1A;
        op.c[branch][1] = t1B;
        op.c[branch][2] = -t2C;
        op.c[branch][3] = -t3C;
        op.c[branch][4] = -t4C;
    }

    inline void append(FusedOpZ&& op, ExternalWeightsZ weights) {
        if constexpr (!b4_use_energy_weights) {
            for (const auto& branch : op.c) {
                for (double coefficient : branch)
                    max_coefficient = std::max(max_coefficient, std::abs(coefficient));
            }
        }
        const uint8_t mask = op.mask;
        auto& bucket = ops[mask];
        const uint32_t pos = static_cast<uint32_t>(bucket.size());
        bucket.push_back(std::move(op));
        if (!chunks.empty() && chunks.back().kind == mask &&
            chunks.back().end == pos &&
            (!b4_use_energy_weights || chunks.back().weights == weights)) {
            chunks.back().end = pos + 1;
        } else {
            chunks.push_back(TapeChunkZ{mask, pos, pos + 1, weights});
        }
    }

    void compile(
        double rho1,
        int Dnu1,
        int Dl1_max,
        double rho2,
        int Dnu2,
        int Dl2_max,
        int Dnu,
        int DmaxJ,
        const PureGeomCacheZ& geom,
        double external_logabs,
        std::span<const double> log_factorials)
    {
        clear_for_compile();
        if (DmaxJ > std::numeric_limits<uint16_t>::max()) {
            throw std::overflow_error("recurrence doubled spin exceeds tape index capacity");
        }

        // Do not reserve a megabyte per active sector on a tiny block.
        const std::size_t initial = std::min<std::size_t>(8192, geom.entries.size());
        ops[7].reserve(initial);
        chunks.reserve(initial);

        const int a = Dnu1;
        const int b = Dnu2;
        const int c = Dnu;

        const double nu1 = 0.5 * Dnu1;
        const double nu2 = 0.5 * Dnu2;
        const double nu  = 0.5 * Dnu;

        max_DJ_needed = DmaxJ;

        ThreadWorkspaceZ ws;

        // The +2 addressing halo in ThreadWorkspaceZ makes predecessors at
        // Dnu1-2/Dnu1-4 and Dnu2-2/Dnu2-4 safe even though those states are
        // nonphysical and remain zero.
        ws.init_dims(Dnu1, Dnu2, DmaxJ & 1);

        ws.resize(
            (Dl1_max - ws.DJ1_min) / 2 + 1,
            (Dl2_max - ws.DJ2_min) / 2 + 1,
            (DmaxJ   - ws.DJ_min ) / 2 + 1
        );

        // The fresh, value-initialized protected_flag is already zero.

        auto validQ = [&](int J1x, int J2x, int Jx) {
            return
                J1x >= a &&
                J2x >= b &&
                Jx  >= c &&
                J1x <= Dl1_max &&
                J2x <= Dl2_max &&
                Jx  <= DmaxJ &&
                Jx  <= J1x + J2x &&
                Jx  >= iabs_int(J1x - J2x);
        };

        auto protect = [&](int DJ1, int DJ2, int DJ) {
            const int idx = ws.get_idx(DJ1, DJ2, DJ);
            ws.protected_flag[idx] = 1;
        };

        seed = b4seed::make_plan(a, b, c, external_logabs, log_factorials);
        if (!validQ(a, b, seed.dJ0))
            throw b4utils::InternalFailure("booster seed outside the coupled-spin workspace");
        protect(a, b, seed.dJ0);

        if (a > b + c && c <= b) {
            for (int q = 0; q < (a - b - c) / 2; ++q) {
                const int n2 = b + 2 * q + 2;
                const int n3 = a - b - 2 * q - 2;

                if (validQ(a, n2, n3)) {
                    protect(a, n2, n3);
                }
            }
        } else if (a > b + c && b < c) {
            for (int q = (a - b - c) / 2 - 1; q >= 0; --q) {
                const int o2 = a - c - 2 * q;
                const int o3 = c + 2 * q;

                if (validQ(a, o2, o3)) {
                    protect(a, o2, o3);
                }
            }
        } else if (b > a + c && c <= a) {
            for (int q = 0; q < (b - a - c) / 2; ++q) {
                const int n1 = a + 2 * q + 2;
                const int n3 = b - a - 2 * q - 2;

                if (validQ(n1, b, n3)) {
                    protect(n1, b, n3);
                }
            }
        } else if (b > a + c && a < c) {
            for (int q = (b - a - c) / 2 - 1; q >= 0; --q) {
                const int o1 = b - c - 2 * q;
                const int o3 = c + 2 * q;

                if (validQ(o1, b, o3)) {
                    protect(o1, b, o3);
                }
            }
        }

        if (c == 0) {
            for (int K = std::max(a, b); K < std::min(Dl1_max, Dl2_max); K += 2) {
                if (validQ(K + 2, K + 2, 0)) {
                    protect(K + 2, K + 2, 0);
                }
            }
        }

        if (a == 0) {
            for (int K = std::max(b, c); K < std::min(Dl2_max, DmaxJ); K += 2) {
                if (validQ(0, K + 2, K + 2)) {
                    protect(0, K + 2, K + 2);
                }
            }
        }

        if (b == 0) {
            for (int K = std::max(a, c); K < std::min(Dl1_max, DmaxJ); K += 2) {
                if (validQ(K + 2, 0, K + 2)) {
                    protect(K + 2, 0, K + 2);
                }
            }
        }

        for (int DJ1 = a; DJ1 <= Dl1_max; DJ1 += 2) {
            const int curr = (DJ1 - ws.DJ1_min) / 2 + 2;
            const double J1  = 0.5 * DJ1;
            const double jj1 = J1 - 1.0;

            const double sqNRJ1 =
                (J1 >= nu1)
                    ? std::sqrt((J1 * J1 - nu1 * nu1) * (J1 * J1 + rho1 * rho1))
                    : 0.0;

            const double inv_sqNRJ1 =
                (sqNRJ1 > 0.0)
                    ? 1.0 / sqNRJ1
                    : 0.0;

            const double sqNR1 =
                (jj1 >= nu1)
                    ? std::sqrt((jj1 * jj1 - nu1 * nu1) * (jj1 * jj1 + rho1 * rho1))
                    : 0.0;

            const double C2_1 =
                (jj1 == 0.0)
                    ? 0.0
                    : (nu1 * rho1) / jj1;

            for (int DJ2 = b; DJ2 <= Dl2_max; DJ2 += 2) {
                const int idx2 =
                    (DJ2 - ws.DJ2_min) / 2 + 2;

                const int ow_idx =
                    ((DJ1 - ws.DJ1_min) / 2) * geom.dim2 +
                    ((DJ2 - ws.DJ2_min) / 2);

                const double J2  = 0.5 * DJ2;
                const double jj2 = J2 - 1.0;

                const double sqNRJ2 =
                    (J2 >= nu2)
                        ? std::sqrt((J2 * J2 - nu2 * nu2) * (J2 * J2 + rho2 * rho2))
                        : 0.0;

                const double sqNR2 =
                    (jj2 >= nu2)
                        ? std::sqrt((jj2 * jj2 - nu2 * nu2) * (jj2 * jj2 + rho2 * rho2))
                        : 0.0;

                const double C3_2 =
                    (jj2 == 0.0)
                        ? 0.0
                        : (nu2 * rho2) / jj2;

                int start_DJ = std::max(c, iabs_int(DJ1 - DJ2));

                if ((start_DJ & 1) != ws.DJ_min) {
                    ++start_DJ;
                }

                const double f3_1 =
                    (DJ2 == 0)
                        ? 0.0
                        : (J1 * nu2 * rho2) / J2;

                const double f2_2 =
                    (DJ1 == 0)
                        ? 0.0
                        : (J2 * nu1 * rho1) / J1;

                const double C1_3_coeff =
                    nu * (J1 - J2);

                const double C23_3 =
                    ((DJ2 == 0) ? 0.0 : (nu2 * rho2) / J2) -
                    ((DJ1 == 0) ? 0.0 : (nu1 * rho1) / J1);

                ExternalWeightsZ weights{};
                if constexpr (b4_use_energy_weights) {
                    weights = {b4_energy_weight(J1, nu1, rho1),
                               b4_energy_weight(J2, nu2, rho2)};
                }
                for (int DJ = start_DJ; DJ <= std::min(DmaxJ, DJ1 + DJ2); DJ += 2) {
                    const int idx3 =
                        (DJ - ws.DJ_min) / 2 + 2;

                    const int i_curr =
                        curr * ws.stride1 +
                        idx2 * ws.stride2 +
                        idx3;

                    if (ws.protected_flag[i_curr]) {
                        continue;
                    }

                    FusedOpZ op{};
                    for (unsigned route = 0; route < 3; ++route) {
                        const PureGeomEntryZ& e =
                            geom.entries[
                                ow_idx * geom.dim3 +
                                (DJ - geom.DJ_min) / 2
                            ][route];

                        if (route == 0 && e.inv_lhs > 0.0) {
                            const double J = 0.5 * DJ;

                            const double inv_J =
                                (DJ == 0)
                                    ? 0.0
                                    : 1.0 / J;

                            push_op(
                                op, 0,
                                static_cast<uint32_t>(i_curr),
                                static_cast<uint32_t>(DJ),

                                (e.g_t1 * inv_sqNRJ1) *
                                    (-J1 * nu * inv_J) *
                                    e.inv_lhs,

                                (e.g_t1 * inv_sqNRJ1) *
                                    (J * C2_1 + f3_1 - J2 * C2_1) *
                                    e.inv_lhs,

                                ((DJ - 2 >= c) ? e.g_t2 : 0.0) * inv_sqNRJ1 * e.inv_lhs,
                                e.g_t3 * sqNR1 * inv_sqNRJ1 * e.inv_lhs,
                                e.g_t4 * sqNRJ2 * inv_sqNRJ1 * e.inv_lhs
                            );
                        } else if (route == 1 && e.inv_lhs > 0.0) {
                            const double J = 0.5 * DJ;

                            const double inv_J =
                                (DJ == 0)
                                    ? 0.0
                                    : 1.0 / J;

                            const double inv_sqNRJ2 =
                                (sqNRJ2 > 0.0)
                                    ? 1.0 / sqNRJ2
                                    : 0.0;

                            push_op(
                                op, 1,
                                static_cast<uint32_t>(i_curr),
                                static_cast<uint32_t>(DJ),

                                -(e.g_t1 * inv_sqNRJ2) *
                                    (-J2 * nu * inv_J) *
                                    e.inv_lhs,

                                -(e.g_t1 * inv_sqNRJ2) *
                                    (J * C3_2 + f2_2 - J1 * C3_2) *
                                    e.inv_lhs,

                                ((DJ - 2 >= c) ? e.g_t2 : 0.0) * inv_sqNRJ2 * e.inv_lhs,
                                e.g_t3 * sqNRJ1 * inv_sqNRJ2 * e.inv_lhs,
                                e.g_t4 * sqNR2 * inv_sqNRJ2 * e.inv_lhs
                            );
                        } else if (route == 2 && e.inv_lhs > 0.0 && DJ > c) {
                            const double J  = 0.5 * DJ;
                            const double jj = J - 1.0;

                            const double inv_jj =
                                (jj == 0.0)
                                    ? 0.0
                                    : 1.0 / jj;

                            push_op(
                                op, 2,
                                static_cast<uint32_t>(i_curr),
                                static_cast<uint32_t>(DJ),

                                e.g_t1 *
                                    (C1_3_coeff * inv_jj) *
                                    e.inv_lhs,

                                e.g_t1 *
                                    (J * C23_3) *
                                    e.inv_lhs,

                                ((DJ - 4 >= c) ? e.g_t2 : 0.0) *
                                    e.inv_lhs,

                                ((DJ1 - 2 >= a) ? e.g_t3 * sqNRJ1 : 0.0) *
                                    e.inv_lhs,

                                ((DJ2 - 2 >= b) ? e.g_t4 * sqNRJ2 : 0.0) *
                                    e.inv_lhs
                            );
                        }
                    }
                    if (op.mask != 0) append(std::move(op), weights);
                }

            }
        }

    }
};

struct OutputZeroBlockZ {
    std::size_t begin = 0;
    std::size_t end   = 0;
};

// ----------------------------------------------------------------------------
// TILE EXECUTOR BRANCH MICROKERNELS
// ----------------------------------------------------------------------------

// Combine all available predictions using w=1/(1+||c||_1^2).
// Cross products remove three vector divisions in the three-branch interior.

// Rare fallback: normalize inverse gains with hypot before squaring. The
// smallest active hypot has weight one, so the denominator cannot underflow.
// Kept outside the vectorized fast path by a once-per-tile bound below.
template <unsigned Mask>
inline double fused_consensus_scaled(double v1, double v2, double v3,
                                     double a1, double a2, double a3)
{
    const double inf = std::numeric_limits<double>::infinity();
    const double h1 = (Mask & 1) ? std::hypot(1.0, a1) : inf;
    const double h2 = (Mask & 2) ? std::hypot(1.0, a2) : inf;
    const double h3 = (Mask & 4) ? std::hypot(1.0, a3) : inf;
    const double h = std::min({h1, h2, h3});
    const double r1 = (Mask & 1) ? h / h1 : 0.0;
    const double r2 = (Mask & 2) ? h / h2 : 0.0;
    const double r3 = (Mask & 4) ? h / h3 : 0.0;
    const double w1 = r1 * r1, w2 = r2 * r2, w3 = r3 * r3;
    const double norm = 1.0 / (w1 + w2 + w3);
    return (w1 * norm) * v1 + (w2 * norm) * v2 + (w3 * norm) * v3;
}

template <int RhoTile, unsigned Mask, bool FullTile, bool ScaleWeights>
inline void execute_fused_tile_impl(
    const std::vector<FusedOpZ>& ops, const TapeChunkZ& chunk,
    const double* __restrict rho, int npt,
    ThreadWorkspaceTileZ<RhoTile>& ws,
    const double* __restrict sq_table,
    const double* __restrict inv_table,
    const double* __restrict sqinv_table)
{
    static_assert(Mask >= 1 && Mask <= 7);
    constexpr bool use1 = (Mask & 1) != 0;
    constexpr bool use2 = (Mask & 2) != 0;
    constexpr bool use3 = (Mask & 4) != 0;
    constexpr int count = int(use1) + int(use2) + int(use3);
    double* __restrict data = ws.z.data();
    const int s1 = ws.stride1;
    const int s2 = ws.stride2;
    for (uint32_t i = chunk.begin; i < chunk.end; ++i) {
        const FusedOpZ& op = ops[i];
        const uint32_t ic = op.ic;
        const auto cell = [&](uint32_t idx) {
            return data + static_cast<std::size_t>(idx) * RhoTile;
        };
        // Exactly nine distinct predecessor cells in the interior. Shared
        // mixed predecessors are loaded once into SIMD registers below.
        const double* __restrict p1 = cell(ic - s1);
        const double* __restrict p2 = cell(ic - s2);
        const double* __restrict p3 = cell(ic - 1);
        const double* __restrict p11 = cell(ic - 2 * s1);
        const double* __restrict p22 = cell(ic - 2 * s2);
        const double* __restrict p33 = cell(ic - 2);
        const double* __restrict p12 = cell(ic - s1 - s2);
        const double* __restrict p13 = cell(ic - s1 - 1);
        const double* __restrict p23 = cell(ic - s2 - 1);
        double* __restrict out = data + static_cast<std::size_t>(ic) * RhoTile;
        const std::size_t qo = static_cast<std::size_t>(op.dj) * RhoTile;
        const double* __restrict sq = sq_table + qo;
        const double* __restrict inv = inv_table + qo;
        const double* __restrict sqinv = sqinv_table + qo;
        // Copy metadata before the SIMD loop: otherwise the compiler must
        // consider stores into the value table aliasing coefficients.
        const double c10 = op.c[0][0];
        const double c11 = op.c[0][1];
        const double c12 = op.c[0][2];
        const double c13 = op.c[0][3];
        const double c14 = op.c[0][4];
        const double c20 = op.c[1][0];
        const double c21 = op.c[1][1];
        const double c22 = op.c[1][2];
        const double c23 = op.c[1][3];
        const double c24 = op.c[1][4];
        const double c30 = op.c[2][0];
        const double c31 = op.c[2][1];
        const double c32 = op.c[2][2];
        const double c33 = op.c[2][3];
        const double c34 = op.c[2][4];
        const double w1 = use1 ? chunk.weights.first : 0.0;
        const double w2 = use2 ? chunk.weights.second : 0.0;
        const double* w3 = nullptr;
        if constexpr (b4_use_energy_weights && use3 && count > 1)
            w3 = ws.rho_energy.aligned_data() + qo;
        const double g1 = std::abs(c13) + std::abs(c14);
        const double g2 = std::abs(c23) + std::abs(c24);
        const double g3 = std::abs(c33) + std::abs(c34);
#pragma omp simd
        for (int lane = 0; lane < (FullTile ? RhoTile : npt); ++lane) {
            const double r = rho[lane];
            double f12 = 0.0, f13 = 0.0, f23 = 0.0;
            if constexpr (use1 || use2) f12 = p12[lane];
            if constexpr (use1 || use3) f13 = p13[lane];
            if constexpr (use2 || use3) f23 = p23[lane];
            double v1 = 0.0, v2 = 0.0, v3 = 0.0;
            double a1 = 0.0, a2 = 0.0, a3 = 0.0;
            if constexpr (use1) {
                const double a = c10 * r + c11;
                const double b = c12 * sq[lane];
                v1 = a * p1[lane] + b * f13 + c13 * p11[lane] + c14 * f12;
                if constexpr (!b4_use_energy_weights && count > 1) {
                    a1 = std::abs(a) + std::abs(b) + g1;
                }
            }
            if constexpr (use2) {
                const double a = c20 * r + c21;
                const double b = c22 * sq[lane];
                v2 = a * p2[lane] + b * f23 + c23 * f12 + c24 * p22[lane];
                if constexpr (!b4_use_energy_weights && count > 1) {
                    a2 = std::abs(a) + std::abs(b) + g2;
                }
            }
            if constexpr (use3) {
                const double ii = inv[lane];
                const double a = (c30 * r + c31) * ii;
                const double b = c32 * sqinv[lane];
                v3 = a * p3[lane] + b * p33[lane] + (c33 * f13 + c34 * f23) * ii;
                if constexpr (!b4_use_energy_weights && count > 1) {
                    a3 = std::abs(a) + std::abs(b) + g3 * ii;
                }
            }
            if constexpr (count == 1) {
                out[lane] = v1 + v2 + v3;
            } else if constexpr (b4_use_energy_weights) {
                // Inactive branches have zero weight, even on a triangle wall.
                // Normalize before multiplying the signed predictions.
                const double w = use3 ? w3[lane] : 0.0;
                const double norm = 1.0 / (w1 + w2 + w);
                out[lane] = (w1 * norm) * v1 + (w2 * norm) * v2 + (w * norm) * v3;
            } else if constexpr (ScaleWeights) {
                out[lane] = fused_consensus_scaled<Mask>(v1, v2, v3, a1, a2, a3);
            } else {
                const double d1 = 1.0 + a1 * a1;
                const double d2 = 1.0 + a2 * a2;
                const double d3 = 1.0 + a3 * a3;
                if constexpr (count == 3) {
                    const double q1 = d2 * d3;
                    const double q2 = d1 * d3;
                    const double q3 = d1 * d2;
                    const double norm = 1.0 / (q1 + q2 + q3);
                    out[lane] = (q1 * norm) * v1 + (q2 * norm) * v2 + (q3 * norm) * v3;
                } else if constexpr (!use3) {
                    const double norm = 1.0 / (d1 + d2);
                    out[lane] = (d2 * norm) * v1 + (d1 * norm) * v2;
                } else if constexpr (!use2) {
                    const double norm = 1.0 / (d1 + d3);
                    out[lane] = (d3 * norm) * v1 + (d1 * norm) * v3;
                } else {
                    const double norm = 1.0 / (d2 + d3);
                    out[lane] = (d3 * norm) * v2 + (d2 * norm) * v3;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
template <int RhoTile, unsigned Mask>
inline void execute_fused_tile(
    const std::vector<FusedOpZ>& ops, const TapeChunkZ& chunk,
    const double* __restrict rho, int npt,
    ThreadWorkspaceTileZ<RhoTile>& ws,
    const double* __restrict sq, const double* __restrict inv,
    const double* __restrict sqinv, bool scale_weights = false)
{
    if (!b4_use_energy_weights && scale_weights) {
        execute_fused_tile_impl<RhoTile, Mask, false, true>(
            ops, chunk, rho, npt, ws, sq, inv, sqinv);
    } else if (npt == RhoTile) {
        execute_fused_tile_impl<RhoTile, Mask, true, false>(
            ops, chunk, rho, npt, ws, sq, inv, sqinv);
    } else {
        execute_fused_tile_impl<RhoTile, Mask, false, false>(
            ops, chunk, rho, npt, ws, sq, inv, sqinv);
    }
}

// ----------------------------------------------------------------------------
// TILED DP EXECUTOR
// ----------------------------------------------------------------------------

template <int RhoTile>
inline void KappaFastZ_ExecuteTapeTile(
    double rho1,
    int Dnu1,
    int Dl1_max,
    double rho2,
    int Dnu2,
    int Dl2_max,
    const double* __restrict rho_vec,
    int npt,
    int Dnu,
    int DmaxJ,
    ThreadWorkspaceTileZ<RhoTile>& ws,
    const KappaTapeZ& tape)
{
    const int a = Dnu1;
    const int b = Dnu2;
    const int c = Dnu;

    const double nu = 0.5 * Dnu;

    auto validQ = [&](int J1x, int J2x, int Jx) {
        return
            J1x >= a &&
            J2x >= b &&
            Jx  >= c &&
            J1x <= Dl1_max &&
            J2x <= Dl2_max &&
            Jx  <= DmaxJ &&
            Jx  <= J1x + J2x &&
            Jx  >= iabs_int(J1x - J2x);
    };

    // The common complex phase cancels in the four-coefficient product.
    // Initialize the positive minimal state, then propagate signed real F.
    auto* seed = ws.cell_R(ws.get_idx(a, b, tape.seed.dJ0));
    for (int lane = 0; lane < npt; ++lane)
        seed[lane] = tape.seed(rho1, rho2, rho_vec[lane]);

    // A physical cell skipped here would retain data from a different sector.
    // Nonphysical cells have already been excluded by validQ or prev_idx.
    const auto boundary_error = [&](const char* reason, int d1, int d2, int dj,
                                    int lane, double value) {
        std::ostringstream message;
        message << "Booster " << reason << " at doubled spins (" << d1 << ", " << d2
                << ", " << dj << "), doubled nu=" << c << ", rho=" << rho_vec[lane]
                << ", divisor=" << value;
        throw b4utils::NumericalFailure(message.str());
    };

    // ------------------------------------------------------------------------
    // Dynamic boundary mapping, vectorized over rho lanes.
    // ------------------------------------------------------------------------

    if (a > b + c && c <= b) {
        for (int q = 0; q < (a - b - c) / 2; ++q) {
            const int o2 = b + 2 * q;
            const int o3 = a - b - 2 * q;

            const int n2 = o2 + 2;
            const int n3 = o3 - 2;

            if (!validQ(a, n2, n3)) continue;

            const int old_idx = ws.get_idx(a, o2, o3);
            const int new_idx = ws.get_idx(a, n2, n3);

            const double denom = rup_val(b, rho2, n2);
            if (!(std::abs(denom) > 1e-300))
                boundary_error("triangle_b_denominator", a, n2, n3, 0, denom);

            const double geom =
                std::sqrt(
                    (b + 2.0 * q + 3.0) *
                    (a - b - 2.0 * q) /
                    (
                        (a - b - 2.0 * q - 1.0) *
                        (b + 2.0 * q + 2.0)
                    )
                ) / denom;

            const double* __restrict OR = ws.cell_R(old_idx);

            double* __restrict NR = ws.cell_R(new_idx);

#pragma omp simd
            for (int lane = 0; lane < npt; ++lane) {
                const double factor =
                    rup_val(c, rho_vec[lane], o3) * geom;

                NR[lane] = factor * OR[lane];

            }
        }
    } else if (a > b + c && b < c) {
        for (int q = (a - b - c) / 2 - 1; q >= 0; --q) {
            const int o2 = a - c - 2 * q;
            const int o3 = c + 2 * q;

            const int n2 = o2 - 2;
            const int n3 = o3 + 2;

            if (!validQ(a, o2, o3)) continue;

            const int old_idx = ws.get_idx(a, o2, o3);
            const int new_idx = ws.get_idx(a, n2, n3);

            const double rup_b = rup_val(b, rho2, o2);

            const double geom =
                std::sqrt(
                    (a - c - 2.0 * q) *
                    (c + 2.0 * q + 1.0) /
                    (
                        (a - c - 2.0 * q + 1.0) *
                        (c + 2.0 * q + 2.0)
                    )
                );

            const double* __restrict NR0 = ws.cell_R(new_idx);

            double* __restrict OR0 = ws.cell_R(old_idx);

            for (int lane = 0; lane < npt; ++lane) {
                const double denom = rup_val(c, rho_vec[lane], n3);

                if (!(std::abs(denom) > 1e-300))
                    boundary_error("triangle_reverse_b_denominator", a, o2, o3, lane, denom);
                const double FX = (rup_b / denom) * geom;
                if (!(std::abs(FX) > 1e-14))
                    boundary_error("triangle_reverse_b_factor", a, o2, o3, lane, FX);
                OR0[lane] = NR0[lane] / FX;
            }
        }
    } else if (b > a + c && c <= a) {
        for (int q = 0; q < (b - a - c) / 2; ++q) {
            const int o1 = a + 2 * q;
            const int o3 = b - a - 2 * q;

            const int n1 = o1 + 2;
            const int n3 = o3 - 2;

            if (!validQ(n1, b, n3)) continue;

            const int old_idx = ws.get_idx(o1, b, o3);
            const int new_idx = ws.get_idx(n1, b, n3);

            const double denom = rup_val(a, rho1, n1);
            if (!(std::abs(denom) > 1e-300))
                boundary_error("triangle_a_denominator", n1, b, n3, 0, denom);

            const double geom =
                std::sqrt(
                    (b - a - 2.0 * q) *
                    (a + 2.0 * q + 3.0) /
                    (
                        (b - a - 2.0 * q - 1.0) *
                        (a + 2.0 * q + 2.0)
                    )
                ) / denom;

            const double* __restrict OR = ws.cell_R(old_idx);

            double* __restrict NR = ws.cell_R(new_idx);

#pragma omp simd
            for (int lane = 0; lane < npt; ++lane) {
                const double factor =
                    rup_val(c, rho_vec[lane], o3) * geom;

                NR[lane] = factor * OR[lane];

            }
        }
    } else if (b > a + c && a < c) {
        for (int q = (b - a - c) / 2 - 1; q >= 0; --q) {
            const int o1 = b - c - 2 * q;
            const int o3 = c + 2 * q;

            const int n1 = o1 - 2;
            const int n3 = o3 + 2;

            if (!validQ(o1, b, o3)) continue;

            const int old_idx = ws.get_idx(o1, b, o3);
            const int new_idx = ws.get_idx(n1, b, n3);

            const double rup_a = rup_val(a, rho1, o1);

            const double geom =
                std::sqrt(
                    (b - c - 2.0 * q) *
                    (c + 2.0 * q + 1.0) /
                    (
                        (b - c - 2.0 * q + 1.0) *
                        (c + 2.0 * q + 2.0)
                    )
                );

            const double* __restrict NR0 = ws.cell_R(new_idx);

            double* __restrict OR0 = ws.cell_R(old_idx);

            for (int lane = 0; lane < npt; ++lane) {
                const double denom = rup_val(c, rho_vec[lane], n3);

                if (!(std::abs(denom) > 1e-300))
                    boundary_error("triangle_reverse_a_denominator", o1, b, o3, lane, denom);
                const double FX = (rup_a / denom) * geom;
                if (!(std::abs(FX) > 1e-14))
                    boundary_error("triangle_reverse_a_factor", o1, b, o3, lane, FX);
                OR0[lane] = NR0[lane] / FX;
            }
        }
    }

    if (c == 0) {
        for (int K = std::max(a, b); K < std::min(Dl1_max, Dl2_max); K += 2) {
            if (!validQ(K + 2, K + 2, 0)) continue;

            const int out_idx = ws.get_idx(K + 2, K + 2, 0);
            const int cur_idx = ws.get_idx(K, K, 0);

            const int prev_idx =
                (K >= std::max(a, b) + 2)
                    ? ws.get_idx(K - 2, K - 2, 0)
                    : -1;

            double* __restrict OR = ws.cell_R(out_idx);

            const double* __restrict CR = ws.cell_R(cur_idx);

            const double* __restrict PR =
                (prev_idx >= 0)
                    ? ws.cell_R(prev_idx)
                    : nullptr;


            const double L_pref =
                -((K + 2.0) / std::sqrt((K + 1.0) * (K + 3.0))) *
                rup_val(a, rho1, K + 2) *
                rup_val(b, rho2, K + 2);

            // Anderson Eq. (25a) has no predecessor on the first admissible
            // diagonal cell.  In particular, for half-integer input K=1 the
            // formal coefficient contains sqrt(K-1) and must not be evaluated:
            // that term multiplies the nonphysical X(K-2,K-2,0), not zero data
            // stored at a physical predecessor.
            const double prev_coeff =
                (prev_idx < 0)
                    ? 0.0
                    : -K / std::sqrt((K - 1.0) * (K + 1.0)) *
                      rup_val(a, rho1, K) *
                      rup_val(b, rho2, K);

            if (!(std::abs(L_pref) > 1e-14))
                boundary_error("zero_nu_diagonal", K + 2, K + 2, 0, 0, L_pref);
#pragma omp simd
            for (int lane = 0; lane < npt; ++lane) {

                const double rho = rho_vec[lane];

                const double center =
                    2.0 * K * K +
                    4.0 * K +
                    4.0 -
                    double(a) * a -
                    double(b) * b +
                    4.0 * rho1 * rho1 +
                    4.0 * rho2 * rho2 -
                    4.0 * rho * rho -
                    (
                        K != 0
                            ? (8.0 * a * rho1 * b * rho2) / (K * (K + 2.0))
                            : 0.0
                    );

                const double pR = (PR != nullptr) ? PR[lane] : 0.0;


                OR[lane] =
                    (-center * CR[lane] - prev_coeff * pR) /
                    L_pref;

            }
        }
    }

    if (a == 0) {
        for (int K = std::max(b, c); K < std::min(Dl2_max, DmaxJ); K += 2) {
            if (!validQ(0, K + 2, K + 2)) continue;

            const int out_idx = ws.get_idx(0, K + 2, K + 2);
            const int cur_idx = ws.get_idx(0, K, K);

            const int prev_idx =
                (K >= std::max(b, c) + 2)
                    ? ws.get_idx(0, K - 2, K - 2)
                    : -1;

            double* __restrict OR = ws.cell_R(out_idx);

            const double* __restrict CR = ws.cell_R(cur_idx);

            const double* __restrict PR =
                (prev_idx >= 0)
                    ? ws.cell_R(prev_idx)
                    : nullptr;


            for (int lane = 0; lane < npt; ++lane) {
                const double rho = rho_vec[lane];

                const double L =
                    -((K + 2.0) / (K + 1.0)) *
                    rup_val(b, rho2, K + 2) *
                    rup_val(c, rho, K + 2);
                if (!(std::abs(L) > 1e-14))
                    boundary_error("external_zero_b_diagonal", 0, K + 2, K + 2, lane, L);

                const double center =
                    -(
                        2.0 * K * K +
                        4.0 * K +
                        4.0 -
                        double(c) * c -
                        double(b) * b -
                        4.0 * rho1 * rho1 +
                        4.0 * rho2 * rho2 +
                        4.0 * rho * rho -
                        (
                            K != 0
                                ? (8.0 * c * rho * b * rho2) / (K * (K + 2.0))
                                : 0.0
                        )
                    );

                const double prev_coeff =
                    (prev_idx < 0)
                        ? 0.0
                        : -K / (K + 1.0) *
                          rup_val(b, rho2, K) *
                          rup_val(c, rho, K);

                const double pR = (PR != nullptr) ? PR[lane] : 0.0;


                OR[lane] =
                    (-center * CR[lane] - prev_coeff * pR) /
                    L;

            }
        }
    }

    if (b == 0) {
        for (int K = std::max(a, c); K < std::min(Dl1_max, DmaxJ); K += 2) {
            if (!validQ(K + 2, 0, K + 2)) continue;

            const int out_idx = ws.get_idx(K + 2, 0, K + 2);
            const int cur_idx = ws.get_idx(K, 0, K);

            const int prev_idx =
                (K >= std::max(a, c) + 2)
                    ? ws.get_idx(K - 2, 0, K - 2)
                    : -1;

            double* __restrict OR = ws.cell_R(out_idx);

            const double* __restrict CR = ws.cell_R(cur_idx);

            const double* __restrict PR =
                (prev_idx >= 0)
                    ? ws.cell_R(prev_idx)
                    : nullptr;


            for (int lane = 0; lane < npt; ++lane) {
                const double rho = rho_vec[lane];

                const double L =
                    -((K + 2.0) / (K + 1.0)) *
                    rup_val(a, rho1, K + 2) *
                    rup_val(c, rho, K + 2);
                if (!(std::abs(L) > 1e-14))
                    boundary_error("external_zero_a_diagonal", K + 2, 0, K + 2, lane, L);

                const double center =
                    -(
                        2.0 * K * K +
                        4.0 * K +
                        4.0 -
                        double(c) * c -
                        double(a) * a +
                        4.0 * rho1 * rho1 -
                        4.0 * rho2 * rho2 +
                        4.0 * rho * rho -
                        (
                            K != 0
                                ? (8.0 * a * rho1 * c * rho) / (K * (K + 2.0))
                                : 0.0
                        )
                    );

                const double prev_coeff =
                    (prev_idx < 0)
                        ? 0.0
                        : -K / (K + 1.0) *
                          rup_val(a, rho1, K) *
                          rup_val(c, rho, K);

                const double pR = (PR != nullptr) ? PR[lane] : 0.0;


                OR[lane] =
                    (-center * CR[lane] - prev_coeff * pR) /
                    L;

            }
        }
    }

    // ------------------------------------------------------------------------
    // Rho-dependent lookup tables.
    // ------------------------------------------------------------------------

    const int maxDJ = tape.max_DJ_needed;
    ws.resize_rho_lookups(maxDJ);

    double* __restrict RHO_sqNRJJ = ws.rho_sq_nrjj.aligned_data();
    double* __restrict RHO_inv_sqNRJJ =
        ws.rho_inv_sq_nrjj.aligned_data();
    double* __restrict RHO_sqNRJ_inv =
        ws.rho_sq_nrj_inv.aligned_data();

    // Every operation has DJ >= Dnu and the same doubled-spin parity.
    // The sole zero row is DJ=Dnu. Reuse Q(J-1) from the preceding row,
    // avoiding a second square root and unused opposite-parity rows.
    {
        const std::size_t qo = static_cast<std::size_t>(c) * RhoTile;
#pragma omp simd
        for (int lane = 0; lane < npt; ++lane) {
            RHO_sqNRJJ[qo + lane] = 0.0;
            RHO_inv_sqNRJJ[qo + lane] = 0.0;
            RHO_sqNRJ_inv[qo + lane] = 0.0;
        }
    }
    for (int DJ = c + 2; DJ <= maxDJ; DJ += 2) {
        const double J = 0.5 * DJ;
        const double factor = J * J - nu * nu;
        const std::size_t qo = static_cast<std::size_t>(DJ) * RhoTile;
        const double* __restrict previous = RHO_sqNRJJ + qo - 2 * RhoTile;
        double* __restrict A = RHO_sqNRJJ + qo;
        double* __restrict B = RHO_inv_sqNRJJ + qo;
        double* __restrict Cc = RHO_sqNRJ_inv + qo;
#pragma omp simd
        for (int lane = 0; lane < npt; ++lane) {
            const double rho = rho_vec[lane];
            const double q = std::sqrt(factor * (J * J + rho * rho));
            const double inv = 1.0 / q;
            A[lane] = q;
            B[lane] = inv;
            Cc[lane] = previous[lane] * inv;
            if constexpr (b4_use_energy_weights)
                ws.rho_energy.aligned_data()[qo + lane] = b4_energy_weight(J, nu, rho);
        }
    }

    // J <= 32767.5 follows from the tape index type, Q <= J*(J+|rho|),
    // and both 1/Q and Q(J-1)/Q(J) are <= 1 on an admissible coupled step.
    // With these conservative bounds each gain is below 1e66 and every
    // pairwise denominator product below 1e264. Screen once per tile, keeping
    // the common SIMD loop entirely branchless. Normalize weights before
    // multiplying predictions to avoid needless large numerator products.
    bool scale_weights = false;
    if constexpr (!b4_use_energy_weights) {
        scale_weights = !(tape.max_coefficient <= 1.0e30);
        for (int lane = 0; lane < npt; ++lane)
            scale_weights |= !(std::abs(rho_vec[lane]) <= 1.0e30);
    }

    for (const TapeChunkZ& ch : tape.chunks) {
        switch (ch.kind) {
#define B4_FUSED_CASE(MASK) \
        case MASK: execute_fused_tile<RhoTile, MASK>(tape.ops[MASK], \
            ch, rho_vec, npt, ws, RHO_sqNRJJ, \
            RHO_inv_sqNRJJ, RHO_sqNRJ_inv, scale_weights); break
        B4_FUSED_CASE(1); B4_FUSED_CASE(2); B4_FUSED_CASE(3);
        B4_FUSED_CASE(4); B4_FUSED_CASE(5); B4_FUSED_CASE(6);
        B4_FUSED_CASE(7);
#undef B4_FUSED_CASE
        }
    }

}

// ----------------------------------------------------------------------------
// HARVESTER TASKS
// ----------------------------------------------------------------------------

// The common seed phases cancel between boundary and virtual coefficients.
// Real rephasing contributes (-1)^((b-a)/2), exactly cancelling the former
// (-1)^((a-b)/2) prefactor. Combining the remaining Z-to-k normalization
// and dimension factors leaves pi^2/32*sqrt((a+1)*(b+1)), and only the
// external lift parity remains in each half-task factor.
template <int RhoTile>
struct RhoRealTileZ {
    alignas(64) double F[RhoTile];
};

struct HalfTaskZ {
    uint32_t dp_idx;
    int flat_offset;
    double fact;
};

struct ABTaskZ {
    int a;
    int b;
    int a_pos;
    int b_pos;
    double base_pref;
    std::size_t flat_out_base;
    std::vector<HalfTaskZ> t12;
    std::vector<HalfTaskZ> t34;
};

struct KGroupZ {
    int k12_max = 0;

    std::vector<int> unique_a;
    std::vector<int> unique_b;

    std::vector<ABTaskZ> ab_tasks;

    std::vector<std::vector<int>> ab_indices_for_dk_slot;
};

struct JobHybridZ {
    int group_idx = 0;
    int dk_slot   = 0;
    int Dk12      = 0;

    std::vector<double> rhos;
    std::vector<double> quad_weights;

    // Stable pointers into the already finalized group task vectors.
    std::vector<const struct ABTaskZ_Rank4*> harvest;
    std::size_t work = 0;
};

namespace b4block {

// At nu=0 the full pair integrand is even. Sort indices, never the rule
// itself: a failed symmetry check must leave both vectors unchanged.
inline std::size_t fold_zero(JobHybridZ& job) {
    if (job.Dk12 != 0) return 0;
    const auto& x = job.rhos;
    const auto& w = job.quad_weights;
    const auto n = x.size();
    if (n != w.size()) throw std::invalid_argument("inconsistent booster quadrature arrays");
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](auto i, auto j){ return x[i] < x[j]; });
    const double tol = 2048 * std::numeric_limits<double>::epsilon();
    if ((n & 1) && std::abs(x[order[n/2]]) > tol) return 0;
    for (std::size_t k = 0; k < n/2; ++k) {
        const double lo = x[order[k]], hi = x[order[n-1-k]];
        if (lo > 0 || hi < 0 || std::abs(lo + hi) > tol * std::max({1.0, -lo, hi})) return 0;
    }
    std::vector<double> nodes, weights;
    nodes.reserve((n+1)/2);
    weights.reserve((n+1)/2);
    if ((n & 1) && x[order[n/2]] != 0.0) {
        // Never turn an approximate central zero into an exact zero.
        nodes.push_back(x[order[n/2]]);
        weights.push_back(w[order[n/2]]);
    }
    for (std::size_t k = n/2; k > 0; --k) {
        const auto lo = order[k-1], hi = order[n-k];
        nodes.push_back(std::midpoint(-x[lo], x[hi]));
        weights.push_back(w[lo] + w[hi]);
        if (!std::isfinite(weights.back()))
            throw b4utils::NumericalFailure("nonfinite folded booster weight");
    }
    job.rhos.swap(nodes);
    job.quad_weights.swap(weights);
    return n - job.rhos.size();
}

inline void fill_quadrature(JobHybridZ& job, b4gauss::Parameters parameters) {
    parameters.dnu = job.Dk12;
    const auto rule = b4gauss::cached(parameters);
    job.rhos = rule->rho;
    job.quad_weights.resize(job.rhos.size());
    const double nu = 0.5 * parameters.dnu;
    const double symmetry = parameters.dnu == 0 ? 0.5 : 1.0;
    for (std::size_t q = 0; q < job.rhos.size(); ++q) {
        const double rho = job.rhos[q];
        job.quad_weights[q] = rule->jac[q] * (rho * rho + nu * nu) * symmetry;
        if (!std::isfinite(job.quad_weights[q]))
            throw b4utils::NumericalFailure("nonfinite booster quadrature weight");
    }
    fold_zero(job);
}

inline void check_output(std::span<const double> values) {
    for (double x : values)
        if (!std::isfinite(x))
            throw b4utils::NumericalFailure("nonfinite harvested booster");
}

} // namespace b4block

struct GroupHarvestIndexZ {
    // Minimal-channel indices for each unique a.
    std::vector<int> min12_idx;
    std::vector<int> min34_idx;
};

template <int RhoTile>
struct EvalBuffersHybridZ {
    std::vector<double> min_F;

    void resize(int n_a) {
        const std::size_t need =
            static_cast<std::size_t>(n_a) * RhoTile;

        if (min_F.size() < need) {
            min_F.resize(need);
        }
    }
};

// ----------------------------------------------------------------------------
// MAIN HARVESTER
// ----------------------------------------------------------------------------

// Optional caller-owned observations, collected by the primary worker inside
// existing parallel regions. Harvest calls sharing this record are sequential.
struct B4HarvestThreadStats {
    std::uint64_t calls = 0;
    int minimum = 0;
    int maximum = 0;
};

template <int FixedIdx, int Rank, int RhoTile>
void harvest_b4_impl(
                int Dj1,
                int Dj2,
                int Dj3,
                int Dj4,
                const std::array<std::size_t,3> Dim_ls,
                std::span<const int> a_vals,
                std::span<const int> b_vals,
                double gamma,
                const std::vector<double>& LF,
                Tensor<double, Rank>& out_tensor,
                const std::array<std::size_t,3> ell0,
                bool reduce_exchange12_harvest,
                sl2cfoamxx::SimplicityConstraint prescription,
                B4HarvestThreadStats* thread_stats)
{
    static_assert(RhoTile == 4 || RhoTile == 8 || RhoTile == 16);
    const std::size_t a_size = a_vals.size();
    const std::size_t b_size = b_vals.size();
    
    if (Rank == 4 && a_size != 1)
        throw std::invalid_argument("rank-four booster requires a single physical intertwiner");
    const auto out_size = b4block::output_size({Dj1,Dj2,Dj3,Dj4}, Dim_ls, ell0,
                                               a_vals, b_vals, out_tensor.size());
    if (!out_size) return;
    b4block::ParallelFailure failure;
    const auto max_di = *std::max_element(a_vals.begin(), a_vals.end());
    const auto max_dk = *std::max_element(b_vals.begin(), b_vals.end());

    const double rho1 = simplicity_constraint(gamma, Dj1, prescription);
    const double rho2 = simplicity_constraint(gamma, Dj2, prescription);
    const double rho3 = simplicity_constraint(gamma, Dj3, prescription);
    const double rho4 = simplicity_constraint(gamma, Dj4, prescription);
    
    int Dl1_max;
    int Dl2_max;
    int Dl3_max;
    int Dl4_max;
    
    static_assert(FixedIdx >= 1 && FixedIdx <= 4,
                  "FixedIdx must be in {1,2,3,4}");

    const int off1 = (FixedIdx == 1) ? 0 : 2 * static_cast<int>(ell0[0]);
    const int off2 = (FixedIdx == 1) ? 2 * static_cast<int>(ell0[0])
                   : (FixedIdx == 2) ? 0 : 2 * static_cast<int>(ell0[1]);
    const int off3 = (FixedIdx <= 2) ? 2 * static_cast<int>(ell0[1])
                   : (FixedIdx == 3) ? 0 : 2 * static_cast<int>(ell0[2]);
    const int off4 = (FixedIdx == 4) ? 0 : 2 * static_cast<int>(ell0[2]);


    // Optional harvest reduction using the 1<->2 booster symmetry.
    // For FixedIdx=3/4 the first two booster legs are both tensor axes
    // (d1,d2). When they have identical ranges and spins, we only build
    // the upper triangular half d1 <= d2, then complete the tensor by a
    // signed copy after the harvest. This reduces output contraction tasks.
    const bool do_reduce_exchange12 =
        reduce_exchange12_harvest &&
        (FixedIdx == 3 || FixedIdx == 4) &&
        Dj1 == Dj2 &&
        Dim_ls[0] == Dim_ls[1] &&
        ell0[0] == ell0[1];
    
    if constexpr (FixedIdx == 1) {
        Dl1_max = Dj1;
        Dl2_max = Dj2 + off2 + 2 * static_cast<int>(Dim_ls[0] - 1);
        Dl3_max = Dj3 + off3 + 2 * static_cast<int>(Dim_ls[1] - 1);
        Dl4_max = Dj4 + off4 + 2 * static_cast<int>(Dim_ls[2] - 1);
    }
    else if constexpr (FixedIdx == 2) {
        Dl1_max = Dj1 + off1 + 2 * static_cast<int>(Dim_ls[0] - 1);
        Dl2_max = Dj2;
        Dl3_max = Dj3 + off3 + 2 * static_cast<int>(Dim_ls[1] - 1);
        Dl4_max = Dj4 + off4 + 2 * static_cast<int>(Dim_ls[2] - 1);
    }
    else if constexpr (FixedIdx == 3) {
        Dl1_max = Dj1 + off1 + 2 * static_cast<int>(Dim_ls[0] - 1);
        Dl2_max = Dj2 + off2 + 2 * static_cast<int>(Dim_ls[1] - 1);
        Dl3_max = Dj3;
        Dl4_max = Dj4 + off4 + 2 * static_cast<int>(Dim_ls[2] - 1);
    }
    else if constexpr (FixedIdx == 4) {
        Dl1_max = Dj1 + off1 + 2 * static_cast<int>(Dim_ls[0] - 1);
        Dl2_max = Dj2 + off2 + 2 * static_cast<int>(Dim_ls[1] - 1);
        Dl3_max = Dj3 + off3 + 2 * static_cast<int>(Dim_ls[2] - 1);
        Dl4_max = Dj4;
    }

    
    // No ordinary predecessor has a larger J. The physical i may be
    // larger than all requested k, and both physical products are needed.
    const int cap = std::max(max_di, max_dk);
    const int DmaxJ12_global = std::min(cap, Dl1_max + Dl2_max);
    const int DmaxJ34_global = std::min(cap, Dl3_max + Dl4_max);

    // Identical *ordered* pairs on exactly the same rectangular domain
    // have the same physical seed, tape, strides and table at every node.
    const bool same_pair = Dj1 == Dj3 && Dj2 == Dj4 &&
                           Dl1_max == Dl3_max && Dl2_max == Dl4_max;
    PureGeomCacheZ geom12;
    geom12.init(Dl1_max, Dl2_max, DmaxJ12_global, Dj1, Dj2);

    PureGeomCacheZ geom34;
    if (!same_pair) geom34.init(Dl3_max, Dl4_max, DmaxJ34_global, Dj3, Dj4);

    const double external12 = b4seed::external_logabs(Dj1, Dj2, rho1, rho2);
    const double external34 = same_pair ? external12 : b4seed::external_logabs(Dj3, Dj4, rho3, rho4);

    const int ws12_DJ1_min = Dj1;
    const int ws12_DJ2_min = Dj2;
    const int ws12_DJ_min  = DmaxJ12_global & 1;
    const int ws12_dim2 = (Dl2_max - ws12_DJ2_min) / 2 + 1;
    const int ws12_dim3 = (DmaxJ12_global - ws12_DJ_min) / 2 + 1;
    const int ws12_stride2 = ws12_dim3 + 2;
    const int ws12_stride1 = (ws12_dim2 + 2) * ws12_stride2;

    const int ws34_DJ1_min = Dj3;
    const int ws34_DJ2_min = Dj4;
    const int ws34_DJ_min  = DmaxJ34_global & 1;
    const int ws34_dim2 = (Dl4_max - ws34_DJ2_min) / 2 + 1;
    const int ws34_dim3 = (DmaxJ34_global - ws34_DJ_min) / 2 + 1;
    const int ws34_stride2 = ws34_dim3 + 2;
    const int ws34_stride1 = (ws34_dim2 + 2) * ws34_stride2;

    std::vector<KGroupZ> groups;
    groups.reserve(static_cast<std::size_t>(std::min(a_vals.empty() ? 0 : a_vals.back(), b_vals.empty() ? 0 : b_vals.back()) / 2 + 2));

    auto get_group_index = [&](int k12_max) -> int {
        for (int i = 0; i < static_cast<int>(groups.size()); ++i) {
            if (groups[i].k12_max == k12_max) return i;
        }
        groups.push_back(KGroupZ{k12_max, {}, {}, {}, {}});
        return static_cast<int>(groups.size()) - 1;
    };

    for (std::size_t a_idx = 0; a_idx < a_size; ++a_idx) {
        for (std::size_t b_idx = 0; b_idx < b_size; ++b_idx) {
            const int a = a_vals[a_idx];
            const int b = b_vals[b_idx];

            KGroupZ& g = groups[get_group_index(std::min(a, b))];

            ABTaskZ ab;
            ab.a = a;
            ab.b = b;
            ab.a_pos = find_or_push_int(g.unique_a, a);
            ab.b_pos = find_or_push_int(g.unique_b, b);
            ab.flat_out_base = flat_tensor_index<Rank>(Dim_ls, a_size, 0, 0, 0, a_idx, b_idx);

            ab.base_pref = B4_PI * B4_PI / 32.0 *
                std::sqrt((a + 1.0) * (b + 1.0));

            if constexpr (FixedIdx == 1 || FixedIdx == 2) {
                for (int d1 = 0; d1 < static_cast<int>(Dim_ls[0]); ++d1) {
                    int Dl1 = (FixedIdx == 1) ? Dj1 : Dj1 + off1 + 2 * d1;
                    int Dl2 = (FixedIdx == 1) ? Dj2 + off2 + 2 * d1 : Dj2;
                    if (b < iabs_int(Dl1 - Dl2) || b > Dl1 + Dl2) continue;
                    if (Dj1 == Dj2 && Dl1 == Dl2 && (((b - a) / 2) & 1)) continue;

                    HalfTaskZ t;
                    t.dp_idx = ws_flat_idx_precomputed(Dl1, Dl2, b, ws12_DJ1_min, ws12_DJ2_min, ws12_DJ_min, ws12_stride1, ws12_stride2);
                    t.flat_offset = d1;

                    t.fact = (((Dl1 - Dj1 + Dl2 - Dj2) / 2) & 1) ? -1.0 : 1.0;
                    ab.t12.push_back(t);
                }
                for (int d2 = 0; d2 < static_cast<int>(Dim_ls[1]); ++d2) {
                    for (int d3 = 0; d3 < static_cast<int>(Dim_ls[2]); ++d3) {
                        int Dl3 = Dj3 + off3 + 2 * d2;
                        int Dl4 = Dj4 + off4 + 2 * d3;
                        if (b < iabs_int(Dl3 - Dl4) || b > Dl3 + Dl4) continue;
                        if (Dj3 == Dj4 && Dl3 == Dl4 && (((b - a) / 2) & 1)) continue;

                        HalfTaskZ t;
                        t.dp_idx = ws_flat_idx_precomputed(Dl3, Dl4, b, ws34_DJ1_min, ws34_DJ2_min, ws34_DJ_min, ws34_stride1, ws34_stride2);
                        t.flat_offset = Dim_ls[0] * d2 + Dim_ls[0] * Dim_ls[1] * d3;

                        t.fact = (((Dl3 - Dj3 + Dl4 - Dj4) / 2) & 1) ? -1.0 : 1.0;
                        ab.t34.push_back(t);
                    }
                }
            } else {
                for (int d1 = 0; d1 < static_cast<int>(Dim_ls[0]); ++d1) {
                    for (int d2 = 0; d2 < static_cast<int>(Dim_ls[1]); ++d2) {
                        if (do_reduce_exchange12 && d2 < d1) continue;

                        int Dl1 = Dj1 + off1 + 2 * d1;
                        int Dl2 = Dj2 + off2 + 2 * d2;
                        if (b < iabs_int(Dl1 - Dl2) || b > Dl1 + Dl2) continue;
                        if (Dj1 == Dj2 && Dl1 == Dl2 && (((b - a) / 2) & 1)) continue;

                        HalfTaskZ t;
                        t.dp_idx = ws_flat_idx_precomputed(Dl1, Dl2, b, ws12_DJ1_min, ws12_DJ2_min, ws12_DJ_min, ws12_stride1, ws12_stride2);
                        t.flat_offset = d1 + Dim_ls[0] * d2;

                        t.fact = (((Dl1 - Dj1 + Dl2 - Dj2) / 2) & 1) ? -1.0 : 1.0;
                        ab.t12.push_back(t);
                    }
                }
                for (int d3 = 0; d3 < static_cast<int>(Dim_ls[2]); ++d3) {
                    int Dl3 = (FixedIdx == 3) ? Dj3 : Dj3 + off3 + 2 * d3;
                    int Dl4 = (FixedIdx == 3) ? Dj4 + off4 + 2 * d3 : Dj4;
                    if (b < iabs_int(Dl3 - Dl4) || b > Dl3 + Dl4) continue;
                    if (Dj3 == Dj4 && Dl3 == Dl4 && (((b - a) / 2) & 1)) continue;

                    HalfTaskZ t;
                    t.dp_idx = ws_flat_idx_precomputed(Dl3, Dl4, b, ws34_DJ1_min, ws34_DJ2_min, ws34_DJ_min, ws34_stride1, ws34_stride2);
                    t.flat_offset = Dim_ls[0] * Dim_ls[1] * d3;

                    t.fact = (((Dl3 - Dj3 + Dl4 - Dj4) / 2) & 1) ? -1.0 : 1.0;
                    ab.t34.push_back(t);
                }
            }

            if (!ab.t12.empty() && !ab.t34.empty()) {
                g.ab_tasks.push_back(std::move(ab));
            }
        }
    }

    const bool symmetric_pair = (Dj1 == Dj2 || Dj3 == Dj4);
    int max_Dk12 = 0;

    for (KGroupZ& g : groups) {
        max_Dk12 = std::max(max_Dk12, g.k12_max);
        const int start_Dk = g.k12_max & 1;
        const int nslots = (g.k12_max - start_Dk) / 2 + 1;
        g.ab_indices_for_dk_slot.assign(nslots, {});
        for (int i = 0; i < static_cast<int>(g.ab_tasks.size()); ++i) {
            for (int slot = 0; slot < nslots; ++slot) {
                const int Dk = start_Dk + 2 * slot;
                if (symmetric_pair && (((g.ab_tasks[i].a + Dk) / 2) & 1)) continue;
                g.ab_indices_for_dk_slot[slot].push_back(i);
            }
        }
    }

    // Compile precisely the sectors referenced by the existing selection rules.
    // This retains every physical nu sector, while skipping unused parity slots.
    std::vector<bool> active_Dk(max_Dk12 + 1, false);
    for (const KGroupZ& g : groups) {
        const int start_Dk = g.k12_max & 1;
        for (int slot = 0; slot < static_cast<int>(g.ab_indices_for_dk_slot.size()); ++slot) {
            if (!g.ab_indices_for_dk_slot[slot].empty()) {
                active_Dk[start_Dk + 2 * slot] = true;
            }
        }
    }
    std::vector<KappaTapeZ> tapes12(max_Dk12 + 1);
    std::vector<KappaTapeZ> tapes34(max_Dk12 + 1);
#pragma omp parallel for schedule(dynamic, 1)
    for (int Dk = 0; Dk <= max_Dk12; ++Dk) {
        if (!active_Dk[Dk] || failure.failed.load()) continue;
        try {
            tapes12[Dk].compile(rho1, Dj1, Dl1_max, rho2, Dj2, Dl2_max, Dk, DmaxJ12_global, geom12, external12, LF);
            if (!same_pair) tapes34[Dk].compile(rho3, Dj3, Dl3_max, rho4, Dj4, Dl4_max, Dk, DmaxJ34_global, geom34, external34, LF);
        } catch (...) { failure.capture(); }
    }
    failure.check();

    b4gauss::Parameters gaussian_parameters;
    gaussian_parameters.dj = {{Dj1, Dj2, Dj3, Dj4}};
    gaussian_parameters.gamma = gamma;
    gaussian_parameters.shifted = prescription == sl2cfoamxx::SimplicityConstraint::gamma_j_p1;
    gaussian_parameters.total_lift = (Dl1_max + Dl2_max + Dl3_max + Dl4_max - Dj1 - Dj2 - Dj3 - Dj4) / 2;
    gaussian_parameters.dk = max_dk;
    gaussian_parameters.di = max_di;
    std::vector<JobHybridZ> jobs;

    for (int gidx = 0; gidx < static_cast<int>(groups.size()); ++gidx) {
        KGroupZ& g = groups[gidx];
        for (int slot = 0; slot < static_cast<int>(g.ab_indices_for_dk_slot.size()); ++slot) {
            if (g.ab_indices_for_dk_slot[slot].empty()) continue;
            JobHybridZ job{};
            job.group_idx = gidx;
            job.dk_slot = slot;
            job.Dk12 = (g.k12_max & 1) + 2 * slot;
            b4block::fill_quadrature(job, gaussian_parameters);
            jobs.push_back(std::move(job));
        }
    }

    if (jobs.empty()) {
        std::fill_n(out_tensor.data(), out_size, 0.0);
        return;
    }

    std::vector<GroupHarvestIndexZ> group_indices(groups.size());
    for (std::size_t gidx = 0; gidx < groups.size(); ++gidx) {
        const KGroupZ& g = groups[gidx];
        GroupHarvestIndexZ& gi = group_indices[gidx];
        gi.min12_idx.resize(g.unique_a.size());
        gi.min34_idx.resize(g.unique_a.size());
        for (std::size_t ia = 0; ia < g.unique_a.size(); ++ia) {
            const int a = g.unique_a[ia];
            gi.min12_idx[ia] = ws_flat_idx_precomputed(Dj1, Dj2, a, ws12_DJ1_min, ws12_DJ2_min, ws12_DJ_min, ws12_stride1, ws12_stride2);
            gi.min34_idx[ia] = ws_flat_idx_precomputed(Dj3, Dj4, a, ws34_DJ1_min, ws34_DJ2_min, ws34_DJ_min, ws34_stride1, ws34_stride2);
        }
    }

    std::vector<std::vector<int>> jobs_by_group(groups.size());
    for (int j_idx = 0; j_idx < static_cast<int>(jobs.size()); ++j_idx) {
        jobs_by_group[jobs[j_idx].group_idx].push_back(j_idx);
    }

    std::vector<std::vector<OutputZeroBlockZ>> zero_blocks_by_group(groups.size());
    auto find_group_index_for_kmax = [&](int k12_max) -> int {
        for (int gidx = 0; gidx < static_cast<int>(groups.size()); ++gidx) {
            if (groups[gidx].k12_max == k12_max) return gidx;
        }
        return -1;
    };

    const std::size_t d_block = Dim_ls[0] * Dim_ls[1] * Dim_ls[2];

    if constexpr (Rank == 5) {
        for (std::size_t a_idx = 0; a_idx < a_size; ++a_idx) {
            for (std::size_t b_idx = 0; b_idx < b_size; ++b_idx) {
                const int gidx = find_group_index_for_kmax(std::min(a_vals[a_idx], b_vals[b_idx]));
                if (gidx < 0) continue;
                const std::size_t block_begin = d_block * (a_idx + a_size * b_idx);
                zero_blocks_by_group[gidx].push_back({block_begin, block_begin + d_block});
            }
        }
    } else {
        const int a_fixed = a_vals.empty() ? 0 : a_vals[0];
        for (std::size_t b_idx = 0; b_idx < b_size; ++b_idx) {
            const int gidx = find_group_index_for_kmax(std::min(a_fixed, b_vals[b_idx]));
            if (gidx < 0) continue;
            const std::size_t block_begin = d_block * b_idx;
            zero_blocks_by_group[gidx].push_back({block_begin, block_begin + d_block});
        }
    }

    double* __restrict dst = out_tensor.data();
    std::size_t total_group_work = 0;
    std::vector<std::size_t> group_work(groups.size(), 0);

    for (int gidx = 0; gidx < static_cast<int>(groups.size()); ++gidx) {
        const KGroupZ& g = groups[gidx];

        std::size_t work = 0;
        for (int j_idx : jobs_by_group[gidx]) {
            const JobHybridZ& job = jobs[j_idx];
            for (int ab_idx : g.ab_indices_for_dk_slot[job.dk_slot]) {
                work += g.ab_tasks[ab_idx].t12.size() * g.ab_tasks[ab_idx].t34.size();
            }
        }
        group_work[gidx] = work;
    }

    int useful_group_count = 0;
    for (std::size_t w : group_work) {
        total_group_work += w;
        useful_group_count += (w != 0);
    }

    std::vector<int> group_order(groups.size());
    for (int gidx = 0; gidx < static_cast<int>(groups.size()); ++gidx) group_order[gidx] = gidx;

    std::sort(group_order.begin(), group_order.end(),
              [&](int lhs, int rhs) {
        const std::size_t wl = group_work[lhs];
        const std::size_t wr = group_work[rhs];
        if (wl != wr) return wl > wr;
        return lhs < rhs;
    }
              );

    const int nthreads = b4_choose_num_threads_for_group_work(useful_group_count, total_group_work);

#if B4_ENABLE_DIAGNOSTICS
    std::cerr << "Nb threads: " << nthreads << "\n";
#endif

    omp_set_dynamic(0);

    const std::size_t max_t12 =
    (FixedIdx == 1 || FixedIdx == 2)
    ? Dim_ls[0]
    : Dim_ls[0] * Dim_ls[1];

#pragma omp parallel num_threads(nthreads)
    {
        if (thread_stats != nullptr && omp_get_thread_num() == 0) {
            const int observed = omp_get_num_threads();
            thread_stats->minimum = thread_stats->calls == 0
                ? observed : std::min(thread_stats->minimum, observed);
            thread_stats->maximum = std::max(thread_stats->maximum, observed);
            ++thread_stats->calls;
        }

        std::vector<RhoRealTileZ<RhoTile>> pre_t12_buffer;
        ThreadWorkspaceTileZ<RhoTile> ws12, ws34_storage;
        auto& ws34 = same_pair ? ws12 : ws34_storage;
        try {
            pre_t12_buffer.resize(max_t12);
            ws12.init_dims(ws12_DJ1_min, ws12_DJ2_min, ws12_DJ_min);
            ws12.resize((Dl1_max - ws12_DJ1_min) / 2 + 1, ws12_dim2, ws12_dim3);
            if (!same_pair) {
                ws34.init_dims(ws34_DJ1_min, ws34_DJ2_min, ws34_DJ_min);
                ws34.resize((Dl3_max - ws34_DJ1_min) / 2 + 1, ws34_dim2, ws34_dim3);
            }
        } catch (...) { failure.capture(); }

        EvalBuffersHybridZ<RhoTile> buf;

#pragma omp for schedule(dynamic, 1)
        for (int ord = 0; ord < static_cast<int>(group_order.size()); ++ord) {
            if (failure.failed.load()) continue;
            try {
                const int gidx = group_order[ord];
                const KGroupZ& g = groups[gidx];
                const GroupHarvestIndexZ& gi = group_indices[gidx];

                for (const OutputZeroBlockZ& zb : zero_blocks_by_group[gidx]) {
                    std::fill(dst + zb.begin, dst + zb.end, 0.0);
                }

                buf.resize(static_cast<int>(g.unique_a.size()));

                for (int j_idx : jobs_by_group[gidx]) {
                    const JobHybridZ& job = jobs[j_idx];
                    const KappaTapeZ& tape12 = tapes12[job.Dk12];
                    const KappaTapeZ& tape34 = tapes34[job.Dk12];

                    for (int pt0 = 0; pt0 < static_cast<int>(job.rhos.size()); pt0 += RhoTile) {
                        const int npt = std::min(RhoTile, static_cast<int>(job.rhos.size()) - pt0);
                        const double* __restrict rho_tile = job.rhos.data() + pt0;

                        alignas(64) double W_ARR[RhoTile]{};
                        for (int lane = 0; lane < npt; ++lane) W_ARR[lane] = job.quad_weights[pt0 + lane];

                        KappaFastZ_ExecuteTapeTile(rho1, Dj1, Dl1_max, rho2, Dj2, Dl2_max, rho_tile, npt, job.Dk12, DmaxJ12_global, ws12, tape12);

                        if (!same_pair) KappaFastZ_ExecuteTapeTile(rho3, Dj3, Dl3_max, rho4, Dj4, Dl4_max, rho_tile, npt, job.Dk12, DmaxJ34_global, ws34, tape34);

                        // Fold the quadrature weight into the boundary product once
                        // for every unique physical intertwiner, then reuse it for b.
                        for (int ia = 0; ia < static_cast<int>(g.unique_a.size()); ++ia) {
                            const double* __restrict f12 = ws12.cell_R(gi.min12_idx[ia]);
                            const double* __restrict f34 = ws34.cell_R(gi.min34_idx[ia]);
                            double* __restrict mF = buf.min_F.data() + ia * RhoTile;
#pragma omp simd
                            for (int lane = 0; lane < npt; ++lane) {
                                mF[lane] = W_ARR[lane] * f12[lane] * f34[lane];
                            }
                        }

                        for (int ab_idx : g.ab_indices_for_dk_slot[job.dk_slot]) {
                            const ABTaskZ& ab = g.ab_tasks[ab_idx];
                            const double* __restrict mF = buf.min_F.data() + ab.a_pos * RhoTile;
                            alignas(64) double w_mF[RhoTile]{};
#pragma omp simd
                            for (int lane = 0; lane < npt; ++lane) {
                                w_mF[lane] = ab.base_pref * mF[lane];
                            }

                            if (pre_t12_buffer.size() < ab.t12.size()) {
                                pre_t12_buffer.resize(ab.t12.size());
                            }
                            for (std::size_t i = 0; i < ab.t12.size(); ++i) {
                                const HalfTaskZ& t12 = ab.t12[i];
                                const double* __restrict f12 = ws12.cell_R(t12.dp_idx);
                                const double fact12 = t12.fact;
#pragma omp simd
                                for (int lane = 0; lane < npt; ++lane) {
                                    pre_t12_buffer[i].F[lane] = fact12 * f12[lane];
                                }
                            }

                            alignas(64) double P_F[RhoTile]{};
                            for (const HalfTaskZ& t34 : ab.t34) {
                                const double* __restrict f34 = ws34.cell_R(t34.dp_idx);
                                const double fact34 = t34.fact;
#pragma omp simd
                                for (int lane = 0; lane < npt; ++lane) {
                                    P_F[lane] = f34[lane] * (w_mF[lane] * fact34);
                                }
                                const std::size_t out_base34 = ab.flat_out_base + t34.flat_offset;
                                for (std::size_t i = 0; i < ab.t12.size(); ++i) {
                                    double sum = 0.0;
#pragma omp simd reduction(+:sum)
                                    for (int lane = 0; lane < npt; ++lane) {
                                        sum += P_F[lane] * pre_t12_buffer[i].F[lane];
                                    }
                                    dst[out_base34 + ab.t12[i].flat_offset] += sum;
                                }
                            }
                        }

                    }

                }
            } catch (...) { failure.capture(); }
        }
    }

    failure.check();
    b4block::check_output({dst, out_size});

}

template <int FixedIdx, int Rank>
void harvest_b4(
    int Dj1,
    int Dj2,
    int Dj3,
    int Dj4,
    const std::array<std::size_t,3> Dim_ls,
    std::span<const int> a_vals,
    std::span<const int> b_vals,
    double gamma,
    const std::vector<double>& LF,
    Tensor<double, Rank>& out_tensor,
    const std::array<std::size_t,3> ell0 = {0,0,0},
    bool reduce_exchange12_harvest = false,
    sl2cfoamxx::SimplicityConstraint prescription =
        sl2cfoamxx::SimplicityConstraint::gamma_j,
    std::uint32_t rho_tile = 0,
    B4HarvestThreadStats* thread_stats = nullptr)
{
    const int resolved = b4_resolve_rho_tile(rho_tile);
    if (resolved == 4) {
        return harvest_b4_impl<FixedIdx, Rank, 4>(
            Dj1, Dj2, Dj3, Dj4, Dim_ls, a_vals, b_vals, gamma, LF,
            out_tensor, ell0, reduce_exchange12_harvest, prescription, thread_stats);
    }
    if (resolved == 8) {
        return harvest_b4_impl<FixedIdx, Rank, 8>(
            Dj1, Dj2, Dj3, Dj4, Dim_ls, a_vals, b_vals, gamma, LF,
            out_tensor, ell0, reduce_exchange12_harvest, prescription, thread_stats);
    }
    return harvest_b4_impl<FixedIdx, Rank, 16>(
        Dj1, Dj2, Dj3, Dj4, Dim_ls, a_vals, b_vals, gamma, LF,
        out_tensor, ell0, reduce_exchange12_harvest, prescription, thread_stats);
}

// ----------------------------------------------------------------------------
// SPECIALIZED RANK 4 HARVESTER
// ----------------------------------------------------------------------------

struct ABTaskZ_Rank4 {
    int b;
    double base_pref;
    std::size_t flat_out_base;
    std::vector<HalfTaskZ> t12;
    std::vector<HalfTaskZ> t34;
};

struct KGroupZ_Rank4 {
    int k12_max = 0;
    std::vector<ABTaskZ_Rank4> ab_tasks;
    std::vector<std::vector<int>> ab_indices_for_dk_slot;
};

template <int FixedIdx, int RhoTile>
void harvest_b4_rank4_impl(
    int Dj1, int Dj2, int Dj3, int Dj4,
                      const std::array<std::size_t,3> Dim_ls, int a, std::span<const int> b_vals,
    double gamma, const std::vector<double>& LF,
    Tensor<double, 4>& out_tensor,
    const std::array<std::size_t,3> ell0,
    bool reduce_exchange12_harvest,
    sl2cfoamxx::SimplicityConstraint prescription)
{
    static_assert(RhoTile == 4 || RhoTile == 8 || RhoTile == 16,
                  "RhoTile must be one of the compiled booster tile widths");

    const std::size_t b_size = b_vals.size();

    const auto out_size = b4block::output_size({Dj1,Dj2,Dj3,Dj4}, Dim_ls, ell0,
                                               {&a, 1}, b_vals, out_tensor.size());
    if (!out_size) return;
    b4block::ParallelFailure failure;
    const int max_di = a;
    const auto max_dk = *std::max_element(b_vals.begin(), b_vals.end());

    double* __restrict dst = out_tensor.data();
    std::fill(dst, dst + out_size, 0.0);

    const double rho1 = simplicity_constraint(gamma, Dj1, prescription);
    const double rho2 = simplicity_constraint(gamma, Dj2, prescription);
    const double rho3 = simplicity_constraint(gamma, Dj3, prescription);
    const double rho4 = simplicity_constraint(gamma, Dj4, prescription);

    int Dl1_max;
    int Dl2_max;
    int Dl3_max;
    int Dl4_max;

    static_assert(FixedIdx >= 1 && FixedIdx <= 4,
                  "FixedIdx must be in {1,2,3,4}");

    const int off1 = (FixedIdx == 1) ? 0 : 2 * static_cast<int>(ell0[0]);
    const int off2 = (FixedIdx == 1) ? 2 * static_cast<int>(ell0[0])
                   : (FixedIdx == 2) ? 0 : 2 * static_cast<int>(ell0[1]);
    const int off3 = (FixedIdx <= 2) ? 2 * static_cast<int>(ell0[1])
                   : (FixedIdx == 3) ? 0 : 2 * static_cast<int>(ell0[2]);
    const int off4 = (FixedIdx == 4) ? 0 : 2 * static_cast<int>(ell0[2]);

    // Optional harvest reduction using the 1<->2 booster symmetry.
    // For FixedIdx=3/4 the first two booster legs are both tensor axes
    // (d1,d2). When they have identical ranges and spins, we only build
    // the upper triangular half d1 <= d2, then complete the tensor by a
    // signed copy after the harvest. This reduces output contraction tasks.
    const bool do_reduce_exchange12 =
        reduce_exchange12_harvest &&
        (FixedIdx == 3 || FixedIdx == 4) &&
        Dj1 == Dj2 &&
        Dim_ls[0] == Dim_ls[1] &&
        ell0[0] == ell0[1];

    if constexpr (FixedIdx == 1) {
        Dl1_max = Dj1;
        Dl2_max = Dj2 + off2 + 2 * static_cast<int>(Dim_ls[0] - 1);
        Dl3_max = Dj3 + off3 + 2 * static_cast<int>(Dim_ls[1] - 1);
        Dl4_max = Dj4 + off4 + 2 * static_cast<int>(Dim_ls[2] - 1);
    }
    else if constexpr (FixedIdx == 2) {
        Dl1_max = Dj1 + off1 + 2 * static_cast<int>(Dim_ls[0] - 1);
        Dl2_max = Dj2;
        Dl3_max = Dj3 + off3 + 2 * static_cast<int>(Dim_ls[1] - 1);
        Dl4_max = Dj4 + off4 + 2 * static_cast<int>(Dim_ls[2] - 1);
    }
    else if constexpr (FixedIdx == 3) {
        Dl1_max = Dj1 + off1 + 2 * static_cast<int>(Dim_ls[0] - 1);
        Dl2_max = Dj2 + off2 + 2 * static_cast<int>(Dim_ls[1] - 1);
        Dl3_max = Dj3;
        Dl4_max = Dj4 + off4 + 2 * static_cast<int>(Dim_ls[2] - 1);
    }
    else if constexpr (FixedIdx == 4) {
        Dl1_max = Dj1 + off1 + 2 * static_cast<int>(Dim_ls[0] - 1);
        Dl2_max = Dj2 + off2 + 2 * static_cast<int>(Dim_ls[1] - 1);
        Dl3_max = Dj3 + off3 + 2 * static_cast<int>(Dim_ls[2] - 1);
        Dl4_max = Dj4;
    }

    // No ordinary predecessor has a larger J. The physical i may be
    // larger than all requested k, and both physical products are needed.
    const int cap = std::max(max_di, max_dk);
    const int DmaxJ12_global = std::min(cap, Dl1_max + Dl2_max);
    const int DmaxJ34_global = std::min(cap, Dl3_max + Dl4_max);

    // Identical *ordered* pairs on exactly the same rectangular domain
    // have the same physical seed, tape, strides and table at every node.
    const bool same_pair = Dj1 == Dj3 && Dj2 == Dj4 &&
                           Dl1_max == Dl3_max && Dl2_max == Dl4_max;
    PureGeomCacheZ geom12;
    geom12.init(Dl1_max, Dl2_max, DmaxJ12_global, Dj1, Dj2);
    PureGeomCacheZ geom34;
    if (!same_pair) geom34.init(Dl3_max, Dl4_max, DmaxJ34_global, Dj3, Dj4);

    const double external12 = b4seed::external_logabs(Dj1, Dj2, rho1, rho2);
    const double external34 = same_pair ? external12 : b4seed::external_logabs(Dj3, Dj4, rho3, rho4);

    const int ws12_DJ1_min = Dj1;
    const int ws12_DJ2_min = Dj2;
    const int ws12_DJ_min  = DmaxJ12_global & 1;
    const int ws12_dim2 = (Dl2_max - ws12_DJ2_min) / 2 + 1;
    const int ws12_dim3 = (DmaxJ12_global - ws12_DJ_min) / 2 + 1;
    const int ws12_stride2 = ws12_dim3 + 2;
    const int ws12_stride1 = (ws12_dim2 + 2) * ws12_stride2;

    const int ws34_DJ1_min = Dj3;
    const int ws34_DJ2_min = Dj4;
    const int ws34_DJ_min  = DmaxJ34_global & 1;
    const int ws34_dim2 = (Dl4_max - ws34_DJ2_min) / 2 + 1;
    const int ws34_dim3 = (DmaxJ34_global - ws34_DJ_min) / 2 + 1;
    const int ws34_stride2 = ws34_dim3 + 2;
    const int ws34_stride1 = (ws34_dim2 + 2) * ws34_stride2;

    std::vector<KGroupZ_Rank4> groups;
    groups.reserve(b_vals.empty() ? 0 : (b_vals.back() / 2 + 2));

    auto get_group_index = [&](int k12_max) -> int {
        for (int i = 0; i < static_cast<int>(groups.size()); ++i) {
            if (groups[i].k12_max == k12_max) return i;
        }
        groups.push_back(KGroupZ_Rank4{k12_max, {}, {}});
        return static_cast<int>(groups.size()) - 1;
    };

    for (std::size_t b_idx = 0; b_idx < b_size; ++b_idx) {
        const int b = b_vals[b_idx];
        KGroupZ_Rank4& g = groups[get_group_index(std::min(a, b))];

        ABTaskZ_Rank4 ab;
        ab.b = b;
        ab.flat_out_base = Dim_ls[0] * Dim_ls[1] * Dim_ls[2] * b_idx;

        ab.base_pref = B4_PI * B4_PI / 32.0 *
                std::sqrt((a + 1.0) * (b + 1.0));

        if constexpr (FixedIdx == 1 || FixedIdx == 2) {
            for (int d1 = 0; d1 < static_cast<int>(Dim_ls[0]); ++d1) {
                int Dl1 = (FixedIdx == 1) ? Dj1 : Dj1 + off1 + 2 * d1;
                int Dl2 = (FixedIdx == 1) ? Dj2 + off2 + 2 * d1 : Dj2;
                if (b < iabs_int(Dl1 - Dl2) || b > Dl1 + Dl2) continue;
                if (Dj1 == Dj2 && Dl1 == Dl2 && (((b - a) / 2) & 1)) continue;

                HalfTaskZ t;
                t.dp_idx = ws_flat_idx_precomputed(Dl1, Dl2, b, ws12_DJ1_min, ws12_DJ2_min, ws12_DJ_min, ws12_stride1, ws12_stride2);
                t.flat_offset = d1;

                t.fact = (((Dl1 - Dj1 + Dl2 - Dj2) / 2) & 1) ? -1.0 : 1.0;
                ab.t12.push_back(t);
            }
            for (int d2 = 0; d2 < static_cast<int>(Dim_ls[1]); ++d2) {
                for (int d3 = 0; d3 < static_cast<int>(Dim_ls[2]); ++d3) {
                    int Dl3 = Dj3 + off3 + 2 * d2;
                    int Dl4 = Dj4 + off4 + 2 * d3;
                    if (b < iabs_int(Dl3 - Dl4) || b > Dl3 + Dl4) continue;
                    if (Dj3 == Dj4 && Dl3 == Dl4 && (((b - a) / 2) & 1)) continue;

                    HalfTaskZ t;
                    t.dp_idx = ws_flat_idx_precomputed(Dl3, Dl4, b, ws34_DJ1_min, ws34_DJ2_min, ws34_DJ_min, ws34_stride1, ws34_stride2);
                    t.flat_offset = Dim_ls[0] * d2 + Dim_ls[0] * Dim_ls[1] * d3;

                    t.fact = (((Dl3 - Dj3 + Dl4 - Dj4) / 2) & 1) ? -1.0 : 1.0;
                    ab.t34.push_back(t);
                }
            }
        } else {
            for (int d1 = 0; d1 < static_cast<int>(Dim_ls[0]); ++d1) {
                for (int d2 = 0; d2 < static_cast<int>(Dim_ls[1]); ++d2) {
                    if (do_reduce_exchange12 && d2 < d1) continue;

                    int Dl1 = Dj1 + off1 + 2 * d1;
                    int Dl2 = Dj2 + off2 + 2 * d2;
                    if (b < iabs_int(Dl1 - Dl2) || b > Dl1 + Dl2) continue;
                    if (Dj1 == Dj2 && Dl1 == Dl2 && (((b - a) / 2) & 1)) continue;

                    HalfTaskZ t;
                    t.dp_idx = ws_flat_idx_precomputed(Dl1, Dl2, b, ws12_DJ1_min, ws12_DJ2_min, ws12_DJ_min, ws12_stride1, ws12_stride2);
                    t.flat_offset = d1 + Dim_ls[0] * d2;

                    t.fact = (((Dl1 - Dj1 + Dl2 - Dj2) / 2) & 1) ? -1.0 : 1.0;
                    ab.t12.push_back(t);
                }
            }
            for (int d3 = 0; d3 < static_cast<int>(Dim_ls[2]); ++d3) {
                int Dl3 = (FixedIdx == 3) ? Dj3 : Dj3 + off3 + 2 * d3;
                int Dl4 = (FixedIdx == 3) ? Dj4 + off4 + 2 * d3 : Dj4;
                if (b < iabs_int(Dl3 - Dl4) || b > Dl3 + Dl4) continue;
                if (Dj3 == Dj4 && Dl3 == Dl4 && (((b - a) / 2) & 1)) continue;

                HalfTaskZ t;
                t.dp_idx = ws_flat_idx_precomputed(Dl3, Dl4, b, ws34_DJ1_min, ws34_DJ2_min, ws34_DJ_min, ws34_stride1, ws34_stride2);
                t.flat_offset =  Dim_ls[0] *  Dim_ls[1] * d3;

                t.fact = (((Dl3 - Dj3 + Dl4 - Dj4) / 2) & 1) ? -1.0 : 1.0;
                ab.t34.push_back(t);
            }
        }

        if (!ab.t12.empty() && !ab.t34.empty()) {
            g.ab_tasks.push_back(std::move(ab));
        }
    }

    const bool symmetric_pair = (Dj1 == Dj2 || Dj3 == Dj4);
    int max_Dk12 = 0;

    for (KGroupZ_Rank4& g : groups) {
        max_Dk12 = std::max(max_Dk12, g.k12_max);
        const int start_Dk = g.k12_max & 1;
        const int nslots = (g.k12_max - start_Dk) / 2 + 1;
        g.ab_indices_for_dk_slot.assign(nslots, {});
        for (int i = 0; i < static_cast<int>(g.ab_tasks.size()); ++i) {
            for (int slot = 0; slot < nslots; ++slot) {
                const int Dk = start_Dk + 2 * slot;
                if (symmetric_pair && (((a + Dk) / 2) & 1)) continue;
                g.ab_indices_for_dk_slot[slot].push_back(i);
            }
        }
    }

    std::vector<bool> active_Dk(max_Dk12 + 1, false);
    for (const KGroupZ_Rank4& g : groups) {
        const int start_Dk = g.k12_max & 1;
        const int nslots = (g.k12_max - start_Dk) / 2 + 1;
        for (int slot = 0; slot < nslots; ++slot) {
            if (!g.ab_indices_for_dk_slot[slot].empty()) {
                active_Dk[start_Dk + 2 * slot] = true;
            }
        }
    }

    std::vector<KappaTapeZ> tapes12(max_Dk12 + 1);
    std::vector<KappaTapeZ> tapes34(max_Dk12 + 1);

    b4gauss::Parameters gaussian_parameters;
    gaussian_parameters.dj = {{Dj1, Dj2, Dj3, Dj4}};
    gaussian_parameters.gamma = gamma;
    gaussian_parameters.shifted = prescription == sl2cfoamxx::SimplicityConstraint::gamma_j_p1;
    gaussian_parameters.total_lift = (Dl1_max + Dl2_max + Dl3_max + Dl4_max - Dj1 - Dj2 - Dj3 - Dj4) / 2;
    gaussian_parameters.dk = max_dk;
    gaussian_parameters.di = a;
    std::vector<JobHybridZ> jobs;

    std::size_t total_work = 0;
    // All groups in this block use the same maxima (i, k and total lift).
    // Consequently there is exactly one complete grid per nu. Construct it
    // once and attach every matching task to the same pair-table evaluation.
    std::vector<int> by_sector(max_Dk12 + 1, -1);
    for (int gidx = 0; gidx < static_cast<int>(groups.size()); ++gidx) {
        const auto& g = groups[gidx];
        for (int slot = 0; slot < static_cast<int>(g.ab_indices_for_dk_slot.size()); ++slot) {
            if (g.ab_indices_for_dk_slot[slot].empty()) continue;
            const int dnu = (g.k12_max & 1) + 2 * slot;
            auto& chosen = by_sector[dnu];
            if (chosen < 0) {
                chosen = static_cast<int>(jobs.size());
                auto& job = jobs.emplace_back();
                job.Dk12 = dnu;
                b4block::fill_quadrature(job, gaussian_parameters);
            }
            auto& selected = jobs[chosen];
            for (int ab_idx : g.ab_indices_for_dk_slot[slot]) {
                const auto& ab = g.ab_tasks[ab_idx];
                selected.harvest.push_back(&ab);
                const auto cost = ab.t12.size() * ab.t34.size();
                selected.work += cost;
                total_work += cost;
            }
        }
    }

    if (jobs.empty()) return;

    // Distribute the larger coalesced jobs first. Physical i is fixed
    // across every group and only needs two common workspace offsets.
    std::vector<int> job_order(jobs.size());
    std::iota(job_order.begin(), job_order.end(), 0);
    std::stable_sort(job_order.begin(), job_order.end(), [&](int lhs, int rhs) {
        return jobs[lhs].work * jobs[lhs].rhos.size() > jobs[rhs].work * jobs[rhs].rhos.size();
    });
    const int min12_idx = ws_flat_idx_precomputed(Dj1, Dj2, a, ws12_DJ1_min, ws12_DJ2_min, ws12_DJ_min, ws12_stride1, ws12_stride2);
    const int min34_idx = ws_flat_idx_precomputed(Dj3, Dj4, a, ws34_DJ1_min, ws34_DJ2_min, ws34_DJ_min, ws34_stride1, ws34_stride2);

    const int nthreads = b4_choose_num_threads_for_group_work(static_cast<int>(jobs.size()), total_work);

    omp_set_dynamic(0);

    const std::size_t max_t12 =
    (FixedIdx == 1 || FixedIdx == 2)
    ? Dim_ls[0]
    : Dim_ls[0] * Dim_ls[1];

    // Compile both tape families and execute their jobs within one parallel
    // region. Static schedules avoid lock-based work queues in both phases.
    #pragma omp parallel num_threads(nthreads)
    {

        std::vector<RhoRealTileZ<RhoTile>> pre_t12_buffer;
        ThreadWorkspaceTileZ<RhoTile> ws12, ws34_storage;
        auto& ws34 = same_pair ? ws12 : ws34_storage;
        try {
            pre_t12_buffer.resize(max_t12);
            ws12.init_dims(ws12_DJ1_min, ws12_DJ2_min, ws12_DJ_min);
            ws12.resize((Dl1_max - ws12_DJ1_min) / 2 + 1, ws12_dim2, ws12_dim3);
            if (!same_pair) {
                ws34.init_dims(ws34_DJ1_min, ws34_DJ2_min, ws34_DJ_min);
                ws34.resize((Dl3_max - ws34_DJ1_min) / 2 + 1, ws34_dim2, ws34_dim3);
            }
        } catch (...) { failure.capture(); }

        std::vector<double> local_buffer;
        double* thread_local_dst = dst;
        if (nthreads != 1) {
            try {
                local_buffer.resize(out_size, 0.0);
                thread_local_dst = local_buffer.data();
            } catch (...) { failure.capture(); }
        }

        // Compile tapes with a static, lock-free assignment.
        #pragma omp for schedule(static, 1) nowait
        for (int Dk = 0; Dk <= max_Dk12; ++Dk) {
            if (!active_Dk[Dk] || failure.failed.load()) continue;
            try {
                tapes12[Dk].compile(rho1, Dj1, Dl1_max, rho2, Dj2, Dl2_max, Dk, DmaxJ12_global, geom12, external12, LF);
                if (!same_pair) tapes34[Dk].compile(rho3, Dj3, Dl3_max, rho4, Dj4, Dl4_max, Dk, DmaxJ34_global, geom34, external34, LF);
            } catch (...) { failure.capture(); }
        }

        // Wait until every tape is ready.
        #pragma omp barrier

        // Execute jobs with a static, lock-free assignment.
        #pragma omp for schedule(static, 1)
        for (int ord = 0; ord < static_cast<int>(job_order.size()); ++ord) {
            if (failure.failed.load()) continue;
            try {
                const int j_idx = job_order[ord];
                const JobHybridZ& job = jobs[j_idx];

                const KappaTapeZ& tape12 = tapes12[job.Dk12];
                const KappaTapeZ& tape34 = tapes34[job.Dk12];

                for (int pt0 = 0; pt0 < static_cast<int>(job.rhos.size()); pt0 += RhoTile) {
                    const int npt = std::min(RhoTile, static_cast<int>(job.rhos.size()) - pt0);
                    const double* __restrict rho_tile = job.rhos.data() + pt0;

                    alignas(64) double W_ARR[RhoTile]{};
                    for (int lane = 0; lane < npt; ++lane) W_ARR[lane] = job.quad_weights[pt0 + lane];

                    KappaFastZ_ExecuteTapeTile(rho1, Dj1, Dl1_max, rho2, Dj2, Dl2_max, rho_tile, npt, job.Dk12, DmaxJ12_global, ws12, tape12);

                    if (!same_pair) KappaFastZ_ExecuteTapeTile(rho3, Dj3, Dl3_max, rho4, Dj4, Dl4_max, rho_tile, npt, job.Dk12, DmaxJ34_global, ws34, tape34);

                    alignas(64) double mF[RhoTile]{};
                    const double* __restrict f12_min = ws12.cell_R(min12_idx);
                    const double* __restrict f34_min = ws34.cell_R(min34_idx);
#pragma omp simd
                    for (int lane = 0; lane < npt; ++lane) {
                        mF[lane] = W_ARR[lane] * f12_min[lane] * f34_min[lane];
                    }

                    for (const auto* task : job.harvest) {
                        const ABTaskZ_Rank4& ab = *task;
                        alignas(64) double w_mF[RhoTile]{};
#pragma omp simd
                        for (int lane = 0; lane < npt; ++lane) {
                            w_mF[lane] = ab.base_pref * mF[lane];
                        }

                        for (std::size_t i = 0; i < ab.t12.size(); ++i) {
                            const HalfTaskZ& t12 = ab.t12[i];
                            const double* __restrict f12 = ws12.cell_R(t12.dp_idx);
                            const double fact12 = t12.fact;
#pragma omp simd
                            for (int lane = 0; lane < npt; ++lane) {
                                pre_t12_buffer[i].F[lane] = fact12 * f12[lane];
                            }
                        }

                        alignas(64) double P_F[RhoTile]{};
                        for (const HalfTaskZ& t34 : ab.t34) {
                            const double* __restrict f34 = ws34.cell_R(t34.dp_idx);
                            const double fact34 = t34.fact;
#pragma omp simd
                            for (int lane = 0; lane < npt; ++lane) {
                                P_F[lane] = f34[lane] * (w_mF[lane] * fact34);
                            }
                            const std::size_t out_base34 = ab.flat_out_base + t34.flat_offset;
                            for (std::size_t i = 0; i < ab.t12.size(); ++i) {
                                double sum = 0.0;
#pragma omp simd reduction(+:sum)
                                for (int lane = 0; lane < npt; ++lane) {
                                    sum += P_F[lane] * pre_t12_buffer[i].F[lane];
                                }
                                thread_local_dst[out_base34 + ab.t12[i].flat_offset] += sum;
                            }
                        }
                    }
                }
            } catch (...) { failure.capture(); }
        }
        if (nthreads != 1 && !failure.failed.load()) {
            #pragma omp critical(b4_rank4_merge)
            {
                #pragma omp simd
                for (std::size_t i = 0; i < out_size; ++i)
                    dst[i] += thread_local_dst[i];
            }
        }
    }

    failure.check();
    b4block::check_output({dst, out_size});

}

template <int FixedIdx>
void harvest_b4_rank4(
    int Dj1, int Dj2, int Dj3, int Dj4,
    const std::array<std::size_t,3> Dim_ls,
    int a,
    std::span<const int> b_vals,
    double gamma,
    const std::vector<double>& LF,
    Tensor<double, 4>& out_tensor,
    const std::array<std::size_t,3> ell0 = {0,0,0},
    bool reduce_exchange12_harvest = false,
    sl2cfoamxx::SimplicityConstraint prescription =
        sl2cfoamxx::SimplicityConstraint::gamma_j,
    std::uint32_t rho_tile = 0)
{
    const int resolved_rho_tile = b4_resolve_rho_tile(rho_tile);
    if (resolved_rho_tile == 4) {
        return harvest_b4_rank4_impl<FixedIdx, 4>(
            Dj1, Dj2, Dj3, Dj4, Dim_ls, a, b_vals, gamma, LF,
            out_tensor, ell0, reduce_exchange12_harvest, prescription);
    }
    if (resolved_rho_tile == 8) {
        return harvest_b4_rank4_impl<FixedIdx, 8>(
            Dj1, Dj2, Dj3, Dj4, Dim_ls, a, b_vals, gamma, LF,
            out_tensor, ell0, reduce_exchange12_harvest, prescription);
    }
    return harvest_b4_rank4_impl<FixedIdx, 16>(
        Dj1, Dj2, Dj3, Dj4, Dim_ls, a, b_vals, gamma, LF,
        out_tensor, ell0, reduce_exchange12_harvest, prescription);
}

// Symmetry-aware replacement snippets for B4TensorFilling.hpp
// Insert the helper functions above fill_rank4_tensors_offset / fill_rank5_tensors_offset,
// then replace those two fill_*_offset functions and their wrappers with the versions below.

// -----------------------------------------------------------------------------
// Booster symmetry copy helpers
// -----------------------------------------------------------------------------

inline int b4_phase_from_even_Dsum_local(int Dsum) noexcept {
#ifndef NDEBUG
    if (Dsum & 1) {
        std::cerr << "Odd doubled-spin phase sum in booster symmetry: "
                  << Dsum << "\n";
        std::abort();
    }
#endif
    const int n = Dsum / 2;
    return (std::abs(n) & 1) ? -1 : 1;
}

// For B4 pair exchange (12)<->(34): (-1)^(2 i + 2 k).
// With doubled labels Da=2 i and Db=2 k, this is (-1)^(Da+Db).
inline int b4_phase_pair_exchange_local(int Da, int Db) noexcept {
    return ((Da + Db) & 1) ? -1 : 1;
}

inline bool b4_equal_int_vectors(const std::vector<int>& a,
                                 const std::vector<int>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

// dst(i0,i1,i2,b) = phase_34(i2,b) * src(i0,i1,i2,b)
// This implements the 3<->4 exchange used to derive B3 from B2.
inline void copy_rank4_exchange34_same_axes_to_dst(
    const Tensor<double, 4>& src,
    Tensor<double, 4>& dst,
    int Dj3,
    int Dj4,
    int Dl3_base,
    int Dl4_fixed,
    int Da,
    std::span<const int> b_vals)
{
    const std::size_t D0 = dst.dims()[0];
    const std::size_t D1 = dst.dims()[1];
    const std::size_t D2 = dst.dims()[2];
    const std::size_t DB = dst.dims()[3];

#ifndef NDEBUG
    assert(src.dims()[0] == D0);
    assert(src.dims()[1] == D1);
    assert(src.dims()[2] == D2);
    assert(src.dims()[3] == DB);
    assert(b_vals.size() == DB);
#endif

    const double* __restrict s = src.data();
    double* __restrict d = dst.data();

    const std::size_t s0 = src.strides()[0];
    const std::size_t s1 = src.strides()[1];
    const std::size_t s2 = src.strides()[2];
    const std::size_t s3 = src.strides()[3];

    const std::size_t d0 = dst.strides()[0];
    const std::size_t d1 = dst.strides()[1];
    const std::size_t d2 = dst.strides()[2];
    const std::size_t d3 = dst.strides()[3];

    const std::size_t total = D0 * D1 * D2 * DB;

    #pragma omp parallel for collapse(2) schedule(static) if(total > (1ull << 20))
    for (std::ptrdiff_t b_s = 0; b_s < static_cast<std::ptrdiff_t>(DB); ++b_s) {
        for (std::ptrdiff_t i2_s = 0; i2_s < static_cast<std::ptrdiff_t>(D2); ++i2_s) {
            const std::size_t ib = static_cast<std::size_t>(b_s);
            const std::size_t i2 = static_cast<std::size_t>(i2_s);

            const int Db  = b_vals[ib];
            const int Dl3 = Dl3_base + 2 * static_cast<int>(i2);
            const double phase = static_cast<double>(
                b4_phase_from_even_Dsum_local(Dj3 + Dj4 + Da + Dl3 + Dl4_fixed + Db)
            );

            for (std::size_t i1 = 0; i1 < D1; ++i1) {
                for (std::size_t i0 = 0; i0 < D0; ++i0) {
                    const std::size_t src_idx =
                        i0 * s0 + i1 * s1 + i2 * s2 + ib * s3;
                    const std::size_t dst_idx =
                        i0 * d0 + i1 * d1 + i2 * d2 + ib * d3;
                    d[dst_idx] = phase * s[src_idx];
                }
            }
        }
    }
}

// dst(i0,i1,i2,b) = phase_pair(b) * src(i1,i2,i0,b)
// This implements the (12)<->(34) pair exchange, used for B4 from B2 and B5 from B3.
inline void copy_rank4_pair_exchange_120_to_dst(
    const Tensor<double, 4>& src,
    Tensor<double, 4>& dst,
    int Da,
    std::span<const int> b_vals)
{
    const std::size_t D0 = dst.dims()[0];
    const std::size_t D1 = dst.dims()[1];
    const std::size_t D2 = dst.dims()[2];
    const std::size_t DB = dst.dims()[3];

#ifndef NDEBUG
    // dst(i0,i1,i2,b) = src(i1,i2,i0,b)
    assert(src.dims()[0] == D1);
    assert(src.dims()[1] == D2);
    assert(src.dims()[2] == D0);
    assert(src.dims()[3] == DB);
    assert(b_vals.size() == DB);
#endif

    const double* __restrict s = src.data();
    double* __restrict d = dst.data();

    const std::size_t s0 = src.strides()[0];
    const std::size_t s1 = src.strides()[1];
    const std::size_t s2 = src.strides()[2];
    const std::size_t s3 = src.strides()[3];

    const std::size_t d0 = dst.strides()[0];
    const std::size_t d1 = dst.strides()[1];
    const std::size_t d2 = dst.strides()[2];
    const std::size_t d3 = dst.strides()[3];

    const std::size_t total = D0 * D1 * D2 * DB;

    #pragma omp parallel for collapse(2) schedule(static) if(total > (1ull << 20))
    for (std::ptrdiff_t b_s = 0; b_s < static_cast<std::ptrdiff_t>(DB); ++b_s) {
        for (std::ptrdiff_t i2_s = 0; i2_s < static_cast<std::ptrdiff_t>(D2); ++i2_s) {
            const std::size_t ib = static_cast<std::size_t>(b_s);
            const std::size_t i2 = static_cast<std::size_t>(i2_s);
            const double phase = static_cast<double>(
                b4_phase_pair_exchange_local(Da, b_vals[ib])
            );

            for (std::size_t i1 = 0; i1 < D1; ++i1) {
                for (std::size_t i0 = 0; i0 < D0; ++i0) {
                    const std::size_t dst_idx =
                        i0 * d0 + i1 * d1 + i2 * d2 + ib * d3;
                    const std::size_t src_idx =
                        i1 * s0 + i2 * s1 + i0 * s2 + ib * s3;
                    d[dst_idx] = phase * s[src_idx];
                }
            }
        }
    }
}

// Rank-5 version: dst(i0,i1,i2,a,b) = phase_34(i2,a,b) * src(i0,i1,i2,a,b)
inline void copy_rank5_exchange34_same_axes_to_dst(
    const Tensor<double, 5>& src,
    Tensor<double, 5>& dst,
    int Dj3,
    int Dj4,
    int Dl3_base,
    int Dl4_fixed,
    std::span<const int> a_vals,
    std::span<const int> b_vals)
{
    const std::size_t D0 = dst.dims()[0];
    const std::size_t D1 = dst.dims()[1];
    const std::size_t D2 = dst.dims()[2];
    const std::size_t DA = dst.dims()[3];
    const std::size_t DB = dst.dims()[4];

#ifndef NDEBUG
    assert(src.dims()[0] == D0);
    assert(src.dims()[1] == D1);
    assert(src.dims()[2] == D2);
    assert(src.dims()[3] == DA);
    assert(src.dims()[4] == DB);
    assert(a_vals.size() == DA);
    assert(b_vals.size() == DB);
#endif

    const double* __restrict s = src.data();
    double* __restrict d = dst.data();

    const std::size_t s0 = src.strides()[0];
    const std::size_t s1 = src.strides()[1];
    const std::size_t s2 = src.strides()[2];
    const std::size_t s3 = src.strides()[3];
    const std::size_t s4 = src.strides()[4];

    const std::size_t d0 = dst.strides()[0];
    const std::size_t d1 = dst.strides()[1];
    const std::size_t d2 = dst.strides()[2];
    const std::size_t d3 = dst.strides()[3];
    const std::size_t d4 = dst.strides()[4];

    const std::size_t total = D0 * D1 * D2 * DA * DB;

    #pragma omp parallel for collapse(3) schedule(static) if(total > (1ull << 20))
    for (std::ptrdiff_t ib_s = 0; ib_s < static_cast<std::ptrdiff_t>(DB); ++ib_s) {
        for (std::ptrdiff_t ia_s = 0; ia_s < static_cast<std::ptrdiff_t>(DA); ++ia_s) {
            for (std::ptrdiff_t i2_s = 0; i2_s < static_cast<std::ptrdiff_t>(D2); ++i2_s) {
                const std::size_t ib = static_cast<std::size_t>(ib_s);
                const std::size_t ia = static_cast<std::size_t>(ia_s);
                const std::size_t i2 = static_cast<std::size_t>(i2_s);

                const int Da  = a_vals[ia];
                const int Db  = b_vals[ib];
                const int Dl3 = Dl3_base + 2 * static_cast<int>(i2);
                const double phase = static_cast<double>(
                    b4_phase_from_even_Dsum_local(Dj3 + Dj4 + Da + Dl3 + Dl4_fixed + Db)
                );

                for (std::size_t i1 = 0; i1 < D1; ++i1) {
                    for (std::size_t i0 = 0; i0 < D0; ++i0) {
                        const std::size_t src_idx =
                            i0 * s0 + i1 * s1 + i2 * s2 + ia * s3 + ib * s4;
                        const std::size_t dst_idx =
                            i0 * d0 + i1 * d1 + i2 * d2 + ia * d3 + ib * d4;
                        d[dst_idx] = phase * s[src_idx];
                    }
                }
            }
        }
    }
}

// Rank-5 version: dst(i0,i1,i2,a,b) = phase_pair(a,b) * src(i1,i2,i0,a,b)
inline void copy_rank5_pair_exchange_120_to_dst(
    const Tensor<double, 5>& src,
    Tensor<double, 5>& dst,
    std::span<const int> a_vals,
    std::span<const int> b_vals)
{
    const std::size_t D0 = dst.dims()[0];
    const std::size_t D1 = dst.dims()[1];
    const std::size_t D2 = dst.dims()[2];
    const std::size_t DA = dst.dims()[3];
    const std::size_t DB = dst.dims()[4];

#ifndef NDEBUG
    assert(src.dims()[0] == D1);
    assert(src.dims()[1] == D2);
    assert(src.dims()[2] == D0);
    assert(src.dims()[3] == DA);
    assert(src.dims()[4] == DB);
    assert(a_vals.size() == DA);
    assert(b_vals.size() == DB);
#endif

    const double* __restrict s = src.data();
    double* __restrict d = dst.data();

    const std::size_t s0 = src.strides()[0];
    const std::size_t s1 = src.strides()[1];
    const std::size_t s2 = src.strides()[2];
    const std::size_t s3 = src.strides()[3];
    const std::size_t s4 = src.strides()[4];

    const std::size_t d0 = dst.strides()[0];
    const std::size_t d1 = dst.strides()[1];
    const std::size_t d2 = dst.strides()[2];
    const std::size_t d3 = dst.strides()[3];
    const std::size_t d4 = dst.strides()[4];

    const std::size_t total = D0 * D1 * D2 * DA * DB;

    #pragma omp parallel for collapse(3) schedule(static) if(total > (1ull << 20))
    for (std::ptrdiff_t ib_s = 0; ib_s < static_cast<std::ptrdiff_t>(DB); ++ib_s) {
        for (std::ptrdiff_t ia_s = 0; ia_s < static_cast<std::ptrdiff_t>(DA); ++ia_s) {
            for (std::ptrdiff_t i2_s = 0; i2_s < static_cast<std::ptrdiff_t>(D2); ++i2_s) {
                const std::size_t ib = static_cast<std::size_t>(ib_s);
                const std::size_t ia = static_cast<std::size_t>(ia_s);
                const std::size_t i2 = static_cast<std::size_t>(i2_s);
                const double phase = static_cast<double>(
                    b4_phase_pair_exchange_local(a_vals[ia], b_vals[ib])
                );

                for (std::size_t i1 = 0; i1 < D1; ++i1) {
                    for (std::size_t i0 = 0; i0 < D0; ++i0) {
                        const std::size_t dst_idx =
                            i0 * d0 + i1 * d1 + i2 * d2 + ia * d3 + ib * d4;
                        const std::size_t src_idx =
                            i1 * s0 + i2 * s1 + i0 * s2 + ia * s3 + ib * s4;
                        d[dst_idx] = phase * s[src_idx];
                    }
                }
            }
        }
    }
}


// Complete a triangular harvest using the 1<->2 exchange symmetry.
// The harvester computed only entries with i0 <= i1 for the first two
// variable legs. This fills the missing lower triangle i1 < i0 by
//
//   B(l1,l2,l3,l4; a,b) = phase12(l1,l2,a,b) * B(l2,l1,l3,l4; a,b)
//
// where phase12 = (-1)^(j1+j2+a+l1+l2+b).
inline void complete_rank4_exchange12_lower_from_upper(
    Tensor<double, 4>& tensor,
    int Dj1,
    int Dj2,
    int Dl1_base,
    int Dl2_base,
    int Da,
    std::span<const int> b_vals)
{
    const std::size_t D0 = tensor.dims()[0];
    const std::size_t D1 = tensor.dims()[1];
    const std::size_t D2 = tensor.dims()[2];
    const std::size_t DB = tensor.dims()[3];

#ifndef NDEBUG
    assert(D0 == D1);
    assert(b_vals.size() == DB);
#endif

    double* __restrict d = tensor.data();

    const std::size_t s0 = tensor.strides()[0];
    const std::size_t s1 = tensor.strides()[1];
    const std::size_t s2 = tensor.strides()[2];
    const std::size_t s3 = tensor.strides()[3];

    const std::size_t total = D0 * D1 * D2 * DB;

    #pragma omp parallel for collapse(2) schedule(static) if(total > (1ull << 20))
    for (std::ptrdiff_t ib_s = 0; ib_s < static_cast<std::ptrdiff_t>(DB); ++ib_s) {
        for (std::ptrdiff_t i2_s = 0; i2_s < static_cast<std::ptrdiff_t>(D2); ++i2_s) {
            const std::size_t ib = static_cast<std::size_t>(ib_s);
            const std::size_t i2 = static_cast<std::size_t>(i2_s);
            const int Db = b_vals[ib];

            for (std::size_t i0 = 1; i0 < D0; ++i0) {
                const int Dl1 = Dl1_base + 2 * static_cast<int>(i0);
                for (std::size_t i1 = 0; i1 < i0; ++i1) {
                    const int Dl2 = Dl2_base + 2 * static_cast<int>(i1);
                    const double phase = static_cast<double>(
                        b4_phase_from_even_Dsum_local(Dj1 + Dj2 + Da + Dl1 + Dl2 + Db)
                    );

                    const std::size_t dst_idx = i0 * s0 + i1 * s1 + i2 * s2 + ib * s3;
                    const std::size_t src_idx = i1 * s0 + i0 * s1 + i2 * s2 + ib * s3;
                    d[dst_idx] = phase * d[src_idx];
                }
            }
        }
    }
}

inline void complete_rank5_exchange12_lower_from_upper(
    Tensor<double, 5>& tensor,
    int Dj1,
    int Dj2,
    int Dl1_base,
    int Dl2_base,
    std::span<const int> a_vals,
    std::span<const int> b_vals)
{
    const std::size_t D0 = tensor.dims()[0];
    const std::size_t D1 = tensor.dims()[1];
    const std::size_t D2 = tensor.dims()[2];
    const std::size_t DA = tensor.dims()[3];
    const std::size_t DB = tensor.dims()[4];

#ifndef NDEBUG
    assert(D0 == D1);
    assert(a_vals.size() == DA);
    assert(b_vals.size() == DB);
#endif

    double* __restrict d = tensor.data();

    const std::size_t s0 = tensor.strides()[0];
    const std::size_t s1 = tensor.strides()[1];
    const std::size_t s2 = tensor.strides()[2];
    const std::size_t s3 = tensor.strides()[3];
    const std::size_t s4 = tensor.strides()[4];

    const std::size_t total = D0 * D1 * D2 * DA * DB;

    #pragma omp parallel for collapse(3) schedule(static) if(total > (1ull << 20))
    for (std::ptrdiff_t ib_s = 0; ib_s < static_cast<std::ptrdiff_t>(DB); ++ib_s) {
        for (std::ptrdiff_t ia_s = 0; ia_s < static_cast<std::ptrdiff_t>(DA); ++ia_s) {
            for (std::ptrdiff_t i2_s = 0; i2_s < static_cast<std::ptrdiff_t>(D2); ++i2_s) {
                const std::size_t ib = static_cast<std::size_t>(ib_s);
                const std::size_t ia = static_cast<std::size_t>(ia_s);
                const std::size_t i2 = static_cast<std::size_t>(i2_s);
                const int Da = a_vals[ia];
                const int Db = b_vals[ib];

                for (std::size_t i0 = 1; i0 < D0; ++i0) {
                    const int Dl1 = Dl1_base + 2 * static_cast<int>(i0);
                    for (std::size_t i1 = 0; i1 < i0; ++i1) {
                        const int Dl2 = Dl2_base + 2 * static_cast<int>(i1);
                        const double phase = static_cast<double>(
                            b4_phase_from_even_Dsum_local(Dj1 + Dj2 + Da + Dl1 + Dl2 + Db)
                        );

                        const std::size_t dst_idx =
                            i0 * s0 + i1 * s1 + i2 * s2 + ia * s3 + ib * s4;
                        const std::size_t src_idx =
                            i1 * s0 + i0 * s1 + i2 * s2 + ia * s3 + ib * s4;
                        d[dst_idx] = phase * d[src_idx];
                    }
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Symmetry guards: conservative exact tensor-layout checks.
// -----------------------------------------------------------------------------


inline bool can_reduce_B2_exchange12_harvest_amp(
    const B4Spins& s,
    const std::array<std::size_t,6>& Dim_ls,
    const std::array<std::size_t,6>& ell0)
{
    return
        s.Dj23 == s.Dj24 &&
        Dim_ls[0] == Dim_ls[1] &&
        ell0[0] == ell0[1];
}

inline bool can_reduce_B2_exchange12_harvest_full(
    const B4Spins& s,
    const std::array<std::size_t,6>& Dim_ls,
    const std::array<std::size_t,6>& ell0)
{
    return
        s.Dj23 == s.Dj24 &&
        Dim_ls[0] == Dim_ls[1] &&
        ell0[0] == ell0[1];
}

inline bool can_derive_B3_from_B2_exchange34_amp(
    const B4Spins& s,
    const std::array<std::size_t,6>& Dim_ls,
    const std::array<std::size_t,6>& ell0,
    const AmplitudeChannels& ch)
{
    return
        s.Dj34 == s.Dj23 &&
        s.Dj35 == s.Dj24 &&
        s.Dj13 == s.Dj12 &&
        s.Dj23 == s.Dj25 &&
        ch.i[2] == ch.i[1] &&
        ch.k3.size() == ch.k2.size() &&
        std::equal(ch.k3.begin(), ch.k3.end(), ch.k2.begin()) &&
        Dim_ls[3] == Dim_ls[0] && ell0[3] == ell0[0] &&
        Dim_ls[4] == Dim_ls[1] && ell0[4] == ell0[1] &&
        Dim_ls[0] == Dim_ls[2] && ell0[0] == ell0[2];
}

inline bool can_derive_B4_from_B2_pair_exchange_amp(
    const B4Spins& s,
    const std::array<std::size_t,6>& Dim_ls,
    const std::array<std::size_t,6>& ell0,
    const AmplitudeChannels& ch)
{
    return
        s.Dj45 == s.Dj25 &&
        s.Dj14 == s.Dj12 &&
        s.Dj24 == s.Dj23 &&
        s.Dj34 == s.Dj24 &&
        ch.i[3] == ch.i[1] &&
        ch.k4.size() == ch.k2.size() &&
        std::equal(ch.k4.begin(), ch.k4.end(), ch.k2.begin()) &&
        Dim_ls[5] == Dim_ls[2] && ell0[5] == ell0[2] &&
        Dim_ls[1] == Dim_ls[0] && ell0[1] == ell0[0] &&
        Dim_ls[3] == Dim_ls[1] && ell0[3] == ell0[1];
}

inline bool can_derive_B5_from_B3_pair_exchange_amp(
    const B4Spins& s,
    const std::array<std::size_t,6>& Dim_ls,
    const std::array<std::size_t,6>& ell0,
    const AmplitudeChannels& ch)
{
    return
        s.Dj15 == s.Dj13 &&
        s.Dj25 == s.Dj23 &&
        s.Dj35 == s.Dj34 &&
        s.Dj45 == s.Dj35 &&
        ch.i[4] == ch.i[2] &&
        ch.k5.size() == ch.k3.size() &&
        std::equal(ch.k5.begin(), ch.k5.end(), ch.k3.begin()) &&
        Dim_ls[2] == Dim_ls[0] && ell0[2] == ell0[0] &&
        Dim_ls[4] == Dim_ls[3] && ell0[4] == ell0[3] &&
        Dim_ls[5] == Dim_ls[4] && ell0[5] == ell0[4];
}


inline bool can_derive_B3_from_B2_exchange34_coherent(
    const B4Spins& s,
    const std::array<std::size_t,6>& Dim_ls,
    const std::array<std::size_t,6>& ell0,
    const AmplitudeChannels& ch)
{
    return
        s.Dj34 == s.Dj23 &&
        s.Dj35 == s.Dj24 &&
        s.Dj13 == s.Dj12 &&
        s.Dj23 == s.Dj25 &&
        ch.k3.size() == ch.k2.size() &&
        std::equal(ch.k3.begin(), ch.k3.end(), ch.k2.begin()) &&
        Dim_ls[3] == Dim_ls[0] && ell0[3] == ell0[0] &&
        Dim_ls[4] == Dim_ls[1] && ell0[4] == ell0[1] &&
        Dim_ls[0] == Dim_ls[2] && ell0[0] == ell0[2];
}

inline bool can_derive_B4_from_B2_pair_exchange_coherent(
    const B4Spins& s,
    const std::array<std::size_t,6>& Dim_ls,
    const std::array<std::size_t,6>& ell0,
    const AmplitudeChannels& ch)
{
    return
        s.Dj45 == s.Dj25 &&
        s.Dj14 == s.Dj12 &&
        s.Dj24 == s.Dj23 &&
        s.Dj34 == s.Dj24 &&
        ch.k4.size() == ch.k2.size() &&
        std::equal(ch.k4.begin(), ch.k4.end(), ch.k2.begin()) &&
        Dim_ls[5] == Dim_ls[2] && ell0[5] == ell0[2] &&
        Dim_ls[1] == Dim_ls[0] && ell0[1] == ell0[0] &&
        Dim_ls[3] == Dim_ls[1] && ell0[3] == ell0[1];
}

inline bool can_derive_B5_from_B3_pair_exchange_coherent(
    const B4Spins& s,
    const std::array<std::size_t,6>& Dim_ls,
    const std::array<std::size_t,6>& ell0,
    const AmplitudeChannels& ch)
{
    return
        s.Dj15 == s.Dj13 &&
        s.Dj25 == s.Dj23 &&
        s.Dj35 == s.Dj34 &&
        s.Dj45 == s.Dj35 &&
        ch.k5.size() == ch.k3.size() &&
        std::equal(ch.k5.begin(), ch.k5.end(), ch.k3.begin()) &&
        Dim_ls[2] == Dim_ls[0] && ell0[2] == ell0[0] &&
        Dim_ls[4] == Dim_ls[3] && ell0[4] == ell0[3] &&
        Dim_ls[5] == Dim_ls[4] && ell0[5] == ell0[4];
}

inline bool can_derive_B3_from_B2_exchange34_full(
    const B4Spins& s,
    const std::array<std::size_t,6>& Dim_ls,
    const std::array<std::size_t,6>& ell0,
    const FullTensorChannels& ch)
{
    return
        s.Dj34 == s.Dj23 &&
        s.Dj35 == s.Dj24 &&
        s.Dj13 == s.Dj12 &&
        s.Dj23 == s.Dj25 &&
        b4_equal_int_vectors(ch.i3, ch.i2) &&
        b4_equal_int_vectors(ch.k3, ch.k2) &&
        Dim_ls[3] == Dim_ls[0] && ell0[3] == ell0[0] &&
        Dim_ls[4] == Dim_ls[1] && ell0[4] == ell0[1] &&
        Dim_ls[0] == Dim_ls[2] && ell0[0] == ell0[2];
}

inline bool can_derive_B4_from_B2_pair_exchange_full(
    const B4Spins& s,
    const std::array<std::size_t,6>& Dim_ls,
    const std::array<std::size_t,6>& ell0,
    const FullTensorChannels& ch)
{
    return
        s.Dj45 == s.Dj25 &&
        s.Dj14 == s.Dj12 &&
        s.Dj24 == s.Dj23 &&
        s.Dj34 == s.Dj24 &&
        b4_equal_int_vectors(ch.i4, ch.i2) &&
        b4_equal_int_vectors(ch.k4, ch.k2) &&
        Dim_ls[5] == Dim_ls[2] && ell0[5] == ell0[2] &&
        Dim_ls[1] == Dim_ls[0] && ell0[1] == ell0[0] &&
        Dim_ls[3] == Dim_ls[1] && ell0[3] == ell0[1];
}

inline bool can_derive_B5_from_B3_pair_exchange_full(
    const B4Spins& s,
    const std::array<std::size_t,6>& Dim_ls,
    const std::array<std::size_t,6>& ell0,
    const FullTensorChannels& ch)
{
    return
        s.Dj15 == s.Dj13 &&
        s.Dj25 == s.Dj23 &&
        s.Dj35 == s.Dj34 &&
        s.Dj45 == s.Dj35 &&
        b4_equal_int_vectors(ch.i5, ch.i3) &&
        b4_equal_int_vectors(ch.k5, ch.k3) &&
        Dim_ls[2] == Dim_ls[0] && ell0[2] == ell0[0] &&
        Dim_ls[4] == Dim_ls[3] && ell0[4] == ell0[3] &&
        Dim_ls[5] == Dim_ls[4] && ell0[5] == ell0[4];
}

// -----------------------------------------------------------------------------
// Symmetry-aware single-amplitude rank-4 booster filling.
// -----------------------------------------------------------------------------

inline void fill_rank4_tensors_offset(
    const B4Spins& s,
    const std::array<std::size_t,6> Dim_ls,
    const std::array<std::size_t,6> ell0,
    double gamma,
    const std::vector<double>& LF,
    const AmplitudeChannels& ch,
    Tensor<double, 4>& T1,
    Tensor<double, 4>& T2,
    Tensor<double, 4>& T3,
    Tensor<double, 4>& T4,
    sl2cfoamxx::SimplicityConstraint prescription =
        sl2cfoamxx::SimplicityConstraint::gamma_j,
    std::uint32_t rho_tile = 0)
{
    std::array<std::size_t,3> Dim_lsLocal{Dim_ls[0], Dim_ls[1], Dim_ls[2]};
    std::array<std::size_t,3> ell0Local{ell0[0], ell0[1], ell0[2]};

    const bool reduce_B2_exchange12 =
        can_reduce_B2_exchange12_harvest_amp(s, Dim_ls, ell0);

    // B2 is the representative. If legs 1 and 2 are exchange-symmetric,
    // harvest only the upper triangular (l23,l24) half and complete it by
    // the analytic 1<->2 phase below.
    harvest_b4_rank4<4>(
        s.Dj23, s.Dj24, s.Dj25, s.Dj12,
        Dim_lsLocal,
        ch.i[1], ch.k2,
        gamma, LF,
        T1,
        ell0Local,
        reduce_B2_exchange12,
        prescription,
        rho_tile
    );

    if (reduce_B2_exchange12) {
        const int Dl23_base = s.Dj23 + 2 * static_cast<int>(ell0[0]);
        const int Dl24_base = s.Dj24 + 2 * static_cast<int>(ell0[1]);
        complete_rank4_exchange12_lower_from_upper(
            T1,
            s.Dj23, s.Dj24,
            Dl23_base, Dl24_base,
            ch.i[1], ch.k2
        );
    }

    const bool make_B3_from_B2 =
        can_derive_B3_from_B2_exchange34_amp(s, Dim_ls, ell0, ch);
    const bool make_B4_from_B2 =
        can_derive_B4_from_B2_pair_exchange_amp(s, Dim_ls, ell0, ch);
    const bool make_B5_from_B3 =
        can_derive_B5_from_B3_pair_exchange_amp(s, Dim_ls, ell0, ch);

    // B3: exchange legs 3<->4 of B2, if allowed.
    if (make_B3_from_B2) {
        const int Dl25_base = s.Dj25 + 2 * static_cast<int>(ell0[2]);
        copy_rank4_exchange34_same_axes_to_dst(
            T1, T2,
            s.Dj25, s.Dj12,
            Dl25_base,
            s.Dj12,
            ch.i[1], ch.k2
        );
    } else {
        Dim_lsLocal = {Dim_ls[3], Dim_ls[4], Dim_ls[0]};
        ell0Local   = {ell0[3],   ell0[4],   ell0[0]};
        harvest_b4_rank4<3>(
            s.Dj34, s.Dj35, s.Dj13, s.Dj23,
            Dim_lsLocal,
            ch.i[2], ch.k3,
            gamma, LF,
            T2,
            ell0Local,
            false,
            prescription,
            rho_tile
        );
    }

    // B4: exchange pairs (12)<->(34) of B2, if allowed.
    if (make_B4_from_B2) {
        copy_rank4_pair_exchange_120_to_dst(T1, T3, ch.i[1], ch.k2);
    } else {
        Dim_lsLocal = {Dim_ls[5], Dim_ls[1], Dim_ls[3]};
        ell0Local   = {ell0[5],   ell0[1],   ell0[3]};
        harvest_b4_rank4<2>(
            s.Dj45, s.Dj14, s.Dj24, s.Dj34,
            Dim_lsLocal,
            ch.i[3], ch.k4,
            gamma, LF,
            T3,
            ell0Local,
            false,
            prescription,
            rho_tile
        );
    }

    // B5: exchange pairs (12)<->(34) of B3, if allowed.
    // If B3 was derived from B2, this still avoids the B5 harvest.
    if (make_B5_from_B3) {
        copy_rank4_pair_exchange_120_to_dst(T2, T4, ch.i[2], ch.k3);
    } else {
        Dim_lsLocal = {Dim_ls[2], Dim_ls[4], Dim_ls[5]};
        ell0Local   = {ell0[2],   ell0[4],   ell0[5]};
        harvest_b4_rank4<1>(
            s.Dj15, s.Dj25, s.Dj35, s.Dj45,
            Dim_lsLocal,
            ch.i[4], ch.k5,
            gamma, LF,
            T4,
            ell0Local,
            false,
            prescription,
            rho_tile
        );
    }

}

inline void fill_rank4_tensors(
    const B4Spins& s,
    const std::array<std::size_t,6> Dim_ls,
    double gamma,
    const std::vector<double>& LF,
    const AmplitudeChannels& ch,
    Tensor<double, 4>& T1,
    Tensor<double, 4>& T2,
    Tensor<double, 4>& T3,
    Tensor<double, 4>& T4,
    sl2cfoamxx::SimplicityConstraint prescription =
        sl2cfoamxx::SimplicityConstraint::gamma_j,
    std::uint32_t rho_tile = 0)
{
    fill_rank4_tensors_offset(
        s, Dim_ls, {0,0,0,0,0,0},
        gamma, LF, ch,
        T1, T2, T3, T4,
        prescription,
        rho_tile
    );
}

// -----------------------------------------------------------------------------
// Symmetry-aware full-tensor rank-5 booster filling.
// -----------------------------------------------------------------------------

inline void fill_rank5_tensors_offset(
    const B4Spins& s,
    const std::array<std::size_t,6> Dim_ls,
    const std::array<std::size_t,6> ell0,
    double gamma,
    const std::vector<double>& LF,
    const FullTensorChannels& ch,
    Tensor<double, 5>& T1,
    Tensor<double, 5>& T2,
    Tensor<double, 5>& T3,
    Tensor<double, 5>& T4,
    sl2cfoamxx::SimplicityConstraint prescription =
        sl2cfoamxx::SimplicityConstraint::gamma_j,
    std::uint32_t rho_tile = 0)
{
    std::array<std::size_t,3> Dim_lsLocal{Dim_ls[0], Dim_ls[1], Dim_ls[2]};
    std::array<std::size_t,3> ell0Local{ell0[0], ell0[1], ell0[2]};

    const bool reduce_B2_exchange12 =
        can_reduce_B2_exchange12_harvest_full(s, Dim_ls, ell0);

    // B2 is the representative. If legs 1 and 2 are exchange-symmetric,
    // harvest only the upper triangular (l23,l24) half and complete it by
    // the analytic 1<->2 phase below.
    harvest_b4<4, 5>(
        s.Dj23, s.Dj24, s.Dj25, s.Dj12,
        Dim_lsLocal,
        ch.i2, ch.k2,
        gamma, LF,
        T1,
        ell0Local,
        reduce_B2_exchange12,
        prescription,
        rho_tile
    );

    if (reduce_B2_exchange12) {
        const int Dl23_base = s.Dj23 + 2 * static_cast<int>(ell0[0]);
        const int Dl24_base = s.Dj24 + 2 * static_cast<int>(ell0[1]);
        complete_rank5_exchange12_lower_from_upper(
            T1,
            s.Dj23, s.Dj24,
            Dl23_base, Dl24_base,
            ch.i2, ch.k2
        );
    }

    const bool make_B3_from_B2 =
        can_derive_B3_from_B2_exchange34_full(s, Dim_ls, ell0, ch);
    const bool make_B4_from_B2 =
        can_derive_B4_from_B2_pair_exchange_full(s, Dim_ls, ell0, ch);
    const bool make_B5_from_B3 =
        can_derive_B5_from_B3_pair_exchange_full(s, Dim_ls, ell0, ch);

    // B3: exchange legs 3<->4 of B2, if allowed.
    if (make_B3_from_B2) {
        const int Dl25_base = s.Dj25 + 2 * static_cast<int>(ell0[2]);
        copy_rank5_exchange34_same_axes_to_dst(
            T1, T2,
            s.Dj25, s.Dj12,
            Dl25_base,
            s.Dj12,
            ch.i2, ch.k2
        );
    } else {
        Dim_lsLocal = {Dim_ls[3], Dim_ls[4], Dim_ls[0]};
        ell0Local   = {ell0[3],   ell0[4],   ell0[0]};
        harvest_b4<3, 5>(
            s.Dj34, s.Dj35, s.Dj13, s.Dj23,
            Dim_lsLocal,
            ch.i3, ch.k3,
            gamma, LF,
            T2,
            ell0Local,
            false,
            prescription,
            rho_tile
        );
    }

    // B4: exchange pairs (12)<->(34) of B2, if allowed.
    if (make_B4_from_B2) {
        copy_rank5_pair_exchange_120_to_dst(T1, T3, ch.i2, ch.k2);
    } else {
        Dim_lsLocal = {Dim_ls[5], Dim_ls[1], Dim_ls[3]};
        ell0Local   = {ell0[5],   ell0[1],   ell0[3]};
        harvest_b4<2, 5>(
            s.Dj45, s.Dj14, s.Dj24, s.Dj34,
            Dim_lsLocal,
            ch.i4, ch.k4,
            gamma, LF,
            T3,
            ell0Local,
            false,
            prescription,
            rho_tile
        );
    }

    // B5: exchange pairs (12)<->(34) of B3, if allowed.
    if (make_B5_from_B3) {
        copy_rank5_pair_exchange_120_to_dst(T2, T4, ch.i3, ch.k3);
    } else {
        Dim_lsLocal = {Dim_ls[2], Dim_ls[4], Dim_ls[5]};
        ell0Local   = {ell0[2],   ell0[4],   ell0[5]};
        harvest_b4<1, 5>(
            s.Dj15, s.Dj25, s.Dj35, s.Dj45,
            Dim_lsLocal,
            ch.i5, ch.k5,
            gamma, LF,
            T4,
            ell0Local,
            false,
            prescription,
            rho_tile
        );
    }

}

inline void fill_rank5_tensors(
    const B4Spins& s,
    const std::array<std::size_t,6> Dim_ls,
    double gamma,
    const std::vector<double>& LF,
    const FullTensorChannels& ch,
    Tensor<double, 5>& T1,
    Tensor<double, 5>& T2,
    Tensor<double, 5>& T3,
    Tensor<double, 5>& T4,
    sl2cfoamxx::SimplicityConstraint prescription =
        sl2cfoamxx::SimplicityConstraint::gamma_j,
    std::uint32_t rho_tile = 0)
{
    fill_rank5_tensors_offset(
        s, Dim_ls, {0,0,0,0,0,0},
        gamma, LF, ch,
        T1, T2, T3, T4,
        prescription,
        rho_tile
    );
}




// -----------------------------------------------------------------------------
// Coherent-state rank-4 booster filling, direct no-atomic b-tile variant.
// -----------------------------------------------------------------------------
// This path keeps the boundary intertwiner index explicit inside the B4 recurrence
// contraction and accumulates directly into complex rank-4 native-layout outputs:
//
//   B2: (l23,l25,l24,k2)
//   B3: (l23,l34,l35,k3)
//   B4: (l45,l24,l34,k4)
//   B5: (l45,l25,l35,k5)
//
// No rank-5 real slab is materialized.  To avoid atomics, each OpenMP thread
// accumulates into a private canonical b-tile, then the thread-local tiles are
// reduced once into the native output layout.

struct B4CoherentCoefficientsView {
    std::span<const int> doubled_iotas;
    std::span<const b4utils::Complex64> coefficients;

    std::size_t size() const noexcept { return doubled_iotas.size(); }
    bool empty() const noexcept { return doubled_iotas.empty(); }
};

inline B4CoherentCoefficientsView make_b4_coherent_coefficients_view(
    const std::vector<int>& doubled_iotas,
    const std::vector<b4utils::Complex64>& coefficients) noexcept
{
    return B4CoherentCoefficientsView{
        std::span<const int>(doubled_iotas.data(), doubled_iotas.size()),
        std::span<const b4utils::Complex64>(coefficients.data(), coefficients.size())};
}

inline void b4_assert_valid_coherent_coefficients(
    const B4CoherentCoefficientsView& C)
{
#ifndef NDEBUG
    assert(C.doubled_iotas.size() == C.coefficients.size());
#endif
    if (C.doubled_iotas.size() != C.coefficients.size()) {
        throw b4utils::InternalFailure(
            "invalid coherent coefficient view: iota/coeff size mismatch");
    }
}

inline bool b4_complex_is_exact_zero(b4utils::Complex64 z) noexcept {
    return z.re == 0.0 && z.im == 0.0;
}

template <int FixedIdx>
inline std::size_t b4_native_rank4_offset_from_canonical_l(
    std::size_t i0,
    std::size_t i1,
    std::size_t i2,
    std::size_t ib,
    const Tensor<b4utils::Complex64, 4>& out) noexcept;

template <int FixedIdx>
inline void b4_check_native_coherent_output_dims(
    const std::array<std::size_t, 3>& dimensions,
    std::size_t b_size,
    const Tensor<b4utils::Complex64, 4>& output);

#ifndef B4_COHERENT_RANK5_SLAB_TARGET_BYTES
#define B4_COHERENT_RANK5_SLAB_TARGET_BYTES (1024ull * 1024ull * 1024ull)
#endif

struct B4ActiveCoherentCoefficients {
    std::vector<int> a;
    std::vector<b4utils::Complex64> c;

    std::size_t size() const noexcept { return a.size(); }
    bool empty() const noexcept { return a.empty(); }
};

inline B4ActiveCoherentCoefficients b4_make_active_coherent_coefficients(
    const B4CoherentCoefficientsView& C)
{
    b4_assert_valid_coherent_coefficients(C);

    B4ActiveCoherentCoefficients active;
    active.a.reserve(C.size());
    active.c.reserve(C.size());

    for (std::size_t i = 0; i < C.size(); ++i) {
        const b4utils::Complex64 z = C.coefficients[i];
        if (b4_complex_is_exact_zero(z)) continue;
        active.a.push_back(C.doubled_iotas[i]);
        active.c.push_back(z);
    }

    return active;
}


struct B4CoherentCoeffUnion4 {
    std::vector<int> a;
    std::vector<b4utils::Complex64> c2;
    std::vector<b4utils::Complex64> c3;
    std::vector<b4utils::Complex64> c4;
    std::vector<b4utils::Complex64> c5;

    std::size_t size() const noexcept { return a.size(); }
    bool empty() const noexcept { return a.empty(); }
};

inline void b4_add_active_iotas_unique(
    std::vector<int>& a_union,
    const B4CoherentCoefficientsView& C)
{
    b4_assert_valid_coherent_coefficients(C);
    for (std::size_t i = 0; i < C.size(); ++i) {
        if (b4_complex_is_exact_zero(C.coefficients[i])) continue;
        const int a = C.doubled_iotas[i];
        if (std::find(a_union.begin(), a_union.end(), a) == a_union.end()) {
            a_union.push_back(a);
        }
    }
}

inline b4utils::Complex64 b4_find_coherent_coeff_for_iota(
    const B4CoherentCoefficientsView& C,
    int doubled_iota) noexcept
{
    for (std::size_t i = 0; i < C.size(); ++i) {
        if (C.doubled_iotas[i] == doubled_iota) return C.coefficients[i];
    }
    return b4utils::Complex64{0.0, 0.0};
}

inline B4CoherentCoeffUnion4 b4_make_coherent_coeff_union4(
    bool use_C2,
    const B4CoherentCoefficientsView& C2,
    bool use_C3,
    const B4CoherentCoefficientsView& C3,
    bool use_C4,
    const B4CoherentCoefficientsView& C4,
    bool use_C5,
    const B4CoherentCoefficientsView& C5)
{
    std::vector<int> a_union;
    if (use_C2) b4_add_active_iotas_unique(a_union, C2);
    if (use_C3) b4_add_active_iotas_unique(a_union, C3);
    if (use_C4) b4_add_active_iotas_unique(a_union, C4);
    if (use_C5) b4_add_active_iotas_unique(a_union, C5);

    std::sort(a_union.begin(), a_union.end());
    a_union.erase(std::unique(a_union.begin(), a_union.end()), a_union.end());

    B4CoherentCoeffUnion4 out;
    out.a = std::move(a_union);
    out.c2.resize(out.a.size(), b4utils::Complex64{0.0, 0.0});
    out.c3.resize(out.a.size(), b4utils::Complex64{0.0, 0.0});
    out.c4.resize(out.a.size(), b4utils::Complex64{0.0, 0.0});
    out.c5.resize(out.a.size(), b4utils::Complex64{0.0, 0.0});

    for (std::size_t i = 0; i < out.a.size(); ++i) {
        const int a = out.a[i];
        if (use_C2) out.c2[i] = b4_find_coherent_coeff_for_iota(C2, a);
        if (use_C3) out.c3[i] = b4_find_coherent_coeff_for_iota(C3, a);
        if (use_C4) out.c4[i] = b4_find_coherent_coeff_for_iota(C4, a);
        if (use_C5) out.c5[i] = b4_find_coherent_coeff_for_iota(C5, a);
    }
    return out;
}

inline bool b4_any_nonzero_coeff(const std::vector<b4utils::Complex64>& c) noexcept {
    for (const b4utils::Complex64 z : c) {
        if (!b4_complex_is_exact_zero(z)) return true;
    }
    return false;
}

inline std::size_t b4_choose_coherent_rank5_b_slab_size(
    std::size_t d_block,
    std::size_t a_count,
    std::size_t b_size,
    std::uint64_t target_bytes)
{
    if (d_block == 0 || a_count == 0 || b_size == 0) return 0;

    const unsigned long long denom =
        static_cast<unsigned long long>(d_block) *
        static_cast<unsigned long long>(a_count) *
        static_cast<unsigned long long>(sizeof(double));

    if (denom == 0ull) return 1;

    std::size_t nb = static_cast<std::size_t>(target_bytes / denom);
    nb = std::max<std::size_t>(1, nb);
    nb = std::min<std::size_t>(nb, b_size);
    return nb;
}

template <int FixedIdx>
inline void b4_contract_rank5_slab_to_native_complex(
    const std::array<std::size_t,3>& Dim_ls,
    std::size_t b_global_begin,
    const std::vector<b4utils::Complex64>& coeff,
    const Tensor<double,5>& real_slab,
    Tensor<b4utils::Complex64,4>& out)
{
    static_assert(FixedIdx >= 1 && FixedIdx <= 4,
                  "FixedIdx must be in {1,2,3,4}");

    const auto& sd = real_slab.dims();
    const auto st = real_slab.strides();

    const std::size_t a_count = sd[3];
    const std::size_t nb = sd[4];

#ifndef NDEBUG
    assert(sd[0] == Dim_ls[0]);
    assert(sd[1] == Dim_ls[1]);
    assert(sd[2] == Dim_ls[2]);
    assert(coeff.size() == a_count);
#endif

    if (a_count == 0 || nb == 0) return;

    const double* __restrict x = real_slab.data();
    b4utils::Complex64* __restrict y = out.data();

    // Each (local b, canonical i2) tile maps to a disjoint region of the
    // native rank-4 output.  Therefore this pass needs no atomics and no
    // thread-local reduction.  The loop order keeps i0 stride-one for the slab.
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(nb * Dim_ls[2] >= 32)
#endif
    for (std::ptrdiff_t ib_s = 0;
         ib_s < static_cast<std::ptrdiff_t>(nb);
         ++ib_s)
    {
        for (std::ptrdiff_t i2_s = 0;
             i2_s < static_cast<std::ptrdiff_t>(Dim_ls[2]);
             ++i2_s)
        {
            const std::size_t ib_local = static_cast<std::size_t>(ib_s);
            const std::size_t ib_global = b_global_begin + ib_local;
            const std::size_t i2 = static_cast<std::size_t>(i2_s);

            for (std::size_t ia = 0; ia < a_count; ++ia) {
                const double cr = coeff[ia].re;
                const double ci = coeff[ia].im;

                const std::size_t ab_i2_base =
                    ia * st[3] + ib_local * st[4] + i2 * st[2];

                for (std::size_t i1 = 0; i1 < Dim_ls[1]; ++i1) {
                    const std::size_t slab_base = ab_i2_base + i1 * st[1];

                    for (std::size_t i0 = 0; i0 < Dim_ls[0]; ++i0) {
                        const double v = x[slab_base + i0 * st[0]];
                        if (v == 0.0) continue;

                        const std::size_t dst =
                            b4_native_rank4_offset_from_canonical_l<FixedIdx>(
                                i0, i1, i2, ib_global, out);

                        b4utils::Complex64& z = y[dst];
                        z.re += cr * v;
                        z.im += ci * v;
                    }
                }
            }
        }
    }
}



template <int FixedIdx>
inline void b4_contract_rank5_slab_exchange34_same_axes_to_native_complex(
    const std::array<std::size_t,3>& Dim_ls,
    std::size_t b_global_begin,
    int Dj3,
    int Dj4,
    int Dl3_base,
    int Dl4_fixed,
    std::span<const int> a_vals,
    std::span<const int> b_vals,
    const std::vector<b4utils::Complex64>& coeff,
    const Tensor<double,5>& real_slab,
    Tensor<b4utils::Complex64,4>& out)
{
    static_assert(FixedIdx >= 1 && FixedIdx <= 4,
                  "FixedIdx must be in {1,2,3,4}");

    const auto& sd = real_slab.dims();
    const auto st = real_slab.strides();

#ifndef NDEBUG
    assert(sd[0] == Dim_ls[0]);
    assert(sd[1] == Dim_ls[1]);
    assert(sd[2] == Dim_ls[2]);
    assert(a_vals.size() == sd[3]);
    assert(coeff.size() == sd[3]);
    assert(b_vals.size() == sd[4]);
#endif

    const std::size_t a_count = sd[3];
    const std::size_t nb = sd[4];
    if (a_count == 0 || nb == 0) return;

    const double* __restrict x = real_slab.data();
    b4utils::Complex64* __restrict y = out.data();

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(nb * Dim_ls[2] >= 32)
#endif
    for (std::ptrdiff_t ib_s = 0; ib_s < static_cast<std::ptrdiff_t>(nb); ++ib_s) {
        for (std::ptrdiff_t i2_s = 0; i2_s < static_cast<std::ptrdiff_t>(Dim_ls[2]); ++i2_s) {
            const std::size_t ib_local = static_cast<std::size_t>(ib_s);
            const std::size_t ib_global = b_global_begin + ib_local;
            const std::size_t i2 = static_cast<std::size_t>(i2_s);
            const int Db = b_vals[ib_local];
            const int Dl3 = Dl3_base + 2 * static_cast<int>(i2);

            for (std::size_t ia = 0; ia < a_count; ++ia) {
                const b4utils::Complex64 c = coeff[ia];
                if (b4_complex_is_exact_zero(c)) continue;

                const int Da = a_vals[ia];
                const double phase = static_cast<double>(
                    b4_phase_from_even_Dsum_local(Dj3 + Dj4 + Da + Dl3 + Dl4_fixed + Db));
                const double cr = phase * c.re;
                const double ci = phase * c.im;

                const std::size_t ab_i2_base =
                    ia * st[3] + ib_local * st[4] + i2 * st[2];

                for (std::size_t i1 = 0; i1 < Dim_ls[1]; ++i1) {
                    const std::size_t slab_base = ab_i2_base + i1 * st[1];
                    for (std::size_t i0 = 0; i0 < Dim_ls[0]; ++i0) {
                        const double v = x[slab_base + i0 * st[0]];
                        if (v == 0.0) continue;

                        const std::size_t dst =
                            b4_native_rank4_offset_from_canonical_l<FixedIdx>(
                                i0, i1, i2, ib_global, out);
                        b4utils::Complex64& z = y[dst];
                        z.re += cr * v;
                        z.im += ci * v;
                    }
                }
            }
        }
    }
}

template <int FixedIdx>
inline void b4_contract_rank5_slab_pair_exchange_120_to_native_complex(
    const std::array<std::size_t,3>& DstDim_ls,
    std::size_t b_global_begin,
    std::span<const int> a_vals,
    std::span<const int> b_vals,
    const std::vector<b4utils::Complex64>& coeff,
    const Tensor<double,5>& src_slab,
    Tensor<b4utils::Complex64,4>& out)
{
    static_assert(FixedIdx >= 1 && FixedIdx <= 4,
                  "FixedIdx must be in {1,2,3,4}");

    const auto& sd = src_slab.dims();
    const auto st = src_slab.strides();

#ifndef NDEBUG
    // dst(i0,i1,i2,a,b) = phase(a,b) * src(i1,i2,i0,a,b)
    assert(sd[0] == DstDim_ls[1]);
    assert(sd[1] == DstDim_ls[2]);
    assert(sd[2] == DstDim_ls[0]);
    assert(a_vals.size() == sd[3]);
    assert(coeff.size() == sd[3]);
    assert(b_vals.size() == sd[4]);
#endif

    const std::size_t a_count = sd[3];
    const std::size_t nb = sd[4];
    if (a_count == 0 || nb == 0) return;

    const double* __restrict x = src_slab.data();
    b4utils::Complex64* __restrict y = out.data();

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(nb * DstDim_ls[2] >= 32)
#endif
    for (std::ptrdiff_t ib_s = 0; ib_s < static_cast<std::ptrdiff_t>(nb); ++ib_s) {
        for (std::ptrdiff_t i2_s = 0; i2_s < static_cast<std::ptrdiff_t>(DstDim_ls[2]); ++i2_s) {
            const std::size_t ib_local = static_cast<std::size_t>(ib_s);
            const std::size_t ib_global = b_global_begin + ib_local;
            const std::size_t i2 = static_cast<std::size_t>(i2_s);
            const int Db = b_vals[ib_local];

            for (std::size_t ia = 0; ia < a_count; ++ia) {
                const b4utils::Complex64 c = coeff[ia];
                if (b4_complex_is_exact_zero(c)) continue;

                const double phase = static_cast<double>(
                    b4_phase_pair_exchange_local(a_vals[ia], Db));
                const double cr = phase * c.re;
                const double ci = phase * c.im;

                for (std::size_t i1 = 0; i1 < DstDim_ls[1]; ++i1) {
                    for (std::size_t i0 = 0; i0 < DstDim_ls[0]; ++i0) {
                        const std::size_t src_idx =
                            i1 * st[0] + i2 * st[1] + i0 * st[2] +
                            ia * st[3] + ib_local * st[4];
                        const double v = x[src_idx];
                        if (v == 0.0) continue;

                        const std::size_t dst =
                            b4_native_rank4_offset_from_canonical_l<FixedIdx>(
                                i0, i1, i2, ib_global, out);
                        b4utils::Complex64& z = y[dst];
                        z.re += cr * v;
                        z.im += ci * v;
                    }
                }
            }
        }
    }
}

template <int FixedIdx>
inline void b4_contract_rank5_slab_exchange34_then_pair120_to_native_complex(
    const std::array<std::size_t,3>& DstDim_ls,
    std::size_t b_global_begin,
    int Dj3,
    int Dj4,
    int Dl3_base,
    int Dl4_fixed,
    std::span<const int> a_vals,
    std::span<const int> b_vals,
    const std::vector<b4utils::Complex64>& coeff,
    const Tensor<double,5>& src_slab,
    Tensor<b4utils::Complex64,4>& out)
{
    static_assert(FixedIdx >= 1 && FixedIdx <= 4,
                  "FixedIdx must be in {1,2,3,4}");

    const auto& sd = src_slab.dims();
    const auto st = src_slab.strides();

#ifndef NDEBUG
    // B3_from_B2(j0,j1,j2) = phase34(j2) * B2(j0,j1,j2)
    // B5(i0,i1,i2)         = phase_pair * B3(i1,i2,i0)
    // hence source B2 index is (i1,i2,i0).
    assert(sd[0] == DstDim_ls[1]);
    assert(sd[1] == DstDim_ls[2]);
    assert(sd[2] == DstDim_ls[0]);
    assert(a_vals.size() == sd[3]);
    assert(coeff.size() == sd[3]);
    assert(b_vals.size() == sd[4]);
#endif

    const std::size_t a_count = sd[3];
    const std::size_t nb = sd[4];
    if (a_count == 0 || nb == 0) return;

    const double* __restrict x = src_slab.data();
    b4utils::Complex64* __restrict y = out.data();

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(nb * DstDim_ls[2] >= 32)
#endif
    for (std::ptrdiff_t ib_s = 0; ib_s < static_cast<std::ptrdiff_t>(nb); ++ib_s) {
        for (std::ptrdiff_t i2_s = 0; i2_s < static_cast<std::ptrdiff_t>(DstDim_ls[2]); ++i2_s) {
            const std::size_t ib_local = static_cast<std::size_t>(ib_s);
            const std::size_t ib_global = b_global_begin + ib_local;
            const std::size_t i2 = static_cast<std::size_t>(i2_s);
            const int Db = b_vals[ib_local];

            for (std::size_t ia = 0; ia < a_count; ++ia) {
                const b4utils::Complex64 c = coeff[ia];
                if (b4_complex_is_exact_zero(c)) continue;
                const int Da = a_vals[ia];
                const double phase_pair = static_cast<double>(
                    b4_phase_pair_exchange_local(Da, Db));

                for (std::size_t i1 = 0; i1 < DstDim_ls[1]; ++i1) {
                    for (std::size_t i0 = 0; i0 < DstDim_ls[0]; ++i0) {
                        const int Dl3 = Dl3_base + 2 * static_cast<int>(i0);
                        const double phase34 = static_cast<double>(
                            b4_phase_from_even_Dsum_local(Dj3 + Dj4 + Da + Dl3 + Dl4_fixed + Db));
                        const double phase = phase_pair * phase34;
                        const double cr = phase * c.re;
                        const double ci = phase * c.im;

                        const std::size_t src_idx =
                            i1 * st[0] + i2 * st[1] + i0 * st[2] +
                            ia * st[3] + ib_local * st[4];
                        const double v = x[src_idx];
                        if (v == 0.0) continue;

                        const std::size_t dst =
                            b4_native_rank4_offset_from_canonical_l<FixedIdx>(
                                i0, i1, i2, ib_global, out);
                        b4utils::Complex64& z = y[dst];
                        z.re += cr * v;
                        z.im += ci * v;
                    }
                }
            }
        }
    }
}

template <int FixedIdx>
void harvest_b4_rank4_coherent_rank5_slabbed_native(
    int Dj1, int Dj2, int Dj3, int Dj4,
    const std::array<std::size_t,3> Dim_ls,
    const B4CoherentCoefficientsView& C,
    std::span<const int> b_vals,
    double gamma,
    const std::vector<double>& LF,
    Tensor<b4utils::Complex64, 4>& out,
    const std::array<std::size_t,3> ell0 = {0,0,0},
    std::uint64_t slab_target_bytes = B4_COHERENT_RANK5_SLAB_TARGET_BYTES,
    bool reduce_exchange12_harvest = false,
    sl2cfoamxx::SimplicityConstraint prescription =
        sl2cfoamxx::SimplicityConstraint::gamma_j,
    std::uint32_t rho_tile = 0)
{
    static_assert(FixedIdx >= 1 && FixedIdx <= 4,
                  "FixedIdx must be in {1,2,3,4}");

    b4_assert_valid_coherent_coefficients(C);

    const std::size_t b_size = b_vals.size();
    b4_check_native_coherent_output_dims<FixedIdx>(Dim_ls, b_size, out);

    b4utils::Complex64* __restrict out_ptr = out.data();
    const std::size_t out_size = out.size();
    std::fill(out_ptr, out_ptr + out_size, b4utils::Complex64{0.0, 0.0});

    if (out_size == 0 || b_size == 0 || C.empty()) return;

    B4ActiveCoherentCoefficients active = b4_make_active_coherent_coefficients(C);
    if (active.empty()) return;

    const std::size_t d_block = Dim_ls[0] * Dim_ls[1] * Dim_ls[2];
    const std::size_t b_slab = b4_choose_coherent_rank5_b_slab_size(
        d_block, active.size(), b_size, slab_target_bytes);
    if (b_slab == 0) return;

#if B4_ENABLE_DIAGNOSTICS
    {
        const double mib = 1024.0 * 1024.0;
        const std::uint64_t slab_bytes = static_cast<std::uint64_t>(d_block) *
            static_cast<std::uint64_t>(active.size()) *
            static_cast<std::uint64_t>(b_slab) *
            static_cast<std::uint64_t>(sizeof(double));
        std::cerr << "coherent rank5 slab harvester<" << FixedIdx << ">\n"
                  << "  active boundary intertwiner = " << active.size() << "\n"
                  << "  b_size       = " << b_size << "\n"
                  << "  b_slab       = " << b_slab << "\n"
                  << "  slab bytes   = " << (static_cast<double>(slab_bytes) / mib) << " MiB\n";
    }
#endif

    const std::span<const int> a_span(active.a.data(), active.a.size());

    const bool do_reduce_exchange12 =
        reduce_exchange12_harvest &&
        (FixedIdx == 3 || FixedIdx == 4) &&
        Dj1 == Dj2 &&
        Dim_ls[0] == Dim_ls[1] &&
        ell0[0] == ell0[1];

    // Allocate once at the maximum chosen slab size and reuse it.  Only the
    // last partial slab, when present, gets its own smaller tensor because
    // harvest_b4 requires dimensions matching b_vals.size().  This avoids the
    // per-boundary intertwiner rank-4 disaster while keeping peak memory bounded.
    Tensor<double, 5> real_slab_full(
        {Dim_ls[0], Dim_ls[1], Dim_ls[2], active.size(), b_slab},
        false);

    for (std::size_t b_begin = 0; b_begin < b_size; b_begin += b_slab) {
        const std::size_t nb = std::min(b_slab, b_size - b_begin);
        const std::span<const int> b_sub(b_vals.data() + b_begin, nb);

        if (nb == b_slab) {
            harvest_b4<FixedIdx, 5>(
                Dj1, Dj2, Dj3, Dj4,
                Dim_ls,
                a_span,
                b_sub,
                gamma,
                LF,
                real_slab_full,
                ell0,
                do_reduce_exchange12,
                prescription,
                rho_tile);

            if (do_reduce_exchange12) {
                const int Dl1_base = Dj1 + 2 * static_cast<int>(ell0[0]);
                const int Dl2_base = Dj2 + 2 * static_cast<int>(ell0[1]);
                complete_rank5_exchange12_lower_from_upper(
                    real_slab_full, Dj1, Dj2, Dl1_base, Dl2_base, a_span, b_sub);
            }

            b4_contract_rank5_slab_to_native_complex<FixedIdx>(
                Dim_ls, b_begin, active.c, real_slab_full, out);
        } else {
            Tensor<double, 5> real_slab_tail(
                {Dim_ls[0], Dim_ls[1], Dim_ls[2], active.size(), nb},
                false);

            harvest_b4<FixedIdx, 5>(
                Dj1, Dj2, Dj3, Dj4,
                Dim_ls,
                a_span,
                b_sub,
                gamma,
                LF,
                real_slab_tail,
                ell0,
                do_reduce_exchange12,
                prescription,
                rho_tile);

            if (do_reduce_exchange12) {
                const int Dl1_base = Dj1 + 2 * static_cast<int>(ell0[0]);
                const int Dl2_base = Dj2 + 2 * static_cast<int>(ell0[1]);
                complete_rank5_exchange12_lower_from_upper(
                    real_slab_tail, Dj1, Dj2, Dl1_base, Dl2_base, a_span, b_sub);
            }

            b4_contract_rank5_slab_to_native_complex<FixedIdx>(
                Dim_ls, b_begin, active.c, real_slab_tail, out);
        }
    }
}

template <int FixedIdx>
inline std::size_t b4_native_rank4_offset_from_canonical_l(
    std::size_t i0,
    std::size_t i1,
    std::size_t i2,
    std::size_t ib,
    const Tensor<b4utils::Complex64, 4>& out) noexcept
{
    const auto st = out.strides();

    if constexpr (FixedIdx == 4) {
        // B2 recurrence canonical: (l23,l24,l25,k2)
        // B2 native output:        (l23,l25,l24,k2)
        return i0 * st[0] + i2 * st[1] + i1 * st[2] + ib * st[3];
    } else if constexpr (FixedIdx == 3) {
        // B3 recurrence canonical: (l34,l35,l23,k3)
        // B3 native output:        (l23,l34,l35,k3)
        return i2 * st[0] + i0 * st[1] + i1 * st[2] + ib * st[3];
    } else if constexpr (FixedIdx == 2) {
        // B4 recurrence canonical: (l45,l24,l34,k4)
        // B4 native output:        (l45,l24,l34,k4)
        return i0 * st[0] + i1 * st[1] + i2 * st[2] + ib * st[3];
    } else {
        static_assert(FixedIdx == 1, "FixedIdx must be in {1,2,3,4}");
        // B5 recurrence canonical: (l25,l35,l45,k5)
        // B5 native output:        (l45,l25,l35,k5)
        return i2 * st[0] + i0 * st[1] + i1 * st[2] + ib * st[3];
    }
}

template <int FixedIdx>
inline void b4_check_native_coherent_output_dims(
    const std::array<std::size_t,3>& Dim_ls,
    std::size_t b_size,
    const Tensor<b4utils::Complex64,4>& out)
{
    const auto& dr = out.dims();

    std::array<std::size_t,4> expected{};

    if constexpr (FixedIdx == 4) {
        expected = {Dim_ls[0], Dim_ls[2], Dim_ls[1], b_size};
    } else if constexpr (FixedIdx == 3) {
        expected = {Dim_ls[2], Dim_ls[0], Dim_ls[1], b_size};
    } else if constexpr (FixedIdx == 2) {
        expected = {Dim_ls[0], Dim_ls[1], Dim_ls[2], b_size};
    } else {
        static_assert(FixedIdx == 1, "FixedIdx must be in {1,2,3,4}");
        expected = {Dim_ls[2], Dim_ls[0], Dim_ls[1], b_size};
    }

    if (dr != expected) {
        throw b4utils::InternalFailure(
            "coherent native output tensor has wrong dimensions");
    }
}

inline void fill_rank4_tensors_coherent_contraction_native_offset(
    const B4Spins& s,
    const std::array<std::size_t,6> Dim_ls,
    const std::array<std::size_t,6> ell0,
    double gamma,
    const std::vector<double>& LF,
    const AmplitudeChannels& ch,
    const B4CoherentCoefficientsView& C2,
    const B4CoherentCoefficientsView& C3,
    const B4CoherentCoefficientsView& C4,
    const B4CoherentCoefficientsView& C5,
    Tensor<b4utils::Complex64, 4>& B2,
    Tensor<b4utils::Complex64, 4>& B3,
    Tensor<b4utils::Complex64, 4>& B4,
    Tensor<b4utils::Complex64, 4>& B5,
    std::uint64_t slab_target_bytes = B4_COHERENT_RANK5_SLAB_TARGET_BYTES,
    sl2cfoamxx::SimplicityConstraint prescription =
        sl2cfoamxx::SimplicityConstraint::gamma_j,
    std::uint32_t rho_tile = 0)
{
    b4_assert_valid_coherent_coefficients(C2);
    b4_assert_valid_coherent_coefficients(C3);
    b4_assert_valid_coherent_coefficients(C4);
    b4_assert_valid_coherent_coefficients(C5);

    // Public coherent outputs are always native rank-4 complex tensors.  Clear
    // them here because representative fanout may skip individual independent
    // fillers entirely.
    std::fill(B2.data(), B2.data() + B2.size(), b4utils::Complex64{0.0, 0.0});
    std::fill(B3.data(), B3.data() + B3.size(), b4utils::Complex64{0.0, 0.0});
    std::fill(B4.data(), B4.data() + B4.size(), b4utils::Complex64{0.0, 0.0});
    std::fill(B5.data(), B5.data() + B5.size(), b4utils::Complex64{0.0, 0.0});

    const bool make_B3_from_B2 =
        can_derive_B3_from_B2_exchange34_coherent(s, Dim_ls, ell0, ch);
    const bool make_B4_from_B2 =
        can_derive_B4_from_B2_pair_exchange_coherent(s, Dim_ls, ell0, ch);
    const bool make_B5_from_B3 =
        can_derive_B5_from_B3_pair_exchange_coherent(s, Dim_ls, ell0, ch);
    const bool make_B5_from_B2 = make_B3_from_B2 && make_B5_from_B3;

#if B4_ENABLE_DIAGNOSTICS
    std::cerr << "coherent booster symmetry plan\n"
              << "  B3 from B2 = " << (make_B3_from_B2 ? "yes" : "no") << "\n"
              << "  B4 from B2 = " << (make_B4_from_B2 ? "yes" : "no") << "\n"
              << "  B5 from B3 = " << (make_B5_from_B3 ? "yes" : "no") << "\n"
              << "  B5 from B2 = " << (make_B5_from_B2 ? "yes" : "no") << "\n";
#endif

    // ------------------------------------------------------------------
    // Representative B2 harvest.  Its real rank-5 slab can feed B2 itself
    // and, when the exact symmetry guards pass, B3/B4/B5.  The active boundary intertwiner
    // set is the union of all coherent maps needed by these targets; each
    // target gets its own coefficient vector aligned with that union.
    // ------------------------------------------------------------------
    {
        const B4CoherentCoeffUnion4 U = b4_make_coherent_coeff_union4(
            true, C2,
            make_B3_from_B2, C3,
            make_B4_from_B2, C4,
            make_B5_from_B2, C5);

        if (!U.empty()) {
            const std::array<std::size_t,3> D2loc{Dim_ls[0], Dim_ls[1], Dim_ls[2]};
            const std::array<std::size_t,3> E2loc{ell0[0], ell0[1], ell0[2]};
            const std::size_t d_block = D2loc[0] * D2loc[1] * D2loc[2];
            const std::size_t b_size = ch.k2.size();
            const std::size_t b_slab = b4_choose_coherent_rank5_b_slab_size(
                d_block, U.size(), b_size, slab_target_bytes);
            const bool reduce_B2_exchange12 = can_reduce_B2_exchange12_harvest_amp(s, Dim_ls, ell0);
            const std::span<const int> a_span(U.a.data(), U.a.size());

#if B4_ENABLE_DIAGNOSTICS
            {
                const double mib = 1024.0 * 1024.0;
                const std::uint64_t slab_bytes = static_cast<std::uint64_t>(d_block) *
                    static_cast<std::uint64_t>(U.size()) *
                    static_cast<std::uint64_t>(std::max<std::size_t>(std::size_t{1}, b_slab)) *
                    static_cast<std::uint64_t>(sizeof(double));
                std::cerr << "coherent rank5 representative B2 fanout\n"
                          << "  active boundary intertwiner = " << U.size() << "\n"
                          << "  b_size       = " << b_size << "\n"
                          << "  b_slab       = " << b_slab << "\n"
                          << "  slab bytes   = " << (static_cast<double>(slab_bytes) / mib) << " MiB\n"
                          << "  reduce 12    = " << (reduce_B2_exchange12 ? "yes" : "no") << "\n";
            }
#endif

            if (b_slab != 0) {
                Tensor<double,5> slab_full({D2loc[0], D2loc[1], D2loc[2], U.size(), b_slab}, false);

                for (std::size_t b_begin = 0; b_begin < b_size; b_begin += b_slab) {
                    const std::size_t nb = std::min(b_slab, b_size - b_begin);
                    const std::span<const int> b_sub(ch.k2.data() + b_begin, nb);

                    Tensor<double,5>* slab_ptr = &slab_full;
                    std::unique_ptr<Tensor<double,5>> slab_tail;
                    if (nb != b_slab) {
                        slab_tail = std::make_unique<Tensor<double,5>>(
                            std::array<std::size_t,5>{D2loc[0], D2loc[1], D2loc[2], U.size(), nb},
                            false);
                        slab_ptr = slab_tail.get();
                    }
                    Tensor<double,5>& slab = *slab_ptr;

                    harvest_b4<4,5>(
                        s.Dj23, s.Dj24, s.Dj25, s.Dj12,
                        D2loc, a_span, b_sub,
                        gamma, LF, slab, E2loc, reduce_B2_exchange12,
                        prescription,
                        rho_tile);

                    if (reduce_B2_exchange12) {
                        const int Dl23_base = s.Dj23 + 2 * static_cast<int>(ell0[0]);
                        const int Dl24_base = s.Dj24 + 2 * static_cast<int>(ell0[1]);
                        complete_rank5_exchange12_lower_from_upper(
                            slab, s.Dj23, s.Dj24, Dl23_base, Dl24_base, a_span, b_sub);
                    }

                    if (b4_any_nonzero_coeff(U.c2)) {
                        b4_contract_rank5_slab_to_native_complex<4>(
                            D2loc, b_begin, U.c2, slab, B2);
                    }
                    if (make_B3_from_B2 && b4_any_nonzero_coeff(U.c3)) {
                        const int Dl25_base = s.Dj25 + 2 * static_cast<int>(ell0[2]);
                        b4_contract_rank5_slab_exchange34_same_axes_to_native_complex<3>(
                            D2loc, b_begin,
                            s.Dj25, s.Dj12,
                            Dl25_base, s.Dj12,
                            a_span, b_sub, U.c3, slab, B3);
                    }
                    if (make_B4_from_B2 && b4_any_nonzero_coeff(U.c4)) {
                        const std::array<std::size_t,3> D4loc{Dim_ls[5], Dim_ls[1], Dim_ls[3]};
                        b4_contract_rank5_slab_pair_exchange_120_to_native_complex<2>(
                            D4loc, b_begin, a_span, b_sub, U.c4, slab, B4);
                    }
                    if (make_B5_from_B2 && b4_any_nonzero_coeff(U.c5)) {
                        const std::array<std::size_t,3> D5loc{Dim_ls[2], Dim_ls[4], Dim_ls[5]};
                        const int Dl25_base = s.Dj25 + 2 * static_cast<int>(ell0[2]);
                        b4_contract_rank5_slab_exchange34_then_pair120_to_native_complex<1>(
                            D5loc, b_begin,
                            s.Dj25, s.Dj12,
                            Dl25_base, s.Dj12,
                            a_span, b_sub, U.c5, slab, B5);
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Fallback B3 representative.  If B3 could not be derived from B2, harvest
    // it.  It may still feed B5 through the pair-exchange symmetry.
    // ------------------------------------------------------------------
    if (!make_B3_from_B2) {
        const bool derive_B5_from_this_B3 = make_B5_from_B3;
        const B4CoherentCoeffUnion4 U = b4_make_coherent_coeff_union4(
            false, C2,
            true, C3,
            false, C4,
            derive_B5_from_this_B3, C5);

        if (!U.empty()) {
            const std::array<std::size_t,3> D3loc{Dim_ls[3], Dim_ls[4], Dim_ls[0]};
            const std::array<std::size_t,3> E3loc{ell0[3], ell0[4], ell0[0]};
            const std::size_t d_block = D3loc[0] * D3loc[1] * D3loc[2];
            const std::size_t b_size = ch.k3.size();
            const std::size_t b_slab = b4_choose_coherent_rank5_b_slab_size(
                d_block, U.size(), b_size, slab_target_bytes);
            const bool reduce_B3_exchange12 =
                s.Dj34 == s.Dj35 && Dim_ls[3] == Dim_ls[4] && ell0[3] == ell0[4];
            const std::span<const int> a_span(U.a.data(), U.a.size());

#if B4_ENABLE_DIAGNOSTICS
            std::cerr << "coherent rank5 representative B3 fanout\n"
                      << "  active boundary intertwiner = " << U.size() << "\n"
                      << "  b_size       = " << b_size << "\n"
                      << "  b_slab       = " << b_slab << "\n"
                      << "  reduce 12    = " << (reduce_B3_exchange12 ? "yes" : "no") << "\n";
#endif

            if (b_slab != 0) {
                Tensor<double,5> slab_full({D3loc[0], D3loc[1], D3loc[2], U.size(), b_slab}, false);

                for (std::size_t b_begin = 0; b_begin < b_size; b_begin += b_slab) {
                    const std::size_t nb = std::min(b_slab, b_size - b_begin);
                    const std::span<const int> b_sub(ch.k3.data() + b_begin, nb);

                    Tensor<double,5>* slab_ptr = &slab_full;
                    std::unique_ptr<Tensor<double,5>> slab_tail;
                    if (nb != b_slab) {
                        slab_tail = std::make_unique<Tensor<double,5>>(
                            std::array<std::size_t,5>{D3loc[0], D3loc[1], D3loc[2], U.size(), nb},
                            false);
                        slab_ptr = slab_tail.get();
                    }
                    Tensor<double,5>& slab = *slab_ptr;

                    harvest_b4<3,5>(
                        s.Dj34, s.Dj35, s.Dj13, s.Dj23,
                        D3loc, a_span, b_sub,
                        gamma, LF, slab, E3loc, reduce_B3_exchange12,
                        prescription,
                        rho_tile);

                    if (reduce_B3_exchange12) {
                        const int Dl34_base = s.Dj34 + 2 * static_cast<int>(ell0[3]);
                        const int Dl35_base = s.Dj35 + 2 * static_cast<int>(ell0[4]);
                        complete_rank5_exchange12_lower_from_upper(
                            slab, s.Dj34, s.Dj35, Dl34_base, Dl35_base, a_span, b_sub);
                    }

                    if (b4_any_nonzero_coeff(U.c3)) {
                        b4_contract_rank5_slab_to_native_complex<3>(
                            D3loc, b_begin, U.c3, slab, B3);
                    }
                    if (derive_B5_from_this_B3 && b4_any_nonzero_coeff(U.c5)) {
                        const std::array<std::size_t,3> D5loc{Dim_ls[2], Dim_ls[4], Dim_ls[5]};
                        b4_contract_rank5_slab_pair_exchange_120_to_native_complex<1>(
                            D5loc, b_begin, a_span, b_sub, U.c5, slab, B5);
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Fallback independent B4/B5 harvests.
    // ------------------------------------------------------------------
    if (!make_B4_from_B2) {
        harvest_b4_rank4_coherent_rank5_slabbed_native<2>(
            s.Dj45, s.Dj14, s.Dj24, s.Dj34,
            {Dim_ls[5], Dim_ls[1], Dim_ls[3]},
            C4, ch.k4, gamma, LF, B4,
            {ell0[5], ell0[1], ell0[3]}, slab_target_bytes, false,
            prescription,
            rho_tile);
    }

    if (!make_B5_from_B2 && !(make_B5_from_B3 && !make_B3_from_B2)) {
        harvest_b4_rank4_coherent_rank5_slabbed_native<1>(
            s.Dj15, s.Dj25, s.Dj35, s.Dj45,
            {Dim_ls[2], Dim_ls[4], Dim_ls[5]},
            C5, ch.k5, gamma, LF, B5,
            {ell0[2], ell0[4], ell0[5]}, slab_target_bytes, false,
            prescription,
            rho_tile);
    }

}

inline void fill_rank4_tensors_coherent_contraction_native(
    const B4Spins& s,
    const std::array<std::size_t,6> Dim_ls,
    double gamma,
    const std::vector<double>& LF,
    const AmplitudeChannels& ch,
    const B4CoherentCoefficientsView& C2,
    const B4CoherentCoefficientsView& C3,
    const B4CoherentCoefficientsView& C4,
    const B4CoherentCoefficientsView& C5,
    Tensor<b4utils::Complex64, 4>& B2,
    Tensor<b4utils::Complex64, 4>& B3,
    Tensor<b4utils::Complex64, 4>& B4,
    Tensor<b4utils::Complex64, 4>& B5,
    std::uint64_t slab_target_bytes = B4_COHERENT_RANK5_SLAB_TARGET_BYTES,
    sl2cfoamxx::SimplicityConstraint prescription =
        sl2cfoamxx::SimplicityConstraint::gamma_j,
    std::uint32_t rho_tile = 0)
{
    fill_rank4_tensors_coherent_contraction_native_offset(
        s, Dim_ls, {0,0,0,0,0,0}, gamma, LF, ch,
        C2, C3, C4, C5,
        B2, B3, B4, B5,
        slab_target_bytes,
        prescription,
        rho_tile);
}
