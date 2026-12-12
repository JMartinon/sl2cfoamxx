// SPDX-FileCopyrightText: 2026 Jeremy Martinon
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <utility>
#include <vector>

// ----------------------------------------------------------------------------
// PUBLIC TENSOR-FILL WRAPPERS
// ----------------------------------------------------------------------------
struct B4Spins {
    int Dj12;
    int Dj13;
    int Dj14;
    int Dj15;
    
    int Dj23;
    int Dj24;
    int Dj25;
    
    int Dj34;
    int Dj35;
    int Dj45;
    
    explicit B4Spins(const std::array<int, 10>& j)
    : Dj12(j[0]),
    Dj13(j[1]),
    Dj14(j[2]),
    Dj15(j[3]),
    Dj23(j[4]),
    Dj24(j[5]),
    Dj25(j[6]),
    Dj34(j[7]),
    Dj35(j[8]),
    Dj45(j[9])
    {}
    
    int max() const {
        return std::max({
            Dj12, Dj13, Dj14, Dj15,
            Dj23, Dj24, Dj25,
            Dj34, Dj35,
            Dj45
        });
    }
};

// Triangle condition for doubled spins
inline bool triangle_condition(int a, int b, int c) {
    // Halve the inputs for the actual triangle condition
    return (a + b >= c) && (a + c >= b) && (b + c >= a) && ((a + b + c) % 2 == 0);
}

inline int iabs_int(int x) noexcept {
    return x < 0 ? -x : x;
}

inline int find_or_push_int(std::vector<int>& xs, int x) {
    for (int i = 0; i < static_cast<int>(xs.size()); ++i) {
        if (xs[i] == x) return i;
    }
    
    xs.push_back(x);
    return static_cast<int>(xs.size()) - 1;
}

inline std::vector<int> get_valid_i(int Dj1, int Dj2, int Dj3, int Dj4) {
    int i_min = std::max(iabs_int(Dj1 - Dj2), iabs_int(Dj3 - Dj4));
    int i_max = std::min(Dj1 + Dj2, Dj3 + Dj4);
    int parity = (Dj1 + Dj2) & 1;
    
    std::vector<int> res;
    
    if (parity != ((Dj3 + Dj4) & 1)) return res;
    
    if ((i_min & 1) != parity) ++i_min;
    
    for (int i = i_min; i <= i_max; i += 2) {
        res.push_back(i);
    }
    
    return res;
}

struct DRange {
    int lo;
    int hi;
};

inline int min_abs_diff_between_doubled_ranges(DRange r1, DRange r2) noexcept {
    // Values in each DRange are assumed to advance by 2.
    //
    // If the integer intervals do not overlap, the minimum distance is the gap.
    // If they overlap:
    //   - same parity ranges can meet exactly -> 0
    //   - opposite parity ranges can get distance 1
    if (r1.hi < r2.lo) {
        return r2.lo - r1.hi;
    }
    
    if (r2.hi < r1.lo) {
        return r1.lo - r2.hi;
    }
    
    return ((r1.lo ^ r2.lo) & 1) ? 1 : 0;
}

inline std::vector<int> get_valid_k_tight(
                                          DRange r1,
                                          DRange r2,
                                          DRange r3,
                                          DRange r4)
{
    std::vector<int> res;
    
    const int parity12 = (r1.lo + r2.lo) & 1;
    const int parity34 = (r3.lo + r4.lo) & 1;
    
    if (parity12 != parity34) {
        return res;
    }
    
    int k_min = std::max(
                         min_abs_diff_between_doubled_ranges(r1, r2),
                         min_abs_diff_between_doubled_ranges(r3, r4)
                         );
    
    const int k_max = std::min(
                               r1.hi + r2.hi,
                               r3.hi + r4.hi
                               );
    
    if (k_min > k_max) {
        return res;
    }
    
    if ((k_min & 1) != parity12) {
        ++k_min;
    }
    
    res.reserve(static_cast<std::size_t>((k_max - k_min) / 2 + 1));
    
    for (int k = k_min; k <= k_max; k += 2) {
        res.push_back(k);
    }
    
    return res;
}

inline void mark_x_interval(
                            std::vector<uint8_t>& mask,
                            int x_min,
                            int x_max,
                            int parity)
{
    if (mask.empty()) return;
    
    const int max_valid_x =
    static_cast<int>(mask.size()) - 1;
    
    if (x_max < 0 || x_min > max_valid_x) {
        return;
    }
    
    x_min = std::max(x_min, 0);
    x_max = std::min(x_max, max_valid_x);
    
    if ((x_min & 1) != parity) {
        ++x_min;
    }
    
    for (int x = x_min; x <= x_max; x += 2) {
        mask[static_cast<std::size_t>(x)] = 1;
    }
}


inline bool exists_value_in_sorted_interval_parity(
                                                   const std::vector<int>& vals,
                                                   int lo,
                                                   int hi,
                                                   int parity)
{
    if (vals.empty() || lo > hi) {
        return false;
    }
    
    auto it = std::lower_bound(vals.begin(), vals.end(), lo);
    
    while (it != vals.end() && *it <= hi) {
        if (((*it) & 1) == parity) {
            return true;
        }
        ++it;
    }
    
    return false;
}

inline bool exists_value_for_two_triangles(
                                           const std::vector<int>& vals,
                                           int a,
                                           int b,
                                           int c,
                                           int d)
{
    // Need one value v such that:
    //
    //   triangle(v,a,b)
    //   triangle(v,c,d)
    //
    // Therefore:
    //
    //   max(|a-b|, |c-d|) <= v <= min(a+b, c+d)
    //
    // and both parity constraints must agree.
    
    const int parity1 = (a + b) & 1;
    const int parity2 = (c + d) & 1;
    
    if (parity1 != parity2) {
        return false;
    }
    
    const int lo = std::max(iabs_int(a - b), iabs_int(c - d));
    const int hi = std::min(a + b, c + d);
    
    return exists_value_in_sorted_interval_parity(vals, lo, hi, parity1);
}

inline bool x_supported_by_A_fast(
                                  int Dx,
                                  const B4Spins& spins,
                                  int Dl,
                                  const std::vector<int>& i1,
                                  const std::vector<int>& k5)
{
    const int Dj14 = spins.Dj14;
    const int Dj15 = spins.Dj15;
    
    const int Dl25_max = spins.Dj25 + 2 * Dl;
    
    for (int Dl25 = spins.Dj25; Dl25 <= Dl25_max; Dl25 += 2) {
        const bool has_i1 =
        exists_value_for_two_triangles(
                                       i1,
                                       Dj14, Dj15,   // triangle(i1,Dj14,Dj15)
                                       Dl25, Dx      // triangle(i1,Dl25,x)
                                       );
        
        if (!has_i1) {
            continue;
        }
        
        const bool has_k5 =
        exists_value_for_two_triangles(
                                       k5,
                                       Dl25, Dj15,   // triangle(k5,Dl25,Dj15)
                                       Dj14, Dx      // triangle(k5,Dj14,x)
                                       );
        
        if (has_k5) {
            return true;
        }
    }
    
    return false;
}

inline bool x_supported_by_B_fast(
                                  int Dx,
                                  const B4Spins& spins,
                                  int Dl,
                                  const std::vector<int>& k4,
                                  const std::vector<int>& k5)
{
    const int Dj14 = spins.Dj14;
    
    const int Dl35_max = spins.Dj35 + 2 * Dl;
    const int Dl45_max = spins.Dj45 + 2 * Dl;
    
    for (int Dl35 = spins.Dj35; Dl35 <= Dl35_max; Dl35 += 2) {
        for (int Dl45 = spins.Dj45; Dl45 <= Dl45_max; Dl45 += 2) {
            const bool has_k5 =
            exists_value_for_two_triangles(
                                           k5,
                                           Dl35, Dl45,  // triangle(k5,Dl35,Dl45)
                                           Dj14, Dx     // triangle(k5,Dj14,x)
                                           );
            
            if (!has_k5) {
                continue;
            }
            
            const bool has_k4 =
            exists_value_for_two_triangles(
                                           k4,
                                           Dj14, Dl45,  // triangle(k4,Dj14,Dl45)
                                           Dl35, Dx     // triangle(k4,Dl35,x)
                                           );
            
            if (has_k4) {
                return true;
            }
        }
    }
    
    return false;
}

inline bool x_supported_by_C_fast(
                                  int Dx,
                                  const B4Spins& spins,
                                  int Dl,
                                  const std::vector<int>& k3,
                                  const std::vector<int>& k4)
{
    const int Dl24_max = spins.Dj24 + 2 * Dl;
    const int Dl34_max = spins.Dj34 + 2 * Dl;
    const int Dl35_max = spins.Dj35 + 2 * Dl;
    
    for (int Dl35 = spins.Dj35; Dl35 <= Dl35_max; Dl35 += 2) {
        for (int Dl34 = spins.Dj34; Dl34 <= Dl34_max; Dl34 += 2) {
            for (int Dl24 = spins.Dj24; Dl24 <= Dl24_max; Dl24 += 2) {
                const bool has_k3 =
                exists_value_for_two_triangles(
                                               k3,
                                               Dl35, Dl34,  // triangle(k3,Dl35,Dl34)
                                               Dl24, Dx     // triangle(k3,Dl24,x)
                                               );
                
                if (!has_k3) {
                    continue;
                }
                
                const bool has_k4 =
                exists_value_for_two_triangles(
                                               k4,
                                               Dl24, Dl34,  // triangle(k4,Dl24,Dl34)
                                               Dl35, Dx     // triangle(k4,Dl35,x)
                                               );
                
                if (has_k4) {
                    return true;
                }
            }
        }
    }
    
    return false;
}

inline bool x_supported_by_D_fast(
                                  int Dx,
                                  const B4Spins& spins,
                                  int Dl,
                                  const std::vector<int>& k2,
                                  const std::vector<int>& k3)
{
    const int Dj13 = spins.Dj13;
    
    const int Dl23_max = spins.Dj23 + 2 * Dl;
    const int Dl24_max = spins.Dj24 + 2 * Dl;
    
    for (int Dl24 = spins.Dj24; Dl24 <= Dl24_max; Dl24 += 2) {
        for (int Dl23 = spins.Dj23; Dl23 <= Dl23_max; Dl23 += 2) {
            const bool has_k2 =
            exists_value_for_two_triangles(
                                           k2,
                                           Dl24, Dl23,  // triangle(k2,Dl24,Dl23)
                                           Dj13, Dx     // triangle(k2,Dj13,x)
                                           );
            
            if (!has_k2) {
                continue;
            }
            
            const bool has_k3 =
            exists_value_for_two_triangles(
                                           k3,
                                           Dj13, Dl23,  // triangle(k3,Dj13,Dl23)
                                           Dl24, Dx     // triangle(k3,Dl24,x)
                                           );
            
            if (has_k3) {
                return true;
            }
        }
    }
    
    return false;
}

inline bool x_supported_by_E_fast(
                                  int Dx,
                                  const B4Spins& spins,
                                  int Dl,
                                  const std::vector<int>& i1,
                                  const std::vector<int>& k2)
{
    const int Dj12 = spins.Dj12;
    const int Dj13 = spins.Dj13;
    
    const int Dl25_max = spins.Dj25 + 2 * Dl;
    
    for (int Dl25 = spins.Dj25; Dl25 <= Dl25_max; Dl25 += 2) {
        const bool has_i1 =
        exists_value_for_two_triangles(
                                       i1,
                                       Dj13, Dj12,  // triangle(i1,Dj13,Dj12)
                                       Dl25, Dx     // triangle(i1,Dl25,x)
                                       );
        
        if (!has_i1) {
            continue;
        }
        
        const bool has_k2 =
        exists_value_for_two_triangles(
                                       k2,
                                       Dl25, Dj12,  // triangle(k2,Dl25,Dj12)
                                       Dj13, Dx     // triangle(k2,Dj13,x)
                                       );
        
        if (has_k2) {
            return true;
        }
    }
    
    return false;
}

inline std::vector<int> make_tight_xvals(
                                         const B4Spins& spins,
                                         int Dl,
                                         const std::vector<int>& i1,
                                         const std::vector<int>& k2,
                                         const std::vector<int>& k3,
                                         const std::vector<int>& k4,
                                         const std::vector<int>& k5)
{
    std::vector<int> xvals;
    
    if (i1.empty() || k2.empty() || k3.empty() ||
        k4.empty() || k5.empty())
    {
        return xvals;
    }
    
    const int Dl24_max = spins.Dj24 + 2 * Dl;
    const int Dl25_max = spins.Dj25 + 2 * Dl;
    const int Dl35_max = spins.Dj35 + 2 * Dl;
    
    const int x_max = std::min({
        i1.back() + Dl25_max,
        k5.back() + spins.Dj14,
        k4.back() + Dl35_max,
        k3.back() + Dl24_max,
        k2.back() + spins.Dj13
    });
    
    if (x_max < 0) {
        return xvals;
    }
    
    xvals.reserve(static_cast<std::size_t>(x_max / 2 + 1));
    
    // Candidate parity is actually fixed if the whole network is nonzero.
    // Using all x remains safe and still cheap. But we can start from the
    // A/E parity to skip half immediately.
    const int x_parity = (i1.front() + spins.Dj25) & 1;
    
    for (int Dx = x_parity; Dx <= x_max; Dx += 2) {
        if (!x_supported_by_A_fast(Dx, spins, Dl, i1, k5)) {
            continue;
        }
        
        if (!x_supported_by_B_fast(Dx, spins, Dl, k4, k5)) {
            continue;
        }
        
        if (!x_supported_by_C_fast(Dx, spins, Dl, k3, k4)) {
            continue;
        }
        
        if (!x_supported_by_D_fast(Dx, spins, Dl, k2, k3)) {
            continue;
        }
        
        if (!x_supported_by_E_fast(Dx, spins, Dl, i1, k2)) {
            continue;
        }
        
        xvals.push_back(Dx);
    }
    
    return xvals;
}

struct FullTensorChannels {
    
    // Boundary intertwiner channels i1,...,i5.
    std::vector<int> i1;
    std::vector<int> i2;
    std::vector<int> i3;
    std::vector<int> i4;
    std::vector<int> i5;
    
    
    // Virtual intertwiner channels k2,...,k5.
    // k1 is fixed by i1 after gauge fixing.
    std::vector<int> k2;
    std::vector<int> k3;
    std::vector<int> k4;
    std::vector<int> k5;
    
    
    std::vector<int> xvals;
    
    
};

struct AmplitudeChannels {
    std::array<int, 5> i;
    
    std::vector<int> k2;
    std::vector<int> k3;
    std::vector<int> k4;
    std::vector<int> k5;
    
    std::vector<int> xvals;
};


// Channels for the coherent-boundary single-amplitude contraction where
// legs 2,3,4,5 have already been projected into coherent booster tensors and
// leg 1 is still summed as
//
//   A_coh = sum_{i1} C1[i1] A(i1).
//
// Unlike AmplitudeChannels, this is not a fixed-boundary intertwiner object.  The i1 axis is
// an active set, usually the nonzero iotas carried by C1, filtered through the
// physical intertwiner range.  The virtual intertwiner and x axes are the tight union axes
// needed by all active i1 values. It is a separate type so `fixed_intertwiners[0]` retains
// its single-channel meaning throughout the ordinary amplitude path.
struct CoherentAmplitudeChannels {
    std::vector<int> i1;

    // Position in the original C1 input array for each i1 entry above.  This is
    // useful when the C1 input order is not sorted.  Duplicate iotas are folded
    // by keeping the first position; callers that need duplicate accumulation
    // should combine coefficients before calling the contraction routine.
    std::vector<std::size_t> c1_positions;

    std::vector<int> k2;
    std::vector<int> k3;
    std::vector<int> k4;
    std::vector<int> k5;

    std::vector<int> xvals;

    bool empty() const noexcept {
        return i1.empty() || k2.empty() || k3.empty() || k4.empty() || k5.empty() || xvals.empty();
    }
};

inline CoherentAmplitudeChannels make_CoherentAmplitudeChannels(
                                                                const B4Spins& spins,
                                                                int Dl,
                                                                const std::vector<int>& C1_doubled_iotas)
{
    CoherentAmplitudeChannels ch;

    const std::vector<int> valid_i1 =
    get_valid_i(spins.Dj14, spins.Dj15,
                spins.Dj13, spins.Dj12);

    if (valid_i1.empty() || C1_doubled_iotas.empty()) {
        return ch;
    }

    // Build sorted active i1 = intersection(C1 iotas, physical valid i1).
    // Keep the first original C1 position for each active i1.
    std::vector<std::pair<int, std::size_t>> requested;
    requested.reserve(C1_doubled_iotas.size());
    for (std::size_t i = 0; i < C1_doubled_iotas.size(); ++i) {
        requested.push_back({C1_doubled_iotas[i], i});
    }
    std::stable_sort(requested.begin(), requested.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });

    int last_added = std::numeric_limits<int>::min();
    for (const auto& [Di1, pos] : requested) {
        if (Di1 == last_added) {
            continue;
        }
        if (std::binary_search(valid_i1.begin(), valid_i1.end(), Di1)) {
            ch.i1.push_back(Di1);
            ch.c1_positions.push_back(pos);
            last_added = Di1;
        }
    }

    if (ch.i1.empty()) {
        return ch;
    }

    const DRange r23{spins.Dj23, spins.Dj23 + 2 * Dl};
    const DRange r24{spins.Dj24, spins.Dj24 + 2 * Dl};
    const DRange r25{spins.Dj25, spins.Dj25 + 2 * Dl};

    const DRange r34{spins.Dj34, spins.Dj34 + 2 * Dl};
    const DRange r35{spins.Dj35, spins.Dj35 + 2 * Dl};
    const DRange r45{spins.Dj45, spins.Dj45 + 2 * Dl};

    const DRange j12{spins.Dj12, spins.Dj12};
    const DRange j13{spins.Dj13, spins.Dj13};
    const DRange j14{spins.Dj14, spins.Dj14};
    const DRange j15{spins.Dj15, spins.Dj15};

    // The coherent boosters B2..B5 have already summed over i2..i5.  Therefore
    // the virtual intertwiner ranges are the full tight ranges, not fixed-boundary intertwiner-pruned ranges.
    ch.k2 = get_valid_k_tight(r23, r24, r25, j12);
    ch.k3 = get_valid_k_tight(r35, r34, r23, j13);
    ch.k4 = get_valid_k_tight(r45, j14, r24, r34);
    ch.k5 = get_valid_k_tight(r25, j15, r35, r45);

    if (ch.k2.empty() || ch.k3.empty() || ch.k4.empty() || ch.k5.empty()) {
        ch.k2.clear(); ch.k3.clear(); ch.k4.clear(); ch.k5.clear(); ch.xvals.clear();
        return ch;
    }

    ch.xvals = make_tight_xvals(
        spins,
        Dl,
        ch.i1,
        ch.k2,
        ch.k3,
        ch.k4,
        ch.k5
    );

    if (ch.xvals.empty()) {
        ch.k2.clear(); ch.k3.clear(); ch.k4.clear(); ch.k5.clear();
    }

    return ch;
}

inline CoherentAmplitudeChannels make_CoherentAmplitudeChannels(
                                                                const B4Spins& spins,
                                                                int Dl,
                                                                std::initializer_list<int> C1_doubled_iotas)
{
    return make_CoherentAmplitudeChannels(spins, Dl, std::vector<int>(C1_doubled_iotas));
}

inline FullTensorChannels make_FullTensorChannels(
                                         const B4Spins& spins,
                                         int Dl)
{
    FullTensorChannels ch;
    
    
    ch.i1 = get_valid_i(spins.Dj14, spins.Dj15, spins.Dj13, spins.Dj12);
    
    ch.i2 = get_valid_i(spins.Dj23, spins.Dj24, spins.Dj25, spins.Dj12);
    
    ch.i3 = get_valid_i(spins.Dj34, spins.Dj35, spins.Dj13, spins.Dj23);
    
    ch.i4 = get_valid_i(spins.Dj45, spins.Dj14, spins.Dj24, spins.Dj34);
    
    ch.i5 = get_valid_i(spins.Dj15, spins.Dj25, spins.Dj35, spins.Dj45);
    
    
    const DRange r23{spins.Dj23, spins.Dj23 + 2 * Dl};
    const DRange r24{spins.Dj24, spins.Dj24 + 2 * Dl};
    const DRange r25{spins.Dj25, spins.Dj25 + 2 * Dl};
    
    const DRange r34{spins.Dj34, spins.Dj34 + 2 * Dl};
    const DRange r35{spins.Dj35, spins.Dj35 + 2 * Dl};
    const DRange r45{spins.Dj45, spins.Dj45 + 2 * Dl};
    
    const DRange j12{spins.Dj12, spins.Dj12};
    const DRange j13{spins.Dj13, spins.Dj13};
    const DRange j14{spins.Dj14, spins.Dj14};
    const DRange j15{spins.Dj15, spins.Dj15};
    
    
    ch.k2 = get_valid_k_tight(r23, r24, r25, j12);
    
    ch.k3 = get_valid_k_tight(r35, r34, r23, j13);
    
    ch.k4 = get_valid_k_tight(r45, j14, r24, r34);
    
    ch.k5 = get_valid_k_tight(r25, j15, r35, r45);
    
    
    if (!ch.i1.empty() && !ch.k2.empty() && !ch.k3.empty() && !ch.k4.empty() && !ch.k5.empty()) {
        
        ch.xvals = make_tight_xvals(
                                    spins,
                                    Dl,
                                    ch.i1,
                                    ch.k2,
                                    ch.k3,
                                    ch.k4,
                                    ch.k5
                                    );

    }
    
    return ch;
}


inline bool vector_contains_sorted(const std::vector<int>& v, int x) {
    return std::binary_search(v.begin(), v.end(), x);
}

inline AmplitudeChannels make_AmplitudeChannels(
                                                const B4Spins& spins,
                                                int Dl,
                                                const std::array<int, 5>& fixed_intertwiners)
{
    AmplitudeChannels ch;
    
    // Store the requested fixed boundary intertwiner channels.
    ch.i = fixed_intertwiners;
    
    // ---------------------------------------------------------------------
    // Build and validate the allowed boundary intertwiner channels.
    //
    // This is not optional. If one fixed boundary intertwiner is invalid, the amplitude is
    // identically zero, so virtual intertwiner/x support construction can be skipped.
    // ---------------------------------------------------------------------
    
    const std::vector<int> valid_i1 =
    get_valid_i(spins.Dj14, spins.Dj15,
                spins.Dj13, spins.Dj12);
    
    const std::vector<int> valid_i2 =
    get_valid_i(spins.Dj23, spins.Dj24,
                spins.Dj25, spins.Dj12);
    
    const std::vector<int> valid_i3 =
    get_valid_i(spins.Dj34, spins.Dj35,
                spins.Dj13, spins.Dj23);
    
    const std::vector<int> valid_i4 =
    get_valid_i(spins.Dj45, spins.Dj14,
                spins.Dj24, spins.Dj34);
    
    const std::vector<int> valid_i5 =
    get_valid_i(spins.Dj15, spins.Dj25,
                spins.Dj35, spins.Dj45);
    
    if (!vector_contains_sorted(valid_i1, fixed_intertwiners[0]) ||
        !vector_contains_sorted(valid_i2, fixed_intertwiners[1]) ||
        !vector_contains_sorted(valid_i3, fixed_intertwiners[2]) ||
        !vector_contains_sorted(valid_i4, fixed_intertwiners[3]) ||
        !vector_contains_sorted(valid_i5, fixed_intertwiners[4]))
    {
        // Leave b/x channels empty. Caller can interpret this as zero amplitude.
        return ch;
    }
    // ---------------------------------------------------------------------
    // Lifted-spin ranges.
    //
    // Dl counts ordinary spin increments, so doubled spins increase by 2*Dl.
    // ---------------------------------------------------------------------
    
    const DRange r23{spins.Dj23, spins.Dj23 + 2 * Dl};
    const DRange r24{spins.Dj24, spins.Dj24 + 2 * Dl};
    const DRange r25{spins.Dj25, spins.Dj25 + 2 * Dl};
    
    const DRange r34{spins.Dj34, spins.Dj34 + 2 * Dl};
    const DRange r35{spins.Dj35, spins.Dj35 + 2 * Dl};
    const DRange r45{spins.Dj45, spins.Dj45 + 2 * Dl};
    
    const DRange j12{spins.Dj12, spins.Dj12};
    const DRange j13{spins.Dj13, spins.Dj13};
    const DRange j14{spins.Dj14, spins.Dj14};
    const DRange j15{spins.Dj15, spins.Dj15};
    
    // ---------------------------------------------------------------------
    // Fixed boundary intertwiner singleton vectors.
    //
    // This is the important part.
    //
    // For amplitude mode, each booster only sees one boundary intertwiner i_n.
    // Therefore, if the booster parity rule is active, roughly half of the
    // corresponding virtual k_n values can disappear.
    // ---------------------------------------------------------------------
    
    const std::vector<int> i1_fixed{fixed_intertwiners[0]};
    // Build virtual intertwiner channels before deriving the support-aware x axis.
    ch.k2 = get_valid_k_tight(r23, r24, r25, j12);
    ch.k3 = get_valid_k_tight(r35, r34, r23, j13);
    ch.k4 = get_valid_k_tight(r45, j14, r24, r34);
    ch.k5 = get_valid_k_tight(r25, j15, r35, r45);

    if (ch.k2.empty() ||
        ch.k3.empty() ||
        ch.k4.empty() ||
        ch.k5.empty())
    {
        ch.k2.clear();
        ch.k3.clear();
        ch.k4.clear();
        ch.k5.clear();
        ch.xvals.clear();
        return ch;
    }
    
    // ---------------------------------------------------------------------
    // Build x after virtual intertwiner pruning.
    //
    // This must happen after the booster selection has removed virtual intertwiner values,
    // because x support depends on k2,k3,k4,k5.
    // ---------------------------------------------------------------------
    
    ch.xvals = make_tight_xvals(
                                spins,
                                Dl,
                                i1_fixed,
                                ch.k2,
                                ch.k3,
                                ch.k4,
                                ch.k5
                                );
    
    if (ch.xvals.empty()) {
        ch.k2.clear();
        ch.k3.clear();
        ch.k4.clear();
        ch.k5.clear();
    }
    
    return ch;
}

inline std::vector<double> LogFactTable(int max_init) {
    // The largest seed factorial is (a+b+J0)/2+1 <= 2*max_init+1.
    // Fill it before parallel work so workers never call lgamma (shared signgam).
    std::vector<double> table(2 * (static_cast<std::size_t>(max_init) + 1));
    for (std::size_t i = 0; i < table.size(); ++i)
        table[i] = std::lgamma(i + 1.0);
    return table;
}
