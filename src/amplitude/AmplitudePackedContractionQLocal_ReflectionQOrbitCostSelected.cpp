// SPDX-FileCopyrightText: 2026 Jeremy Martinon
// SPDX-License-Identifier: GPL-3.0-or-later

#include "amplitude/AmplitudePackedContractionQLocal_ReflectionQOrbitCostSelected.hpp"

namespace b4support {

QLocalEstimatedQCost estimate_qlocal_qblock_cost(
    const AmplitudeInputSupportPlan& support,
    const RangeBlockSupport1D& T1_support,
    const RangeBlockSupport1D& T2_support,
    std::size_t il24,
    std::size_t il34,
    std::size_t il35,
    const Range2D& rC)
{
    QLocalEstimatedQCost out;
    if (rC.empty()) {
        out.score = std::numeric_limits<std::uint64_t>::max();
        return out;
    }

    const std::size_t L25 = support.l25.size();
    const std::size_t nk3 = static_cast<std::size_t>(rC.i_end - rC.i_begin);
    const std::size_t nk4 = static_cast<std::size_t>(rC.j_end - rC.j_begin);

    out.strategy = choose_qlocal_strategy(nk3, nk4, L25);
    out.c_pairs = static_cast<std::uint64_t>(nk3) * static_cast<std::uint64_t>(nk4);

    // Estimate all L rows and their combined l25 cover.
    Range1D L_cover = empty_range_1d();
    std::uint64_t L_range_sum = 0ull;

    for (std::size_t jb = 0; jb < nk4; ++jb) {
        const std::size_t ik4 = rC.j_begin + jb;
        std::uint64_t row_work = 0ull;
        const Range1D r_L = estimate_L_row_range_for_q_k4(
            support, T1_support, ik4, il24, il34, il35, row_work
        );

        if (r_L.empty()) {
            continue;
        }

        ++out.L_rows;
        out.L_row_work += row_work;
        L_range_sum += qlocal_range_count_u64(r_L);
        qlocal_cover_range_with_range(L_cover, r_L);
    }

    // Estimate all R rows and their combined l25 cover.
    Range1D R_cover = empty_range_1d();
    std::uint64_t R_range_sum = 0ull;

    for (std::size_t ib = 0; ib < nk3; ++ib) {
        const std::size_t ik3 = rC.i_begin + ib;
        std::uint64_t row_work = 0ull;
        const Range1D r_R = estimate_R_row_range_for_q_k3(
            support, T2_support, ik3, il24, il34, il35, row_work
        );

        if (r_R.empty()) {
            continue;
        }

        ++out.R_rows;
        out.R_row_work += row_work;
        R_range_sum += qlocal_range_count_u64(r_R);
        qlocal_cover_range_with_range(R_cover, r_R);
    }

    if (out.L_rows == 0 || out.R_rows == 0 ||
        L_cover.empty() || R_cover.empty())
    {
        out.score = std::numeric_limits<std::uint64_t>::max() / 4ull;
        return out;
    }

    out.empty = false;

    // Average row lengths and the common l25 range suffice to compare the
    // members of a reflected pair without reading C or visiting every pair.
    const std::uint64_t L_avg = L_range_sum / std::max<std::uint64_t>(1ull, out.L_rows);
    const std::uint64_t R_avg = R_range_sum / std::max<std::uint64_t>(1ull, out.R_rows);
    const std::uint64_t cover_intersection = qlocal_intersection_count_u64(L_cover, R_cover);

    switch (out.strategy) {
        case QLocalFinalStrategy::ProjectCTimesL:
            // Build L rows, project through C onto k3 rows, then build R rows
            // and take final dots against the projected panel.
            out.projected_work = out.c_pairs * std::max<std::uint64_t>(1ull, L_avg);
            out.final_work = out.R_rows * std::max<std::uint64_t>(1ull, cover_intersection);
            break;

        case QLocalFinalStrategy::ProjectCtTimesR:
            out.projected_work = out.c_pairs * std::max<std::uint64_t>(1ull, R_avg);
            out.final_work = out.L_rows * std::max<std::uint64_t>(1ull, cover_intersection);
            break;

        case QLocalFinalStrategy::PairwiseStoreR:
        case QLocalFinalStrategy::PairwiseStoreL:
        default:
            out.projected_work = 0ull;
            out.final_work = out.c_pairs * std::max<std::uint64_t>(1ull, cover_intersection);
            break;
    }

    // Row-zeroing and row-building matter at this scale, so include a small
    // constant model for them. Exact constants are not sacred; the ordering is.
    const std::uint64_t row_zero_work = (out.L_rows + out.R_rows)
        * static_cast<std::uint64_t>(L25);

    out.score = row_zero_work
              + out.L_row_work
              + out.R_row_work
              + out.projected_work
              + out.final_work;

    return out;
}

} // namespace b4support
