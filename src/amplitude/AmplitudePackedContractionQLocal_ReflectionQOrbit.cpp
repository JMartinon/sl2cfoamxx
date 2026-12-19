// SPDX-FileCopyrightText: 2026 Jeremy Martinon
// SPDX-License-Identifier: GPL-3.0-or-later

#include "amplitude/AmplitudePackedContractionQLocal_ReflectionQOrbit.hpp"

namespace b4support {

void build_T1_support_qlocal_slice_into(
    const AmplitudeInputSupportPlan& in,
    std::size_t ix,
    RangeBlockSupport1D& T1,
    PackedContractionOptions opt)
{
    const std::size_t K4d = in.channels.k4.size();

    const std::size_t L25 = in.l25.size();
    const std::size_t L35 = in.l35.size();
    const std::size_t L45 = in.l45.size();

    assert(ix < in.channels.xvals.size());
    assert(T1.blocks.size() == L45 * K4d * L35);

    const std::size_t nblocks = L45 * K4d * L35;

#ifdef _OPENMP
#pragma omp parallel for collapse(3) schedule(static) \
    if(opt.use_openmp && nblocks >= opt.parallel_threshold)
#endif
    for (std::ptrdiff_t il45_s = 0;
         il45_s < static_cast<std::ptrdiff_t>(L45);
         ++il45_s)
    {
        for (std::size_t ik4 = 0; ik4 < K4d; ++ik4) {
            for (std::size_t il35 = 0; il35 < L35; ++il35) {
                const std::size_t il45 = static_cast<std::size_t>(il45_s);

                const std::size_t T1_block =
                    idx3(il45, ik4, il35, K4d, L35);

                const std::size_t sjB_block =
                    idx4(ix, ik4, il35, il45, K4d, L35, L45);

                const Range1D& r_sjB = in.sjB.blocks[sjB_block];

                if (r_sjB.empty()) {
                    T1.blocks[T1_block] = empty_range_1d();
                    continue;
                }

                CoverRangeBuilder cover;

                for (std::size_t il25 = 0; il25 < L25; ++il25) {
                    const std::size_t sjA_block = idx2(ix, il25, L25);
                    const std::size_t B5_block  = idx3(il25, il35, il45,
                                                       L35, L45);

                    const Range1D& r_sjA = in.sjA.blocks[sjA_block];
                    const Range1D& r_B5  = in.B5.blocks[B5_block];

                    if (ranges_intersect(r_sjA, r_sjB, r_B5)) {
                        cover.add(il25);
                    }
                }

                T1.blocks[T1_block] = cover.finish();
            }
        }
    }

    finalize_offsets(T1);
}

void build_T2_support_qlocal_slice_into(
    const AmplitudeInputSupportPlan& in,
    std::size_t ix,
    RangeBlockSupport1D& T2,
    PackedContractionOptions opt)
{
    const std::size_t K3d = in.channels.k3.size();

    const std::size_t L23 = in.l23.size();
    const std::size_t L24 = in.l24.size();
    const std::size_t L25 = in.l25.size();

    assert(ix < in.channels.xvals.size());
    assert(T2.blocks.size() == L23 * K3d * L24);

    const std::size_t nblocks = L23 * K3d * L24;

#ifdef _OPENMP
#pragma omp parallel for collapse(3) schedule(static) \
    if(opt.use_openmp && nblocks >= opt.parallel_threshold)
#endif
    for (std::ptrdiff_t il23_s = 0;
         il23_s < static_cast<std::ptrdiff_t>(L23);
         ++il23_s)
    {
        for (std::size_t ik3 = 0; ik3 < K3d; ++ik3) {
            for (std::size_t il24 = 0; il24 < L24; ++il24) {
                const std::size_t il23 = static_cast<std::size_t>(il23_s);

                const std::size_t T2_block =
                    idx3(il23, ik3, il24, K3d, L24);

                const std::size_t sjD_block =
                    idx4(ix, ik3, il23, il24, K3d, L23, L24);

                const Range1D& r_sjD = in.sjD.blocks[sjD_block];

                if (r_sjD.empty()) {
                    T2.blocks[T2_block] = empty_range_1d();
                    continue;
                }

                CoverRangeBuilder cover;

                for (std::size_t il25 = 0; il25 < L25; ++il25) {
                    const std::size_t sjE_block = idx2(ix, il25, L25);
                    const std::size_t B2_block  = idx3(il23, il24, il25,
                                                       L24, L25);

                    const Range1D& r_sjE = in.sjE.blocks[sjE_block];
                    const Range1D& r_B2  = in.B2.blocks[B2_block];

                    if (ranges_intersect(r_sjE, r_sjD, r_B2)) {
                        cover.add(il25);
                    }
                }

                T2.blocks[T2_block] = cover.finish();
            }
        }
    }

    finalize_offsets(T2);
}

Range1D build_L_row_for_q_k4(
    const AmplitudeInputSupportPlan& support,
    const RangeBlockSupport1D& T1_support,
    const double* B4PACK_RESTRICT T1_values,
    const PackedAmplitudeBoosters& B,
    std::size_t ik4,
    std::size_t il24,
    std::size_t il34,
    std::size_t il35,
    double* B4PACK_RESTRICT row,
    PackedQLocalThreadCounters* counters)
{
    const std::size_t K4d = support.channels.k4.size();
    const std::size_t L24 = support.l24.size();
    const std::size_t L34 = support.l34.size();
    const std::size_t L35 = support.l35.size();
    const std::size_t L25 = support.l25.size();

    qlocal_zero_row(row, L25);

    Range1D row_range = empty_range_1d();

    const std::size_t B4_block = idx3(ik4, il24, il34, L24, L34);
    const Range1D& r_B4 = support.B4.blocks[B4_block];

    if (r_B4.empty()) {
        return row_range;
    }

    const double* B4PACK_RESTRICT B4_base = B.B4.data() + r_B4.offset;

    for (std::size_t il45 = r_B4.begin; il45 < r_B4.end; ++il45) {
        const std::size_t T1_block = idx3(il45, ik4, il35, K4d, L35);
        const Range1D& r_T1 = T1_support.blocks[T1_block];

        if (r_T1.empty()) {
            continue;
        }

        const double coeff = B4_base[il45 - r_B4.begin];
        const double* B4PACK_RESTRICT src = T1_values + r_T1.offset;

        qlocal_axpy_adaptive(coeff,
                             src,
                             row + r_T1.begin,
                             r_T1.count(),
                             counters,
                             QLocalAxpyKind::RowBuild,
                             L25);
        qlocal_cover_range_with_range(row_range, r_T1);
    }

    return row_range;
}

Range1D build_R_row_for_q_k3(
    const AmplitudeInputSupportPlan& support,
    const RangeBlockSupport1D& T2_support,
    const double* B4PACK_RESTRICT T2_values,
    const PackedAmplitudeBoosters& B,
    std::size_t ik3,
    std::size_t il24,
    std::size_t il34,
    std::size_t il35,
    double* B4PACK_RESTRICT row,
    PackedQLocalThreadCounters* counters)
{
    const std::size_t K3d = support.channels.k3.size();
    const std::size_t L24 = support.l24.size();
    const std::size_t L34 = support.l34.size();
    const std::size_t L35 = support.l35.size();
    const std::size_t L25 = support.l25.size();

    qlocal_zero_row(row, L25);

    Range1D row_range = empty_range_1d();

    const std::size_t B3_block = idx3(ik3, il34, il35, L34, L35);
    const Range1D& r_B3 = support.B3.blocks[B3_block];

    if (r_B3.empty()) {
        return row_range;
    }

    const double* B4PACK_RESTRICT B3_base = B.B3.data() + r_B3.offset;

    for (std::size_t il23 = r_B3.begin; il23 < r_B3.end; ++il23) {
        const std::size_t T2_block = idx3(il23, ik3, il24, K3d, L24);
        const Range1D& r_T2 = T2_support.blocks[T2_block];

        if (r_T2.empty()) {
            continue;
        }

        const double coeff = B3_base[il23 - r_B3.begin];
        const double* B4PACK_RESTRICT src = T2_values + r_T2.offset;

        qlocal_axpy_adaptive(coeff,
                             src,
                             row + r_T2.begin,
                             r_T2.count(),
                             counters,
                             QLocalAxpyKind::RowBuild,
                             L25);
        qlocal_cover_range_with_range(row_range, r_T2);
    }

    return row_range;
}

Range1D build_L_panel_for_q(
    const AmplitudeInputSupportPlan& support,
    const RangeBlockSupport1D& T1_support,
    const double* B4PACK_RESTRICT T1_values,
    const PackedAmplitudeBoosters& B,
    std::size_t ik4_begin,
    std::size_t nk4,
    std::size_t il24,
    std::size_t il34,
    std::size_t il35,
    double* B4PACK_RESTRICT L_panel,
    Range1D* B4PACK_RESTRICT L_ranges,
    PackedQLocalThreadCounters* counters)
{
    const std::size_t K4d = support.channels.k4.size();
    const std::size_t L24 = support.l24.size();
    const std::size_t L34 = support.l34.size();
    const std::size_t L35 = support.l35.size();
    const std::size_t L25 = support.l25.size();

    Range1D panel_cover = empty_range_1d();

    for (std::size_t jb = 0; jb < nk4; ++jb) {
        const std::size_t ik4 = ik4_begin + jb;
        double* B4PACK_RESTRICT row = L_panel + jb * L25;
        std::memset(row, 0, L25 * sizeof(double));

        Range1D row_range = empty_range_1d();

        const std::size_t B4_block = idx3(ik4, il24, il34, L24, L34);
        const Range1D& r_B4 = support.B4.blocks[B4_block];

        if (!r_B4.empty()) {
            const double* B4PACK_RESTRICT B4_base = B.B4.data() + r_B4.offset;

            for (std::size_t il45 = r_B4.begin; il45 < r_B4.end; ++il45) {
                const std::size_t T1_block = idx3(il45, ik4, il35, K4d, L35);
                const Range1D& r_T1 = T1_support.blocks[T1_block];

                if (r_T1.empty()) {
                    continue;
                }

                const double coeff = B4_base[il45 - r_B4.begin];
                const double* B4PACK_RESTRICT src = T1_values + r_T1.offset;

                qlocal_axpy_adaptive(coeff,
                                     src,
                                     row + r_T1.begin,
                                     r_T1.count(),
                                     counters,
                                     QLocalAxpyKind::RowBuild,
                                     L25);
                qlocal_cover_range_with_range(row_range, r_T1);
            }
        }

        L_ranges[jb] = row_range;
        if (!row_range.empty()) {
            qlocal_cover_range_with_range(panel_cover, row_range);
            if (counters) {
                ++counters->L_rows_built;
            }
        }
    }

    return panel_cover;
}

Range1D build_R_panel_for_q(
    const AmplitudeInputSupportPlan& support,
    const RangeBlockSupport1D& T2_support,
    const double* B4PACK_RESTRICT T2_values,
    const PackedAmplitudeBoosters& B,
    std::size_t ik3_begin,
    std::size_t nk3,
    std::size_t il24,
    std::size_t il34,
    std::size_t il35,
    double* B4PACK_RESTRICT R_panel,
    Range1D* B4PACK_RESTRICT R_ranges,
    PackedQLocalThreadCounters* counters)
{
    const std::size_t K3d = support.channels.k3.size();
    const std::size_t L34 = support.l34.size();
    const std::size_t L35 = support.l35.size();
    const std::size_t L24 = support.l24.size();
    const std::size_t L25 = support.l25.size();

    Range1D panel_cover = empty_range_1d();

    for (std::size_t ib = 0; ib < nk3; ++ib) {
        const std::size_t ik3 = ik3_begin + ib;
        double* B4PACK_RESTRICT row = R_panel + ib * L25;
        std::memset(row, 0, L25 * sizeof(double));

        Range1D row_range = empty_range_1d();

        const std::size_t B3_block = idx3(ik3, il34, il35, L34, L35);
        const Range1D& r_B3 = support.B3.blocks[B3_block];

        if (!r_B3.empty()) {
            const double* B4PACK_RESTRICT B3_base = B.B3.data() + r_B3.offset;

            for (std::size_t il23 = r_B3.begin; il23 < r_B3.end; ++il23) {
                const std::size_t T2_block = idx3(il23, ik3, il24, K3d, L24);
                const Range1D& r_T2 = T2_support.blocks[T2_block];

                if (r_T2.empty()) {
                    continue;
                }

                const double coeff = B3_base[il23 - r_B3.begin];
                const double* B4PACK_RESTRICT src = T2_values + r_T2.offset;

                qlocal_axpy_adaptive(coeff,
                                     src,
                                     row + r_T2.begin,
                                     r_T2.count(),
                                     counters,
                                     QLocalAxpyKind::RowBuild,
                                     L25);
                qlocal_cover_range_with_range(row_range, r_T2);
            }
        }

        R_ranges[ib] = row_range;
        if (!row_range.empty()) {
            qlocal_cover_range_with_range(panel_cover, row_range);
            if (counters) {
                ++counters->R_rows_built;
            }
        }
    }

    return panel_cover;
}

double contract_q_block_project_C_times_L_streamed(
    const AmplitudeInputSupportPlan& support,
    const PackedAmplitudeSJTensors& sj,
    const PackedAmplitudeBoosters& B,
    const RangeBlockSupport1D& T1_support,
    const double* B4PACK_RESTRICT T1_values,
    const RangeBlockSupport1D& T2_support,
    const double* B4PACK_RESTRICT T2_values,
    std::size_t il24,
    std::size_t il34,
    std::size_t il35,
    const Range2D& rC,
    PackedQLocalThreadWorkspace& ws,
    PackedQLocalThreadCounters* counters)
{
    const std::size_t L25 = support.l25.size();

    const std::size_t nk3 = static_cast<std::size_t>(rC.i_end - rC.i_begin);
    const std::size_t nk4 = static_cast<std::size_t>(rC.j_end - rC.j_begin);

    const double* B4PACK_RESTRICT C_base = sj.sjC.data() + rC.offset;

    double* B4PACK_RESTRICT L_panel = ws.L_panel.data(); // [local k4, l25]
    double* B4PACK_RESTRICT R_panel = ws.R_panel.data(); // [local k3, l25]
    double* B4PACK_RESTRICT CL = ws.work_panel.data(); // [local k3, l25]

    Range1D* B4PACK_RESTRICT L_ranges = ws.L_ranges.data();
    Range1D* B4PACK_RESTRICT R_ranges = ws.R_ranges.data();

    const Range1D L_cover = build_L_panel_for_q(
        support, T1_support, T1_values, B,
        rC.j_begin, nk4,
        il24, il34, il35,
        L_panel,
        L_ranges,
        counters
    );

    if (L_cover.empty()) {
        return 0.0;
    }

    const Range1D R_cover = build_R_panel_for_q(
        support, T2_support, T2_values, B,
        rC.i_begin, nk3,
        il24, il34, il35,
        R_panel,
        R_ranges,
        counters
    );

    if (R_cover.empty()) {
        return 0.0;
    }

    std::memset(CL, 0, nk3 * L25 * sizeof(double));

    for (std::size_t jb = 0; jb < nk4; ++jb) {
        const Range1D& r_L = L_ranges[jb];
        if (r_L.empty()) {
            continue;
        }

        const double* B4PACK_RESTRICT L_row = L_panel + jb * L25;
        const double* B4PACK_RESTRICT C_col = C_base + nk3 * jb;

        for (std::size_t ib = 0; ib < nk3; ++ib) {
            const double c = C_col[ib];
            double* B4PACK_RESTRICT CL_row = CL + ib * L25;

            qlocal_axpy_adaptive(c,
                                 L_row + r_L.begin,
                                 CL_row + r_L.begin,
                                 r_L.count(),
                                 counters,
                                 QLocalAxpyKind::Projection,
                                 L25);
        }
    }

    const Range1D active_cover = intersect_2_ranges(L_cover, R_cover);
    if (active_cover.empty()) {
        return 0.0;
    }

    double z = 0.0;

    for (std::size_t ib = 0; ib < nk3; ++ib) {
        const Range1D& r_R = R_ranges[ib];
        if (r_R.empty()) {
            continue;
        }

        const Range1D r = intersect_2_ranges(active_cover, r_R);
        if (r.empty()) {
            continue;
        }

        const double* B4PACK_RESTRICT R_row = R_panel + ib * L25;
        const double* B4PACK_RESTRICT CL_row = CL + ib * L25;

        z += qlocal_dot_adaptive(R_row + r.begin,
                                 CL_row + r.begin,
                                 r.count(),
                                 counters,
                                 L25);
    }

    return z;
}

double contract_q_block_project_Ct_times_R_streamed(
    const AmplitudeInputSupportPlan& support,
    const PackedAmplitudeSJTensors& sj,
    const PackedAmplitudeBoosters& B,
    const RangeBlockSupport1D& T1_support,
    const double* B4PACK_RESTRICT T1_values,
    const RangeBlockSupport1D& T2_support,
    const double* B4PACK_RESTRICT T2_values,
    std::size_t il24,
    std::size_t il34,
    std::size_t il35,
    const Range2D& rC,
    PackedQLocalThreadWorkspace& ws,
    PackedQLocalThreadCounters* counters)
{
    const std::size_t L25 = support.l25.size();

    const std::size_t nk3 = static_cast<std::size_t>(rC.i_end - rC.i_begin);
    const std::size_t nk4 = static_cast<std::size_t>(rC.j_end - rC.j_begin);

    const double* B4PACK_RESTRICT C_base = sj.sjC.data() + rC.offset;

    double* B4PACK_RESTRICT L_panel = ws.L_panel.data(); // [local k4, l25]
    double* B4PACK_RESTRICT R_panel = ws.R_panel.data(); // [local k3, l25]
    double* B4PACK_RESTRICT D_R = ws.work_panel.data(); // [local k4, l25]

    Range1D* B4PACK_RESTRICT L_ranges = ws.L_ranges.data();
    Range1D* B4PACK_RESTRICT R_ranges = ws.R_ranges.data();

    const Range1D R_cover = build_R_panel_for_q(
        support, T2_support, T2_values, B,
        rC.i_begin, nk3,
        il24, il34, il35,
        R_panel,
        R_ranges,
        counters
    );

    if (R_cover.empty()) {
        return 0.0;
    }

    const Range1D L_cover = build_L_panel_for_q(
        support, T1_support, T1_values, B,
        rC.j_begin, nk4,
        il24, il34, il35,
        L_panel,
        L_ranges,
        counters
    );

    if (L_cover.empty()) {
        return 0.0;
    }

    std::memset(D_R, 0, nk4 * L25 * sizeof(double));

    for (std::size_t ib = 0; ib < nk3; ++ib) {
        const Range1D& r_R = R_ranges[ib];
        if (r_R.empty()) {
            continue;
        }

        const double* B4PACK_RESTRICT R_row = R_panel + ib * L25;

        for (std::size_t jb = 0; jb < nk4; ++jb) {
            const double c = C_base[ib + nk3 * jb];
            double* B4PACK_RESTRICT D_R_row = D_R + jb * L25;

            qlocal_axpy_adaptive(c,
                                 R_row + r_R.begin,
                                 D_R_row + r_R.begin,
                                 r_R.count(),
                                 counters,
                                 QLocalAxpyKind::Projection,
                                 L25);
        }
    }

    const Range1D active_cover = intersect_2_ranges(R_cover, L_cover);
    if (active_cover.empty()) {
        return 0.0;
    }

    double z = 0.0;

    for (std::size_t jb = 0; jb < nk4; ++jb) {
        const Range1D& r_L = L_ranges[jb];
        if (r_L.empty()) {
            continue;
        }

        const Range1D r = intersect_2_ranges(active_cover, r_L);
        if (r.empty()) {
            continue;
        }

        const double* B4PACK_RESTRICT L_row = L_panel + jb * L25;
        const double* B4PACK_RESTRICT D_R_row = D_R + jb * L25;

        z += qlocal_dot_adaptive(L_row + r.begin,
                                 D_R_row + r.begin,
                                 r.count(),
                                 counters,
                                 L25);
    }

    return z;
}

double contract_q_block_pairwise_store_R(
    const AmplitudeInputSupportPlan& support,
    const PackedAmplitudeSJTensors& sj,
    const PackedAmplitudeBoosters& B,
    const RangeBlockSupport1D& T1_support,
    const double* B4PACK_RESTRICT T1_values,
    const RangeBlockSupport1D& T2_support,
    const double* B4PACK_RESTRICT T2_values,
    std::size_t il24,
    std::size_t il34,
    std::size_t il35,
    const Range2D& rC,
    PackedQLocalThreadWorkspace& ws,
    PackedQLocalThreadCounters* counters)
{
    const std::size_t L25 = support.l25.size();

    const std::size_t nk3 = static_cast<std::size_t>(rC.i_end - rC.i_begin);
    const std::size_t nk4 = static_cast<std::size_t>(rC.j_end - rC.j_begin);
    const double* B4PACK_RESTRICT C_base = sj.sjC.data() + rC.offset;

    double* B4PACK_RESTRICT R_panel = ws.panel.data();
    double* B4PACK_RESTRICT L_row = ws.row.data();

    for (std::size_t ib = 0; ib < nk3; ++ib) {
        const std::size_t ik3 = rC.i_begin + ib;
        double* B4PACK_RESTRICT row = R_panel + ib * L25;
        ws.panel_ranges[ib] = build_R_row_for_q_k3(
            support, T2_support, T2_values, B,
            ik3, il24, il34, il35,
            row,
            counters
        );
        if (!ws.panel_ranges[ib].empty() && counters) {
            ++counters->R_rows_built;
        }
    }

    double z = 0.0;

    for (std::size_t jb = 0; jb < nk4; ++jb) {
        const std::size_t ik4 = rC.j_begin + jb;
        const Range1D r_L = build_L_row_for_q_k4(
            support, T1_support, T1_values, B,
            ik4, il24, il34, il35,
            L_row,
            counters
        );

        if (r_L.empty()) {
            continue;
        }

        if (counters) {
            ++counters->L_rows_built;
        }

        const double* B4PACK_RESTRICT C_col = C_base + nk3 * jb;

        for (std::size_t ib = 0; ib < nk3; ++ib) {
            const Range1D& r_R = ws.panel_ranges[ib];
            if (r_R.empty()) {
                continue;
            }

            const Range1D r = intersect_2_ranges(r_L, r_R);
            if (r.empty()) {
                continue;
            }

            const double c = C_col[ib];

            const double* B4PACK_RESTRICT R_row = R_panel + ib * L25;
            z += c * qlocal_dot_adaptive(L_row + r.begin,
                                         R_row + r.begin,
                                         r.count(),
                                         counters,
                                         L25);
        }
    }

    return z;
}

double contract_q_block_pairwise_store_L(
    const AmplitudeInputSupportPlan& support,
    const PackedAmplitudeSJTensors& sj,
    const PackedAmplitudeBoosters& B,
    const RangeBlockSupport1D& T1_support,
    const double* B4PACK_RESTRICT T1_values,
    const RangeBlockSupport1D& T2_support,
    const double* B4PACK_RESTRICT T2_values,
    std::size_t il24,
    std::size_t il34,
    std::size_t il35,
    const Range2D& rC,
    PackedQLocalThreadWorkspace& ws,
    PackedQLocalThreadCounters* counters)
{
    const std::size_t L25 = support.l25.size();

    const std::size_t nk3 = static_cast<std::size_t>(rC.i_end - rC.i_begin);
    const std::size_t nk4 = static_cast<std::size_t>(rC.j_end - rC.j_begin);
    const double* B4PACK_RESTRICT C_base = sj.sjC.data() + rC.offset;

    double* B4PACK_RESTRICT L_panel = ws.panel.data();
    double* B4PACK_RESTRICT R_row = ws.row.data();

    for (std::size_t jb = 0; jb < nk4; ++jb) {
        const std::size_t ik4 = rC.j_begin + jb;
        double* B4PACK_RESTRICT row = L_panel + jb * L25;
        ws.panel_ranges[jb] = build_L_row_for_q_k4(
            support, T1_support, T1_values, B,
            ik4, il24, il34, il35,
            row,
            counters
        );
        if (!ws.panel_ranges[jb].empty() && counters) {
            ++counters->L_rows_built;
        }
    }

    double z = 0.0;

    for (std::size_t ib = 0; ib < nk3; ++ib) {
        const std::size_t ik3 = rC.i_begin + ib;
        const Range1D r_R = build_R_row_for_q_k3(
            support, T2_support, T2_values, B,
            ik3, il24, il34, il35,
            R_row,
            counters
        );

        if (r_R.empty()) {
            continue;
        }

        if (counters) {
            ++counters->R_rows_built;
        }

        for (std::size_t jb = 0; jb < nk4; ++jb) {
            const Range1D& r_L = ws.panel_ranges[jb];
            if (r_L.empty()) {
                continue;
            }

            const Range1D r = intersect_2_ranges(r_L, r_R);
            if (r.empty()) {
                continue;
            }

            const double c = C_base[ib + nk3 * jb];

            const double* B4PACK_RESTRICT L_row = L_panel + jb * L25;
            z += c * qlocal_dot_adaptive(L_row + r.begin,
                                         R_row + r.begin,
                                         r.count(),
                                         counters,
                                         L25);
        }
    }

    return z;
}

double contract_q_block_streamed_adaptive(
    const AmplitudeInputSupportPlan& support,
    const PackedAmplitudeSJTensors& sj,
    const PackedAmplitudeBoosters& B,
    const RangeBlockSupport1D& T1_support,
    const double* B4PACK_RESTRICT T1_values,
    const RangeBlockSupport1D& T2_support,
    const double* B4PACK_RESTRICT T2_values,
    std::size_t il24,
    std::size_t il34,
    std::size_t il35,
    const Range2D& rC,
    PackedQLocalThreadWorkspace& ws,
    PackedQLocalThreadCounters* counters)
{
    const std::size_t L25 = support.l25.size();
    const std::size_t nk3 = static_cast<std::size_t>(rC.i_end - rC.i_begin);
    const std::size_t nk4 = static_cast<std::size_t>(rC.j_end - rC.j_begin);

    if (counters) {
        ++counters->active_q_blocks;
        counters->final_pairs += static_cast<std::uint64_t>(nk3) * static_cast<std::uint64_t>(nk4);
    }

    const QLocalFinalStrategy strategy = choose_qlocal_strategy(nk3, nk4, L25);

    switch (strategy) {
        case QLocalFinalStrategy::PairwiseStoreR:
            if (counters) ++counters->pairwise_blocks;
            return contract_q_block_pairwise_store_R(
                support, sj, B,
                T1_support, T1_values,
                T2_support, T2_values,
                il24, il34, il35, rC,
                ws, counters
            );

        case QLocalFinalStrategy::PairwiseStoreL:
            if (counters) ++counters->pairwise_blocks;
            return contract_q_block_pairwise_store_L(
                support, sj, B,
                T1_support, T1_values,
                T2_support, T2_values,
                il24, il34, il35, rC,
                ws, counters
            );

        case QLocalFinalStrategy::ProjectCtTimesR:
            if (counters) ++counters->project_Ct_times_R_blocks;
            return contract_q_block_project_Ct_times_R_streamed(
                support, sj, B,
                T1_support, T1_values,
                T2_support, T2_values,
                il24, il34, il35, rC,
                ws, counters
            );

        case QLocalFinalStrategy::ProjectCTimesL:
        default:
            if (counters) ++counters->project_C_times_L_blocks;
            return contract_q_block_project_C_times_L_streamed(
                support, sj, B,
                T1_support, T1_values,
                T2_support, T2_values,
                il24, il34, il35, rC,
                ws, counters
            );
    }
}

} // namespace b4support
