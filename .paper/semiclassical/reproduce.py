#!/usr/bin/env python3
"""Rebuild the semiclassical comparison in section 8 and Appendix F."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
# Rounded percentages in Table 9, used only as independent acceptance checks.
EXPECTED = {
    "euclidean-gamma1p2": (5.994, 1.788, 0.169),
    "euclidean-gamma2": (7.208, 2.227, 0.238),
    "lorentzian-gamma1p2": (1.668, 0.694, 0.679),
    "lorentzian-gamma2": (11.068, 0.403, 0.448),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_amplitudes():
    records = {tag: ({}, {}) for tag in EXPECTED}
    with (HERE / "amplitudes.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            series = records[row["case"]][int(row["eta"])]
            key = int(row["Dl"]), int(row["lambda"])
            z = complex(float(row["W_re"]), float(row["W_im"]))
            require(key not in series and np.isfinite(z) and z != 0, f"Bad sample {row}")
            series[key] = z
    return records


def rms(x, axis=None):
    return np.sqrt(np.mean(x ** 2, axis=axis))


def phase_check(p, reference, measured):
    """Refit alpha and beta using only the largest measured eta=0 cutoff per spin."""
    keys = sorted(reference, key=lambda key: key[1])
    x = np.array([lam for d, lam in keys], dtype=float)
    w = np.array([reference[key] for key in keys])
    last = 140 if p["geometry"] == "Euclidean" else 80
    np.testing.assert_array_equal(x, np.arange(2, last + 1))
    u = w / abs(w)
    # Squaring u removes sign flips. A weighted line fit seeds the sine residual.
    b, a = np.polyfit(x, np.unwrap(np.angle(u ** 2)) / 2, 1, w=x)

    def residual(q):
        return x * (u * np.exp(-1j * (q[0] + q[1] * x))).imag

    fit = least_squares(residual, [a, b])
    require(fit.success, "Phase calibration failed")
    a, b = fit.x
    a = (a + np.pi / 2) % np.pi - np.pi / 2

    def roughness(beta):
        f = (x ** 12 * w * np.exp(-1j * (a + beta * x))).real
        return np.linalg.norm(np.diff(f)) / np.linalg.norm(f)

    b = min(b % np.pi, b % np.pi + np.pi, key=roughness)
    frozen = p["alpha"], p["beta"]
    np.testing.assert_allclose([a, b], frozen, rtol=0, atol=2e-12)
    # Keep the paper's stored fit for reproducible digits across optimizers.
    r_phi = np.linalg.norm(residual(frozen)) / np.linalg.norm(x)
    require(len(measured) == p["shifted_count"], "Incomplete shifted measurements")
    z = {(d, lam): lam ** 12 * v * np.exp(-1j * (frozen[0] + lam * frozen[1]))
         for (d, lam), v in measured.items()}
    leakage = rms(np.array([v.imag / abs(v) for v in z.values()]))
    require(leakage < 7.4e-7, "Shifted-map imaginary component exceeds section 8 bound")
    stats = dict(r_phi=float(r_phi), shifted_rms_imag_fraction=float(leakage),
                 phase_refit_max_abs_error=float(np.max(np.abs(np.array([a, b]) - frozen))))
    return {k: v.real for k, v in z.items()}, stats


def frequency(p):
    euclidean = p["geometry"] == "Euclidean"
    thin, thick = math.acosh(5 / math.sqrt(22)), math.acosh(13 / 11)
    omega = 5 * math.acos(-0.25) if euclidean else p["gamma"] * (20 * thin - 12 * thick)
    chi = 0 if euclidean else p["gamma"] * (4 * thin - 6 * thick)
    np.testing.assert_allclose([p["omega_physical"], p["eta1"]["delta"] - p["eta0"]["delta"]],
                               [omega, chi], atol=1e-12, rtol=0)
    return p["omega_physical"] - (3 * math.pi if euclidean else 0)


def theory(p, x):
    """Columns are strict LO and cumulative NLO, NNLO for the shifted map."""
    c = p["eta1"]
    wave = p["A"] * np.exp(1j * (frequency(p) * x + c["delta"]))
    if p["geometry"] == "Euclidean":
        dimensions = (1 + 1 / x) ** 10
    else:
        dimensions = (1 + 1 / (10 * x)) ** 4 * (1 + 1 / (4 * x)) ** 6
    nlo = 1 + complex(*c["kappa1"]) / x
    nnlo = nlo + complex(*c["kappa2"]) / x ** 2
    return np.column_stack([wave.real, dimensions * (wave * nlo).real,
                            dimensions * (wave * nnlo).real])


def plot_data(folder, tag, p, display, f):
    """Use all knots to set PCHIP slopes, then export only the visible window."""
    start, end = display["lambda_min"], display["lambda_max"]
    x = np.arange(1, 1 + max(lam for d, lam in f))
    shown = (start <= x) & (x <= end)
    scale = 10 ** p["scale_power"]
    series = {f"dl{d}": [f[d, lam] for lam in x] for d in display["fixed_Dl"]}
    extra = {}
    if tag == "lorentzian-gamma2":
        brown = display["lorentzian_gamma2_brown"]
        dl = np.where(x < brown["transition_lambda"],
                      brown["lambda_lt_70_Dl"], brown["lambda_ge_70_Dl"])
        series["dlHigh"] = [f[d, lam] for d, lam in zip(dl, x)]
        extra["sourceDlHigh"] = dl[shown]
    y = scale * np.column_stack(list(series.values()))
    tx = np.linspace(start, end, 15 * (end - start) + 1)
    cx = np.linspace(start, end, 40 * (end - start) + 1)
    spline = PchipInterpolator(x, y, axis=0)
    np.testing.assert_allclose(spline(x[shown]), y[shown], rtol=0, atol=1e-13)

    def save(kind, columns, *arrays):
        np.savetxt(folder / f"{tag}-{kind}.dat", np.column_stack(arrays), fmt="%.16g",
                   header="lambda " + " ".join(columns), comments="")

    save("theory", ["LO", "NLO", "NNLO"], tx, scale * theory(p, tx))
    save("points", [*series, *extra], x[shown], y[shown], *extra.values())
    save("cubic", series, cx, spline(cx))


def discrepancies(tag, p, f, stats, fig8, rows):
    """Evaluate residuals exclusively at measured integer samples."""
    dl = 40 if tag == "lorentzian-gamma2" else 20

    def values(d, x):
        return np.array([f[d, lam] for lam in x])

    x = np.arange(75, 81)
    pred = theory(p, x)
    discrepancy = 100 * rms((values(dl, x)[:, None] - pred) / p["A"], axis=0)
    np.testing.assert_allclose(discrepancy, EXPECTED[tag], atol=0.0005, rtol=0)
    rows.append([tag, dl, 75, 80, *discrepancy])
    if tag == "euclidean-gamma2":
        change = rms(values(32, x) - values(20, x)) / p["A"]
        require(change < 1e-6, "Unexpected Euclidean cutoff change")
        stats["rms_20_to_32_over_A"] = float(change)
    if tag == "lorentzian-gamma2":
        nnlo20 = 100 * rms(values(20, x) - pred[:, 2]) / p["A"]
        ratio = rms(values(40, x) - values(36, x)) / rms(pred[:, 2] - pred[:, 1])
        require(round(nnlo20, 2) == 29.24 and round(ratio) == 19, "Lorentzian check failed")
        stats.update(nnlo_Dl20_percent=float(nnlo20), rms_36_to_40_over_nnlo_term=float(ratio))
    if p["geometry"] == "Euclidean":
        x = np.arange(21, 81)
        residuals = (values(20, x)[:, None] - theory(p, x)) / p["A"]
        blocks = residuals.reshape(6, 10, 3)
        markers = 100 * rms(blocks, axis=1)
        weighted = rms(blocks * x.reshape(6, 10, 1) ** np.arange(1, 4), axis=1)[2:]
        ratios = weighted.max(axis=0) / weighted.min(axis=0)
        require(np.all(ratios < 1.07), "Rescaled RMS spread exceeds section 8 bound")
        stats["rescaled_rms_max_over_min"] = ratios.tolist()
        mid = x.reshape(6, 10).mean(axis=1)
        for m, errors in zip(mid, markers):
            rows.append([tag, 20, int(m - 4.5), int(m + 4.5), *errors])
        gamma = tag.split("-")[1]
        for order, y in enumerate(markers.T, 1):
            guide = y[-1] * (mid[-1] / mid[0]) ** order
            line = f"({mid[0]},{guide:.8f}) ({mid[-1]},{y[-1]:.8f})"
            points = " ".join(f"({m},{v:.8f})" for m, v in zip(mid, y))
            fig8 = fig8.replace(f"@@{gamma}-line-{order}@@", line)
            fig8 = fig8.replace(f"@@{gamma}-points-{order}@@", points)
    return dl, discrepancy, fig8


def write_tables(out, cases):
    def tabular(name, columns, headings, rows):
        lines = [r"\begin{tabular}{" + columns + "}", r"\toprule", headings + r" \\",
                 r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
        (out / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def row(*cells):
        return " & ".join(cells) + r" \\"

    def coefficient(pair):
        return r"$%.8f%+.8f\ii$" % tuple(pair)

    t9, t11, t12, phase = [], [], [], []
    for p, stats, dl, errors in cases:
        g = f"{p['gamma']:g}"
        label = p["geometry"] if g == "1.2" else ""
        if label == "Lorentzian":
            t9.append(r"\addlinespace[2pt]")
        t9.append(row(label, "$%s$" % g, "$%d$" % dl,
                      *("$%.3f" % v + r"\%$" for v in errors)))
        angles = []
        for eta in (0, 1):
            c = p[f"eta{eta}"]
            t11.append(row(label if eta == 0 else "", g, str(eta),
                           coefficient(c["kappa1"]), coefficient(c["kappa2"])))
            angles.append("$0$" if abs(c["delta"]) < 4e-15 else "$%.12f$" % c["delta"])
        mantissa, exponent = f"{p['A']:.11e}".split("e")
        amp = "$" + mantissa + r"\times10^{" + str(int(exponent)) + "}$"
        t12.append(row(label, g, amp, "$%.12f$" % frequency(p), *angles))
        phase.append(row(label, "$%s$" % g, "$%.9f$" % (1e7 * p["alpha"]),
                         "$%.15f$" % p["beta"], "$%.3f$" % (1e7 * stats["r_phi"])))
    tabular("table-09", "@{}lccrrr@{}", r"Geometry & $\gamma$ & $\Dl$ & LO & LO + NLO & LO + NLO + NNLO", t9)
    tabular("table-11", "lrrll", r"Boundary & $\gamma$ & $\eta$ & $\kappa_1$ & $\kappa_2$", t11)
    tabular("table-12", "lrrrrr", r"Boundary & $\gamma$ & $\mathcal A$ & $\omega$ & $\delta_0$ & $\delta_1$", t12)
    tabular("phase", "lrrrr", r"Geometry & $\gamma$ & $10^7\alpha$ & $\beta$ & $10^7 r_\phi$", phase)


def main(out):
    meta = json.loads((HERE / "parameters.json").read_text(encoding="utf-8"))
    records = read_amplitudes()
    folder = out / "data" / "asymptotics"
    folder.mkdir(parents=True, exist_ok=True)
    fig8 = (HERE / "rms.tex.in").read_text(encoding="utf-8")
    cases, rows, checks = [], [], {}
    for tag in EXPECTED:
        p = meta["cases"][tag]
        f, stats = phase_check(p, *records[tag])
        plot_data(folder, tag, p, meta["figure_07"], f)
        dl, errors, fig8 = discrepancies(tag, p, f, stats, fig8, rows)
        cases.append((p, stats, dl, errors))
        checks[tag] = stats
    require("@@" not in fig8, "Incomplete Figure 8")
    write_tables(out, cases)
    (out / "figure-07.tex").write_bytes((HERE / "amplitudes.tex").read_bytes())
    (out / "figure-08.tex").write_text(fig8, encoding="utf-8")
    with (folder / "rms.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["case", "Dl", "first", "last", "LO_pct", "through_NLO_pct", "through_NNLO_pct"])
        writer.writerows(rows)
    (folder / "checks.json").write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Semiclassical checks passed for all four panels.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
