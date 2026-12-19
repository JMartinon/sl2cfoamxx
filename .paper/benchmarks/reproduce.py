"""Regenerate Figure 6 and Tables 5–8 from archived timing records."""
import csv
import math
import sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
OUTPUTS = {"fixed": "Fixed intertwiners", "full": "Full vertex tensor",
           "coherent": "Coherent amplitude"}


def rows(name):
    with (HERE / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def table(out, num, cols, header, body):
    lines = [r"\begin{tabular}{" + cols + "}", r"\toprule", header, r"\midrule"]
    for row in body:
        lines.append(row if isinstance(row, str) else " & ".join(row) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out / f"table-{num:02d}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def duration(seconds, stage=False):
    if seconds is None:
        return "---"
    scale, unit = (3600, "h") if seconds >= 3600 else (1, "s")
    if stage and seconds < 1:
        scale, unit = .001, "ms"
    if stage and unit == "h":
        # Preserve the draft's display precision, including the rounding
        # boundary at 17.8493 h. Calculations always use the supplied seconds.
        hours = Decimal(str(seconds)) / 3600
        via_hundredths = hours.quantize(Decimal(".01"), ROUND_HALF_UP)
        shown = via_hundredths.quantize(Decimal(".1"), ROUND_HALF_UP)
        if shown != hours.quantize(Decimal(".1"), ROUND_HALF_UP):
            print(f"Table 6: {seconds:.6f} s = {hours:.6f} h, displayed as {shown} h (two-stage rounding)")
        return "$" + str(shown) + r"\,\mathrm{h}$"
    return rf"${seconds / scale:.3g}\,\mathrm{{{unit}}}$"


def speedup(value):
    if value is None:
        return "---"
    n = int(float(format(value, ".1g" if value < 1000 else ".2g")))
    return "$" + f"{n:,}".replace(",", r"\,") + "$"


def workstation(out):
    grid = defaultdict(list)
    for r in rows("workstation.csv"):
        expected = {3, 7} if r["output"] == "full" else {7}
        for backend in ("cpu", "gpu"):
            if not r[backend + "_s"]:
                continue
            if int(r[backend + "_repeats"]) not in expected:
                raise ValueError("Unexpected workstation repeat count")
            options = r[backend + "_settings"].split()
            extra = 2 if r["output"] == "full" else int(backend == "gpu")
            if len(options) != 3 + extra:
                raise ValueError("Missing workload settings")
        ref = float(r["next_s"]) if r["next_s"] else math.nan
        ref += float(r["next_post_s"] or 0)
        cpu, gpu = float(r["cpu_s"]), float(r["gpu_s"] or "nan")
        j, dl = float(r["j"]), int(r["Dl"])
        grid[r["output"], r["sweep"]].append((j, dl, ref, cpu, gpu, dl + 1))
    # The reference full-tensor sweep stops at j=17.5. The coherent
    # point at j=18 has the two direct timings only.
    for key, last in (("fixed", 60), ("full", 35), ("coherent", 36)):
        spin = sorted((j, dl) for j, dl, *_ in grid[key, "spin"])
        levels = sorted((j, dl) for j, dl, *_ in grid[key, "dl"])
        if spin != [(i / 2, 5) for i in range(10, last + 1)]:
            raise ValueError(f"Incomplete {key} spin sweep")
        if levels != [(10, i) for i in range(5, 28 if key == "fixed" else 13)]:
            raise ValueError(f"Incomplete {key} truncation sweep")
    for (key, sweep), records in grid.items():
        for j, dl, ref, cpu, gpu, _ in records:
            missing_ref = (key, sweep, j) == ("coherent", "spin", 18)
            if math.isnan(ref) != missing_ref or math.isnan(gpu) != (key == "fixed"):
                raise ValueError(f"Unexpected missing timing for {key}, {j}, {dl}")
            if not math.isfinite(cpu) or min(cpu, ref, gpu) <= 0:
                raise ValueError("Invalid timing")
    data = out / "data"
    data.mkdir(exist_ok=True)
    body = []
    for key, label in OUTPUTS.items():
        for sweep in ("spin", "dl"):
            with (data / f"{key}-{sweep}.dat").open("w", encoding="ascii") as f:
                print("j dl next cpu gpu shells", file=f)
                for row in sorted(grid[key, sweep]):
                    print(*(f"{x:.12g}" for x in row), file=f)
        j, dl, ref, cpu, gpu, _ = max(grid[key, "dl"], key=lambda x: x[1])
        if j != 10 or dl != (27 if key == "fixed" else 12):
            raise ValueError("Unexpected workstation sweep endpoint")
        gpu = None if math.isnan(gpu) else gpu
        body.append([label, str(dl), duration(ref), duration(cpu), duration(gpu),
                     speedup(ref / cpu), speedup(ref / gpu if gpu else None)])
    table(out, 5, "lrrrrrr", r""" & & \multicolumn{3}{c}{Computation time} & \multicolumn{2}{c}{Speedup}\\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}
Output & $\Dl$ & \nextfoam & \shortstack{\foam\\CPU} & \shortstack{\foam\\V100} & CPU & V100\\""", body)

    stages = {(r["output"], r["implementation"]): r for r in rows("stages.csv")}
    body = []
    for key, label in OUTPUTS.items():
        if body:
            body.append(r"\addlinespace")
        for impl in ("next", "cpu"):
            base = stages["full" if key == "coherent" and impl == "next" else key, impl]
            assembly = float(base["assembly_s"]) + float(stages[key, impl]["projection_s"] or 0)
            left = ([label, str(max(x[1] for x in grid[key, "dl"])), r"\nextfoam"]
                    if impl == "next" else ["", "", r"\foam\ CPU"])
            body.append(left + [duration(float(x), True)
                                for x in (base["sixj_s"], base["boosters_s"], assembly)])
    table(out, 6, "lr lrrr", r"Output & $\Dl$ & Library & $6j$ tensors & $B_4$ tensors & Contraction\\", body)


def orders(out):
    groups = defaultdict(dict)
    for r in rows("orders.csv"):
        k = int(r["j"]), int(r["Dl"]), r["method"]
        groups[k][int(r["repeat"])] = (float(r["total_s"]), float(r["peak_GiB"]),
                                       complex(float(r["re"]), float(r["im"])))
    if len(groups) != 36 or any(len(g) != 3 for g in groups.values()):
        raise ValueError("Incomplete paired contraction grid")
    worst = 0
    ratios = {}
    for j in (5, 10, 15):
        for dl in (2, 4, 6, 8):
            base, sep, reuse = (groups[j, dl, key] for key in ("full", "separate", "reuse"))
            for i, (_, _, ref) in base.items():
                worst = max(worst, *(abs(d[i][2] - ref) / abs(ref) for d in (sep, reuse)))
            ratio = median(sep[i][0] / reuse[i][0] for i in base)
            ratios[j, dl] = ratio
            if (ratio < 1) != (dl == 2):
                raise ValueError("Unexpected ordering of the direct contractions")
    if f"{worst:.2e}" != "8.83e-16" or round(ratios[15, 8], 1) != 39.7:
        raise ValueError(f"Paired check failed: {worst}, {ratios[15, 8]}")
    body = []
    for method, label, digits in (("full", "Full tensor, then projection", 1),
                                   ("separate", "Direct, separate configurations", 2),
                                   ("reuse", "Direct, with reuse", 4)):
        times, peak, _ = zip(*groups[15, 8, method].values())
        center = median(times)
        mad = median(abs(t - center) for t in times)
        val = f"{center:,.{digits}f}".replace(",", r"\,")
        body.append([label, rf"${val}\pm{mad:.{digits}f}$", f"${median(peak):.3f}$"])
    table(out, 7, "@{}lrr@{}", r"CPU calculation & Total time (s) & Peak memory (GiB)\\", body)


def athene(out):
    grid = defaultdict(dict)
    for r in rows("athene.csv"):
        key = r["output"], r["sweep"], int(r["j"]), int(r["Dl"])
        grid[key][r["backend"]] = median(map(float, r["samples_s"].split()))
    if len(grid) != 15 or any(len(pair) != 2 or min(pair.values()) <= 5 for pair in grid.values()):
        raise ValueError("Incomplete Athene pairs")
    body = []
    for kind, label in (("full", "Full tensor"), ("coherent", "Coherent amplitude")):
        for sweep in ("spin", "dl"):
            k = max(k for k in grid if k[:2] == (kind, sweep))
            cpu, gpu = grid[k]["cpu"], grid[k]["gpu"]
            body.append([label, str(k[2]), str(k[3]), f"{cpu:.1f}", f"{gpu:.2f}",
                         rf"${cpu / gpu:.2f}\times$"])
    table(out, 8, "lrrrrr", r"Output & $j$ & $\Dl$ & CPU (s) & Two A100s (s) & Speedup \\", body)


if __name__ == "__main__":
    target = Path(sys.argv[1])
    target.mkdir(parents=True, exist_ok=True)
    workstation(target)
    orders(target)
    athene(target)
