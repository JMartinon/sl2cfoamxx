"""Check the cancellation data and typeset the archived component summaries."""
import csv
import math
import shutil
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def check_data(name, count, columns, out):
    path = HERE / name
    lines = path.read_text(encoding="ascii").splitlines()
    if lines[0].split() != columns.split() or len(lines) != count + 1:
        raise ValueError(f"Unexpected {name} grid")
    rows = [tuple(map(float, line.split())) for line in lines[1:]]
    if any(len(r) != len(columns.split()) or not all(math.isfinite(v) and v > 0 for v in r) for r in rows):
        raise ValueError(f"Invalid {name} row")
    shutil.copyfile(path, out / name)
    return rows


def reproduce(out):
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    cases = check_data("benchmark-accuracy.dat", 664, "condition relative", data)
    near = check_data("benchmark-cancellation.dat", 16,
                      "rank condition relative nextcondition nextrelative shell", data)
    if [row[0] for row in near] != list(range(1, 17)):
        raise ValueError("Missing or unordered near-zero cases")
    large = [(k, r) for k, r in cases if r > 1e-11]
    if len(large) != 2 or any(k <= 40000 or r/k >= 2.5e-15 for k, r in large):
        raise ValueError("Cancellation check failed")
    if max(r[2] / r[5] for r in near) >= 2.84e-12:
        raise ValueError("Next-shell comparison failed")
    print(f"Figure 5 archive: median relative error {median(r for _, r in cases):.3g}, "
          f"maximum {max(r for _, r in cases):.3g}")
    labels = {
        "booster_relative": (r"Boosters with $|\widehat B^{\rm ref}_{ik}|>10^{-12}L_B$", "Relative"),
        "booster_absolute": (r"Boosters with $|\widehat B^{\rm ref}_{ik}|\leq10^{-12}L_B$", "Absolute"),
        "sixj_weighted": ("$6j$ symbols", r"Absolute, weighted by $\sqrt{d_q d_c}$"),
        "fifteenj_weighted": ("Weighted $15j$ symbols", "Absolute"),
    }
    with (HERE / "stages.csv").open(newline="", encoding="ascii") as stream:
        rows = list(csv.DictReader(stream))
    if [r["component"] for r in rows] != list(labels):
        raise ValueError("Incomplete component tests")
    tex = [r"\begin{tabular}{@{}lrlr@{}}", r"\toprule",
           r"Quantity & Cases & Error measure & Maximum \\", r"\midrule"]
    for r in rows:
        name, metric = labels[r["component"]]
        count = f"{int(r['cases']):,}".replace(",", r"\,")
        m, e = r["maximum"].split("e")
        tex.append(rf"{name} & $" + count + rf"$ & {metric} & $" + m + rf"\times10^{{{e}}}$ \\")
    tex.extend([r"\bottomrule", r"\end{tabular}"])
    (out / "table-04.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


if __name__ == "__main__":
    reproduce(Path(sys.argv[1]))
