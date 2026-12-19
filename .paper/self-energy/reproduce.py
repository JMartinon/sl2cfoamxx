"""Rebuild the self-energy estimates, Table 10 and Figure 9 from the observations."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
K = np.array([12, 24, 36, 48])
DEPTHS = (64, 76, 88, 128)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def count_shell(k):
    """Count labelled assignments with max 2j = m, using symmetry of the six edges."""
    m = 2 * int(k)
    # Fix one edge at m, the opposite at t, and a second opposite pair at b,e.
    # Each of the remaining edges independently completes two admissible triples.
    b, e = np.ogrid[:m+1, :m+1]
    total = 0
    for t in range(m + 1):
        # A triple (u,v,x) couples to 1/2 iff u+v+x is odd and
        # |u-v|-1 <= x <= u+v+1, in doubled-spin units.
        parity = (1 + m + b) % 2
        valid = parity == (1 + t + e) % 2
        lo = np.maximum(0, np.maximum(m-b-1, abs(t-e)-1))
        lo += (parity-lo) % 2
        hi = np.minimum(m, t+e+1)
        n = valid * np.maximum(0, 1 + (hi-lo)//2)
        hit = (valid & (hi == m) & (parity == m % 2)).astype(int)
        # An assignment with r maximal edges has r possible distinguished edges.
        # Sum 6/r per assignment using the integer scale lcm(1,...,6)=60.
        fixed = 1 + int(t == m) + (b == m) + (e == m)
        for i, u in enumerate((n-hit, hit)):
            for j, v in enumerate((n-hit, hit)):
                total += int(np.sum(u * v.T * (60 // (fixed+i+j))))
    check(total % 10 == 0, "Non-integral shell count")
    return total // 10


def draw(ids, size, seed):
    """Fisher-Yates with the two recorded streams for the continuation samples."""
    def numbers():
        if seed.isdigit():  # SplitMix64, uniform integers via rejection at the low end
            state, mask = int(seed), (1 << 64) - 1
            while True:
                state = (state + 0x9E3779B97F4A7C15) & mask
                z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
                z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
                yield z ^ (z >> 31)
        else:  # separate draw for the omitted group
            counter = 0
            while True:
                digest = hashlib.sha256(f"{seed}|{counter}".encode()).digest()
                counter += 1
                yield int.from_bytes(digest, "big")

    order = sorted(ids)
    stream = numbers()
    for n in range(len(order), 1, -1):
        while True:
            z = next(stream)
            if seed.isdigit():
                accept = z >= (1 << 64) % n
            else:
                accept = z < ((1 << 256) // n) * n
            if accept:
                break
        j = z % n
        order[n-1], order[j] = order[j], order[n-1]
    return set(order[:size])


def screen_spins(k, sampling):
    """Replay uniform sampling from the labelled shell, rejecting invalid tuples."""
    m = 2*int(k)
    # Group all raw tuples by the position of the first maximal spin.
    sizes = [m**i * (m+1)**(5-i) for i in range(6)]
    edges = np.cumsum([0]+sizes)
    width = int(edges[-1])
    n = sampling["proposals"]
    # Vectorized SplitMix64. Use modulo only after the rejection threshold.
    counter = np.arange(1, n+65, dtype=np.uint64)
    z = np.uint64(sampling["screen_seed"]) + counter*np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30))*np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27))*np.uint64(0x94D049BB133111EB)
    z ^= z >> 31
    index = (z[z >= (1 << 64) % width][:n] % width).astype(np.int64)
    check(len(index) == n, "Insufficient screening proposals")
    first = np.searchsorted(edges[1:], index, side="right")
    index -= edges[first]
    spins = np.empty((6, n), dtype=np.int16)
    for j in range(6):
        base = np.where(first > j, m, m+1)
        spins[j] = np.where(first == j, m, index % base)
        index //= np.where(first == j, 1, base)
    mask = admissible(*spins)
    return np.unique(spins[:, mask].T, axis=0)


def admissible(a, b, c, d, e, f):
    valid = True
    for u, v, w in [(a,b,c), (a,d,e), (b,d,f), (c,e,f)]:
        total = u+v+w
        valid = valid & (total % 2 == 1) & (2*np.maximum(np.maximum(u, v), w) <= total+1)
    return valid


def replay_screens(design, rows):
    """Recreate D=8 ranking and draws into D=64, checking the deep sample IDs."""
    with gzip.open(HERE / "screen.csv.gz", "rt", newline="") as f:
        reader = csv.reader(f)
        names = next(reader)
        columns = dict(zip(names, zip(*reader)))
    for k, spec in design.items():
        for name, sampling in spec.get("screen", {}).items():
            spins = screen_spins(k, sampling)
            scores = np.array([float(x) if x else np.nan for x in columns[name]])
            check(len(spins) == len(scores) == spec["screen_size"], name)
            groups = {}
            for row in rows[name]:
                i = int(row.name.removeprefix(name + "_s"))
                check(np.array_equal(spins[i], row.spin), row.name)
                if np.isnan(scores[i]):
                    scores[i] = row.y[8]
                check(math.isclose(scores[i], row.y[8], rel_tol=3e-12), row.name)
                groups[i] = row.groups[0]
            check(np.all(np.isfinite(scores) & (scores >= 0)), name)
            # Ties are resolved by ascending screen index in both rankings.
            ids = np.argsort(scores, kind="stable")
            top = set(np.argsort(-scores, kind="stable")[:spec["strata"]["sure"][0]])
            expected = {i: "sure" for i in top}
            for h, seed in enumerate(sampling["audit_seeds"]):
                a, b = (0, 4096, 7372, 8192)[h:h+2]
                members = set(ids[a:b]) - top
                size, n = spec["strata"][str(h)]
                check(len(members) == size, name)
                expected.update({i: str(h) for i in draw(members, n, seed)})
            check(groups == expected, f"D=64 draw mismatch for {name}")


def lower_draw(N, n, seed, domain):
    """Floyd's algorithm for distinct zero-based residual census ordinals."""
    key = hashlib.sha256(b"EPRL_D40_SRSWOR_V1\0"+bytes.fromhex(seed)+domain.encode()).digest()
    selected, counter = set(), 0
    for j in range(N-n, N):
        while True:
            word = hashlib.sha256(key+counter.to_bytes(16, "big")).digest()
            counter += 1
            value = int.from_bytes(word, "big")
            if value < ((1 << 256)//(j+1))*(j+1):
                break
        t = value % (j+1)
        selected.add(j if t in selected else t)
    return sorted(selected)


def replay_lower(k, spec, frame, seed):
    """Check the observed classes, residual sample ordinals and census total."""
    # Eight permutations preserve the boundary pairing {2,3}|{4,5}.
    group = ["012345", "021435", "034125", "043215",
             "513240", "531420", "524130", "542310"]
    scores = {}
    core = []
    for r in frame:
        orbit = {tuple(r.spin[int(i)] for i in p) for p in group}
        check(tuple(r.spin) == min(orbit) and len(orbit) == r.multiplicity, r.name)
        scores[r.name] = Fraction(r.norm0)*math.prod(j+1 for j in r.spin)
        if r.groups[0] == "core":
            core.append(scores[r.name]*r.multiplicity)
    peak, threshold = max(scores.values()), min(core)
    for label in spec["residual_totals"]:
        members = sorted((r for r in frame if r.groups[0] == label), key=lambda r: r.spin)
        N, n = spec["strata"][label]
        ordinals = lower_draw(N, n, seed, f"K{k}/{label}")
        check([r.ordinal for r in members] == ordinals, f"Invalid draw K{k}/{label}")
        for r in members:
            ratio = float(scores[r.name]/peak)
            band = int(ratio > 0) + sum(ratio >= cut for cut in (1e-6, 1e-4, 1e-2))
            check(label == f"H{band}" and scores[r.name]*r.multiplicity <= threshold, r.name)
    return float(sum(core) + sum(Fraction(v) for v in spec["residual_totals"].values()))


@dataclass
class Observation:
    name: str
    groups: list
    spin: list
    y: np.ndarray
    multiplicity: int
    norm0: float
    ordinal: int


def load_data():
    manifest = json.loads((HERE / "design.json").read_text())
    design = manifest["shells"]
    rows = defaultdict(list)
    with gzip.open(HERE / "contributions.csv.gz", "rt", newline="") as f:
        reader = csv.reader(f)
        fields = ["case", "cohort", "2j23", "2j24", "2j25", "2j34", "2j35", "2j45",
                  "multiplicity", "census_norm", "group64", "group76", "group88", "group128",
                  "ordinal"] + [f"Y{d}" for d in range(129)]
        check(next(reader) == fields, "Unexpected contribution columns")
        for row in reader:
            name, cohort = row[:2]
            spins = list(map(int, row[2:8]))
            k = max(spins) // 2
            spec = design[str(k)]
            check(max(spins) == 2*k and cohort in spec["continuation"] and
                  admissible(*spins), name)
            last = next((i for i, x in enumerate(row[15:]) if not x), 129)
            check(len(row) == len(fields) and not any(row[15+last:]), name)
            y = np.array(row[15:15+last], dtype=float)
            check(len(y)-1 in DEPTHS and np.all(np.isfinite(y) & (y >= 0)), name)
            rows[cohort].append(Observation(name, row[10:14], spins, y, int(row[8]),
                                            float(row[9] or 0), int(row[14] or -1)))
    check(set(rows) == {c for s in design.values() for c in s["continuation"]},
          "Unexpected cohorts")
    for k, spec in design.items():
        if "residual_totals" in spec:
            name, = spec["continuation"]
            spec["census_total"] = replay_lower(k, spec, rows[name], manifest["census_draw_seed"])
    replay_screens(design, rows)
    return design, rows


def prediction(row, end):
    """Frozen geometric control from the last two four-shell changes."""
    y = row.y
    if end == 128 or (end > 64 and row.groups[1] == "omitted"):
        return y
    a, b, c = y[end-8:end+1:4]
    q = (c-b)/(b-a) if b != a else math.nan
    if 0 < q < 1 and c >= b:
        tail = [c + (c-b)*q*(-math.expm1(math.log(q)*h/4))/(1-q)
                for h in range(1, 129-end)]
    else:
        tail = np.full(128-end, c)
    return np.r_[y[:end+1], tail]


def srs_pair_weight(N, n):
    """Coefficient of each unordered pair in the SRS sum variance estimate."""
    return N*(N-n)/(n*n*(n-1)) if n < N else 0.


def selection(frame, stage, groups):
    """Selection probabilities, joint probabilities and SRS pair coefficients."""
    selected = [r for r in frame if len(r.y) > DEPTHS[stage]]
    labels = np.array([r.groups[stage] for r in selected])
    check(set(labels) <= set(groups) | {"sure"}, "Unknown design stratum")
    p = np.ones(len(selected))
    A = np.zeros((len(p), len(p)))
    for name, (N, n, *seeds) in groups.items():
        idx = np.flatnonzero(labels == name)
        check(len(idx) == n and 2 <= n <= N, f"Wrong stratum size for {name}")
        if seeds:
            ids = [r.name for r in frame if r.groups[stage] == name]
            observed = {selected[i].name for i in idx}
            check(len(ids) == N and draw(ids, n, seeds[0]) == observed,
                  f"Draw mismatch at {DEPTHS[stage]}, {name}")
        p[idx] = n/N
        A[np.ix_(idx, idx)] = srs_pair_weight(N, n)
    np.fill_diagonal(A, 0.)
    joint = np.outer(p, p)
    for name, (N, n, *_) in groups.items():
        idx = np.flatnonzero(labels == name)
        joint[np.ix_(idx, idx)] = n*(n-1)/(N*(N-1))
    np.fill_diagonal(joint, p)
    return p, joint, A


def covariance(A, Z):
    """Sum A_ij (Z_i-Z_j)(Z_i-Z_j)^T over i<j, using a graph Laplacian."""
    return Z.T @ (A.sum(axis=1)[:, None]*Z - A @ Z)


def reduce_cohort(frame, spec, continuation, population, gradients=None):
    """Estimate all B(D), or project each row first for stable tail variances."""
    def project(matrix):
        if gradients is None:
            return matrix
        # Limit the dot products to nonzero entries of each gradient.
        columns = []
        for g in gradients:
            ix = np.flatnonzero(g)
            columns.append(matrix[:, ix].astype(np.longdouble) @ g[ix])
        return np.column_stack(columns).astype(float)

    predictions = np.array([prediction(r, 64) for r in frame])
    P = project(predictions)
    p, joint, A = selection(frame, 0, spec["strata"])
    C = np.zeros_like(P)
    strata = spec["strata"]
    if "census_total" in spec:
        # The D=0 census is exact. For D>0, estimate the residual to beta*Y0.
        C = np.array([np.full(129, float(spec["beta"])*r.norm0*r.multiplicity*
                              math.prod(j+1 for j in r.spin)) for r in frame])
        C[:, 0] = [r.y[0] for r in frame]
        weights = np.array([strata[r.groups[0]][0]/strata[r.groups[0]][1] for r in frame])
        base = float(spec["census_total"])*np.r_[1., np.full(64, float(spec["beta"]))]
        for i in sorted(range(len(frame)), key=lambda j: frame[j].name):
            base += weights[i]*(predictions[i, :65]-C[i, :65])
        C = project(C)
    else:
        # The first sample is a uniform screen of labelled configurations.
        # Lift its variance through the stratified second draw, then add the
        # conditional variance of that draw.
        n = spec["screen_size"]
        scale = population/n
        weights = np.array([population*strata[r.groups[0]][0]/(n*strata[r.groups[0]][1])
                            for r in frame])
        A = srs_pair_weight(population, n)/joint + scale**2*A
        np.fill_diagonal(A, 0.)
        base = scale*np.sum(predictions[:, :65]/p[:, None], axis=0)

    # Match the original accumulation order, anchoring predictions to B(64).
    tail = np.full(64, base[64])
    for weight, y in zip(weights, predictions):
        tail += weight*(y[65:]-y[64])
    mean = project(np.r_[base, tail][None, :])[0]
    V = covariance(A, P-C)
    # Each covariance term is a pair sum for b_i * P_i - C_i.
    forms = [(A, np.ones(len(frame)), C)]
    for stage, end in enumerate(DEPTHS[1:], 1):
        p, joint, A = selection(frame, stage, continuation[str(end)])
        ix = np.array([i for i, r in enumerate(frame) if len(r.y) > end])
        frame = [frame[i] for i in ix]
        Q = project(np.array([prediction(r, end) for r in frame]))
        old, weights = P[ix], weights[ix]
        mean += np.sum((weights/p)[:, None]*(Q-old), axis=0)

        # Correct every earlier pair sum by its observed change divided by
        # the pair inclusion probability, including retained–omitted pairs.
        lifted = []
        for matrix, b, offset in forms:
            matrix = matrix[np.ix_(ix, ix)]/joint
            b, offset = b[ix], offset[ix]
            V += covariance(matrix, b[:, None]*Q-offset)
            V -= covariance(matrix, b[:, None]*old-offset)
            lifted.append((matrix, b, offset))
        V += covariance(A, weights[:, None]*(Q-old))
        lifted.append((A, weights, weights[:, None]*old))
        forms, weights, P = lifted, weights/p, Q
    return mean, (V+V.T)/2


def levin(y, end=128):
    """Third-order u-transform, spacing four, and derivative w.r.t. five inputs."""
    d = np.arange(end-16, end+1, 4)
    z = y[d].astype(np.longdouble)
    x = d[1:]//4 + 1
    # The remainder estimate is x*delta z, giving coefficients proportional
    # to (-1)^j binom(3,j) x^2 / (x*delta z).
    w = np.array([1, -3, 3, -1])*x/np.diff(z)
    w /= w.sum()
    limit = z[-1] + w @ (z[1:]-z[-1])
    g = np.r_[0., w]
    shift = w * (z[1:]-limit)/np.diff(z)
    g[:-1] += shift
    g[1:] -= shift
    return limit, g, x, z


def forecast(y, end):
    """Fit (z-L)/(x*delta z) as a quadratic in 1/x and advance 10 grid steps."""
    limit, _, x, z = levin(y, end)
    X = np.vander(x[-1]/x, 3, increasing=True)
    target = (z[1:]-limit)/(x*np.diff(z))
    coeff = np.linalg.lstsq(X, target.astype(float), rcond=None)[0]
    value = z[-1]
    for t in range(x[-1]+1, x[-1]+11):
        f = t*np.polynomial.polynomial.polyval(x[-1]/t, coeff)
        value = limit + (value-limit)*f/(f-1)
    return float(value)


METHODS = ("Levin", "Aitken", "Richardson")


def extrapolate(y):
    """Aggregate extrapolants and analytic gradients with respect to B(D)."""
    G = np.zeros((3, 129), dtype=np.longdouble)
    L, G[0, 112::4], _, _ = levin(y)
    a, b, c = y[120::4]
    q = (c-b)/(b-a)
    check(0 < q < 1, "Invalid Aitken ratio")
    A = c + (c-b)*q/(1-q)
    G[1, 120::4] = np.array([q*q, -2*q, 1.])/(1-q)**2
    x = 129./np.arange(113, 130)
    G[2, 112:] = np.linalg.pinv(np.vander(x, 3, increasing=True))[0]
    R = G[2] @ y
    np.testing.assert_allclose(G.sum(axis=1), 1., atol=1e-8)
    return np.array([L, A, R], float), G


def score(alpha, y, se, with_log=False):
    """Profile out the amplitudes at a fixed exponent using exact half-steps."""
    log_ratio = -np.log1p(-0.5/K)
    increment = K**alpha * (-np.expm1(-alpha*log_ratio))
    X = np.column_stack((increment, log_ratio)) if with_log else increment[:, None]
    coef = np.linalg.lstsq(X/se[:, None], y/se, rcond=None)[0]
    residual = (y - X @ coef)/se
    return float(residual @ residual)


def fit(y, se):
    def objective(alpha):
        return score(alpha, y, se)

    best = minimize_scalar(objective, bounds=(0.04, 2.), method="bounded",
                           options={"xatol": 1e-12})
    check(best.success, "Power fit failed")

    def level(alpha):
        return objective(alpha) - best.fun - chi2.ppf(.95, 1)

    return dict(mean=y.tolist(), se=se.tolist(), alpha=float(best.x),
                conditional_95=[brentq(level, .04, best.x), brentq(level, best.x, 2.)],
                chi2_min=best.fun, chi2_at_one=objective(1.))


def analyze():
    design, rows = load_data()
    samples, means, covs, limits, errors = [], [], [], [], []
    for k in K:
        spec = design[str(k)]
        cohorts = spec["continuation"]
        N = count_shell(k)
        counts = [sum(len(r.y) > d for name in cohorts for r in rows[name]) for d in DEPTHS]
        samples.append([int(k), N, *counts])

        def pooled(gradients=None):
            reduced = [reduce_cohort(rows[name], spec, stage, N, gradients)
                       for name, stage in cohorts.items()]
            mean = sum((1/len(reduced))*u for u, _ in reduced)*1e6
            cov = np.sum([v for _, v in reduced], axis=0)*(1e12/len(reduced)**2)
            return mean, cov

        mean, cov = pooled()
        values, G = extrapolate(mean)
        # Project before forming the covariance. Subtracting nearly equal
        # entries of the full covariance loses digits for the Levin gradient.
        _, projected = pooled(G)
        se = np.sqrt(projected.diagonal())
        np.testing.assert_allclose(se, np.sqrt((G @ cov @ G.T).diagonal()), rtol=.003)
        means.append(mean)
        covs.append(cov)
        limits.append(values)
        errors.append(se)

    y, V = np.array(means), np.array(covs)
    se = np.sqrt(V.diagonal(axis1=1, axis2=2))
    fits = {name: fit(z, s) for name, z, s in zip(METHODS, np.array(limits).T,
                                                  np.array(errors).T)}
    return samples, y, se, V, fits


def summarize(samples, y, se, fits):
    def at(depth):
        return y[np.arange(len(K)), depth], se[np.arange(len(K)), depth]

    fixed, matched = at(128), at(8*K//3)
    ratios = np.array([at(i*K//12)[0]/at(2*K)[0] for i in range(12, 33)])
    forecasts = {d: [100*(forecast(v, d)/v[d+40]-1) for v in y] for d in range(48, 89, 4)}
    levin_inputs = tuple(np.array(fits["Levin"][key]) for key in ("mean", "se"))
    report = dict(
        units="B in multiples of 1e-6, uncertainties are sampling standard errors",
        sample_columns=["K", "labelled", "n64", "n76", "n88", "n128"], samples=samples,
        measured={key: dict(mean=z.tolist(), se=s.tolist())
                  for key, (z, s) in [("fixed128", fixed), ("matched", matched)]},
        growth_96_to_128_pct=(100*(fixed[0]/at(96)[0]-1)).tolist(),
        growth_2K_to_matched_pct=(100*(ratios[-1]-1)).tolist(),
        fixed_128_decline_pct=float(100*(1-fixed[0][-1]/fixed[0][0])),
        normalized_max_spread_pct=float(100*np.max(ratios.max(1)/ratios.min(1)-1)),
        matched_constant_chi2=score(1., *matched),
        forecasts_40_shells_error_pct=forecasts,
        max_abs_forecast_error_pct=float(np.abs(list(forecasts.values())).max()),
        extrapolations=fits,
        levin_tail_K48_pct=float(100*(levin_inputs[0][-1]/fixed[0][-1]-1)),
        log_chi2={str(a): score(a, *levin_inputs, with_log=True) for a in (.9, 1., 1.1)})
    return report, fixed, matched, levin_inputs


def verify(report):
    # Check published precision and a few unrounded reference points.
    check([s[:3]+s[-1:] for s in report["samples"]] ==
          [[12, 1265964, 888, 16], [24, 33238776, 1160, 22],
           [36, 235896804, 1152, 26], [48, 960725616, 2048, 34]], "Sample sizes")
    np.testing.assert_allclose(list(report["measured"]["matched"].values()),
                               [[3.523, 3.608, 3.514, 3.460], [.084, .103, .132, .128]],
                               atol=.0005, rtol=0)
    np.testing.assert_allclose(list(report["measured"]["fixed128"].values()),
                               [[5.2442003, 4.7774205, 4.0534401, 3.4603487],
                                [.1377623, .1360767, .1507755, .1276452]], atol=5e-8, rtol=0)
    fits = report["extrapolations"]
    np.testing.assert_allclose([fits[n]["alpha"] for n in METHODS] + fits["Levin"]["conditional_95"],
                               [.981, .921, 1.041, .912, 1.050], atol=.0005, rtol=0)
    np.testing.assert_allclose([report["matched_constant_chi2"], fits["Levin"]["chi2_at_one"],
                                *report["log_chi2"].values()],
                               [.88, .92, .20, .75, 1.69], atol=.005, rtol=0)
    growth = report["growth_2K_to_matched_pct"]
    fixed = report["growth_96_to_128_pct"]
    np.testing.assert_allclose([min(growth), max(growth), fixed[0], fixed[-1]],
                               [20.4, 20.8, 3.8, 20.8], rtol=0, atol=.05)
    check(round(report["fixed_128_decline_pct"]) == 34, "D=128 comparison")
    check(report["normalized_max_spread_pct"] < 2.1, "Truncation spread")
    check(report["max_abs_forecast_error_pct"] < .305, "Levin holdouts")
    check(round(report["levin_tail_K48_pct"], 1) == 55.8, "Levin tail")


def write_tex(out, samples, fixed, matched, levin_inputs):
    def thousands(n):
        return "$" + f"{n:,}".replace(",", r"\,") + "$" if n >= 1000 else str(n)

    lines = [r"\begin{tabular}{rrrrrr}", r"\toprule",
             r"$K$ & Labelled assignments & $n_{64}$ & $n_{128}$",
             r"    & $\Dl=8K/3$ & $10^6\,\widehat B_K(8K/3)$ \\", r"\midrule"]
    for (k, count, n64, _, _, n128), z, s in zip(samples, *matched):
        lines.append(f"{k} & {thousands(count)} & {thousands(n64)} & {n128} & {8*k//3} & "
                     rf"${z:.3f}\pm{s:.3f}$ \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "table-10.tex").write_text("\n".join(lines) + "\n")

    fig = (HERE / "figure-09.in.tex").read_text()
    for key, values in [("fixed", fixed), ("matched", matched)]:
        coords = [f"   ({k},{z:.7f}) +- (0,{s:.7f})" for k, z, s in zip(K, *values)]
        fig = fig.replace(f"@{key}@", "\n".join(coords))
    for key in ("power", "log"):
        coords = [f"   ({a:.4f},{score(a, *levin_inputs, with_log=key == 'log'):.6f})"
                  for a in np.linspace(.84, 1.16, 129)]
        fig = fig.replace(f"@{key}@", "\n".join(coords))
    (out / "figure-09.tex").write_text(fig)


def main(out):
    samples, y, se, V, fits = analyze()
    report, fixed, matched, levin_inputs = summarize(samples, y, se, fits)
    verify(report)
    out.mkdir(parents=True, exist_ok=True)
    write_tex(out, samples, fixed, matched, levin_inputs)
    data = out / "data" / "self-energy"
    data.mkdir(parents=True, exist_ok=True)
    (data / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(data / "estimates.npz", K=K, D=np.arange(129), B=y, covariance=V)
    print(f"Self-energy checks passed. Levin power {fits['Levin']['alpha']:.6f}, "
          f"maximum forecast error {report['max_abs_forecast_error_pct']:.6f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    main(parser.parse_args().output_dir)
