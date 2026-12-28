#!/usr/bin/env python3
"""HCCBC with adaptive consensus: full pipeline and runtime/memory benchmark for the Raspberry Pi 5.

What it does
  1. Feature extraction: for each day folder (YYYY-MM-DD), selects the images in a fixed clock
     window (default 13:10-13:40), resamples them evenly to 31 images, and computes the
     whole-frame mean red intensity (DN) of each image -> one 31-value vector per day.
  2. Runs the five approaches of the manuscript on the daily vectors:
       uncalibrated, vanilla FedAvg, single-anchor FedCal analogue,
       HCCBC with the fixed cut-off (1.5), HCCBC with adaptive consensus
       (Ridler-Calvard cut-off iterated from 1.5), plus the online sequence of adaptive
       consensus (one round per added day, restarting from 1.5 every round).
     HCCBC is run with two tree implementations: "scipy" (compiled, vectorised) and
     "lance_williams" (explicit Lance-Williams recurrence for Ward's linkage, Eq. 1).
  3. Benchmarks each approach in its own fresh Python process: wall-clock time (median and
     interquartile range over many repeats), memory allocated by the approach (tracemalloc
     peak) and the process's peak resident memory (VmHWM).
  4. Benchmarks feature extraction (decode + mean red) per image, also in its own process.

Image files are expected as  <root>/<YYYY-MM-DD>/.../img_YYYYMMDD_HHMMSS.jpg

Usage on the Raspberry Pi 5
  python3 hccbc_pi.py /path/to/Filter_exp2 --start 2025-08-18 --end 2025-08-29 \
          --exclude 2025-08-23 2025-08-24 --out hccbc_pi_results
  # algorithm only, from a features CSV written by an earlier run:
  python3 hccbc_pi.py --features hccbc_pi_results/daily_features.csv --out hccbc_pi_results

Before timing: close other programs, keep the Pi cool, and preferably set the CPU governor
to performance:  echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

Needs: Python 3.8+, numpy, scipy, pillow.
"""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time as _time
import tracemalloc
from datetime import datetime, time, timedelta
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
STAMP_RE = re.compile(r"(\d{8})_(\d{6})")          # img_20250818_131048.jpg
TAU0 = 1.5                                           # fixed cut-off of the original design
APPROACHES = ["uncalibrated", "fedavg", "single_fedcal", "hccbc_fixed", "hccbc_adaptive", "hccbc_online"]
HCCBC = {"hccbc_fixed", "hccbc_adaptive", "hccbc_online"}


# ----------------------------------------------------------------------------- features
def frame_time(path):
    m = STAMP_RE.search(path.stem)
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S") if m else None


def mean_red(path, work_size):
    """Whole-frame mean red (DN). With work_size, the JPEG is decoded at reduced scale and resized,
    as in the manuscript (320 x 240); with None, the full-resolution image is used."""
    from PIL import Image
    with Image.open(path) as im:
        if work_size:
            im.draft("RGB", work_size)
            im = im.convert("RGB").resize(work_size)
        else:
            im = im.convert("RGB")
        return float(np.asarray(im)[..., 0].mean())


def find_days(roots, start, end, exclude):
    days = {}
    for root in roots:
        found = sorted(p for p in Path(root).rglob("*") if p.is_dir() and DAY_RE.search(p.name))
        found = [p for p in found if not any(q in p.parents for q in found)]
        for p in found:
            d = DAY_RE.search(p.name).group()
            if (start and d < start) or (end and d > end) or d in exclude:
                continue
            days[d] = sorted(f for f in p.rglob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return dict(sorted(days.items()))


def select_window(files, w0, w1, shift, n_images):
    """Images in the clock window (shifted for a day whose clock is off), resampled evenly to n_images.
    Returns (selected paths, indices into them for each of the n_images positions, interpolate flag)."""
    lo = (datetime.combine(datetime.min, w0) + shift).time()
    hi = (datetime.combine(datetime.min, w1) + shift).time()
    stamped = sorted((t, f) for t, f in ((frame_time(f), f) for f in files) if t is not None)
    win = [f for t, f in stamped if lo <= t.time() <= hi]
    if len(win) >= n_images:
        idx = np.linspace(0, len(win) - 1, n_images).round().astype(int)
        return [win[i] for i in idx], False
    return win, True


def day_vector(values, n_images, interpolate):
    v = np.asarray(values, float)
    if not interpolate:
        return v
    return np.interp(np.linspace(0, len(v) - 1, n_images), np.arange(len(v)), v)


# ----------------------------------------------------------------------------- HCCBC core
def standardise(X):
    """z-scores across days at each time index (population SD; constant columns left at 0)."""
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - X.mean(axis=0)) / sd


def ward_lance_williams(S):
    """Ward's linkage by the Lance-Williams recurrence (Eq. 1), on squared Euclidean distances:
    d2(UV, W) = [(nU + nW) d2(U, W) + (nV + nW) d2(V, W) - nW d2(U, V)] / (nU + nV + nW).
    Returns a SciPy-style linkage matrix (merge heights are Euclidean, as in scipy)."""
    n = len(S)
    sq = (S * S).sum(axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * S @ S.T, 0.0)
    np.fill_diagonal(D2, np.inf)
    size = np.ones(n)
    label = np.arange(n)
    active = np.ones(n, bool)
    Z = np.empty((n - 1, 4))
    for step in range(n - 1):
        idx = np.flatnonzero(active)
        sub = D2[np.ix_(idx, idx)]
        a, b = np.unravel_index(np.argmin(sub), sub.shape)
        i, j = sorted((idx[a], idx[b]))
        dij = D2[i, j]
        lo_lab, hi_lab = sorted((label[i], label[j]))
        Z[step] = (lo_lab, hi_lab, np.sqrt(dij), size[i] + size[j])
        k = idx[(idx != i) & (idx != j)]
        D2[i, k] = ((size[i] + size[k]) * D2[i, k] + (size[j] + size[k]) * D2[j, k] - size[k] * dij) \
                   / (size[i] + size[j] + size[k])
        D2[k, i] = D2[i, k]
        size[i] += size[j]
        label[i] = n + step
        active[j] = False
        D2[j, :] = np.inf
        D2[:, j] = np.inf
    return Z


def build_tree(S, impl):
    return linkage(S, method="ward") if impl == "scipy" else ward_lance_williams(S)


def converge_threshold(h, tau0=TAU0, tol=1e-6, max_iter=100):
    """Ridler-Calvard iteration on merge heights (Eq. 2), started from tau0."""
    tau = float(tau0)
    for _ in range(max_iter):
        lo, hi = h[h <= tau], h[h > tau]
        if lo.size == 0 or hi.size == 0:
            break
        new = 0.5 * (lo.mean() + hi.mean())
        if abs(new - tau) < tol:
            return new
        tau = new
    return tau


def reference(X, ids):
    """Largest cluster; a tie goes to the cluster with the lowest mean within-day SD."""
    labs, counts = np.unique(ids, return_counts=True)
    top = labs[counts == counts.max()]
    ref_c = min(top, key=lambda c: X[ids == c].std(axis=1).mean())
    return ref_c, X[ids == ref_c].mean(axis=0)


def hccbc(X, impl="scipy", adaptive=True, tau0=TAU0):
    S = standardise(X)
    Z = build_tree(S, impl)
    tau = converge_threshold(Z[:, 2], tau0) if adaptive else tau0
    ids = fcluster(Z, tau, "distance")
    ref_c, R = reference(X, ids)
    beta = (R - X).mean(axis=1)                                     # Eq. 4
    return {"ids": ids, "tau": tau, "ref": ref_c, "beta": beta, "corrected": X + beta[:, None], "S": S}


def hccbc_online(X, impl="scipy"):
    """Adaptive consensus as days arrive: one full run per round (days 1..r), restarting from 1.5."""
    return [hccbc(X[:r], impl, adaptive=True) for r in range(2, len(X) + 1)]


def fedavg(X):
    beta = (X.mean(axis=0) - X).mean(axis=1)
    return {"beta": beta, "corrected": np.repeat(X.mean(axis=0)[None, :], len(X), axis=0)}


def single_fedcal(X, anchor=0):
    beta = (X[anchor] - X).mean(axis=1)
    return {"beta": beta, "corrected": X + beta[:, None]}


def uncalibrated(X):
    return {"beta": np.zeros(len(X)), "corrected": X.copy()}


def silhouette(S, ids):
    """Mean silhouette width (singletons count 0, as in scikit-learn); NaN if k < 2 or k = n."""
    k = len(np.unique(ids))
    if k < 2 or k >= len(ids):
        return float("nan")
    D = np.sqrt(np.maximum(((S[:, None, :] - S[None, :, :]) ** 2).sum(-1), 0))
    s = np.zeros(len(ids))
    for i in range(len(ids)):
        own = ids == ids[i]
        if own.sum() == 1:
            continue
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, ids == c].mean() for c in np.unique(ids) if c != ids[i])
        s[i] = (b - a) / max(a, b)
    return float(s.mean())


def run_approach(name, X, impl, anchor):
    if name == "uncalibrated":
        return uncalibrated(X)
    if name == "fedavg":
        return fedavg(X)
    if name == "single_fedcal":
        return single_fedcal(X, anchor)
    if name == "hccbc_fixed":
        return hccbc(X, impl, adaptive=False)
    if name == "hccbc_adaptive":
        return hccbc(X, impl, adaptive=True)
    if name == "hccbc_online":
        return hccbc_online(X, impl)
    raise ValueError(name)


# ----------------------------------------------------------------------------- memory helpers
def proc_kb(field):
    """VmRSS or VmHWM of this process in KB (Linux); falls back to ru_maxrss elsewhere."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except OSError:
        pass
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r // 1024 if sys.platform == "darwin" else r


# ----------------------------------------------------------------------------- child processes
def child_algorithm(name, impl, features, repeats, warmup, anchor):
    X = np.load(features)
    rss0, hwm0 = proc_kb("VmRSS"), proc_kb("VmHWM")
    run_approach(name, X, impl, anchor)                      # first call (imports, caches)
    tracemalloc.start()
    run_approach(name, X, impl, anchor)
    tm_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    for _ in range(warmup):
        run_approach(name, X, impl, anchor)
    t = np.empty(repeats)
    for r in range(repeats):
        t0 = _time.perf_counter_ns()
        run_approach(name, X, impl, anchor)
        t[r] = (_time.perf_counter_ns() - t0) / 1e6
    hwm1 = proc_kb("VmHWM")
    return {"approach": name, "impl": impl if name in HCCBC else "-", "repeats": repeats,
            "median_ms": float(np.median(t)), "p25_ms": float(np.percentile(t, 25)),
            "p75_ms": float(np.percentile(t, 75)), "min_ms": float(t.min()),
            "tracemalloc_peak_kb": tm_peak / 1024, "rss_baseline_kb": rss0,
            "process_peak_rss_kb": hwm1, "rss_increase_kb": max(0, hwm1 - hwm0)}


def child_extract(paths_file, work_size, warmup):
    paths = [Path(p) for p in json.loads(Path(paths_file).read_text())]
    rss0, hwm0 = proc_kb("VmRSS"), proc_kb("VmHWM")
    for p in paths[:warmup]:
        mean_red(p, work_size)
    t = np.empty(len(paths))
    for k, p in enumerate(paths):
        t0 = _time.perf_counter_ns()
        mean_red(p, work_size)
        t[k] = (_time.perf_counter_ns() - t0) / 1e6
    hwm1 = proc_kb("VmHWM")
    return {"images": len(paths), "median_ms_per_image": float(np.median(t)),
            "p25_ms": float(np.percentile(t, 25)), "p75_ms": float(np.percentile(t, 75)),
            "total_ms": float(t.sum()), "rss_baseline_kb": rss0, "process_peak_rss_kb": hwm1,
            "rss_increase_kb": max(0, hwm1 - hwm0)}


def spawn(args, threads):
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = str(threads)
    out = subprocess.run([sys.executable, os.path.abspath(__file__), "--child-mode"] + args,
                         capture_output=True, text=True, env=env, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


# ----------------------------------------------------------------------------- reporting
def system_info(threads):
    def read(p):
        try:
            return Path(p).read_text().strip().strip("\x00")
        except OSError:
            return None
    import scipy
    cpu = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "hardware")):
                cpu = line.split(":", 1)[1].strip()
    except OSError:
        pass
    mem = None
    try:
        mem = int(Path("/proc/meminfo").read_text().split()[1])
    except (OSError, ValueError, IndexError):
        pass
    try:
        import PIL
        pil = PIL.__version__
    except ImportError:
        pil = None
    return {"date": datetime.now().isoformat(timespec="seconds"), "device": read("/proc/device-tree/model"),
            "cpu": cpu, "cores": os.cpu_count(), "memory_total_kb": mem, "os": platform.platform(),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pillow": pil, "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            "cpu_temp_c": (int(read("/sys/class/thermal/thermal_zone0/temp")) / 1000
                           if read("/sys/class/thermal/thermal_zone0/temp") else None),
            "blas_threads": threads}


def write_csv(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(("%.4f" % v) if isinstance(v, float) else str(v) for v in (r[k] for k in keys)) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="*", help="folder(s) holding the YYYY-MM-DD day folders")
    ap.add_argument("--features", help="CSV of daily vectors (day,v1..vN) instead of images")
    ap.add_argument("--start"), ap.add_argument("--end")
    ap.add_argument("--exclude", nargs="*", default=["2025-08-23", "2025-08-24"],
                    help="days left out (default: 23 Aug clock error, 24 Aug outage)")
    ap.add_argument("--window", nargs=2, default=["13:10", "13:40"], metavar=("FROM", "TO"))
    ap.add_argument("--clock-offset", nargs="*", default=[], help="DAY=+HH:MM for a day whose clock is off")
    ap.add_argument("--n-images", type=int, default=31, help="images per day after resampling (default 31)")
    ap.add_argument("--work-size", nargs=2, type=int, default=[320, 240], metavar=("W", "H"),
                    help="decode size for mean red (default 320 240, as in the manuscript)")
    ap.add_argument("--full-res", action="store_true", help="compute mean red on full-resolution images")
    ap.add_argument("--anchor", default=None, help="anchor day of the single-anchor approach (default: first day)")
    ap.add_argument("--repeats", type=int, default=200, help="timed repeats per approach (default 200)")
    ap.add_argument("--warmup", type=int, default=10, help="untimed warm-up runs (default 10)")
    ap.add_argument("--threads", type=int, default=1, help="BLAS/OpenMP threads in benchmark processes (default 1)")
    ap.add_argument("--out", default="hccbc_pi_results", help="output folder")
    ap.add_argument("--child-mode", nargs="+", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child_mode:                                       # internal: one benchmark per process
        m = args.child_mode
        if m[0] == "algo":
            res = child_algorithm(m[1], m[2], m[3], int(m[4]), int(m[5]), int(m[6]))
        else:
            ws = None if m[2] == "full" else tuple(int(v) for v in m[2].split("x"))
            res = child_extract(m[1], ws, int(m[3]))
        print(json.dumps(res))
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = None if args.full_res else tuple(args.work_size)
    extract = None

    # ---- 1. daily feature vectors
    if args.features:
        rows = [l.strip().split(",") for l in Path(args.features).read_text().splitlines() if l.strip()]
        days = [r[0] for r in rows[1:]]
        X = np.array([[float(v) for v in r[1:]] for r in rows[1:]])
    else:
        if not args.roots:
            ap.error("give image folder(s) or --features")
        found = find_days(args.roots, args.start, args.end, set(args.exclude))
        if not found:
            sys.exit("No YYYY-MM-DD day folders found.")
        w0, w1 = (time.fromisoformat(s) for s in args.window)
        offs = {}
        for item in args.clock_offset:
            d, o = item.split("=")
            h, mi = o.lstrip("+-").split(":")
            offs[d] = (-1 if o.startswith("-") else 1) * timedelta(hours=int(h), minutes=int(mi))
        days, vecs, all_paths = [], [], []
        for d, files in found.items():
            sel, interp = select_window(files, w0, w1, offs.get(d, timedelta(0)), args.n_images)
            if len(sel) < 2:
                print(f"  {d}: {len(sel)} image(s) in the window, day left out")
                continue
            vals = [mean_red(p, work) for p in sel]
            days.append(d)
            vecs.append(day_vector(vals, args.n_images, interp))
            all_paths += [str(p) for p in sel]
            print(f"  {d}: {len(sel)} images in {args.window[0]}-{args.window[1]}"
                  + (" (interpolated to %d)" % args.n_images if interp else ""))
        X = np.vstack(vecs)
        with open(out / "daily_features.csv", "w") as fh:
            fh.write("day," + ",".join(f"v{k + 1}" for k in range(X.shape[1])) + "\n")
            for d, v in zip(days, X):
                fh.write(d + "," + ",".join("%.4f" % x for x in v) + "\n")
        (out / "selected_images.json").write_text(json.dumps(all_paths))
        extract = out / "selected_images.json"
    anchor = days.index(args.anchor) if args.anchor else 0
    np.save(out / "daily_features.npy", X)
    print(f"\n{len(days)} days x {X.shape[1]} values: {days[0]} to {days[-1]}; anchor day {days[anchor]}")

    # ---- 2. results of each approach (scipy tree; the Lance-Williams tree must give the same partition)
    res_a, res_f = hccbc(X, "scipy", True), hccbc(X, "scipy", False)
    lw = hccbc(X, "lance_williams", True)
    zs, zl = linkage(res_a["S"], "ward")[:, 2], ward_lance_williams(res_a["S"])[:, 2]
    same = np.allclose(np.sort(zs), np.sort(zl), atol=1e-9) and np.array_equal(res_a["ids"], lw["ids"])
    print(f"Lance-Williams tree identical to scipy: {same}")
    fa, sf = fedavg(X), single_fedcal(X, anchor)
    with open(out / "offline_results.csv", "w") as fh:
        fh.write("day,cluster_adaptive,reference_adaptive,beta_adaptive,cluster_fixed,reference_fixed,"
                 "beta_fixed,beta_fedavg,beta_single_fedcal\n")
        for i, d in enumerate(days):
            fh.write(f"{d},{res_a['ids'][i]},{res_a['ids'][i] == res_a['ref']},{res_a['beta'][i]:.3f},"
                     f"{res_f['ids'][i]},{res_f['ids'][i] == res_f['ref']},{res_f['beta'][i]:.3f},"
                     f"{fa['beta'][i]:.3f},{sf['beta'][i]:.3f}\n")
    print(f"Adaptive consensus: tau* = {res_a['tau']:.2f}, k = {len(set(res_a['ids']))}, "
          f"silhouette = {silhouette(res_a['S'], res_a['ids']):.2f}, reference = "
          f"{', '.join(d for d, c in zip(days, res_a['ids']) if c == res_a['ref'])}")
    print(f"Fixed cut-off 1.5:  k = {len(set(res_f['ids']))}, silhouette = {silhouette(res_f['S'], res_f['ids']):.2f}")
    online = []
    for r, rr in zip(range(2, len(days) + 1), hccbc_online(X)):
        online.append({"day_added": days[r - 1], "tau": rr["tau"], "k": len(set(rr["ids"])),
                       "silhouette": silhouette(rr["S"], rr["ids"]),
                       "reference_days": " ".join(d[-2:] for d, c in zip(days[:r], rr["ids"]) if c == rr["ref"])})
    write_csv(out / "online_rounds.csv", online)

    # ---- 3. benchmarks, each in a fresh process
    print(f"\nBenchmarking ({args.repeats} repeats, {args.warmup} warm-up, {args.threads} BLAS thread(s)) ...")
    bench = []
    for name in APPROACHES:
        for impl in (["scipy", "lance_williams"] if name in HCCBC else ["-"]):
            r = spawn(["algo", name, impl, str(out / "daily_features.npy"), str(args.repeats),
                       str(args.warmup), str(anchor)], args.threads)
            bench.append(r)
            print(f"  {name:15s} {r['impl']:15s} median {r['median_ms']:9.3f} ms "
                  f"(IQR {r['p25_ms']:.3f}-{r['p75_ms']:.3f})  allocated {r['tracemalloc_peak_kb']:8.1f} KB  "
                  f"process peak RSS {r['process_peak_rss_kb']} KB")
    write_csv(out / "benchmark_algorithms.csv", bench)
    ext = None
    if extract is not None:
        ws = "full" if work is None else f"{work[0]}x{work[1]}"
        ext = spawn(["extract", str(extract), ws, "5"], args.threads)
        ext["work_size"] = ws
        write_csv(out / "benchmark_extraction.csv", [ext])
        print(f"  feature extraction ({ws}): median {ext['median_ms_per_image']:.2f} ms per image, "
              f"{ext['total_ms'] / 1000:.2f} s for {ext['images']} images; process peak RSS {ext['process_peak_rss_kb']} KB")

    # ---- 4. summary for Table 2 and Section 3.7
    info = system_info(args.threads)
    (out / "system_info.json").write_text(json.dumps(info, indent=2))
    get = {(b["approach"], b["impl"]): b for b in bench}
    lines = ["Table 2 columns (scipy tree for HCCBC): runtime = median time of one run; memory = peak memory",
             "allocated by the approach (tracemalloc); process peak RSS includes Python, NumPy and SciPy.", ""]
    for name, lab in [("uncalibrated", "Uncalibrated"), ("fedavg", "Vanilla FedAvg"), ("single_fedcal", "Single FedCal"),
                      ("hccbc_fixed", "HCCBC, fixed tau = 1.5"), ("hccbc_adaptive", "HCCBC, adaptive consensus")]:
        b = get[(name, "scipy" if name in HCCBC else "-")]
        lines.append(f"{lab:28s} runtime {b['median_ms']:.3f} ms   memory {b['tracemalloc_peak_kb']:.1f} KB   "
                     f"process peak RSS {b['process_peak_rss_kb']} KB")
    b1, b2 = get[("hccbc_adaptive", "scipy")], get[("hccbc_adaptive", "lance_williams")]
    lines += ["", f"Adaptive consensus, scipy vs Lance-Williams tree: {b1['median_ms']:.3f} vs {b2['median_ms']:.3f} ms",
              f"Online sequence ({len(days) - 1} rounds), scipy tree: {get[('hccbc_online', 'scipy')]['median_ms']:.3f} ms in total"]
    if ext:
        daily = ext["median_ms_per_image"] * args.n_images + b1["median_ms"]
        lines.append(f"Daily cost on the node (extract {args.n_images} images + one adaptive round): {daily:.1f} ms")
    lines += ["", "Device: %s | %s | Python %s, NumPy %s, SciPy %s | governor %s | CPU %s C"
              % (info["device"], info["cpu"], info["python"], info["numpy"], info["scipy"], info["governor"], info["cpu_temp_c"])]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nFiles written to {out.resolve()}")


if __name__ == "__main__":
    main()

