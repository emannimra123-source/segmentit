# Speedup test.  Chalana: python3 tests/benchmark.py
# Chhota test:            python3 tests/benchmark.py 50000 100000 200000
# Natije docs/performance/ mein: results.csv, report.md aur 4 graphs.
import csv
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
ENG, DATA, OUT = ROOT / "engine", ROOT / "data", ROOT / "docs/performance"
SIZES = sorted(int(a) for a in sys.argv[1:]) or [100_000, 500_000, 2_000_000]
COUNTS = [1, 2, 4, 8]
MIXES = [(1, 8), (2, 4), (4, 2), (8, 1)]   # processes x threads
K, REPEAT = 10, 3
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]


def measure(kind, n, procs=1, threads=1):
    """3 dafa chala kar darmiyana (median) time deta hai."""
    cmd = [str(ENG / kind), str(DATA / f"bench_{n}.csv"), str(K), os.devnull]
    if kind == "kmeans":
        cmd = ["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(procs)] + cmd
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    times = []
    for _ in range(REPEAT):
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        times.append(float(re.search(r"^Time: (\S+)", r.stdout, re.M).group(1)))
    t = statistics.median(times)
    print(f"{n:>9,} rows  {kind:7} {procs} x {threads}  {t:.4f} s", flush=True)
    return t


def physical_cores():
    text = subprocess.run(["lscpu", "-p=CORE,SOCKET"], capture_output=True, text=True).stdout
    return len({line for line in text.split() if re.fullmatch(r"\d+,\d+", line)})


def line_chart(name, title, ylabel, get, ideal=None):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, kind, xlabel in ((axes[0], "omp", "OpenMP threads"), (axes[1], "kmeans", "MPI processes")):
        for color, n in zip(COLORS, SIZES):
            ax.plot(COUNTS, [get(kind, n, c) for c in COUNTS], marker="o", color=color, label=f"{n:,} rows")
        if ideal:
            ax.plot(COUNTS, [ideal(c) for c in COUNTS], "--", color="gray", label="Ideal")
        ax.set(xlabel=xlabel, xticks=COUNTS)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(ylabel)
    axes[0].set_ylim(bottom=0)
    axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=120)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for cmd in (["g++", "-O2", "serial.cpp", "-o", "serial"],
                ["g++", "-O2", "-fopenmp", "omp.cpp", "-o", "omp"],
                ["mpicxx", "-O2", "-fopenmp", "kmeans.cpp", "-o", "kmeans"]):
        subprocess.run(cmd, cwd=ENG, check=True)

    serial, times, rows = {}, {}, []

    def add(kind, n, p, t, sec):
        s = serial[n] / sec
        rows.append([n, {"omp": "OpenMP", "kmeans": "MPI+OpenMP", "serial": "Serial"}[kind],
                     p, t, f"{sec:.4f}", f"{s:.2f}", f"{100 * s / (p * t):.0f}"])

    for n in SIZES:
        path = DATA / f"bench_{n}.csv"
        if not path.exists():
            subprocess.run([sys.executable, str(DATA / "make_data.py"), str(n), str(path)], check=True)
        serial[n] = measure("serial", n)
        add("serial", n, 1, 1, serial[n])
        for c in COUNTS:
            times["omp", n, c] = measure("omp", n, 1, c)
            add("omp", n, 1, c, times["omp", n, c])
        for c in COUNTS:
            times["kmeans", n, c] = measure("kmeans", n, c, 1)
            add("kmeans", n, c, 1, times["kmeans", n, c])

    big = SIZES[-1]
    mix = []
    for p, t in MIXES:
        if (p, t) == (8, 1):
            mix.append(times["kmeans", big, 8])     # pehle hi naapa ja chuka
        else:
            mix.append(measure("kmeans", big, p, t))
            add("kmeans", big, p, t, mix[-1])

    line_chart("time.png", "Run time", "Seconds", lambda e, n, c: times[e, n, c])
    line_chart("speedup.png", "Speedup compared with serial", "Speedup",
               lambda e, n, c: serial[n] / times[e, n, c], lambda c: c)
    line_chart("efficiency.png", "Efficiency", "Efficiency (%)",
               lambda e, n, c: 100 * serial[n] / times[e, n, c] / c, lambda c: 100)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar([f"{p} x {t}" for p, t in MIXES], mix, color=COLORS[0])
    ax.bar_label(bars, fmt="%.3f")
    ax.set(xlabel="Processes x threads", ylabel="Seconds", title=f"Hybrid mixes, {big:,} rows")
    fig.tight_layout()
    fig.savefig(OUT / "hybrid.png", dpi=120)
    plt.close(fig)

    head = ["Rows", "Engine", "Processes", "Threads", "Seconds", "Speedup", "Efficiency %"]
    with open(OUT / "results.csv", "w", newline="") as f:
        csv.writer(f).writerows([head] + rows)
    cpu = re.search(r"Model name:\s*(.*)", subprocess.run(["lscpu"], capture_output=True, text=True).stdout)
    cores = physical_cores()
    md = ["# SegmentIt performance results", "",
          f"CPU: {cpu.group(1) if cpu else 'unknown'}  ",
          f"Physical cores: {cores}, logical CPUs: {os.cpu_count()}  ",
          f"k = {K}, median of {REPEAT} runs. File reading and writing are not included.", "",
          "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print(f"\nPhysical cores: {cores}. Graphs aur report: docs/performance/")


if __name__ == "__main__":
    main()