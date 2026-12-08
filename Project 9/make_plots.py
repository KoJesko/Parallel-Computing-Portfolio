"""make_plots.py -- the plots the lab handout asks for, drawn from results/*.txt.

  plot-lab01-blocksize.png   kernel bandwidth vs threads per block (Lab 1 Q1)
  plot-lab01-size.png        kernel bandwidth and speedups vs n (Lab 1 Q4)
  plot-lab03-stride.png      useful bandwidth vs stride (Lab 3 Q1)
  plot-lab07-timeline.png    copies and kernels per stream, from the nsys trace (Lab 7 Q3)
  plot-lab09b-training.png   MLP training throughput vs batch size, FP32 vs AMP (Lab 9b Q3)
  plot-ex2-bitonic.png       bitonic sort time per element vs n (textbook Exercise 2), if run

Run with the Lab 9 venv:  ~/ml-env/bin/python make_plots.py
"""
import os
import re
import sqlite3

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = RES
PEAK_BW = 896.0
C_BLUE, C_ORANGE, C_GREEN, C_GREY = "#2a6fdb", "#e8822a", "#2e9e5b", "#8a8f98"

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def read(name):
    with open(os.path.join(RES, name)) as f:
        return f.read()


def lab01_kernel(text):
    k = re.search(r"one thread/element\s*:\s*([\d.]+) ms\s+\((\d+) GB/s", text)
    g = re.search(r"grid-stride \(\s*\d+ b\)\s*:\s*([\d.]+) ms\s+\((\d+) GB/s", text)
    sk = re.search(r"Speedup, kernel only\s*:\s*([\d.]+)x", text)
    sc = re.search(r"Speedup, including copies\s*:\s*([\d.]+)x", text)
    return float(k[2]), float(g[2]), float(sk[1]), float(sc[1])


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("  wrote", name)


def plot_lab01():
    bs = [32, 64, 128, 256, 512, 1024]
    one, gs = zip(*[lab01_kernel(read(f"lab01_bs{t}.txt"))[:2] for t in bs])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(bs, one, "o-", color=C_BLUE, label="one thread per element")
    ax.plot(bs, gs, "s--", color=C_ORANGE, label="grid-stride (560 blocks)")
    ax.axhline(PEAK_BW, color=C_GREY, ls=":", label="DRAM peak 896 GB/s")
    ax.set_xscale("log", base=2)
    ax.set_xticks(bs, [str(b) for b in bs])
    ax.set_ylim(0, 1000)
    ax.set_xlabel("threads per block")
    ax.set_ylabel("kernel bandwidth (GB/s)")
    ax.set_title("Lab 1: vector add, n = 2^26 (median of 5 runs)")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "plot-lab01-blocksize.png")

    ks = [16, 20, 24, 26, 28]
    vals = [lab01_kernel(read(f"lab01_n{k}.txt")) for k in ks]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    a1.plot(ks, [v[0] for v in vals], "o-", color=C_BLUE, label="kernel")
    a1.axhline(PEAK_BW, color=C_GREY, ls=":", label="DRAM peak")
    a1.axvspan(16, 21.9, color=C_GREEN, alpha=0.08)
    a1.text(18, 1750, "3 arrays fit in\nthe 48 MB L2", fontsize=8, color=C_GREEN, ha="center")
    a1.set_xlabel("log2(n)")
    a1.set_ylabel("GB/s")
    a1.set_title("Kernel bandwidth vs n")
    a1.legend(fontsize=8)
    a2.plot(ks, [v[2] for v in vals], "o-", color=C_BLUE, label="kernel only")
    a2.plot(ks, [v[3] for v in vals], "s-", color=C_ORANGE, label="including PCIe copies")
    a2.axhline(1, color=C_GREY, ls=":")
    a2.set_yscale("log")
    a2.set_xlabel("log2(n)")
    a2.set_ylabel("speedup over 1 CPU core")
    a2.set_title("Speedup vs n (Amdahl)")
    a2.legend(fontsize=8)
    save(fig, "plot-lab01-size.png")


def plot_lab03():
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for name, label, color in [("lab03.txt", "64 MB array", C_BLUE)]:
        rows = re.findall(r"^\s+(\d+)\s+\d+\s+[\d.]+\s+([\d.]+)\s+[\d.]+%", read(name).split("offset")[0], re.M)
        s = [int(r[0]) for r in rows]
        bw = [float(r[1]) for r in rows]
        ax.plot(s, bw, "o-", color=color, label=f"measured ({label})")
        # Reads AND writes are strided. A partly written 32-byte sector must be read, merged
        # and written back, so each touched sector costs ~3 transfers instead of 2.
        model = [bw[0] if x == 1 else bw[0] / min(x, 8) * 2 / 3 for x in s]
        ax.plot(s, model, ":", color=C_ORANGE,
                label="sector model: BW(1)/min(s,8) x 2/3 (partial-sector writes)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(s, [str(x) for x in s])
    ax.set_xlabel("stride (floats)")
    ax.set_ylabel("useful bandwidth (GB/s)")
    ax.set_title("Lab 3: strided copy (32-byte sectors = 8 floats)")
    ax.legend(fontsize=8)
    save(fig, "plot-lab03-stride.png")


def plot_lab07():
    from matplotlib.patches import Patch
    db = os.path.join(RES, "lab07.sqlite")
    rep = os.path.join(RES, "lab07.nsys-rep")
    if not os.path.exists(db) and os.path.exists(rep):       # the export is not kept in git
        os.system(f"nsys export --type sqlite --force-overwrite=true -o '{db}' '{rep}' > /dev/null")
    if not os.path.exists(db):
        print("  (no lab07 trace: run make profile; keeping the existing timeline plot)")
        return
    c = sqlite3.connect(db)
    ev = [(s, e, st, "kernel") for s, e, st in c.execute("select start, end, streamId from CUPTI_ACTIVITY_KIND_KERNEL")]
    ev += [(s, e, st, "H2D" if k == 1 else "D2H") for s, e, st, k in
           c.execute("select start, end, streamId, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY")]
    ev.sort()
    # Serial phase: the one device->host copy on the default stream, with the copy-in and
    # kernel that precede it. Pipelines: the other streams, created 2, then 4, then 8 at a time.
    main = min(e[2] for e in ev)
    d2h = [e for e in ev if e[2] == main and e[3] == "D2H"][-1]
    h2d = [e for e in ev if e[2] == main and e[3] == "H2D" and e[0] < d2h[0]][-1]
    phases = [("serial, 1 stream", [e for e in ev if e[2] == main and h2d[0] <= e[0] <= d2h[0]])]
    others = sorted({e[2] for e in ev if e[2] != main})
    k = 0
    for size in (2, 4, 8):
        group = others[k:k + size]
        k += size
        phases.append((f"pipelined, {size} streams", [e for e in ev if e[2] in group]))
    span = max(max(e[1] for e in p) - min(e[0] for e in p) for _, p in phases) / 1e6
    colors = {"H2D": C_BLUE, "kernel": C_GREEN, "D2H": C_ORANGE}
    heights = [len({e[2] for e in p}) for _, p in phases]
    fig, axes = plt.subplots(len(phases), 1, figsize=(10, 1.2 + 0.32 * sum(heights) + 0.5 * len(phases)),
                             sharex=True, gridspec_kw={"height_ratios": heights})
    for ax, (title, p) in zip(axes, phases):
        t0 = min(e[0] for e in p)
        streams = sorted({e[2] for e in p})
        for s, e, st, kind in p:
            ax.barh(streams.index(st), (e - s) / 1e6, left=(s - t0) / 1e6, height=0.75,
                    color=colors[kind], edgecolor="white", linewidth=0.5)
        total = (max(e[1] for e in p) - t0) / 1e6
        ax.set_yticks(range(len(streams)), [f"stream {x}" for x in streams], fontsize=7)
        ax.invert_yaxis()
        ax.set_title(f"{title}: {total:.1f} ms", fontsize=9, loc="left")
        ax.axvline(total, color=C_GREY, ls=":", lw=1)
        ax.grid(axis="y", alpha=0)
    axes[-1].set_xlim(0, span * 1.03)
    axes[-1].set_xlabel("time from the start of each run (ms)")
    fig.legend(handles=[Patch(color=C_BLUE, label="copy host->device"), Patch(color=C_GREEN, label="kernel"),
                        Patch(color=C_ORANGE, label="copy device->host")],
               loc="upper right", ncol=3, fontsize=8)
    fig.suptitle("Lab 7: Nsight Systems trace (2^26 floats, work = 40)", x=0.02, ha="left", fontsize=10)
    save(fig, "plot-lab07-timeline.png")


def plot_lab09b():
    rows = re.findall(r"^\s+(\d+)\s+(\d+)\s+(\d+)\s*$", read("lab09b.txt"), re.M)
    b = [int(r[0]) for r in rows]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(b, [int(r[1]) for r in rows], "o-", color=C_BLUE, label="FP32")
    ax.plot(b, [int(r[2]) for r in rows], "s-", color=C_ORANGE, label="AMP (FP16 Tensor Cores)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(b, [str(x) for x in b])
    ax.set_xlabel("batch size")
    ax.set_ylabel("training samples / s")
    ax.set_title("Lab 9b: MLP training throughput")
    ax.legend(fontsize=8)
    save(fig, "plot-lab09b-training.png")


def plot_ex2():
    path = os.path.join(HERE, "textbook", "exercises", "results", "ex2_bitonic_sizes.txt")
    if not os.path.exists(path):
        return
    rows = re.findall(r"^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+\d+\s+([\d.]+)\s+\d+\s+([\d.]+)\s+yes",
                      open(path).read(), re.M)
    n = [int(r[0]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, (lab, col, mk) in enumerate([("CPU std::sort", C_GREY, "x"), ("GPU global", C_BLUE, "o"),
                                         ("GPU shared", C_GREEN, "s"), ("thrust::sort", C_ORANGE, "^")]):
        ax.plot(n, [float(r[2 + i]) * 1000 / x for r, x in zip(rows, n)], mk + "-", color=col, label=lab, ms=4)
    ax.axvline(1024, color=C_GREY, ls=":")
    ax.text(1100, ax.get_ylim()[1] * 0.5, "n > 1024: shared version\nneeds > 1 block", fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("n")
    ax.set_ylabel("time per element (ns)")
    ax.set_title("Exercise 2: bitonic sort granularity")
    ax.legend(fontsize=8)
    save(fig, "plot-ex2-bitonic.png")


if __name__ == "__main__":
    print("Plots ->", OUT)
    plot_lab01()
    plot_lab03()
    plot_lab07()
    plot_lab09b()
    plot_ex2()
