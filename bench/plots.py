"""Figures for the report, drawn from bench/results/*.json into docs/fig/*.png.

    python bench/plots.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from common import ROOT, load  # noqa: E402

OUT = ROOT / "docs" / "fig"
# validated categorical slots (in fixed order), text and grid inks, on a white surface
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"

_cjk = next((f for f in ("Microsoft JhengHei", "Microsoft YaHei", "Noto Sans CJK TC", "PingFang TC")
             if any(x.name == f for x in font_manager.fontManager.ttflist)), None)
plt.rcParams.update({
    "font.family": [_cjk, "DejaVu Sans"] if _cjk else ["DejaVu Sans"], "font.size": 10, "axes.unicode_minus": False,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "grid.linestyle": "-", "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0,
    "ytick.minor.size": 0, "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 170,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def L(zh, en):
    return zh if _cjk else en


def secs(t):
    return f"{t:.2f} s" if t >= 1 else (f"{t * 1e3:.0f} ms" if t >= 0.01 else f"{t * 1e3:.1f} ms")


def _tick_seconds(v, _=None):
    return f"{v:g} s" if v >= 1 else (f"{v * 1e3:g} ms" if v >= 1e-3 else f"{v * 1e6:g} µs")


def _tick_us(v, _=None):
    return _tick_seconds(v * 1e-6)


def time_axis(axis, unit="s"):
    """Log time axis with ticks written out in units, not as powers of ten."""
    axis.set_major_formatter(FuncFormatter(_tick_seconds if unit == "s" else _tick_us))
    axis.set_minor_formatter(NullFormatter())


def finish(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"[plots] wrote docs/fig/{name}")


def fig_global(g):
    rows = [r for r in g["rows"] if r["size"] in ("S", "M", "L", "XL", "XXL") and r["displaced_fraction"]]
    if not rows:
        return
    x = [r["objects"] for r in rows]
    nt = rows[0]["cpu"]["threads"]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    for ys, color, name in (([r["cpu1"]["total"] for r in rows], BLUE, L("1 執行緒", "1 thread")),
                            ([r["cpu"]["best"] for r in rows], ORANGE, L(f"{nt} 執行緒", f"{nt} threads"))):
        ax.plot(x, ys, color=color, lw=2, marker="o", ms=6, label=name, solid_capstyle="round")
        ax.annotate(f"{name}  {secs(ys[-1])}", (x[-1], ys[-1]), xytext=(-8, 9), textcoords="offset points", ha="right", color=TEXT)
    ax.set_xscale("log")
    ax.set_yscale("log")
    time_axis(ax.yaxis)
    ax.set_ylim(min(r["cpu"]["best"] for r in rows) * 0.5, max(r["cpu1"]["total"] for r in rows) * 3.5)
    ax.set_xlim(x[0] * 0.7, x[-1] * 1.45)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['objects']:,}\n{r['size']} · {r['world_triangles'] / 1e6:.1f}M" for r in rows])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(L("物件數（同一座合成晶圓廠的五種規模；第二行：規模代號 · 三角形數）",
                    "objects (the same synthetic fab at five sizes; second line: size · triangles)"))
    ax.set_ylabel(L("全廠檢測時間（對數刻度）", "plant-wide check (log scale)"))
    ax.set_title(L("全域檢測時間隨廠房規模近似線性成長", "Plant-wide check time grows about linearly with plant size"))
    ax.legend(loc="upper left")
    fig.text(0.01, -0.07, L("可動物件中有 15% 被隨機移位（製造違規），精確模式；每個數字取多次執行的最佳值。",
                            "15% of the movable objects displaced (to create violations); exact mode; best of several runs."), fontsize=8, color=TEXT2)
    finish(fig, "global_scaling.png")


def fig_threads(g):
    rows = [r for r in g["rows"] if r.get("thread_sweep")]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    names = {"XL": L("XL 廠（7.5 萬物件）", "XL plant (75k objects)"), "L": L("L 廠（2.5 萬物件）", "L plant (25k objects)"),
             "soup": L("壓力場景（2 萬個隨機姿態物件）", "stress scene (20k randomly posed objects)")}
    tmax = 1
    ends = []
    for r, color in zip(rows, (BLUE, ORANGE, AQUA)):
        sw = r["thread_sweep"]
        t = [s["threads"] for s in sw]
        sp = [sw[0]["best"] / s["best"] for s in sw]
        tmax = max(tmax, t[-1])
        ax.plot(t, sp, color=color, lw=2, marker="o", ms=6, label=names.get(r["size"], r["size"]))
        ends.append((sp[-1], t[-1]))
    # the three curves end within a few percent of each other: one label for the range
    lo_end, hi_end = min(e[0] for e in ends), max(e[0] for e in ends)
    ax.annotate(f"{lo_end:.1f}～{hi_end:.1f}×" if _cjk else f"{lo_end:.1f}-{hi_end:.1f}x", (ends[0][1], 0.5 * (lo_end + hi_end)),
                xytext=(9, -4), textcoords="offset points", color=TEXT)
    ax.set_xlim(0, tmax * 1.16)
    ax.plot([1, tmax], [1, tmax], color=TEXT2, lw=1.5, ls=(0, (6, 4)))
    ax.annotate(L("理想線性", "ideal"), (tmax * 0.72, tmax * 0.72), xytext=(-6, 8), textcoords="offset points", color=TEXT2, ha="right")
    ax.set_xlabel(L("執行緒數", "threads"))
    ax.set_ylabel(L("相對單執行緒的加速倍數", "speed-up over one thread"))
    ax.set_title(L("多執行緒加速（8 個效能核心 + 16 個效率核心）", "Multithreaded speed-up (8 performance + 16 efficiency cores)"))
    ax.set_xticks([1, 4, 8, 16, 24, 32])
    ax.legend(loc="upper left")
    finish(fig, "thread_scaling.png")


def fig_drag(d):
    rows = [r for r in d["rows"] if r["mode"] == "exact"]
    if not rows:
        return
    short = {"tool": L("機台＋作業區＋二次配管線（剛體群組）", "tool + work area + hook-ups (rigid group)"),
             "precision": L("精密儀器（6～12 m 干擾距離）", "precision instrument (6-12 m keep-outs)"),
             "cart": L("推車沿走道推 15 m", "cart pushed 15 m along an aisle"), "lift": L("電梯車廂走完整個井道", "lift car through the whole shaft"),
             "1000": L("1000 個箱子瞬移到隨機位置", "1000 crates teleported")}
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([r["p50_us"], r["p99_us"]], [y, y], color=MUTED, lw=2, zorder=1, solid_capstyle="round")
        ax.scatter([r["p50_us"]], [y], s=64, color="#8fbdf0", zorder=2, edgecolor="white", linewidth=1.5, label=L("中位數 (p50)", "median (p50)") if i == 0 else None)
        ax.scatter([r["p99_us"]], [y], s=64, color=BLUE, zorder=2, edgecolor="white", linewidth=1.5, label="p99" if i == 0 else None)
        ax.annotate(f"{r['p99_us']:.0f} µs" if r["p99_us"] < 1000 else f"{r['p99_us'] / 1000:.1f} ms", (r["p99_us"], y), xytext=(9, -4),
                    textcoords="offset points", color=TEXT)
    ax.axvline(16667, color=TEXT2, lw=1.5, ls=(0, (6, 4)))
    ax.annotate(L("60 Hz 一幀 16.7 ms", "one 60 Hz frame, 16.7 ms"), (16667, len(rows) - 0.45), xytext=(-6, 0), textcoords="offset points", ha="right", color=TEXT2, fontsize=9)
    ax.set_xscale("log")
    time_axis(ax.xaxis, "us")
    ax.set_xlim(1, 40000)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([next(v for k, v in short.items() if r["scenario"].startswith(k)) for r in rows][::-1], color=TEXT)
    ax.set_xlabel(L("每一步編輯的延遲（對數刻度）", "latency of one edit step (log scale)"))
    ax.set_title(L(f"拖曳時每一步的檢測延遲（{d['rows'][0]['plant']} 廠，精確模式）", f"Per-step check latency while dragging ({d['rows'][0]['plant']} plant, exact mode)"))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", ncol=1)
    finish(fig, "drag_latency.png")


def fig_pair(p):
    rows = [r for r in p["rows"] if "t_fcl_distance" in r]
    if not rows:
        return
    pick = {}
    for r in rows:  # one row per family and resolution: the middle gap
        pick.setdefault((r["family"], r["triangles_a"]), []).append(r)
    sel = [v[len(v) // 2] for v in pick.values()]
    fam = {"torus / torus": L("環面對環面", "torus / torus"), "parallel pipes": L("平行長管", "parallel pipes"), "nested spheres": L("同心球殼", "nested spheres")}
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for i, r in enumerate(sel):
        y = len(sel) - 1 - i
        a, b = r["t_exact"] * 1e6, r["t_fcl_distance"] * 1e6
        ax.plot([a, b], [y, y], color=MUTED, lw=2, zorder=1)
        ax.scatter([a], [y], s=64, color=BLUE, zorder=3, edgecolor="white", linewidth=1.5, label=L("本實作（AABB 樹）", "this work (AABB trees)") if i == 0 else None)
        ax.scatter([b], [y], s=64, color=ORANGE, zorder=2, edgecolor="white", linewidth=1.5, marker="s", label="FCL 0.7 (OBB-RSS)" if i == 0 else None)
        ratio = b / a
        txt = L(f"快 {ratio:.1f} 倍", f"{ratio:.1f}x faster") if ratio >= 1 else L(f"慢 {1 / ratio:.1f} 倍", f"{1 / ratio:.1f}x slower")
        ax.annotate(txt, (max(a, b), y), xytext=(9, -4), textcoords="offset points", color=TEXT, fontsize=9)
    ax.set_xscale("log")
    time_axis(ax.xaxis, "us")
    ax.set_xlim(8, 2.5e7)
    ax.set_yticks(range(len(sel)))
    ax.set_yticklabels([f"{fam.get(r['family'], r['family'])}  {r['triangles_a'] / 1000:.1f}k {L('三角形', 'tris')}, {r['gap'] * 1e3:.0f} mm" for r in sel][::-1], color=TEXT)
    ax.set_xlabel(L("一次精確最小距離查詢的時間（對數刻度，單執行緒）", "one exact minimum-distance query (log scale, one thread)"))
    ax.set_title(L("單一物件對的精確距離：與 FCL 比較", "Exact distance for one object pair, compared with FCL"))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left")
    fig.text(0.01, -0.03, L("每列右側：本實作相對於 FCL 的快慢。列名為每個網格的三角形數與兩物件的最小間距。",
                            "Right of each row: this work relative to FCL. Row names give triangles per mesh and the gap."), fontsize=8, color=TEXT2)
    finish(fig, "pair_vs_fcl.png")


def fig_gpu(g):
    rows = [r for r in g["rows"] if r.get("gpu") and r["size"] in ("XL", "XXL", "L16", "soup") and r["displaced_fraction"] != 0.0]
    if not rows:
        return
    names = {"soup": L("壓力場景", "stress scene")}
    parts = ((L("寬階段", "broad phase"), BLUE), (L("float32 篩選（含準備與傳輸）", "float32 filter (incl. set-up and transfers)"), ORANGE),
             (L("窄階段（雙精度）", "narrow phase (double)"), AQUA))
    fig, ax = plt.subplots(figsize=(7.6, 1.2 + 1.0 * len(rows)))
    y, labels, ticks = 0.0, [], []
    for r in rows[::-1]:
        bars = [(L("GPU，閒置後", "GPU, idle before"), r.get("gpu_from_idle")), (L("GPU，工作時脈", "GPU, working clock"), r["gpu"]),
                (L("只用 CPU", "CPU only"), dict(broad=r["cpu"]["broad"], prepare=0.0, filter=0.0, narrow=r["cpu"]["narrow"], best=r["cpu"]["best"]))]
        for tag, st in bars:
            if st is None:
                continue
            left = 0.0
            for (_, color), v in zip(parts, (st["broad"], st["prepare"] + st["filter"], st["narrow"])):
                if v > 0:
                    ax.barh(y, v * 1e3, left=left * 1e3, height=0.56, color=color, edgecolor="white", linewidth=2)
                left += v
            ax.annotate(f"{st['best'] * 1e3:.0f} ms", (left * 1e3, y), xytext=(6, -4), textcoords="offset points", color=TEXT)
            labels.append(f"{names.get(r['size'], r['size'])} · {tag}")
            ticks.append(y)
            y += 1.0
        y += 0.5
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, color=TEXT)
    ax.set_ylim(-0.6, y - 0.9)
    ax.set_xlabel(L("全廠檢測時間（毫秒）", "plant-wide check (ms)"))
    gain = max(1.0 - r["gpu"]["best"] / r["cpu"]["best"] for r in rows)  # the best case among the scenes shown
    if gain >= 0.005:
        title = L(f"GPU 篩選最多縮短 {gain:.0%} 的總時間，顯示卡閒置後反而變慢", f"The GPU filter saves {gain:.0%} at best, and an idle GPU makes the check slower")
    else:
        title = L("GPU 篩選沒有縮短總時間，顯示卡閒置後還會變慢", "The GPU filter does not shorten the check, and an idle GPU makes it slower")
    ax.set_title(title, pad=30)
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in parts]
    ax.legend(handles, [n for n, _ in parts], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, borderaxespad=0.2, columnspacing=1.6,
              handlelength=1.2)  # above the bars: every corner of the plot is taken
    ax.set_xlim(0, ax.get_xlim()[1] * 1.08)
    fig.text(0.01, -0.03, L("每個場景三列：只用 CPU、先用 GPU 篩選（顯示卡在工作時脈）、先用 GPU 篩選（顯示卡先閒置 5 秒）。數字是該次執行的總時間。",
                            "Three rows per scene: CPU only; GPU filter first (GPU at its working clock); GPU filter first (GPU idle for 5 s before). Numbers: total of that run."),
             fontsize=8, color=TEXT2)
    finish(fig, "gpu_breakdown.png")


def main():
    g, d, p = load("global"), load("drag"), load("pair")
    fig_global(g)
    fig_threads(g)
    fig_drag(d)
    fig_pair(p)
    fig_gpu(g)


if __name__ == "__main__":
    main()
