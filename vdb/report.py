"""Stage 4: statistics, figures, LaTeX tables and in-text macros for vdb_paper/ -- every number
in the paper is generated here from results_vdb/ (offline.json, traces/, server_meta.json)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from .config import (CONCURRENCY, CONFIGS, FIGS, MEASURE_S, OPEN_RATES, RESULTS, SEED, SLA_MS,
                     TABLES, TIMEOUT_S, TRACES)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"hnsw_sq8": "#257de0", "flat": "#f47230", "hnsw": "#00b894", "flat_sq8": "#f2a600",
       "ivf": "#ee7fac"}
MRK = {"hnsw_sq8": "o", "flat": "s", "hnsw": "^", "flat_sq8": "D", "ivf": "v"}
NAME = {"flat": "Flat", "flat_sq8": "Flat-SQ8", "hnsw": "HNSW", "hnsw_sq8": "HNSW-SQ8",
        "ivf": "IVF-Flat"}
ORDER = ["flat", "flat_sq8", "ivf", "hnsw", "hnsw_sq8"]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
                     "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def _save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png", dpi=220)
    plt.close(fig)


def _style(ax):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ----------------------------------------------------------------------------- statistics
def cond_stats(g):
    """Statistics of one measured condition (one run): all denominators are requests sent."""
    n = len(g)
    ok = g[g.status == "ok"]
    lat = ok.lat_ms.to_numpy()
    cens = np.where(g.status == "ok", g.lat_ms, TIMEOUT_S * 1e3)
    fail = n - len(ok)
    r = dict(n_sent=n, n_ok=len(ok), n_fail=fail, err=fail / n,
             p50=np.median(lat) if len(lat) else np.nan,
             p95=np.percentile(lat, 95) if len(lat) else np.nan,
             p99=np.percentile(lat, 99) if len(lat) else np.nan,
             p50_cens=np.median(cens), thr=len(ok) / MEASURE_S)
    for t in (100, 200, 500):
        r[f"sla{t}"] = float(((g.status != "ok") | (g.lat_ms > t)).mean())
    for k in ("queue_ms", "embed_ms", "search_ms"):
        r[k] = ok[k].median()
    r["net_ms"] = (ok.lat_ms - ok.server_ms).median()
    return r


def cliffs_delta(a, b, rng, m=3000):
    a = rng.choice(a, size=min(m, len(a)), replace=False)
    b = rng.choice(b, size=min(m, len(b)), replace=False)
    d = a[:, None] - b[None, :]
    return float(((d > 0).sum() - (d < 0).sum()) / d.size), float(np.median(d))


def load_traces():
    df = pd.concat([pd.read_csv(p) for p in sorted(TRACES.glob("*.csv.gz"))], ignore_index=True)
    return df[df.measured]


def aggregate(df):
    rows = []
    for (cfg, mode, level, rep), g in df.groupby(["config", "mode", "level", "rep"]):
        rows.append(dict(config=cfg, mode=mode, level=level, rep=rep, **cond_stats(g)))
    runs = pd.DataFrame(rows)
    agg = runs.groupby(["config", "mode", "level"]).agg(["mean", "min", "max"])
    return runs, agg


def comparisons(df):
    """Effect sizes per run, Flat vs HNSW-SQ8 and the factorial contrasts, at every level."""
    rng = np.random.default_rng(SEED)
    out = []
    pairs = [("flat", "hnsw_sq8"), ("flat", "hnsw"), ("hnsw", "hnsw_sq8"), ("flat", "flat_sq8"),
             ("flat", "ivf")]
    c = df[df["mode"] == "closed"]
    for (level, rep), g in c.groupby(["level", "rep"]):
        for a, b in pairs:
            ga, gb = g[g.config == a], g[g.config == b]
            if not len(ga) or not len(gb):
                continue
            ca = np.where(ga.status == "ok", ga.lat_ms, TIMEOUT_S * 1e3)
            cb = np.where(gb.status == "ok", gb.lat_ms, TIMEOUT_S * 1e3)
            delta, hl = cliffs_delta(ca, cb, rng)
            out.append(dict(level=level, rep=rep, a=a, b=b, cliffs_delta=delta, hl_shift_ms=hl,
                            ratio_p50=np.median(ca) / np.median(cb),
                            separated=bool(ca.min() > cb.max())))
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- figures
def fig_architecture():
    fig, ax = plt.subplots(figsize=(3.5, 1.45))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, t, fc="#f5f5f5", ec=INK2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=5.9, color=INK)

    def arr(x0, x1, y):
        ax.annotate("", xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.7, shrinkA=0, shrinkB=0))

    box(0.5, 16, 20.5, 12, "Load gen.\nclosed/open loop")
    box(24, 16, 14.5, 12, "HTTP API\n(aiohttp)")
    box(43, 16, 14.5, 12, "FIFO queue\n8 workers")
    box(62, 16, 15.5, 12, "Encoder\nbge-small", fc="#fdf1e0", ec=COL["flat_sq8"])
    box(82, 16, 17.5, 12, "Index search\ntop-10", fc="#e3effc", ec=COL["hnsw_sq8"])
    for x0, x1 in [(21.4, 23.6), (38.9, 42.6), (57.9, 61.6), (77.9, 81.6)]:
        arr(x0, x1, 22)
    ax.plot([90.7, 90.7, 10, 10], [15.4, 9, 9, 15.4], color=INK2, lw=0.6, ls="--")
    ax.annotate("", xy=(10, 15.4), xytext=(10, 14), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.6))
    ax.text(50, 3.2, "M1: client latency, send → full response (timeout 5 s)", ha="center",
            fontsize=6, color=INK2)
    for x, t in [(31.2, "API"), (50.2, "queue wait"), (69.7, "M2: encode"), (90.7, "M3: search")]:
        ax.text(x, 31.5, t, ha="center", fontsize=6, color=INK2)
    _save(fig, "fig_architecture")


def fig_latency(agg):
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
    for ax, key, title in [(axes[0], "p50", "median"), (axes[1], "p99", "99th percentile")]:
        for cfg in ORDER:
            a = agg.loc[(cfg, "closed")]
            x = np.array(a.index)
            y, lo, hi = a[(key, "mean")], a[(key, "min")], a[(key, "max")]
            ax.errorbar(x, y, yerr=[y - lo, hi - y], color=COL[cfg], marker=MRK[cfg], ms=3.2,
                        lw=1.2, capsize=1.5, elinewidth=0.6, label=NAME[cfg])
        ax.axhline(SLA_MS, color=INK2, lw=0.7, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(CONCURRENCY)
        ax.set_xticklabels([str(c) for c in CONCURRENCY])
        ax.minorticks_off()
        ax.set_title(title)
        ax.set_xlabel("concurrent clients C")
        _style(ax)
    axes[0].text(1.1, SLA_MS * 1.12, "200 ms", fontsize=6, color=INK2)
    axes[0].set_ylabel("client latency (ms)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.1),
               handlelength=1.4, columnspacing=0.8)
    fig.tight_layout(w_pad=0.4)
    _save(fig, "fig_latency")


def fig_tradeoff(off):
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75))
    ax = axes[0]
    for cfg, lab in [("hnsw", "efSearch"), ("hnsw_sq8", "efSearch"), ("ivf", "nprobe")]:
        pts = off["sweeps"][cfg]
        x = [p["search_ms"]["median"] for p in pts]
        y = [p["recall10"] for p in pts]
        ax.plot(x, y, color=COL[cfg], marker=MRK[cfg], ms=3, lw=1.2, label=NAME[cfg])
    for cfg in ("flat", "flat_sq8"):
        c = off["configs"][cfg]
        ax.plot(c["search_ms"]["median"], c["recall10"], MRK[cfg], color=COL[cfg], ms=4, label=NAME[cfg])
    ax.set_xscale("log")
    ax.set_xlabel("search time / query (ms, 1 thread)")
    ax.set_ylabel("Recall@10 vs. exact")
    ax.set_title("speed-recall sweep")
    _style(ax)
    ax = axes[1]
    sc = off["scaling"]
    n = [r["n"] for r in sc]
    for cfg in ("flat", "hnsw_sq8"):
        ax.plot(n, [r[cfg]["median"] for r in sc], color=COL[cfg], marker=MRK[cfg], ms=3, lw=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(n)
    ax.set_xticklabels([f"{x // 1000}K" for x in n])
    ax.minorticks_off()
    ax.set_xlabel("corpus size N")
    ax.set_ylabel("search time (ms)")
    ax.set_title("scaling with N")
    _style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.1),
               handlelength=1.4, columnspacing=0.8)
    fig.tight_layout(w_pad=0.6)
    _save(fig, "fig_tradeoff")


def fig_stages(agg):
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.55), sharey=True)
    parts = [("queue_ms", "queue wait", "#c9c9c9"), ("embed_ms", "M2 encode", COL["flat_sq8"]),
             ("search_ms", "M3 search", COL["hnsw_sq8"]), ("net_ms", "HTTP + client", INK2)]
    for ax, c in zip(axes, (1, 100)):
        for yi, cfg in enumerate(ORDER):
            a = agg.loc[(cfg, "closed", c)]
            left = 0.0
            for k, lab, col in parts:
                v = a[(k, "mean")]
                ax.barh(yi, v, left=left, color=col, height=0.66, edgecolor="white", lw=0.5,
                        label=lab if yi == 0 else None)
                left += v
        ax.set_title(f"C = {c}")
        ax.set_xlabel("median ms per stage" if c == 1 else "median ms per stage")
        _style(ax)
        ax.grid(False, axis="y")
    axes[0].set_yticks(range(len(ORDER)))
    axes[0].set_yticklabels([NAME[c] for c in ORDER])
    axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.55, 1.1),
               fontsize=6.3, handlelength=1.0, columnspacing=0.8)
    fig.tight_layout(w_pad=0.5)
    _save(fig, "fig_stages")


# ----------------------------------------------------------------------------- tables/macros
def _ms(x):
    if x != x:
        return "--"
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}" if x >= 10 else f"{x:.2f}"


def tables(agg, off, runs, meta):
    L = ["\\begin{tabular}{llrrrrr}", "\\toprule",
         "Index & $C$ & $p_{50}$ & $p_{99}$ & QPS & Fail & SLA$_{200}$ \\\\", "\\midrule"]
    for cfg in ORDER:
        for c in (1, 20, 100):
            a = agg.loc[(cfg, "closed", c)]
            p50 = f"{_ms(a[('p50', 'mean')])} [{_ms(a[('p50', 'min')])}, {_ms(a[('p50', 'max')])}]"
            L.append(f"{NAME[cfg] if c == 1 else ''} & {c} & {p50} & {_ms(a[('p99', 'mean')])} & "
                     f"{a[('thr', 'mean')]:.0f} & {100 * a[('err', 'mean')]:.1f}\\% & "
                     f"{100 * a[('sla200', 'mean')]:.1f}\\% \\\\")
        if cfg != ORDER[-1]:
            L.append("\\addlinespace[2pt]")
    L += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "tab_load.tex").write_text("\n".join(L), encoding="utf-8")

    rss = pd.DataFrame(meta).groupby("config").rss_mb_start.mean()
    L = ["\\begin{tabular}{lrrrrr}", "\\toprule",
         "Index & Size & RSS & Build & Recall@10 & nDCG@10 \\\\",
         " & MB & MB & s & (95\\% CI) & \\\\", "\\midrule"]
    for cfg in ORDER:
        c = off["configs"][cfg]
        ci = c["recall10_ci"]
        L.append(f"{NAME[cfg]} & {c['size_mb']:.0f} & {rss.get(cfg, float('nan')):.0f} & "
                 f"{c['build_s']:.0f} & {c['recall10']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] & "
                 f"{c['ndcg10']:.3f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "tab_index.tex").write_text("\n".join(L), encoding="utf-8")

    o = agg.xs("open", level="mode") if "open" in agg.index.get_level_values("mode") else None
    if o is not None:
        L = ["\\begin{tabular}{l" + "r" * len(OPEN_RATES) + "}", "\\toprule",
             "Arrival rate (req/s) & " + " & ".join(str(r) for r in OPEN_RATES) + " \\\\", "\\midrule"]
        for cfg in ("flat", "hnsw_sq8"):
            L.append(f"{NAME[cfg]}: $p_{{50}}$ (ms) & " + " & ".join(
                _ms(o.loc[(cfg, r)][('p50', 'mean')]) for r in OPEN_RATES) + " \\\\")
            L.append(f"\\quad fail / SLA$_{{200}}$ (\\%) & " + " & ".join(
                f"{100 * o.loc[(cfg, r)][('err', 'mean')]:.0f}/{100 * o.loc[(cfg, r)][('sla200', 'mean')]:.0f}"
                for r in OPEN_RATES) + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        (TABLES / "tab_open.tex").write_text("\n".join(L), encoding="utf-8")


def macros(agg, off, comp, runs, meta):
    M = {}
    g = lambda cfg, c, k, s="mean": agg.loc[(cfg, "closed", c)][(k, s)]
    om = json.loads((RESULTS.parent / "cache" / "vdb" / "meta.json").read_text())
    M["NDocs"] = f"{off['n_docs']:,}".replace(",", "{,}")
    M["NQueries"] = f"{off['n_queries']:,}".replace(",", "{,}")
    M["EncodeMin"] = f"{om['encode_corpus_s'] / 60:.0f}"
    M["AvgQueryWords"] = f"{om['avg_query_words']:.1f}"
    M["NRequests"] = f"{int(runs.n_sent.sum()):,}".replace(",", "{,}")
    M["NRuns"] = str(runs.groupby(['config', 'rep']).ngroups)
    for cfg in ORDER:
        D = NAME[cfg].replace("-", "").replace("SQ8", "Sq")
        c = off["configs"][cfg]
        M[f"Rec{D}"] = f"{c['recall10']:.3f}"
        M[f"Ndcg{D}"] = f"{c['ndcg10']:.3f}"
        M[f"Size{D}"] = f"{c['size_mb']:.0f}"
        M[f"Srch{D}"] = _ms(c["search_ms"]["median"])
        for C, lv in ((1, "One"), (20, "Twenty"), (100, "Hundred")):
            M[f"Med{D}{lv}"] = _ms(g(cfg, C, "p50"))
            M[f"Pnn{D}{lv}"] = _ms(g(cfg, C, "p99"))
            M[f"Thr{D}{lv}"] = f"{g(cfg, C, 'thr'):.0f}"
            M[f"Fail{D}{lv}"] = f"{100 * g(cfg, C, 'err'):.1f}"
            M[f"Sla{D}{lv}"] = f"{100 * g(cfg, C, 'sla200'):.1f}"
    # first C at which each index breaks the 200 ms / 5 % guardrail (mean over runs)
    for cfg in ORDER:
        D = NAME[cfg].replace("-", "").replace("SQ8", "Sq")
        br = [c for c in CONCURRENCY if g(cfg, c, "sla200") > 0.05]
        M[f"Break{D}"] = str(br[0]) if br else "--"
    cc = comp[(comp.level == 100) & (comp.a == "flat") & (comp.b == "hnsw_sq8")]
    M["RatioHundredMin"] = f"{cc.ratio_p50.min():.1f}"
    M["RatioHundredMax"] = f"{cc.ratio_p50.max():.1f}"
    M["CliffHundredMin"] = f"{cc.cliffs_delta.min():.2f}"
    M["HLHundred"] = _ms(cc.hl_shift_ms.mean())
    M["SeparatedRuns"] = str(int(cc.separated.sum()))
    for (a, b), nm in [(("flat", "hnsw"), "Graph"), (("hnsw", "hnsw_sq8"), "Quant"),
                       (("flat", "flat_sq8"), "FlatQuant"), (("flat", "ivf"), "Ivf")]:
        x = comp[(comp.level == 100) & (comp.a == a) & (comp.b == b)]
        M[f"Ratio{nm}"] = f"{x.ratio_p50.mean():.2f}"
    M["EmbedShareHnswSqOne"] = f"{100 * g('hnsw_sq8', 1, 'embed_ms') / g('hnsw_sq8', 1, 'p50'):.0f}"
    M["SearchFlatOneMs"] = _ms(g("flat", 1, "search_ms"))
    M["SearchHnswSqOneMs"] = _ms(g("hnsw_sq8", 1, "search_ms"))
    M["QueueFlatHundred"] = _ms(g("flat", 100, "queue_ms"))
    M["QueueHnswSqHundred"] = _ms(g("hnsw_sq8", 100, "queue_ms"))
    M["EmbedOneMs"] = _ms(g("hnsw_sq8", 1, "embed_ms"))
    M["EmbedHundredMs"] = _ms(g("hnsw_sq8", 100, "embed_ms"))
    M["SearchFlatHundredMs"] = _ms(g("flat", 100, "search_ms"))
    cap = lambda cfg: max(g(cfg, c, "thr") for c in CONCURRENCY)
    M["CapFlat"] = f"{cap('flat'):.0f}"
    M["CapFlatSq"] = f"{cap('flat_sq8'):.0f}"
    M["CapAnnMin"] = f"{min(cap(c) for c in ('ivf', 'hnsw', 'hnsw_sq8')):.0f}"
    M["CapAnnMax"] = f"{max(cap(c) for c in ('ivf', 'hnsw', 'hnsw_sq8')):.0f}"
    q = comp[(comp.level == 100) & (comp.a == "hnsw") & (comp.b == "hnsw_sq8")]
    M["CliffQuantMin"] = f"{q.cliffs_delta.min():.2f}"
    M["CliffQuantMax"] = f"{q.cliffs_delta.max():.2f}"
    o = lambda cfg, r, k: agg.loc[(cfg, "open", r)][(k, "mean")]
    M["OpenFlatFiftyMed"] = _ms(o("flat", 50, "p50"))
    M["OpenFlatFiftySla"] = f"{100 * o('flat', 50, 'sla200'):.0f}"
    M["OpenFlatHundredFail"] = f"{100 * o('flat', 100, 'err'):.0f}"
    M["OpenHnswHundredMed"] = _ms(o("hnsw_sq8", 100, "p50"))
    M["OpenHnswTwoHundredMed"] = _ms(o("hnsw_sq8", 200, "p50"))
    M["OpenHnswTwoHundredSla"] = f"{100 * o('hnsw_sq8', 200, 'sla200'):.0f}"
    cf = off["configs"]
    M["MemRatioFlat"] = f"{cf['flat']['size_mb'] / cf['flat_sq8']['size_mb']:.1f}"
    M["MemRatioHnsw"] = f"{cf['hnsw']['size_mb'] / cf['hnsw_sq8']['size_mb']:.1f}"
    M["NdcgGapMax"] = f"{max(cf['flat']['ndcg10'] - cf[c]['ndcg10'] for c in ORDER):.3f}"
    M["RecMin"] = f"{min(cf[c]['recall10'] for c in ORDER):.3f}"
    M["SlowdownSqFlat"] = f"{cf['flat_sq8']['search_ms']['median'] / cf['flat']['search_ms']['median']:.1f}"
    M["SlowdownSqHnsw"] = f"{cf['hnsw_sq8']['search_ms']['median'] / cf['hnsw']['search_ms']['median']:.1f}"
    M["NFail"] = str(int(runs[runs['mode'] == 'closed'].n_fail.sum()))
    sc = off["scaling"]
    M["ScaleFlat"] = f"{sc[-1]['flat']['median'] / sc[0]['flat']['median']:.1f}"
    M["ScaleHnsw"] = f"{sc[-1]['hnsw_sq8']['median'] / sc[0]['hnsw_sq8']['median']:.1f}"
    M["ScaleN"] = f"{sc[-1]['n'] / sc[0]['n']:.0f}"
    M = {k: (f"$-${v[1:]}" if v.startswith("-") else v) for k, v in M.items()}
    txt = "% auto-generated by vdb/report.py -- do not edit\n" + "\n".join(
        f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items())
    (TABLES / "numbers.tex").write_text(txt + "\n", encoding="utf-8")
    return M


def run():
    off = json.loads((RESULTS / "offline.json").read_text())
    df = load_traces()
    runs, agg = aggregate(df)
    comp = comparisons(df)
    meta = json.loads((RESULTS / "server_meta.json").read_text())
    runs.to_csv(RESULTS / "per_run_stats.csv", index=False)
    comp.to_csv(RESULTS / "effect_sizes.csv", index=False)
    agg.to_csv(RESULTS / "summary_stats.csv")
    fig_architecture()
    fig_latency(agg)
    fig_tradeoff(off)
    fig_stages(agg)
    tables(agg, off, runs, meta)
    M = macros(agg, off, comp, runs, meta)
    print(json.dumps(M, indent=1))


if __name__ == "__main__":
    run()
