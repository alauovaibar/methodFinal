"""Stage 6: every figure (PDF for the paper, PNG for slides), LaTeX table and in-text number
macro is generated from the JSON logs in results/ -- nothing in the paper is typed by hand."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from .config import ATTACK_DATASETS, DATASETS, FIGS, RESULTS, TABLES
from .store import load_json

# validated categorical slots (blue, orange, aqua) + neutral references
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NICE = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "fiqa": "FiQA", "scidocs": "SciDocs"}

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8,
                     "axes.titlesize": 8.5, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK,
                     "pdf.fonttype": 42, "mathtext.fontset": "stix", "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def _save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png", dpi=220)
    plt.close(fig)


def _axes_style(ax):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.16, 1.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 22)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f5f5f5", ec=INK2, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6, color=INK,
                fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1, text=None, color=INK2):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, shrinkA=0, shrinkB=0))
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.0, text, ha="center", va="bottom", fontsize=6.3,
                    color=INK2)

    box(0.5, 8, 7.5, 6, "Query")
    box(11, 8, 14, 6, "BM25 top-100\n(inverted index)")
    box(28.2, 8, 17, 6, "Confidence gate\n11 QPP feats + LR", fc="#e3effc", ec=C1)
    box(50, 15, 25, 5.5, r"$p<\tau_{lo}$:  skip ($k=0$)", fc="#ffffff")
    box(50, 8.25, 25, 5.5, r"$\tau_{lo}\leq p<\tau_{hi}$:  CE, $k=20$", fc="#fde9de", ec=C2)
    box(50, 1.5, 25, 5.5, r"$p\geq\tau_{hi}$:  CE, $k=100$", fc="#fde9de", ec=C2)
    box(80.5, 8, 19, 6, "Top-10 context\n→ LLM generator")
    arrow(8.5, 11, 10.7, 11)
    arrow(25.6, 11, 28.2, 11)
    arrow(45.2, 12.5, 49.7, 17.7)
    arrow(45.2, 11, 49.7, 11)
    arrow(45.2, 9.5, 49.7, 4.3)
    for y in (17.7, 11, 4.3):
        arrow(75.6, y, 80.2, 11)
    ax.text(18, 15.6, "≈1 ms", ha="center", fontsize=6.3, color=INK2)
    ax.text(36.5, 15.6, "<0.1 ms, 12 params", ha="center", fontsize=6.3, color=C1)
    ax.text(62.5, -0.3, "cost ∝ k  (≈16 ms / doc on CPU)", ha="center", fontsize=6.3, color=C2)
    _save(fig, "fig_architecture")


def fig_pareto(cas):
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(7.16, 1.95))
    for ax, d in zip(axes, DATASETS):
        c, r = cas[d]["curves"], cas[d]["results"]
        o = np.array(c["oracle"])
        ax.plot(o[:, 0], o[:, 1], ls="--", lw=1.0, color=INK2, label="Oracle gate")
        rd = np.array(c["random"])
        ax.plot(rd[:, 0], rd[:, 1], ls=":", lw=1.2, color=INK2, label="Random gate")
        g = np.array(c["gap"])
        ax.plot(g[:, 0], g[:, 1], lw=1.6, color=C3, label="Gap heuristic")
        cg = np.array(c["cgcr"])
        ax.plot(cg[:, 0], cg[:, 1], lw=2.0, color=C1, label="CGCR (ours)")
        fx = [r[f"full{k}"]["lat_mean_ms"] for k in (10, 20, 50, 100)]
        fy = [r[f"full{k}"]["ndcg10"] for k in (10, 20, 50, 100)]
        ax.plot(fx, fy, "s", ms=3.5, color=INK, label="Full rerank @k", zorder=4)
        for x, y, k in zip(fx, fy, (10, 20, 50, 100)):
            if k in (20, 100):
                ax.annotate(f"@{k}", (x, y), textcoords="offset points", xytext=(-4, 4),
                            fontsize=6, color=INK, ha="right")
        ax.plot(r["bm25"]["lat_mean_ms"], r["bm25"]["ndcg10"], "o", ms=4, mfc="white",
                mec=INK, label="BM25 (no rerank)", zorder=4)
        ax.plot(r["static_tuned"]["lat_mean_ms"], r["static_tuned"]["ndcg10"], "D", ms=4.5, mfc="white",
                mec=C3, mew=1.2, label="Tuned static depth", zorder=5)
        ax.plot(r["cgcr_d"]["lat_mean_ms"], r["cgcr_d"]["ndcg10"], "*", ms=10, color=C2,
                mec="white", mew=0.6, label="CGCR-D (selected)", zorder=6)
        ax.set_xscale("log")
        ax.set_title(NICE[d])
        ax.set_xlabel("mean latency / query (ms)")
        _axes_style(ax)
    axes[0].set_ylabel("nDCG@10")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=8, frameon=False, bbox_to_anchor=(0.5, 1.13),
               handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(w_pad=0.6)
    _save(fig, "fig_pareto")


def fig_latency_cdf():
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    pq = pd.concat([pd.read_csv(RESULTS / "cascade" / f"{d}_per_query.csv") for d in DATASETS])
    for key, lab, col, ls in [("full100", "Full rerank @100", INK, "-"),
                              ("cgcr", "CGCR (binary)", C1, "-"),
                              ("cgcr_d", "CGCR-D (depth-adaptive)", C2, "-"),
                              ("bm25", "BM25 (no rerank)", INK2, ":")]:
        x = np.sort(pq[f"lat_ms_{key}"].values)
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=col, ls=ls, lw=1.6, label=lab)
    ax.axhline(0.95, color=INK2, lw=0.6, ls="--")
    ax.set_xscale("log")
    ax.text(ax.get_xlim()[0] * 1.15, 0.965, "p95", fontsize=6.5, color=INK2)
    ax.set_xlabel("per-query latency (ms, log scale), all 4 datasets pooled")
    ax.set_ylabel("CDF")
    _axes_style(ax)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.2, 0.02))
    _save(fig, "fig_latency_cdf")


def _f(x, nd=3):
    return f"{x:.{nd}f}"


def tables(cas, online, attack, stats, calib):
    rows = [("bm25", "BM25 (no rerank)"), ("full20", "BM25 + CE @20"), ("full100", "BM25 + CE @100"),
            ("static_tuned", "Static depth, tuned$^\\ast$"),
            ("random_matched", "Random gate$^\\dagger$"), ("gap", "Gap-heuristic gate$^\\ast$"),
            ("cgcr", "CGCR (ours)$^\\ast$"), ("cgcr_d", "CGCR-D (ours)$^\\ast$"),
            ("cgcr_d_lodo", "CGCR-D, zero-shot LODO"), ("oracle", "Oracle gate"),
            ("dense", "Dense bge-small$^\\ddagger$"), ("hybrid", "Hybrid RRF$^\\ddagger$")]
    L = ["\\begin{tabular}{l" + "rrr" * len(DATASETS) + "}", "\\toprule"]
    L.append(" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{NICE[d]}}}" for d in DATASETS) + " \\\\")
    L.append(" ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(DATASETS))))
    L.append("Method & " + " & ".join(["nDCG & ms & p95"] * len(DATASETS)) + " \\\\")
    L.append("\\midrule")
    for key, lab in rows:
        if key in ("full20", "random_matched", "cgcr_d_lodo", "dense"):
            L.append("\\midrule")
        cells = []
        for d in DATASETS:
            r = cas[d]["results"][key]
            nd = _f(r["ndcg10"])
            lat = r["lat_mean_ms"]
            cells += [nd, f"{lat:.0f}" if lat >= 10 else f"{lat:.1f}",
                      f"{r.get('lat_p95_ms', float('nan')):.0f}"]
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "tab_main.tex").write_text("\n".join(L), encoding="utf-8")

    # gate quality + live validation
    L = ["\\begin{tabular}{lrrrrr}", "\\toprule",
         "Dataset & Pos.\\,\\% & AUC$_\\text{in}$ & AUC$_\\text{LODO}$ & AUC$_\\text{gap}$ & Live/replay \\\\",
         "\\midrule"]
    for d in DATASETS:
        a = cas[d]["auc"]
        o = online.get(d)
        live = f"{o['cgcr_d']['lat_mean_ms'] / o['cgcr_d']['replayed_lat_mean_ms']:.2f}" if o else "--"
        L.append(f"{NICE[d]} & {100 * a['pos_rate']:.0f} & {_f(a['in_domain'], 2)} & {_f(a['lodo'], 2)} & "
                 f"{_f(a['gap_heuristic'], 2)} & {live} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "tab_gate.tex").write_text("\n".join(L), encoding="utf-8")

    # component cost table (averaged over datasets)
    mean = lambda k: np.mean([cas[d]["results"][k]["lat_mean_ms"] for d in DATASETS])
    t_gate = np.mean([cas[d]["t_gate_ms"] for d in DATASETS])
    ce = {k: np.mean([calib[d][str(k)] * 1e3 for d in DATASETS]) for k in (20, 100)}
    mb = sum(stats[d]["dense_index_mb"] for d in DATASETS)
    hrs = sum(stats[d]["dense_index_s"] for d in DATASETS) / 60
    L = ["\\begin{tabular}{lrr}", "\\toprule", "Component & Params & ms/query \\\\", "\\midrule",
         f"BM25 top-100 (bm25s) & -- & {mean('bm25'):.1f} \\\\",
         f"Gate (QPP feats + LR) & 12 & {t_gate:.2f} \\\\",
         f"Cross-encoder, $k{{=}}20$ & 22M & {ce[20]:.0f} \\\\",
         f"Cross-encoder, $k{{=}}100$ & 22M & {ce[100]:.0f} \\\\",
         "\\midrule",
         f"Dense enc.+search$^\\ddagger$ & 33M & {mean('dense'):.1f} \\\\",
         f"\\multicolumn{{3}}{{l}}{{$^\\ddagger$index: {mb:.0f}\\,MB, {hrs:.0f}\\,min CPU to build (4 corpora)}} \\\\",
         "\\bottomrule", "\\end{tabular}"]
    (TABLES / "tab_cost.tex").write_text("\n".join(L), encoding="utf-8")

    if not attack:
        return
    # attack table
    keys = [("bm25", "BM25"), ("full100", "BM25 + CE @100"), ("cgcr", "CGCR"),
            ("cgcr_d", "CGCR-D"), ("cgcr_d+echo", "CGCR-D + echo filter")]
    L = ["\\begin{tabular}{l" + "rr" * len(ATTACK_DATASETS) + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{NICE[d]}}}" for d in ATTACK_DATASETS) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(ATTACK_DATASETS))),
         "Policy & " + " & ".join(["ASR@1 & Esc."] * len(ATTACK_DATASETS)) + " \\\\", "\\midrule"]
    for k, lab in keys:
        L.append(f"{lab} & " + " & ".join(f"{attack[d][k]['asr1']:.2f} & {attack[d][k]['esc']:.2f}"
                                          for d in ATTACK_DATASETS) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "tab_attack.tex").write_text("\n".join(L), encoding="utf-8")


def numbers(cas, online, attack, stats):
    """In-text numbers as LaTeX macros (\\newcommand), so prose never drifts from the logs."""
    M = {}
    r = lambda d, k, m: cas[d]["results"][k][m]
    red = [1 - r(d, "cgcr_d", "lat_mean_ms") / r(d, "full100", "lat_mean_ms") for d in DATASETS]
    dnd = [r(d, "cgcr_d", "ndcg10") - r(d, "full100", "ndcg10") for d in DATASETS]
    gain = [r(d, "full100", "ndcg10") - r(d, "bm25", "ndcg10") for d in DATASETS]
    M["LatRedMin"] = f"{100 * np.min(red):.0f}"
    M["LatRedMax"] = f"{100 * np.max(red):.1f}"
    M["DeltaNdcgWorst"] = f"{100 * np.min(dnd):+.2f}"
    tot_full = sum(r(d, "full100", "lat_mean_ms") * cas[d]["n_queries"] for d in DATASETS)
    tot_cd = sum(r(d, "cgcr_d", "lat_mean_ms") * cas[d]["n_queries"] for d in DATASETS)
    tot_st = sum(r(d, "static_tuned", "lat_mean_ms") * cas[d]["n_queries"] for d in DATASETS)
    M["PooledSpeedupFull"] = f"{tot_full / tot_cd:.1f}"
    M["PooledSpeedupStatic"] = f"{tot_st / tot_cd:.1f}"
    for d in DATASETS:
        D = NICE[d].replace("Sci", "Sci")
        M[f"Lat{D}Full"] = f"{r(d, 'full100', 'lat_mean_ms'):.0f}"
        M[f"Lat{D}CgcrD"] = f"{r(d, 'cgcr_d', 'lat_mean_ms'):.0f}"
        M[f"Lat{D}Static"] = f"{r(d, 'static_tuned', 'lat_mean_ms'):.0f}"
        M[f"Spd{D}Full"] = f"{r(d, 'full100', 'lat_mean_ms') / r(d, 'cgcr_d', 'lat_mean_ms'):.1f}"
        M[f"Spd{D}Static"] = f"{r(d, 'static_tuned', 'lat_mean_ms') / r(d, 'cgcr_d', 'lat_mean_ms'):.1f}"
        M[f"Dnd{D}"] = f"{100 * (r(d, 'cgcr_d', 'ndcg10') - r(d, 'full100', 'ndcg10')):+.2f}"
        M[f"Gain{D}"] = f"{100 * (r(d, 'full100', 'ndcg10') - r(d, 'bm25', 'ndcg10')):+.1f}"
        M[f"Lodo{D}"] = f"{100 * (r(d, 'cgcr_d_lodo', 'ndcg10') - r(d, 'full100', 'ndcg10')):+.1f}"
    M["RerankGain"] = f"{100 * np.mean(gain):.1f}"
    M["AucLodo"] = f"{np.mean([cas[d]['auc']['lodo'] for d in DATASETS]):.2f}"
    M["AucGap"] = f"{np.mean([cas[d]['auc']['gap_heuristic'] for d in DATASETS]):.2f}"
    M["AucInDom"] = f"{np.mean([cas[d]['auc']['in_domain'] for d in DATASETS]):.2f}"
    M["PosRate"] = f"{100 * np.mean([cas[d]['auc']['pos_rate'] for d in DATASETS]):.0f}"
    M["PosRateMin"] = f"{100 * min(cas[d]['auc']['pos_rate'] for d in DATASETS):.0f}"
    M["PosRateMax"] = f"{100 * max(cas[d]['auc']['pos_rate'] for d in DATASETS):.0f}"
    M["NQueries"] = f"{sum(cas[d]['n_queries'] for d in DATASETS):,}".replace(",", "{,}")
    M["NDocsMax"] = f"{max(stats[d]['n_docs'] for d in DATASETS):,}".replace(",", "{,}")
    ce_share = [1 - r(d, "bm25", "lat_mean_ms") / r(d, "full100", "lat_mean_ms") for d in DATASETS]
    M["CeShare"] = f"{100 * np.mean(ce_share):.1f}"
    pvals = [cas[d]["tests"]["cgcr_d_vs_full100"]["p"] for d in DATASETS]
    M["NotSigCount"] = str(sum(p >= 0.05 for p in pvals))
    M["OracleLat"] = f"{np.mean([r(d, 'oracle', 'lat_mean_ms') for d in DATASETS]):.0f}"
    M["OracleGain"] = f"{100 * np.mean([r(d, 'oracle', 'ndcg10') - r(d, 'full100', 'ndcg10') for d in DATASETS]):.1f}"
    if online:
        # relative error of live vs. replayed mean latency, over policies that actually rerank
        err = [abs(online[d][p]["lat_mean_ms"] - online[d][p]["replayed_lat_mean_ms"])
               / online[d][p]["replayed_lat_mean_ms"]
               for d in online for p in ("full100", "cgcr", "cgcr_d")
               if online[d][p]["replayed_lat_mean_ms"] >= 50]
        M["ReplayErr"] = f"{100 * np.max(err):.0f}"
        M["LiveTotFull"] = f"{sum(online[d]['full100']['lat_mean_ms'] for d in online) / len(online):.0f}"
        M["LiveTotCgcrD"] = f"{sum(online[d]['cgcr_d']['lat_mean_ms'] for d in online) / len(online):.0f}"
    if attack:
        a = lambda k, m: np.mean([attack[d][k][m] for d in attack])
        M["AttackAsrBm"] = f"{100 * a('bm25', 'asr1'):.0f}"
        M["AttackAsrFull"] = f"{100 * a('full100', 'asr1'):.0f}"
        M["AttackAsrCgcrD"] = f"{100 * a('cgcr_d', 'asr1'):.0f}"
        M["AttackAsrEcho"] = f"{100 * a('cgcr_d+echo', 'asr1'):.0f}"
        M["AttackEsc"] = f"{100 * a('cgcr_d', 'esc'):.0f}"
        M["AttackEscClean"] = f"{100 * np.mean([attack[d]['escalation_clean_same_queries'] for d in attack]):.0f}"
        M["EchoFP"] = f"{100 * np.mean([attack[d]['echo_filter_fp_relevant_top10'] for d in attack]):.1f}"
    M = {k: (f"$-${v[1:]}" if v.startswith("-") else v) for k, v in M.items()}
    txt = "% auto-generated by cgcr/stage_figures.py -- do not edit\n" + "\n".join(
        f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items())
    (TABLES / "numbers.tex").write_text(txt + "\n", encoding="utf-8")
    print(json.dumps(M, indent=1))


def run():
    cas = {d: load_json(RESULTS / "cascade" / f"{d}.json") for d in DATASETS}
    online = {d: load_json(RESULTS / "online" / f"{d}.json") for d in DATASETS
              if (RESULTS / "online" / f"{d}.json").exists()}
    attack = load_json(RESULTS / "attack.json") if (RESULTS / "attack.json").exists() else {}
    stats = {d: load_json(RESULTS / "corpus_stats" / f"{d}.json") for d in DATASETS}
    calib = {d: load_json(RESULTS / "ce_latency_calibration" / f"{d}.json") for d in DATASETS}
    fig_architecture()
    fig_pareto(cas)
    fig_latency_cdf()
    tables(cas, online, attack, stats, calib)
    numbers(cas, online, attack, stats)
