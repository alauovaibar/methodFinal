"""Stage 3: evaluate static baselines and gated cascades.

Main protocol: in-domain 5-fold cross-fitting (gate + operating point fit on 4 folds, applied to
the 5th). Secondary protocol: zero-shot leave-one-dataset-out (LODO) gate with a robust
(worst-training-domain) operating point.

Every policy is replayed from the cached per-query first-stage results, cross-encoder scores and
measured latencies, so the whole sweep is exact and cheap. The operating point of each gated
policy is selected on training queries only (min mean latency s.t. nDCG@10 within
QUALITY_EPS of full reranking) and then applied unchanged to held-out queries.
Stage `online` re-runs the selected policies live to validate the replayed latencies."""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

from .config import BUDGETS, CACHE, DEPTHS, FIRST_STAGE, QUALITY_EPS, RESULTS, SEED
from .data import load
from .gate import FEATURES, depths_from_scores, features, fit_gate, gate_score
from .metrics import mrr, ndcg, paired_bootstrap, recall
from .retrieval import BM25
from .store import load_pkl, save_json

LEVELS = [0] + DEPTHS  # 0 = no reranking (BM25 order)
K_HI, K_LO = 100, 20


def reranked(ids, ce_scores, k):
    if k == 0:
        return ids
    k = min(k, len(ids))
    order = np.argsort(-ce_scores[:k], kind="stable")
    return np.concatenate([ids[:k][order], ids[k:]])


def build_table(name):
    ds = load(name)
    recs = load_pkl(CACHE / "first_stage" / f"{name}.pkl")
    ce = load_pkl(CACHE / "ce" / f"{name}_{FIRST_STAGE}.pkl")
    bm = BM25(ds.doc_texts)  # only for query IDF statistics (same tokenizer as the index)
    did = np.array(ds.doc_ids)
    nq = len(ds.qids)
    ND = np.zeros((nq, len(LEVELS)))
    TCE = np.zeros((nq, len(LEVELS)))
    base = {m: np.zeros(nq) for m in ["dense_ndcg", "hybrid_ndcg", "bm25_r100", "bm25_r10",
                                       "rr100_r10", "bm25_mrr", "rr100_mrr"]}
    X = np.zeros((nq, len(FEATURES)))
    lat_first, lat_dense, lat_hybrid = np.zeros(nq), np.zeros(nq), np.zeros(nq)
    qstats = {q: bm.query_stats(ds.queries[q]) for q in ds.qids}
    calib = ce["calib"]
    for i, q in enumerate(ds.qids):
        r, rel, s = recs[q], ds.qrels[q], ce["scores"][q]
        for j, lvl in enumerate(LEVELS):
            ranked = did[reranked(r["bm25_ids"], s, lvl)].tolist()
            ND[i, j] = ndcg(ranked, rel)
            TCE[i, j] = 0.0 if lvl == 0 else ce["t100"][q] * calib[lvl] / calib[100]
            if lvl == 0:
                base["bm25_r100"][i] = recall(ranked, rel, 100)
                base["bm25_r10"][i] = recall(ranked, rel, 10)
                base["bm25_mrr"][i] = mrr(ranked, rel)
            if lvl == 100:
                base["rr100_r10"][i] = recall(ranked, rel, 10)
                base["rr100_mrr"][i] = mrr(ranked, rel)
        base["dense_ndcg"][i] = ndcg(did[r["dense_ids"]].tolist(), rel)
        base["hybrid_ndcg"][i] = ndcg(did[r["hyb_ids"]].tolist(), rel)
        X[i] = features(r, qstats[q])
        lat_first[i] = r["t_bm25"]
        lat_dense[i] = r["t_qenc"] + r["t_dsearch"]
        lat_hybrid[i] = r["t_bm25"] + lat_dense[i] + r["t_fuse"]
    # measured cost of query statistics + feature extraction + gate inference (per gated query)
    g0 = fit_gate(X, (ND[:, -1] > ND[:, 0]).astype(int))
    ts = []
    for q in ds.qids[:200]:
        t0 = time.perf_counter()
        gate_score(g0, features(recs[q], bm.query_stats(ds.queries[q])))
        ts.append(time.perf_counter() - t0)
    return dict(name=name, qids=ds.qids, ND=ND, TCE=TCE, X=X, base=base, lat_first=lat_first,
                lat_dense=lat_dense, lat_hybrid=lat_hybrid, t_gate=float(np.median(ts)),
                qlen=X[:, FEATURES.index("log_qlen")])


def replay(T, depth, gated=True):
    idx = np.array([LEVELS.index(int(d)) for d in depth])
    rows = np.arange(len(idx))
    nd = T["ND"][rows, idx]
    lat = T["lat_first"] + (T["t_gate"] if gated else 0.0) + T["TCE"][rows, idx]
    return nd, lat


def summary(nd, lat, depth):
    depth = np.asarray(depth)
    return dict(ndcg10=float(nd.mean()), lat_mean_ms=float(lat.mean() * 1e3),
                lat_p50_ms=float(np.percentile(lat, 50) * 1e3),
                lat_p95_ms=float(np.percentile(lat, 95) * 1e3),
                lat_p99_ms=float(np.percentile(lat, 99) * 1e3),
                escalation=float((depth > 0).mean()), avg_depth=float(depth.mean()))


def pool(tables):
    T = {k: np.concatenate([t[k] for t in tables]) for k in ["ND", "TCE", "X", "lat_first"]}
    T["t_gate"] = np.concatenate([np.full(len(t["qids"]), t["t_gate"]) for t in tables])
    return T


def thresholds(scores, b_hi, b_lo):
    tau_hi = np.inf if b_hi <= 0 else float(np.quantile(scores, 1 - b_hi))
    tot = b_hi + b_lo
    tau_lo = np.inf if tot <= 0 else float(np.quantile(scores, max(0.0, 1 - tot)))
    return tau_hi, min(tau_lo, tau_hi)


def select(Ttr, s_tr, family):
    """Cheapest (mean latency) policy on the training pool within QUALITY_EPS of full reranking."""
    target = Ttr["ND"][:, LEVELS.index(100)].mean() - QUALITY_EPS
    best = None
    for b_hi in BUDGETS:
        for b_lo in (BUDGETS if family == "depth" else [0.0]):
            if b_hi + b_lo > 1 + 1e-9:
                continue
            th, tl = thresholds(s_tr, b_hi, b_lo)
            dep = depths_from_scores(s_tr, th, tl, K_HI, K_LO)
            nd, lat = replay(Ttr, dep)
            if nd.mean() >= target and (best is None or lat.mean() < best["train_lat"]):
                best = dict(b_hi=b_hi, b_lo=b_lo, tau_hi=th, tau_lo=tl, k_hi=K_HI, k_lo=K_LO,
                            train_ndcg=float(nd.mean()), train_lat=float(lat.mean()))
    return best


def cv_scores(X, y):
    s = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        s[va] = gate_score(fit_gate(X[tr], y[tr]), X[va])
    return s


def subset(T, idx):
    out = dict(T)
    for k in ["ND", "TCE", "X", "lat_first", "qlen"]:
        out[k] = T[k][idx]
    out["qids"] = [T["qids"][j] for j in idx]
    return out


def select_robust(Ts, ss, family):
    """Cheapest policy that stays within QUALITY_EPS of full reranking on *every* training domain."""
    best = None
    for b_hi in BUDGETS:
        for b_lo in (BUDGETS if family == "depth" else [0.0]):
            if b_hi + b_lo > 1 + 1e-9:
                continue
            th, tl = thresholds(np.concatenate(ss), b_hi, b_lo)
            ok, lat, n = True, 0.0, 0
            for T, s in zip(Ts, ss):
                nd, l = replay(T, depths_from_scores(s, th, tl, K_HI, K_LO))
                ok &= nd.mean() >= T["ND"][:, -1].mean() - QUALITY_EPS
                lat, n = lat + l.sum(), n + len(l)
            if ok and (best is None or lat / n < best["train_lat"]):
                best = dict(b_hi=b_hi, b_lo=b_lo, tau_hi=th, tau_lo=tl, k_hi=K_HI, k_lo=K_LO,
                            train_lat=float(lat / n))
    return best


def label(T):
    return (T["ND"][:, -1] > T["ND"][:, 0]).astype(int)


def heur(T):
    return -T["X"][:, 1]  # gap heuristic: small relative BM25 top-1/top-2 gap => escalate


def crossfit(T):
    """In-domain protocol: 5-fold cross-fitting. Gate and operating point are fit on 4 folds
    (operating point on their out-of-fold scores) and applied to the held-out fold."""
    n, y = len(T["qids"]), label(T)
    dep = {k: np.zeros(n, int) for k in ["cgcr", "cgcr_d", "gap", "static_tuned"]}
    s_cf = np.zeros(n)
    curve_dep = {k: np.zeros((len(BUDGETS), n), int) for k in ["cgcr", "gap"]}
    for tr, va in KFold(5, shuffle=True, random_state=SEED).split(np.arange(n)):
        Ttr = subset(T, tr)
        # tuned static baseline: cheapest single depth within QUALITY_EPS on the training folds
        ok = Ttr["ND"].mean(0) >= Ttr["ND"][:, -1].mean() - QUALITY_EPS
        dep["static_tuned"][va] = LEVELS[int(np.argmax(ok))]
        s_tr = cv_scores(Ttr["X"], y[tr])
        g = fit_gate(Ttr["X"], y[tr])
        s_va = gate_score(g, T["X"][va])
        s_cf[va] = s_va
        h_tr, h_va = heur(Ttr), heur(T)[va]
        for key, fam, st, sv in [("cgcr", "binary", s_tr, s_va), ("cgcr_d", "depth", s_tr, s_va),
                                 ("gap", "binary", h_tr, h_va)]:
            p = select(Ttr, st, fam)
            dep[key][va] = depths_from_scores(sv, p["tau_hi"], p["tau_lo"], K_HI, K_LO)
        for key, st, sv in [("cgcr", s_tr, s_va), ("gap", h_tr, h_va)]:
            for bi, b in enumerate(BUDGETS):
                th, tl = thresholds(st, b, 0.0)
                curve_dep[key][bi, va] = depths_from_scores(sv, th, tl, K_HI, K_LO)
    return dep, s_cf, curve_dep


def deploy_policy(T):
    """Policy shipped for the live benchmark / attack: gate fit on all in-domain queries."""
    y = label(T)
    s = cv_scores(T["X"], y)
    return dict(gate=fit_gate(T["X"], y), cgcr=select(T, s, "binary"), cgcr_d=select(T, s, "depth"))


def run(dsets):
    tabs = {d: build_table(d) for d in dsets}
    policies, rows = {}, []
    for test in dsets:
        T = tabs[test]
        nq, y = len(T["qids"]), label(T)
        dep, s_cf, curve_dep = crossfit(T)
        # zero-shot transfer: leave-one-dataset-out gate, robust (worst-domain) operating point
        tr_names = [d for d in dsets if d != test]
        Xtr = np.concatenate([tabs[d]["X"] for d in tr_names])
        ytr = np.concatenate([label(tabs[d]) for d in tr_names])
        s_all, ss, i = cv_scores(Xtr, ytr), [], 0
        for d in tr_names:
            ss.append(s_all[i:i + len(tabs[d]["qids"])])
            i += len(tabs[d]["qids"])
        g_lodo = fit_gate(Xtr, ytr)
        s_lodo = gate_score(g_lodo, T["X"])
        for key, fam in [("cgcr_lodo", "binary"), ("cgcr_d_lodo", "depth")]:
            p = select_robust([tabs[d] for d in tr_names], ss, fam)
            dep[key] = depths_from_scores(s_lodo, p["tau_hi"], p["tau_lo"], K_HI, K_LO)
        policies[test] = deploy_policy(T)
        res, perq = {}, {"qid": T["qids"]}

        def add(key, nd, lat, d):
            res[key] = summary(nd, lat, d)
            perq[f"ndcg_{key}"], perq[f"lat_ms_{key}"] = nd, lat * 1e3

        z = np.zeros(nq, int)
        add("bm25", *replay(T, z, gated=False), z)
        add("dense", T["base"]["dense_ndcg"], T["lat_dense"], z)
        add("hybrid", T["base"]["hybrid_ndcg"], T["lat_hybrid"], z)
        for k in DEPTHS:
            dk = np.full(nq, k)
            add(f"full{k}", *replay(T, dk, gated=False), dk)
        add("static_tuned", *replay(T, dep["static_tuned"], gated=False), dep["static_tuned"])
        perq["depth_static_tuned"] = dep["static_tuned"]
        for key in ["cgcr", "cgcr_d", "gap", "cgcr_lodo", "cgcr_d_lodo"]:
            add(key, *replay(T, dep[key]), dep[key])
            perq[f"depth_{key}"] = dep[key]
        best = T["ND"].argmax(1)  # first (= cheapest) level reaching the per-query max
        dep_or = np.array([LEVELS[j] for j in best])
        add("oracle", *replay(T, dep_or), dep_or)
        rng = np.random.default_rng(SEED)
        esc = res["cgcr"]["escalation"]
        rnd = [replay(T, np.where(rng.random(nq) < esc, 100, 0)) for _ in range(50)]
        res["random_matched"] = dict(ndcg10=float(np.mean([r[0].mean() for r in rnd])),
                                     lat_mean_ms=float(np.mean([r[1].mean() for r in rnd]) * 1e3),
                                     lat_p95_ms=float(np.mean([np.percentile(r[1], 95) for r in rnd]) * 1e3),
                                     escalation=esc)
        perq["gate_score"] = s_cf
        for j, L in enumerate(LEVELS):  # per-level costs, used to validate the live benchmark
            perq[f"tce_ms_k{L}"] = T["TCE"][:, j] * 1e3
        perq["lat_first_ms"] = T["lat_first"] * 1e3
        curves = {"budget": BUDGETS}
        for key in ["cgcr", "gap"]:
            pts = []
            for bi in range(len(BUDGETS)):
                nd, lat = replay(T, curve_dep[key][bi])
                pts.append([lat.mean() * 1e3, nd.mean(), float((curve_dep[key][bi] > 0).mean())])
            curves[key] = pts
        gain = T["ND"][:, -1] - T["ND"][:, 0]
        order = np.argsort(-gain, kind="stable")
        pts = []
        for b in BUDGETS:
            d = np.zeros(nq, int)
            d[order[: int(round(b * nq))]] = 100
            nd, lat = replay(T, d)
            pts.append([lat.mean() * 1e3, nd.mean(), b])
        curves["oracle"] = pts
        curves["random"] = [[(T["lat_first"].mean() + b * T["TCE"][:, -1].mean()) * 1e3,
                             (1 - b) * T["ND"][:, 0].mean() + b * T["ND"][:, -1].mean(), b]
                            for b in BUDGETS]
        auc = dict(in_domain=float(roc_auc_score(y, s_cf)), lodo=float(roc_auc_score(y, s_lodo)),
                   gap_heuristic=float(roc_auc_score(y, heur(T))), pos_rate=float(y.mean()))
        tests = {}
        for a, b in [("cgcr", "full100"), ("cgcr_d", "full100"), ("cgcr_d", "bm25"), ("gap", "full100"),
                     ("cgcr_d_lodo", "full100"), ("cgcr_d", "static_tuned")]:
            m, ci, p = paired_bootstrap(perq[f"ndcg_{a}"], perq[f"ndcg_{b}"], seed=SEED)
            tests[f"{a}_vs_{b}"] = dict(mean_diff=m, ci95=ci, p=p)
        terc = np.unique(np.quantile(T["qlen"], [1 / 3, 2 / 3]))
        bucket = np.digitize(T["qlen"], terc)
        by_len = [dict(bucket=int(k), n=int((bucket == k).sum()),
                       mean_gain=float(gain[bucket == k].mean()),
                       esc_cgcr_d=float((dep["cgcr_d"][bucket == k] > 0).mean()))
                  for k in np.unique(bucket)]
        recall_info = {k: float(v.mean()) for k, v in T["base"].items()}
        save_json(dict(dataset=test, n_queries=nq, t_gate_ms=T["t_gate"] * 1e3, results=res,
                       curves=curves, auc=auc, tests=tests, by_query_length=by_len,
                       recall=recall_info, policy=policies[test]), RESULTS / "cascade" / f"{test}.json")
        pd.DataFrame(perq).to_csv(RESULTS / "cascade" / f"{test}_per_query.csv", index=False)
        for key, v in res.items():
            rows.append(dict(dataset=test, method=key, **v))
        print(f"[cascade] {test}: full100 {res['full100']['ndcg10']:.4f}/{res['full100']['lat_mean_ms']:.0f}ms"
              + "".join(f"  {k} {res[k]['ndcg10']:.4f}/{res[k]['lat_mean_ms']:.0f}ms"
                        for k in ["static_tuned", "cgcr", "cgcr_d", "gap", "cgcr_d_lodo"])
              + f"  AUC in {auc['in_domain']:.3f} lodo {auc['lodo']:.3f}")
    save_json(policies, RESULTS / "policies.json")
    pd.DataFrame(rows).to_csv(RESULTS / "main_table.csv", index=False)
