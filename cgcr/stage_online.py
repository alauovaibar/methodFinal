"""Stage 4: live end-to-end serving benchmark. Each test query is served by Full-100, CGCR and
CGCR-D with real models (policies interleaved per query to cancel thermal / cache drift), to
validate that the latencies replayed in stage `cascade` match wall-clock behaviour."""
import time

import numpy as np
import pandas as pd

from .config import CACHE, ONLINE_N, RESULTS, SEED
from .data import load
from .gate import features, gate_score
from .metrics import ndcg
from .retrieval import BM25, lexical_stage, load_cross_encoder
from .stage_cascade import reranked
from .store import load_json, save_json

POLICIES = ["full100", "cgcr", "cgcr_d"]


def run(dsets):
    pols = load_json(RESULTS / "policies.json")
    ce = load_cross_encoder()
    for name in dsets:
        ds = load(name)
        bm = BM25(ds.doc_texts)
        did = np.array(ds.doc_ids)
        P = pols[name]

        def serve(qtext, policy):
            t0 = time.perf_counter()
            r = lexical_stage(qtext, bm)
            if policy == "full100":
                k = 100
            else:
                p = P[policy]
                s = gate_score(P["gate"], features(r, r["qstats"]))[0]
                k = p["k_hi"] if s >= p["tau_hi"] else (p["k_lo"] if s >= p["tau_lo"] else 0)
            ids = r["bm25_ids"]
            if k > 0 and len(ids):
                sc = ce.predict([(qtext, ds.doc_texts[d]) for d in ids[:k]], batch_size=128,
                                show_progress_bar=False)
                ids = reranked(ids, np.asarray(sc), k)
            return ids, time.perf_counter() - t0, k

        for q in ds.qids[:10]:
            for p in POLICIES:
                serve(ds.queries[q], p)
        log = {p: dict(lat=[], ndcg=[], depth=[]) for p in POLICIES}
        rng = np.random.default_rng(SEED)
        sample = sorted(rng.choice(ds.qids, size=min(ONLINE_N, len(ds.qids)), replace=False))
        for i, q in enumerate(sample):
            for j in range(len(POLICIES)):
                p = POLICIES[(i + j) % len(POLICIES)]
                ids, t, k = serve(ds.queries[q], p)
                log[p]["lat"].append(t)
                log[p]["ndcg"].append(ndcg(did[ids].tolist(), ds.qrels[q]))
                log[p]["depth"].append(k)
        pq = pd.read_csv(RESULTS / "cascade" / f"{name}_per_query.csv", dtype={"qid": str})
        pq = pq.set_index("qid").loc[sample]
        t_gate = load_json(RESULTS / "cascade" / f"{name}.json")["t_gate_ms"]
        out = {"n_queries": len(sample)}
        for p in POLICIES:
            lat = np.array(log[p]["lat"])
            # replayed latency for the depths chosen live: measured first stage + gate + CE cost
            rep = [pq.at[q, "lat_first_ms"] + (t_gate if p != "full100" else 0.0) + pq.at[q, f"tce_ms_k{k}"]
                   for q, k in zip(sample, log[p]["depth"])]
            out[p] = dict(ndcg10=float(np.mean(log[p]["ndcg"])), lat_mean_ms=float(lat.mean() * 1e3),
                          lat_p50_ms=float(np.percentile(lat, 50) * 1e3),
                          lat_p95_ms=float(np.percentile(lat, 95) * 1e3),
                          escalation=float(np.mean(np.array(log[p]["depth"]) > 0)),
                          replayed_lat_mean_ms=float(np.mean(rep)))
        out["speedup_mean_cgcr_d"] = out["full100"]["lat_mean_ms"] / out["cgcr_d"]["lat_mean_ms"]
        out["speedup_mean_cgcr"] = out["full100"]["lat_mean_ms"] / out["cgcr"]["lat_mean_ms"]
        save_json(out, RESULTS / "online" / f"{name}.json")
        print(f"[online] {name}: " + "  ".join(
            f"{p} {out[p]['ndcg10']:.4f}/{out[p]['lat_mean_ms']:.0f}ms (replay {out[p]['replayed_lat_mean_ms']:.0f})"
            for p in POLICIES))


if __name__ == "__main__":
    import sys
    run(sys.argv[1:])
