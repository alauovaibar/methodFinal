"""Stages 1-2: first-stage retrieval (BM25, dense, hybrid) and cross-encoder scoring of the
BM25 top-100 for every test query, with per-query wall-clock timings (batch size 1 query,
fixed CPU thread budget), as in an online RAG service."""
import time

import numpy as np

from .config import CACHE, FIRST_STAGE, RESULTS, SEED
from .data import load
from .retrieval import BM25, Dense, first_stage, load_cross_encoder
from .store import load_json, save_json, save_pkl


def run_first_stage(name: str):
    out = CACHE / "first_stage" / f"{name}.pkl"
    if out.exists():
        return
    ds = load(name)
    print(f"[first-stage] {name}: {len(ds.doc_texts)} docs, {len(ds.qids)} queries")
    bm = BM25(ds.doc_texts)
    t0 = time.perf_counter()
    dn = Dense(ds.doc_texts, CACHE / "emb" / f"{name}.npy")
    dense_build = time.perf_counter() - t0
    for q in ds.qids[:10]:  # warm-up (excluded from timings)
        first_stage(ds.queries[q], bm, dn)
    recs = {}
    for q in ds.qids:
        recs[q] = first_stage(ds.queries[q], bm, dn)
    save_pkl(recs, out)
    stats = dict(n_docs=len(ds.doc_texts), n_queries=len(ds.qids),
                 bm25_index_s=bm.build_s, dense_index_s=dense_build,
                 dense_index_mb=dn.emb.nbytes / 2**20,
                 avg_doc_words=float(np.mean([len(t.split()) for t in ds.doc_texts])),
                 avg_query_words=float(np.mean([len(ds.queries[q].split()) for q in ds.qids])))
    save_json(stats, RESULTS / "corpus_stats" / f"{name}.json")


def run_rerank(name: str, ce=None):
    out = CACHE / "ce" / f"{name}_{FIRST_STAGE}.pkl"
    if out.exists():
        return
    from .store import load_pkl
    ds = load(name)
    recs = load_pkl(CACHE / "first_stage" / f"{name}.pkl")
    ce = ce or load_cross_encoder()
    pairs_of = lambda q, k: [(ds.queries[q], ds.doc_texts[d]) for d in recs[q][f"{FIRST_STAGE}_ids"][:k]]
    for q in ds.qids[:5]:
        ce.predict(pairs_of(q, 100), batch_size=128, show_progress_bar=False)
    scores, t100 = {}, {}
    for i, q in enumerate(ds.qids):
        p = pairs_of(q, 100)
        t0 = time.perf_counter()
        s = ce.predict(p, batch_size=128, show_progress_bar=False)
        t100[q] = time.perf_counter() - t0
        scores[q] = np.asarray(s, np.float32)
        if i % 200 == 0:
            print(f"[rerank] {name} {i}/{len(ds.qids)}  {t100[q]*1000:.0f} ms")
    # latency calibration: median CE time as a function of depth k on a fixed query sample
    rng = np.random.default_rng(SEED)
    sample = rng.choice(ds.qids, size=min(60, len(ds.qids)), replace=False)
    calib = {}
    for k in (10, 20, 50, 100):
        ts = []
        for q in sample:
            p = pairs_of(q, k)
            t0 = time.perf_counter()
            ce.predict(p, batch_size=128, show_progress_bar=False)
            ts.append(time.perf_counter() - t0)
        calib[k] = float(np.median(ts))
    save_pkl(dict(scores=scores, t100=t100, calib=calib), out)
    save_json(calib, RESULTS / "ce_latency_calibration" / f"{name}.json")


if __name__ == "__main__":  # one dataset per process keeps peak memory low
    import sys
    run_first_stage(sys.argv[1])
    run_rerank(sys.argv[1])
