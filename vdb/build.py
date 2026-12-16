"""Stage 2: build the five indexes, then measure offline (no concurrent load):
Recall@10 against exact search, nDCG@10 against the human qrels, single-query search time,
index size and build time; parameter sweeps (efSearch, nprobe) and corpus-size scaling."""
import json
import time

import faiss
import numpy as np

from cgcr.data import load
from cgcr.metrics import ndcg

from .config import (BOOT, CACHE, CONFIGS, DATASET, DIM, EF_SWEEP, HNSW_EF_CONSTRUCTION,
                     HNSW_EF_SEARCH, HNSW_M, IVF_NLIST, IVF_NPROBE, N_SCALE, NPROBE_SWEEP,
                     RESULTS, SEED, TOPK)

IP = faiss.METRIC_INNER_PRODUCT
SQ8 = faiss.ScalarQuantizer.QT_8bit  # 8 bits per dimension, per-dimension min/max fitted on the corpus


def make(cfg, X):
    if cfg == "flat":
        idx = faiss.IndexFlatIP(DIM)
    elif cfg == "flat_sq8":
        idx = faiss.IndexScalarQuantizer(DIM, SQ8, IP)
    elif cfg == "hnsw":
        idx = faiss.IndexHNSWFlat(DIM, HNSW_M, IP)
        idx.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    elif cfg == "hnsw_sq8":
        idx = faiss.IndexHNSWSQ(DIM, SQ8, HNSW_M, IP)
        idx.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    elif cfg == "ivf":
        idx = faiss.IndexIVFFlat(faiss.IndexFlatIP(DIM), DIM, IVF_NLIST, IP)
    else:
        raise ValueError(cfg)
    t0 = time.perf_counter()
    if not idx.is_trained:
        rng = np.random.default_rng(SEED)
        sample = X[np.sort(rng.choice(len(X), size=min(len(X), 200_000), replace=False))]
        idx.train(sample)
    idx.add(X)
    return idx, time.perf_counter() - t0


def set_search(idx, cfg, param=None):
    if cfg.startswith("hnsw"):
        idx.hnsw.efSearch = param or HNSW_EF_SEARCH
    elif cfg == "ivf":
        idx.nprobe = param or IVF_NPROBE


def search_excl_self(idx, Q, self_ids):
    """Top-10 after dropping the query's own corpus entry (BEIR Quora queries are corpus questions)."""
    faiss.omp_set_num_threads(8)
    _, I = idx.search(Q, TOPK + 1)
    out = np.empty((len(Q), TOPK), dtype=np.int64)
    for r in range(len(Q)):
        row = [i for i in I[r] if i != self_ids[r] and i >= 0][:TOPK]
        out[r, :len(row)] = row
        out[r, len(row):] = -1
    return out


def single_query_ms(idx, Q, n=1000):
    """Per-query search time with one thread, one query at a time (no batching)."""
    faiss.omp_set_num_threads(1)
    t = []
    for q in Q[:n]:
        t0 = time.perf_counter()
        idx.search(q[None, :], TOPK)
        t.append(time.perf_counter() - t0)
    faiss.omp_set_num_threads(8)
    t = np.array(t[10:]) * 1e3  # drop the first few (cache warm-up)
    return dict(median=float(np.median(t)), p95=float(np.percentile(t, 95)))


def recall_at_k(I, G):
    return np.array([len(set(a[a >= 0]) & set(g[g >= 0])) / TOPK for a, g in zip(I, G)])


def boot_ci(v, seed=SEED):
    rng = np.random.default_rng(seed)
    m = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(BOOT // 10)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def quality(I, ds, did):
    nd = np.array([ndcg([did[i] for i in row if i >= 0], ds.qrels[q], 10) for row, q in zip(I, ds.qids)])
    return nd


def run():
    ds = load(DATASET)
    X = np.ascontiguousarray(np.load(CACHE / "docs.npy"))
    Q = np.load(CACHE / "queries.npy")
    did = np.array(ds.doc_ids)
    pos = {d: i for i, d in enumerate(ds.doc_ids)}
    self_ids = np.array([pos.get(q, -1) for q in ds.qids])
    out = {"n_docs": len(X), "n_queries": len(Q), "self_in_corpus": float((self_ids >= 0).mean()),
           "configs": {}, "sweeps": {}, "scaling": []}
    faiss.omp_set_num_threads(8)
    G = None
    rng = np.random.default_rng(SEED)
    tq = Q[rng.permutation(len(Q))]  # timing sample in random order
    for cfg in CONFIGS:
        idx, build_s = make(cfg, X)
        set_search(idx, cfg)
        path = CACHE / f"{cfg}.faiss"
        faiss.write_index(idx, str(path))
        I = search_excl_self(idx, Q, self_ids)
        if cfg == "flat":
            G = I
        rec = recall_at_k(I, G)
        nd = quality(I, ds, did)
        out["configs"][cfg] = dict(build_s=build_s, size_mb=path.stat().st_size / 2**20,
                                   recall10=float(rec.mean()), recall10_ci=boot_ci(rec),
                                   ndcg10=float(nd.mean()), ndcg10_ci=boot_ci(nd),
                                   search_ms=single_query_ms(idx, tq))
        print(f"[build] {cfg}: {out['configs'][cfg]}", flush=True)
        sweep = EF_SWEEP if cfg.startswith("hnsw") else NPROBE_SWEEP if cfg == "ivf" else []
        pts = []
        for p in sweep:
            set_search(idx, cfg, p)
            I = search_excl_self(idx, Q, self_ids)
            pts.append(dict(param=p, recall10=float(recall_at_k(I, G).mean()),
                            ndcg10=float(quality(I, ds, did).mean()),
                            search_ms=single_query_ms(idx, tq)))
        if pts:
            out["sweeps"][cfg] = pts
            print(f"[build] sweep {cfg}: " + " ".join(
                f"{p['param']}:{p['recall10']:.3f}/{p['search_ms']['median']:.2f}ms" for p in pts), flush=True)
        del idx
    # corpus-size scaling of single-query search time (Flat vs HNSW-SQ8), random subsets
    perm = np.random.default_rng(SEED).permutation(len(X))
    for n in N_SCALE:
        n = n or len(X)
        Xs = np.ascontiguousarray(X[np.sort(perm[:n])])
        row = {"n": n}
        for cfg in ["flat", "hnsw_sq8"]:
            idx, _ = make(cfg, Xs)
            set_search(idx, cfg)
            row[cfg] = single_query_ms(idx, tq, 500)
            if cfg == "flat":
                _, Gs = idx.search(Q[:1000], TOPK)
            else:
                _, Is = idx.search(Q[:1000], TOPK)
                row["recall10_hnsw_sq8"] = float(recall_at_k(Is, Gs).mean())
            del idx
        out["scaling"].append(row)
        print(f"[build] scaling {row}", flush=True)
    out["faiss_version"] = faiss.__version__
    (RESULTS / "offline.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    run()
