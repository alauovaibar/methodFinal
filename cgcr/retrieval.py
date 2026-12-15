"""First-stage retrievers: BM25 (bm25s), dense bi-encoder (FAISS exact IP) and RRF fusion."""
import time

import bm25s
import faiss
import numpy as np
import Stemmer
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from .config import (CE_MAX_LEN, CE_MODEL, DENSE_MAX_LEN, DENSE_MODEL,
                     DENSE_QUERY_PREFIX, N_THREADS, RRF_K, TOPK)

torch.set_num_threads(N_THREADS)
faiss.omp_set_num_threads(N_THREADS)


class QueryStats:
    """Corpus document frequencies for pre-retrieval QPP features (IDF of query terms)."""

    def __init__(self, tok, n_docs):
        df = np.zeros(len(tok.vocab), np.int64)
        for ids in tok.ids:
            df[np.unique(np.asarray(ids, np.int64))] += 1
        self.vocab = tok.vocab
        self.idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def __call__(self, query, stemmer):
        terms = bm25s.tokenize([query], stopwords="en", stemmer=stemmer, return_ids=False,
                               show_progress=False)[0]
        idf = [self.idf[self.vocab[t]] for t in terms if t in self.vocab]
        n = max(len(terms), 1)
        return dict(max_idf=max(idf) if idf else 0.0, mean_idf=float(np.mean(idf)) if idf else 0.0,
                    oov=1.0 - len(idf) / n, n_terms=len(terms))


class BM25:
    def __init__(self, texts):
        self.stemmer = Stemmer.Stemmer("english")
        t0 = time.perf_counter()
        tok = bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, show_progress=False)
        self.r = bm25s.BM25()
        self.r.index(tok, show_progress=False)
        self.build_s = time.perf_counter() - t0
        self.n = len(texts)
        self.stats = QueryStats(tok, self.n)

    def query_stats(self, query):
        return self.stats(query, self.stemmer)

    def search(self, query: str, k: int = TOPK):
        qt = bm25s.tokenize([query], stopwords="en", stemmer=self.stemmer, show_progress=False)
        try:
            idx, sc = self.r.retrieve(qt, k=min(k, self.n), show_progress=False, n_threads=1)
            return idx[0].astype(np.int64), sc[0].astype(np.float32)
        except Exception:  # edge case: query made only of stop-words / OOV terms
            return np.zeros(0, np.int64), np.zeros(0, np.float32)


class Dense:
    def __init__(self, texts, cache_file=None):
        self.m = SentenceTransformer(DENSE_MODEL, device="cpu")
        self.m.max_seq_length = DENSE_MAX_LEN
        if cache_file is not None and cache_file.exists():
            emb = np.load(cache_file)
        else:
            emb = self.encode_docs(texts)
            if cache_file is not None:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_file, emb)
        self.emb = emb
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    def encode_docs(self, texts):
        return self.m.encode(texts, batch_size=32, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=True).astype(np.float32)

    def add(self, texts):
        e = self.encode_docs(texts)
        self.index.add(e)
        return e

    def encode_query(self, q: str):
        return self.m.encode([DENSE_QUERY_PREFIX + q], normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    def search(self, qvec, k: int = TOPK):
        s, i = self.index.search(qvec, k)
        return i[0].astype(np.int64), s[0].astype(np.float32)


def rrf(lists, k: int = RRF_K, topk: int = TOPK):
    sc = {}
    for ids in lists:
        for r, d in enumerate(ids):
            sc[int(d)] = sc.get(int(d), 0.0) + 1.0 / (k + r + 1)
    items = sorted(sc.items(), key=lambda x: -x[1])[:topk]
    return (np.array([d for d, _ in items], np.int64), np.array([s for _, s in items], np.float32))


def load_cross_encoder():
    return CrossEncoder(CE_MODEL, max_length=CE_MAX_LEN, device="cpu")


def lexical_stage(query, bm):
    """The cascade's first stage: BM25 top-100 + query IDF statistics (used by the gate)."""
    t0 = time.perf_counter()
    bi, bs = bm.search(query)
    qs = bm.query_stats(query)
    return dict(bm25_ids=bi, bm25_scores=bs, qstats=qs, t_bm25=time.perf_counter() - t0)


def first_stage(query, bm, dn):
    """Run hybrid retrieval for one query; returns a record with per-stage wall-clock times."""
    t0 = time.perf_counter()
    bi, bs = bm.search(query)
    t1 = time.perf_counter()
    v = dn.encode_query(query)
    t2 = time.perf_counter()
    di, dsc = dn.search(v)
    t3 = time.perf_counter()
    hi, hs = rrf([bi, di])
    t4 = time.perf_counter()
    return dict(bm25_ids=bi, bm25_scores=bs, dense_ids=di, dense_scores=dsc, hyb_ids=hi,
                hyb_scores=hs, t_bm25=t1 - t0, t_qenc=t2 - t1, t_dsearch=t3 - t2, t_fuse=t4 - t3)
