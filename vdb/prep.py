"""Stage 1: download BEIR Quora and encode corpus + test queries with the shared encoder."""
import json
import time

import numpy as np
import torch

from cgcr.data import load

from .config import CACHE, DATASET, ENC_MAX_LEN, ENC_MODEL
from .encoder import Encoder


def run():
    torch.set_num_threads(8)
    ds = load(DATASET)
    enc = Encoder()
    out = CACHE / "docs.npy"
    if not out.exists():
        n = len(ds.doc_texts)
        order = np.argsort([len(t) for t in ds.doc_texts])  # length-sorted batches: little padding
        X = np.lib.format.open_memmap(out.with_suffix(".tmp.npy"), mode="w+", dtype=np.float32,
                                      shape=(n, 384))
        t0, bs = time.time(), 256
        for i in range(0, n, bs):
            idx = order[i:i + bs]
            X[idx] = enc.encode([ds.doc_texts[j] for j in idx])
            if i % (bs * 200) == 0:
                print(f"[prep] {i}/{n}  {i / max(1e-9, time.time() - t0):.0f} docs/s", flush=True)
        X.flush()
        del X
        out.with_suffix(".tmp.npy").replace(out)
        enc_s = time.time() - t0
    else:
        enc_s = json.loads((CACHE / "meta.json").read_text())["encode_corpus_s"]
    Q = enc.encode([ds.queries[q] for q in ds.qids])
    np.save(CACHE / "queries.npy", Q)
    meta = dict(dataset=DATASET, encoder=ENC_MODEL, max_len=ENC_MAX_LEN, n_docs=len(ds.doc_ids),
                n_queries=len(ds.qids), encode_corpus_s=enc_s,
                avg_doc_words=float(np.mean([len(t.split()) for t in ds.doc_texts])),
                avg_query_words=float(np.mean([len(ds.queries[q].split()) for q in ds.qids])))
    (CACHE / "meta.json").write_text(json.dumps(meta, indent=1))
    print("[prep]", meta)


if __name__ == "__main__":
    run()
