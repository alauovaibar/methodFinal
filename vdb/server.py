"""Retrieval service under test: HTTP API -> worker pool -> query encoder (probe M2) ->
vector index search (probe M3) -> top-10 ids. One index configuration per process.

Timestamps (perf_counter, server side): t_arr when the request handler starts, t_start when a
worker picks it up (queue wait = t_start - t_arr), t_emb after encoding, t_end after search.
The client measures end-to-end latency separately (send -> full response received)."""
import argparse
import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor

import faiss
import psutil
import torch
from aiohttp import web

from .config import CACHE, PORT, TOPK, WORKERS
from .encoder import Encoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args()
    torch.set_num_threads(1)          # parallelism comes from the worker pool, one core per request
    faiss.omp_set_num_threads(1)
    index = faiss.read_index(str(CACHE / f"{a.config}.faiss"))
    enc = Encoder()
    pool = ThreadPoolExecutor(max_workers=WORKERS)
    for _ in range(WORKERS):          # build per-thread tokenizers and warm the model once
        pool.submit(enc.encode, ["warm up"]).result()
    proc = psutil.Process(os.getpid())
    inflight = {"n": 0}

    def work(text, t_arr):
        t_start = time.perf_counter()
        q = enc.encode([text])
        t_emb = time.perf_counter()
        _, I = index.search(q, TOPK)
        t_end = time.perf_counter()
        return dict(ids=I[0].tolist(), queue_ms=(t_start - t_arr) * 1e3,
                    embed_ms=(t_emb - t_start) * 1e3, search_ms=(t_end - t_emb) * 1e3)

    async def search(request):
        t_arr = time.perf_counter()
        inflight["n"] += 1
        try:
            body = await request.json()
            res = await asyncio.get_running_loop().run_in_executor(pool, work, body["q"], t_arr)
        finally:
            inflight["n"] -= 1
        res["server_ms"] = (time.perf_counter() - t_arr) * 1e3
        return web.json_response(res)

    async def stats(_):
        return web.json_response(dict(config=a.config, rss_mb=proc.memory_info().rss / 2**20,
                                      ntotal=index.ntotal, workers=WORKERS,
                                      inflight=inflight["n"]))

    app = web.Application()
    app.add_routes([web.post("/search", search), web.get("/stats", stats)])
    print(f"[server] {a.config} ready on {a.port}", flush=True)
    web.run_app(app, host="127.0.0.1", port=a.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
