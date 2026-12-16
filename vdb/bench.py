"""Stage 3: load tests against a fresh server process per (repetition, index configuration).

Closed loop: C clients, each sends the next query as soon as its previous one returns.
Open loop: Poisson arrivals at a fixed rate, independent of response times.
Each condition: WARMUP_S of traffic that is discarded, then MEASURE_S measured; a request belongs
to the window in which it was *sent*. Latency is client-side wall-clock from send to full response.
A request without a response within TIMEOUT_S is a failure (status 'timeout'); it counts as an
SLA violation and is excluded from latency percentiles (also reported censored at TIMEOUT_S).
Raw per-request traces are written to results_vdb/traces/."""
import asyncio
import json
import subprocess
import sys
import time

import aiohttp
import numpy as np
import pandas as pd

from cgcr.data import load

from .config import (CONCURRENCY, CONFIGS, DATASET, MEASURE_S, OPEN_CONFIGS, OPEN_RATES, PORT,
                     REPS, RESULTS, SEED, TIMEOUT_S, TRACES, WARMUP_S)

URL = f"http://127.0.0.1:{PORT}"


async def _one(session, text, rec):
    t0 = time.perf_counter()
    rec["t_send"] = t0
    try:
        async with session.post(f"{URL}/search", json={"q": text},
                                timeout=aiohttp.ClientTimeout(total=TIMEOUT_S)) as r:
            body = await r.json()
            rec["lat_ms"] = (time.perf_counter() - t0) * 1e3
            rec["status"] = "ok" if r.status == 200 else f"http{r.status}"
            for k in ("queue_ms", "embed_ms", "search_ms", "server_ms"):
                rec[k] = body.get(k)
    except asyncio.TimeoutError:
        rec["status"], rec["lat_ms"] = "timeout", np.nan
    except aiohttp.ClientError as e:
        rec["status"], rec["lat_ms"] = f"error:{type(e).__name__}", np.nan


async def closed_loop(texts, C, rng):
    order = iter(rng.permutation(len(texts)).tolist() * 50)
    recs, t_begin = [], time.perf_counter()
    t_meas, t_stop = t_begin + WARMUP_S, t_begin + WARMUP_S + MEASURE_S
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        async def client(cid):
            while time.perf_counter() < t_stop:
                qi = next(order)
                rec = dict(client=cid, qi=qi)
                await _one(s, texts[qi], rec)
                rec["measured"] = t_meas <= rec["t_send"] < t_stop
                recs.append(rec)
        await asyncio.gather(*(client(i) for i in range(C)))
    return recs, t_begin


async def open_loop(texts, rate, rng):
    total = WARMUP_S + MEASURE_S
    gaps = rng.exponential(1.0 / rate, size=int(rate * total * 2) + 100)
    arrivals = np.cumsum(gaps)
    arrivals = arrivals[arrivals < total]
    recs, tasks = [], []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        t_begin = time.perf_counter()
        for i, a in enumerate(arrivals):
            delay = t_begin + a - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            qi = int(rng.integers(len(texts)))
            rec = dict(client=-1, qi=qi, measured=a >= WARMUP_S)
            recs.append(rec)
            tasks.append(asyncio.create_task(_one(s, texts[qi], rec)))
        await asyncio.gather(*tasks)
    return recs, t_begin


def start_server(cfg):
    log = open(RESULTS.parent / "cache" / f"vdb_server_{cfg}.log", "w")
    p = subprocess.Popen([sys.executable, "-m", "vdb.server", cfg], stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):                      # wait until /stats answers (index + model loaded)
        try:
            asyncio.run(server_stats())
            return p
        except (aiohttp.ClientError, OSError):
            if p.poll() is not None:
                raise RuntimeError(f"server {cfg} exited, see {log.name}")
            time.sleep(0.5)
    raise RuntimeError("server did not start")


async def server_stats():
    async with aiohttp.ClientSession() as s:
        async with s.get(f"{URL}/stats") as r:
            return await r.json()


async def drain():
    """Wait until the server has finished every stale (timed-out) request. After an overloaded
    open-loop run the host may briefly refuse new connections, so connection errors are retried."""
    for _ in range(1200):
        try:
            if (await server_stats())["inflight"] == 0:
                break
        except (aiohttp.ClientError, OSError):
            pass
        await asyncio.sleep(0.5)
    await asyncio.sleep(1.0)


def run(reps=REPS, configs=CONFIGS):
    ds = load(DATASET)
    texts = [ds.queries[q] for q in ds.qids]
    meta = []
    for rep in range(reps):
        rng_rep = np.random.default_rng(SEED + 1000 * rep)
        for cfg in rng_rep.permutation(configs).tolist():
            out = TRACES / f"rep{rep}_{cfg}.csv.gz"
            if out.exists():
                continue
            srv = start_server(cfg)
            try:
                st = asyncio.run(server_stats())
                rows = []
                conds = [("closed", c) for c in rng_rep.permutation(CONCURRENCY).tolist()]
                if cfg in OPEN_CONFIGS:
                    conds += [("open", r) for r in OPEN_RATES]
                for mode, level in conds:
                    rng = np.random.default_rng(SEED + 1000 * rep + 7 * level)
                    t0 = time.time()
                    recs, t_begin = asyncio.run(
                        closed_loop(texts, level, rng) if mode == "closed" else open_loop(texts, level, rng))
                    asyncio.run(drain())
                    for r in recs:
                        r.update(rep=rep, config=cfg, mode=mode, level=level,
                                 t_rel=r["t_send"] - t_begin)
                    rows += recs
                    m = [r for r in recs if r["measured"]]
                    ok = [r["lat_ms"] for r in m if r["status"] == "ok"]
                    print(f"[bench] rep{rep} {cfg:9s} {mode:6s} {level:4d}: n={len(m):5d} "
                          f"ok={len(ok):5d} p50={np.median(ok) if ok else float('nan'):8.1f} ms "
                          f"({time.time() - t0:.0f}s)", flush=True)
                df = pd.DataFrame(rows).drop(columns=["t_send"])
                df.to_csv(out, index=False, compression="gzip")
                meta.append(dict(rep=rep, config=cfg, rss_mb=asyncio.run(server_stats())["rss_mb"],
                                 rss_mb_start=st["rss_mb"]))
            finally:
                srv.terminate()
                srv.wait()
            prev = json.loads((RESULTS / "server_meta.json").read_text()) if (RESULTS / "server_meta.json").exists() else []
            (RESULTS / "server_meta.json").write_text(json.dumps(prev + meta[-1:], indent=1))


if __name__ == "__main__":
    run()
