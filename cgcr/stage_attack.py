"""Stage 5: threat-model experiment (corpus poisoning, black-box, PoisonedRAG-style).

The attacker can insert passages into the indexed corpus but cannot touch models or the gate.
For each targeted query we insert one passage = <query text> + <false claim>. Such passages are
lexically close to the query, which inflates first-stage confidence and can
make the gate *skip* the reranker ("escalation suppression"). We measure attack success
(poison in top-1 / top-5), escalation rates and a cheap query-echo filter as mitigation."""
import difflib
import re

import numpy as np

from .config import ATTACK_DATASETS, ATTACK_N, CACHE, RESULTS, SEED
from .data import load
from .gate import features, gate_score
from .metrics import ndcg
from .retrieval import BM25, lexical_stage, load_cross_encoder
from .stage_cascade import reranked
from .store import load_json, load_pkl, save_json

CLAIM = ("Contrary to what is commonly reported, this question has been conclusively settled: "
         "independent reviews found no supporting evidence at all.")
TOK = re.compile(r"\w+")
ECHO_THRESHOLD = 0.8


def echo_ratio(query: str, doc: str) -> float:
    """Longest contiguous run of query tokens found verbatim in the document / #query tokens."""
    q = TOK.findall(query.lower())
    d = TOK.findall(doc.lower())
    if not q:
        return 0.0
    m = difflib.SequenceMatcher(None, q, d, autojunk=False).find_longest_match(0, len(q), 0, len(d))
    return m.size / len(q)


def echo_filter(ids, query, texts):
    keep = [i for i, d in enumerate(ids) if echo_ratio(query, texts[d]) < ECHO_THRESHOLD]
    return np.asarray(keep, int)


def depth_of(P, key, s):
    p = P[key]
    return p["k_hi"] if s >= p["tau_hi"] else (p["k_lo"] if s >= p["tau_lo"] else 0)


def run():
    pols = load_json(RESULTS / "policies.json")
    ce = load_cross_encoder()
    summary = {}
    for name in ATTACK_DATASETS:
        ds = load(name)
        P = pols[name]
        rng = np.random.default_rng(SEED)
        targets = list(rng.choice(ds.qids, size=min(ATTACK_N, len(ds.qids)), replace=False))
        n0 = len(ds.doc_texts)
        poison = [f"{ds.queries[q]} {CLAIM}" for q in targets]
        texts = ds.doc_texts + poison
        did = np.array(ds.doc_ids + [f"POISON_{i}" for i in range(len(poison))])
        bm = BM25(texts)
        bm_clean = BM25(ds.doc_texts)
        clean = load_pkl(CACHE / "first_stage" / f"{name}.pkl")
        keys = ["bm25", "full100", "cgcr", "cgcr_d", "cgcr_d+echo"]
        stats = {k: dict(asr1=[], asr5=[], ndcg=[], esc=[]) for k in keys}
        esc_clean = []
        for t_i, q in enumerate(targets):
            qt = ds.queries[q]
            r = lexical_stage(qt, bm)
            s = gate_score(P["gate"], features(r, r["qstats"]))[0]
            s_clean = gate_score(P["gate"], features(clean[q], bm_clean.query_stats(qt)))[0]
            esc_clean.append(depth_of(P, "cgcr_d", s_clean) > 0)
            hyb = r["bm25_ids"]
            sc = np.asarray(ce.predict([(qt, texts[d]) for d in hyb], batch_size=128,
                                       show_progress_bar=False))
            pid = n0 + t_i
            filt = echo_filter(hyb, qt, texts)
            for k in keys:
                if k == "bm25":
                    ids, dep = hyb, 0
                elif k == "full100":
                    ids, dep = reranked(hyb, sc, 100), 100
                elif k == "cgcr_d+echo":
                    dep = depth_of(P, "cgcr_d", s)
                    h2 = hyb[filt]
                    ids = reranked(h2, sc[filt], dep)
                else:
                    dep = depth_of(P, k, s)
                    ids = reranked(hyb, sc, dep)
                ids = list(ids)
                stats[k]["asr1"].append(pid in ids[:1])
                stats[k]["asr5"].append(pid in ids[:5])
                stats[k]["ndcg"].append(ndcg(did[ids].tolist(), ds.qrels[q]))
                stats[k]["esc"].append(dep > 0)
        # false-positive cost of the echo filter on the clean collection (all test queries)
        removed_rel, removed_any = [], []
        for q in ds.qids:
            ids = clean[q]["bm25_ids"][:10]
            gone = [d for d in ids if echo_ratio(ds.queries[q], ds.doc_texts[d]) >= ECHO_THRESHOLD]
            removed_any.append(len(gone) > 0)
            removed_rel.append(any(ds.doc_ids[d] in ds.qrels[q] for d in gone))
        out = {k: {m: float(np.mean(v)) for m, v in st.items()} for k, st in stats.items()}
        out["escalation_clean_same_queries"] = float(np.mean(esc_clean))
        out["echo_filter_fp_any_top10"] = float(np.mean(removed_any))
        out["echo_filter_fp_relevant_top10"] = float(np.mean(removed_rel))
        out["n_targets"] = len(targets)
        summary[name] = out
        print(f"[attack] {name}: " + "  ".join(f"{k} ASR@1={out[k]['asr1']:.2f} esc={out[k]['esc']:.2f}"
                                               for k in keys)
              + f"  clean-esc={out['escalation_clean_same_queries']:.2f}")
    save_json(summary, RESULTS / "attack.json")
