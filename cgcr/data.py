"""Download and load BEIR collections (corpus, test queries, graded qrels)."""
import csv
import io
import json
import zipfile
from dataclasses import dataclass

import requests

from .config import DATA

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"


@dataclass
class Dataset:
    name: str
    doc_ids: list      # corpus index -> BEIR doc id
    doc_texts: list    # corpus index -> "title text"
    qids: list         # test query ids that have at least one positive judgement
    queries: dict      # qid -> query text
    qrels: dict        # qid -> {doc_id: graded relevance > 0}


def download(name: str):
    out = DATA / "raw" / name
    if (out / "corpus.jsonl").exists():
        return out
    print(f"[data] downloading {name} ...")
    r = requests.get(BEIR_URL.format(name), timeout=900)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for m in z.infolist():
            if m.is_dir():
                continue
            rel = "/".join(m.filename.split("/")[1:])  # strip "<name>/" prefix
            # extract only the expected files (no path traversal from the archive)
            if rel in ("corpus.jsonl", "queries.jsonl") or (
                rel.startswith("qrels/") and rel.endswith(".tsv") and rel.count("/") == 1
            ):
                dest = out / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(m))
    return out


def load(name: str, split: str = "test") -> Dataset:
    d = download(name)
    doc_ids, texts = [], []
    with open(d / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            doc_ids.append(str(o["_id"]))
            texts.append(f"{o.get('title', '')} {o.get('text', '')}".strip())
    qrels = {}
    with open(d / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd)
        for qid, did, s in rd:
            if int(s) > 0:
                qrels.setdefault(str(qid), {})[str(did)] = int(s)
    queries = {}
    with open(d / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if str(o["_id"]) in qrels:
                queries[str(o["_id"])] = o["text"]
    qids = sorted(queries)
    return Dataset(name, doc_ids, texts, qids, queries, {q: qrels[q] for q in qids})
