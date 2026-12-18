# CGCR — Confidence-Gated Cascade Reranking for Latency-Bounded RAG

Code, logs and paper for **“Confidence-Gated Cascade Reranking for Latency-Bounded
Retrieval-Augmented Generation”** by Aibar Alauov and Balkybek Baurzhan (Narxoz University)
(IEEE conference format, 4 pages).

**Papers in this repository**

| Paper | PDF | Code / logs |
|---|---|---|
| Confidence-Gated Cascade Reranking for Latency-Bounded RAG | [`paper/main.pdf`](paper/main.pdf) | `cgcr/`, `results/` |
| Empirical Evaluation of Vector Index Architectures for the Retrieval Tier of RAG Pipelines (revised) | [`vdb_paper/main.pdf`](vdb_paper/main.pdf), [response to reviewers](vdb_paper/response_to_reviewers.pdf) | `vdb/`, `results_vdb/` |

Setting: a CPU-served RAG retriever that uses **BM25 over an existing inverted index + a
cross-encoder reranker** (no vector index). The reranker is >99 % of retrieval latency at depth 100,
yet its benefit is very uneven: it *hurts* SciFact on average, helps FiQA a lot, and helps only a
minority of queries elsewhere. CGCR predicts, from 11 cheap QPP features of the BM25 result,
whether a query needs reranking **and how deep** (k ∈ {0, 20, 100}), with the operating point
chosen under an explicit nDCG@10 constraint (ε = 0.005 below full reranking).

Main findings (numbers regenerate from `results/`):

* in-domain calibration (5-fold cross-fitting): CGCR-D is several times faster than reranking the
  top-100 **and** than a tuned static depth on NFCorpus/SciDocs, with no significant nDCG@10 loss;
* zero-shot transfer (leave-one-dataset-out) is unreliable — it fails on FiQA;
* query-echo corpus poisoning reaches rank 1 and interacts with the gate; an echo filter mitigates it.

![architecture](paper/figures/fig_architecture.png)

## Reproduce everything (one command)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python run_all.py
```

`run_all.py` downloads the four BEIR collections, builds the indexes, runs all baselines and
cascades, the live serving benchmark and the poisoning attack, and regenerates every figure,
table and in-text number of the paper (`paper/figures/`, `paper/tables/`). Runtime: ≈3–4 h on an
8-core CPU (no GPU needed; latency numbers are hardware-specific).

To **re-draw the paper's figures and tables from the committed logs only** (≈30 s, no models):

```bash
python run_all.py --stages figures
```

Compile the paper (any TeX distribution; we used [Tectonic](https://tectonic-typesetting.github.io)):

```bash
cd paper && tectonic main.tex
```

Rebuild the 5-slide pitch from the same numbers (Node.js ≥ 18):

```bash
cd slides && npm install && node build_pitch.js
```

## Repository layout

| Path | Content |
|---|---|
| `cgcr/config.py` | every experimental constant (models, depths, seeds, thread budget) |
| `cgcr/data.py` | BEIR download + loading |
| `cgcr/retrieval.py` | BM25 (bm25s) + query IDF stats; dense (bge-small + FAISS) and RRF as reference points |
| `cgcr/gate.py` | 11 QPP gate features + logistic-regression gate |
| `cgcr/stage_retrieve.py` | stage 1–2: first stage + cross-encoder scores, per-query timings |
| `cgcr/stage_cascade.py` | stage 3: baselines (incl. tuned static depth), in-domain cross-fitted and zero-shot LODO gates, operating-point selection, Pareto curves, bootstrap tests |
| `cgcr/stage_online.py` | stage 4: live end-to-end serving benchmark (validates replayed latency) |
| `cgcr/stage_attack.py` | stage 5: corpus-poisoning threat model + echo-filter mitigation |
| `cgcr/stage_figures.py` | stage 6: figures, LaTeX tables, `numbers.tex` macros |
| `results/` | experiment logs (JSON/CSV, per-query) — the source of every number in the paper |
| `paper/` | LaTeX source (IEEEtran), `refs.bib`, generated figures/tables |
| `slides/` | 5-slide lightning pitch (`pitch.pptx`) |
| `docs/stage1_plan.md` | Stage-1 plan: problem, gap, LitMap, trade-offs, risks, ethics |

## Ethics & data

Only public BEIR test collections are used (no personal data). The poisoning experiment
inserts a harmless false claim into a *local* copy of the corpus; see `docs/stage1_plan.md` §7.

## License

MIT for the code. Datasets and models keep their original licenses.

## Second study: vector index architectures for the RAG retrieval tier (`vdb/`, `vdb_paper/`)

A revised, fully measured version of our earlier paper *Empirical Evaluation of Vector Index
Architectures for the Retrieval Tier of RAG Pipelines* (BEIR Quora, 522,931 questions; Flat,
Flat-SQ8, HNSW, HNSW-SQ8, IVF-Flat served over HTTP under closed- and open-loop load, three
repetitions). Paper: `vdb_paper/main.pdf`; response to reviewers: `vdb_paper/response_to_reviewers.pdf`.

```bash
python -m vdb.prep      # download BEIR Quora, encode corpus + queries (~25 min CPU)
python -m vdb.build     # build 5 indexes; recall, nDCG, size, sweeps, scaling (~10 min)
python -m vdb.bench     # load tests, 3 repetitions (~1.5 h); raw traces -> results_vdb/traces/
python -m vdb.report    # statistics, figures, tables, numbers.tex (seconds)
cd vdb_paper && tectonic main.tex
```

