"""Single source of truth for every experimental constant used in the paper."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"            # downloaded BEIR datasets (git-ignored)
CACHE = ROOT / "cache"          # embeddings, first-stage runs, CE scores (git-ignored)
RESULTS = ROOT / "results"      # JSON/CSV experiment logs (committed)
FIGS = ROOT / "paper" / "figures"
TABLES = ROOT / "paper" / "tables"

# Four BEIR test collections from different domains (science, bio-medical, finance, citations).
DATASETS = ["scifact", "nfcorpus", "fiqa", "scidocs"]

DENSE_MODEL = "BAAI/bge-small-en-v1.5"   # 33M params, 384-d
DENSE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DENSE_MAX_LEN = 512
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # 22M params; BEIR BM25+CE numbers are published for it
CE_MAX_LEN = 256

TOPK = 100                 # first-stage depth (candidates handed to the reranker)
FIRST_STAGE = "bm25"       # cascade input: lexical first stage, no vector index needed
DEPTHS = [10, 20, 50, 100]  # reranking depths evaluated
RRF_K = 60                 # Cormack et al. (2009) default
SEED = 13
N_THREADS = 8              # fixed CPU thread budget for every latency measurement
QUALITY_EPS = 0.005        # operating point: stay within 0.5 nDCG points of full reranking
BUDGETS = [round(0.05 * i, 2) for i in range(21)]  # escalation budgets swept for Pareto curves
ONLINE_N = 200            # queries per dataset in the live serving benchmark
ATTACK_DATASETS =["scifact", "nfcorpus"]
ATTACK_N = 100

for _p in (DATA, CACHE, RESULTS, FIGS, TABLES):
    _p.mkdir(parents=True, exist_ok=True)
