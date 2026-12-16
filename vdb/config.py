"""Every constant of the vector-index serving benchmark (paper: vdb_paper/)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "vdb"
RESULTS = ROOT / "results_vdb"
TRACES = RESULTS / "traces"
FIGS = ROOT / "vdb_paper" / "figures"
TABLES = ROOT / "vdb_paper" / "tables"

DATASET = "quora"                       # BEIR Quora: 522,931 questions, 10,000 test queries
ENC_MODEL = "BAAI/bge-small-en-v1.5"    # 33M params, d = 384, CLS pooling, L2-normalised
ENC_MAX_LEN = 128                       # tokens; Quora questions are short
DIM = 384
TOPK = 10
SEED = 42

# index configurations (2x2 factorial: {Flat, HNSW} x {fp32, SQ8} + IVF as a second ANN family)
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 64
IVF_NLIST = 2048
IVF_NPROBE = 32
CONFIGS = ["flat", "flat_sq8", "hnsw", "hnsw_sq8", "ivf"]
EF_SWEEP = [16, 32, 64, 128, 256]
NPROBE_SWEEP = [4, 8, 16, 32, 64, 128]
N_SCALE = [65_536, 131_072, 262_144, None]   # None = full corpus

# serving / load generation
WORKERS = 8                  # server worker threads (one CPU core each; 1 intra-op thread per request)
PORT = 8765
TIMEOUT_S = 5.0              # client-side timeout: a request not answered within 5 s is a failure
SLA_MS = 200.0               # interactive budget for the retrieval tier (also reported at 100 / 500 ms)
CONCURRENCY = [1, 5, 10, 20, 50, 100]
WARMUP_S = 10.0
MEASURE_S = 30.0
REPS = 3                     # independent repetitions (fresh server process each time)
OPEN_RATES = [10, 25, 50, 100, 200]   # open-loop Poisson arrival rates (req/s)
OPEN_CONFIGS = ["flat", "hnsw_sq8"]
BOOT = 10_000

for p in (CACHE, RESULTS, TRACES, FIGS, TABLES):
    p.mkdir(parents=True, exist_ok=True)
