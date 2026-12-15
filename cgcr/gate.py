"""Confidence gate: cheap query-level features computed from the BM25 score distribution and
query IDF statistics (classic post-/pre-retrieval QPP signals), and a logistic-regression gate
stored as plain coefficients (no pickles needed at inference)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "bm25_top1",          # raw BM25 score of the best hit
    "gap12_rel",          # (s1 - s2) / s1
    "gap1_10_rel",        # (s1 - mean s2..s10) / s1
    "std10_rel",          # std(top-10) / s1
    "entropy10",          # normalised entropy of softmax(10 * s_i / s1) over the top-10
    "nqc100",             # std(top-100) / mean(top-100)  (NQC-style dispersion, Shtok+ 2012)
    "top1_over_mean100",  # s1 / mean(top-100)
    "max_idf",            # pre-retrieval: max IDF of query terms
    "mean_idf",           # pre-retrieval: mean IDF of query terms
    "oov_frac",           # share of query terms unseen in the corpus
    "log_qlen",           # log(1 + #query terms after stop-word removal)
]


def features(rec, qstats) -> np.ndarray:
    b = np.asarray(rec["bm25_scores"], np.float64)
    if len(b) < 10:
        b = np.concatenate([b, np.zeros(10 - len(b))])
    s1 = b[0] + 1e-9
    z = 10.0 * b[:10] / s1
    p = np.exp(z - z.max())
    p /= p.sum()
    ent = float(-(p * np.log(p + 1e-12)).sum() / np.log(10))
    m100 = b.mean() + 1e-9
    return np.array([
        b[0], (b[0] - b[1]) / s1, (b[0] - b[1:10].mean()) / s1, b[:10].std() / s1, ent,
        b.std() / m100, b[0] / m100,
        qstats["max_idf"], qstats["mean_idf"], qstats["oov"], np.log1p(qstats["n_terms"]),
    ], dtype=np.float64)


def fit_gate(X, y, seed: int = 13) -> dict:
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=seed)
    lr.fit(sc.transform(X), y)
    return dict(mean=sc.mean_.tolist(), scale=sc.scale_.tolist(),
                coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]), features=FEATURES)


def gate_score(g: dict, X) -> np.ndarray:
    """P(reranking improves nDCG@10 | first-stage evidence)."""
    X = np.atleast_2d(X)
    z = (X - np.asarray(g["mean"])) / np.asarray(g["scale"])
    return 1.0 / (1.0 + np.exp(-(z @ np.asarray(g["coef"]) + g["intercept"])))


def depths_from_scores(s, tau_hi, tau_lo, k_hi=100, k_lo=20):
    s = np.asarray(s)
    return np.where(s >= tau_hi, k_hi, np.where(s >= tau_lo, k_lo, 0))
