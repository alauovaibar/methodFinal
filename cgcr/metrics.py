"""IR metrics (pytrec_eval-compatible definitions) and paired significance testing."""
import numpy as np


def ndcg(ranked, rel: dict, k: int = 10) -> float:
    dcg = sum(rel.get(d, 0) / np.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall(ranked, rel: dict, k: int) -> float:
    return len(set(ranked[:k]) & set(rel)) / len(rel)


def mrr(ranked, rel: dict, k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if d in rel:
            return 1.0 / (i + 1)
    return 0.0


def paired_bootstrap(a, b, n: int = 10000, seed: int = 0):
    """Mean of (a - b), its 95% CI and a two-sided bootstrap p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(d.mean()), (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))), float(min(p, 1.0))
