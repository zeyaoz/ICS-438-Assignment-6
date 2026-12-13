import numpy as np

from . import config
from .models import rmse


def mae(pred, true):
    return float(np.mean(np.abs(pred - true, dtype=np.float64)))


def rating_metrics(pred, heldout):
    return {"rmse": rmse(pred, heldout.r), "mae": mae(pred, heldout.r), "n": len(heldout)}


def top_k(scores, k):
    part = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)


def ranking_metrics(score_fn, train_csr, heldout, k=config.TOP_K, threshold=config.LIKE_THRESHOLD, batch_size=256):
    liked = heldout.subset(heldout.r >= threshold).csr()
    users = np.flatnonzero(np.diff(liked.indptr))
    item_counts = np.bincount(train_csr.indices, minlength=train_csr.shape[1])
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    ideal = np.cumsum(discount)
    totals = dict.fromkeys(("precision", "recall", "ndcg", "hit_rate", "avg_item_ratings"), 0.0)
    shown = np.zeros(train_csr.shape[1], dtype=bool)

    for start in range(0, len(users), batch_size):
        batch = users[start:start + batch_size]
        scores = score_fn(batch)
        scores[train_csr[batch].nonzero()] = -np.inf
        top = top_k(scores, k)
        relevant = liked[batch]
        hits = np.array([np.isin(top[j], relevant.indices[relevant.indptr[j]:relevant.indptr[j + 1]])
                         for j in range(len(batch))])
        n_hits = hits.sum(axis=1)
        n_relevant = np.diff(relevant.indptr)
        totals["precision"] += np.sum(n_hits / k)
        totals["recall"] += np.sum(n_hits / n_relevant)
        totals["ndcg"] += np.sum((hits * discount).sum(axis=1) / ideal[np.minimum(n_relevant, k) - 1])
        totals["hit_rate"] += np.sum(n_hits > 0)
        totals["avg_item_ratings"] += item_counts[top].mean(axis=1).sum()
        shown[top] = True

    result = {name: float(value / len(users)) for name, value in totals.items()}
    result["coverage"] = float(shown.sum() / np.count_nonzero(item_counts))
    result["users"] = int(len(users))
    return result
