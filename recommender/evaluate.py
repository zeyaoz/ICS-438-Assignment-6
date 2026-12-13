#This module computes the rating error metrics and the top-k ranking metrics.

import numpy as np

from . import config
from .models import rmse


#The mean absolute error is averaged in double precision, like the RMSE.
def mae(pred, true):
    return float(np.mean(np.abs(pred - true, dtype=np.float64)))


#This function reports the RMSE, the MAE, and the number of held-out ratings.
def rating_metrics(pred, heldout):
    return {"rmse": rmse(pred, heldout.r), "mae": mae(pred, heldout.r), "n": len(heldout)}


#This function returns the indexes of the k highest scores in each row, best first.
#A partial sort finds the k best movies, so only those k need a full sort.
def top_k(scores, k):
    part = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)


#This function measures how well the top-k lists find the held-out movies that each user liked.
def ranking_metrics(score_fn, train_csr, heldout, k=config.TOP_K, threshold=config.LIKE_THRESHOLD, batch_size=256):
    #A held-out rating at or above the threshold marks a relevant movie.
    liked = heldout.subset(heldout.r >= threshold).csr()
    #Only users with at least one relevant movie are evaluated.
    users = np.flatnonzero(np.diff(liked.indptr))
    item_counts = np.bincount(train_csr.indices, minlength=train_csr.shape[1])
    #A hit at rank p adds 1 / log2(p + 1) to the DCG, and the ideal DCG puts all relevant movies first.
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    ideal = np.cumsum(discount)
    totals = dict.fromkeys(("precision", "recall", "ndcg", "hit_rate", "avg_item_ratings"), 0.0)
    shown = np.zeros(train_csr.shape[1], dtype=bool)

    #Users are scored in batches to keep the score matrix small.
    for start in range(0, len(users), batch_size):
        batch = users[start:start + batch_size]
        scores = score_fn(batch)
        #Movies that the user rated in training cannot be recommended.
        scores[train_csr[batch].nonzero()] = -np.inf
        top = top_k(scores, k)
        relevant = liked[batch]
        #A hit is a recommended movie that is relevant for the user.
        hits = np.array([np.isin(top[j], relevant.indices[relevant.indptr[j]:relevant.indptr[j + 1]])
                         for j in range(len(batch))])
        #Precision divides the hits by k, and recall divides them by the number of relevant movies.
        #The hit rate counts users with at least one hit, and NDCG rewards hits near the top of the list.
        n_hits = hits.sum(axis=1)
        n_relevant = np.diff(relevant.indptr)
        totals["precision"] += np.sum(n_hits / k)
        totals["recall"] += np.sum(n_hits / n_relevant)
        totals["ndcg"] += np.sum((hits * discount).sum(axis=1) / ideal[np.minimum(n_relevant, k) - 1])
        totals["hit_rate"] += np.sum(n_hits > 0)
        #The average number of training ratings of the recommended movies shows how popular the lists are.
        totals["avg_item_ratings"] += item_counts[top].mean(axis=1).sum()
        #Every recommended movie is marked to measure the catalog coverage.
        shown[top] = True

    #The metrics are averages over the evaluated users.
    result = {name: float(value / len(users)) for name, value in totals.items()}
    #Coverage is the share of movies rated in training that appear in at least one list.
    result["coverage"] = float(shown.sum() / np.count_nonzero(item_counts))
    result["users"] = int(len(users))
    return result
