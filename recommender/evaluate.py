#Computes the rating error metrics and the top-k ranking metrics.

import numpy as np

from . import config
from .models import rmse


#Returns the mean absolute error (MAE), averaged in double precision like the RMSE.
def mae(predicted, actual):
    return float(np.mean(np.abs(predicted - actual, dtype=np.float64)))


#Returns the RMSE, the MAE, and the number of held-out ratings.
def rating_metrics(predicted, heldout):
    return {"rmse": rmse(predicted, heldout.rating), "mae": mae(predicted, heldout.rating), "n_ratings": len(heldout)}


#Returns the indexes of the k highest scores in each row, best first.
#A partial sort finds the k best movies, so only those k need a full sort.
def top_k(scores, k):
    candidates = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, candidates, axis=1), axis=1)
    return np.take_along_axis(candidates, order, axis=1)


#Measures how well the top-k lists find the held-out movies that each user liked.
#The score_users function turns a batch of user indexes into one row of movie scores per user.
def ranking_metrics(score_users, train_matrix, heldout, k=config.TOP_K, threshold=config.LIKE_THRESHOLD,
                    batch_size=256):
    #A held-out rating at or above the threshold marks a relevant movie.
    liked = heldout.subset(heldout.rating >= threshold).sparse_matrix()
    #Only users with at least one relevant movie are evaluated.
    users = np.flatnonzero(np.diff(liked.indptr))
    ratings_per_movie = np.bincount(train_matrix.indices, minlength=train_matrix.shape[1])
    #A hit at rank p adds 1 / log2(p + 1) to the DCG, and the ideal DCG puts all relevant movies first.
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    ideal_dcg = np.cumsum(discount)
    totals = dict.fromkeys(("precision", "recall", "ndcg", "hit_rate", "avg_movie_ratings"), 0.0)
    ever_recommended = np.zeros(train_matrix.shape[1], dtype=bool)

    #Scores the users in batches to keep the score matrix small.
    for start in range(0, len(users), batch_size):
        batch = users[start:start + batch_size]
        scores = score_users(batch)
        #Movies that the user rated in training cannot be recommended.
        scores[train_matrix[batch].nonzero()] = -np.inf
        top_movies = top_k(scores, k)
        relevant = liked[batch]
        #A hit is a recommended movie that is relevant for the user.
        hits = np.array([np.isin(top_movies[row], relevant.indices[relevant.indptr[row]:relevant.indptr[row + 1]])
                         for row in range(len(batch))])
        #Precision divides the hits by k, and recall divides them by the number of relevant movies.
        #The hit rate counts users with at least one hit, and NDCG rewards hits near the top of the list.
        n_hits = hits.sum(axis=1)
        n_relevant = np.diff(relevant.indptr)
        totals["precision"] += np.sum(n_hits / k)
        totals["recall"] += np.sum(n_hits / n_relevant)
        totals["ndcg"] += np.sum((hits * discount).sum(axis=1) / ideal_dcg[np.minimum(n_relevant, k) - 1])
        totals["hit_rate"] += np.sum(n_hits > 0)
        #The average number of training ratings of the recommended movies shows how popular the lists are.
        totals["avg_movie_ratings"] += ratings_per_movie[top_movies].mean(axis=1).sum()
        #Marks every recommended movie to measure the catalog coverage.
        ever_recommended[top_movies] = True

    #Averages the metrics over the evaluated users.
    metrics = {name: float(value / len(users)) for name, value in totals.items()}
    #Coverage is the share of movies rated in training that appear in at least one list.
    metrics["coverage"] = float(ever_recommended.sum() / np.count_nonzero(ratings_per_movie))
    metrics["users"] = int(len(users))
    return metrics
