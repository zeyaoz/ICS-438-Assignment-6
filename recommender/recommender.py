#This module serves recommendations for one user at a time from the trained model.

import time

import numpy as np
import pandas as pd

from . import config, data
from .evaluate import top_k
from .models import MatrixFactorization, clip, rerank


#This class loads the data and the trained model once and then answers requests for single users.
class Recommender:
    #The constructor loads the dataset, the trained model, and the tuned re-ranking settings.
    def __init__(self, variant="full"):
        self.dataset = data.load(variant)
        self.model = MatrixFactorization.load(config.artifacts_dir(variant) / "mf.npz")
        self.ranking = config.best_params(variant)["ranking"]
        #The sparse matrix of all ratings lists the movies that each user has already rated.
        self.seen = self.dataset.ratings.csr()
        #The display columns are formatted once here instead of on every request.
        #A missing year is stored as 0 and shown as a blank, and the genres are separated by commas.
        movies = self.dataset.movies
        self.movies = movies.assign(year=movies["year"].astype(str).replace("0", ""),
                                    genres=movies["genres"].str.replace("|", ", "))

    #This method picks a random user ID from the dataset.
    def random_user(self):
        return int(np.random.default_rng().choice(self.dataset.user_ids))

    #This method returns the top n movies for a user and the time that the request took in milliseconds.
    def recommend(self, user_id, n=config.TOP_K):
        start = time.perf_counter()
        u = self.dataset.user_index(user_id)
        #The model predicts the user's rating for every movie at once.
        predicted = self.model.score_users(np.array([u]))[0]
        #The predicted ratings are copied, because rerank changes its input in place.
        scores = rerank(predicted.copy(), self.model.item_counts, **self.ranking)
        #Movies that the user has already rated are never recommended.
        scores[self.seen[u].indices] = -np.inf
        top = top_k(scores[None, :], n)[0]
        movies = self.movies.iloc[top]
        #The table shows the predicted rating without the popularity bonus, clipped to the star range.
        table = pd.DataFrame({
            "rank": np.arange(1, len(top) + 1),
            "title": movies["title"].to_numpy(),
            "year": movies["year"].to_numpy(),
            "genres": movies["genres"].to_numpy(),
            "predicted": clip(predicted[top]).astype(float).round(2),
            "ratings": movies["n_ratings"].to_numpy(),
        })
        return table, (time.perf_counter() - start) * 1000

    #This method returns the highest-rated movies of a user and the number of movies that the user rated.
    def history(self, user_id, n=10):
        row = self.seen[self.dataset.user_index(user_id)]
        #Movies with the same rating are ordered by popularity, so well-known movies come first.
        popularity = self.movies["n_ratings"].to_numpy()[row.indices]
        order = np.lexsort((-popularity, -row.data))[:n]
        movies = self.movies.iloc[row.indices[order]]
        table = pd.DataFrame({
            "title": movies["title"].to_numpy(),
            "year": movies["year"].to_numpy(),
            "genres": movies["genres"].to_numpy(),
            "rating": row.data[order],
        })
        return table, row.nnz


#This function measures the model load time and the response time for random users.
def measure_latency(variant="full", n_users=200):
    start = time.perf_counter()
    recommender = Recommender(variant)
    load_s = time.perf_counter() - start
    users = np.random.default_rng(config.SEED).choice(recommender.dataset.user_ids, n_users)
    #One untimed request runs first, so one-time setup costs do not count toward the latency.
    recommender.recommend(int(users[0]))
    times = [recommender.recommend(int(user))[1] for user in users]
    return {"load_s": load_s, "mean_ms": float(np.mean(times)), "p95_ms": float(np.percentile(times, 95)),
            "users": n_users}
