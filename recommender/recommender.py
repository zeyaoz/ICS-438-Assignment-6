import time

import numpy as np
import pandas as pd

from . import config, data
from .evaluate import top_k
from .models import MatrixFactorization, clip, rerank


class Recommender:
    def __init__(self, variant="full"):
        self.dataset = data.load(variant)
        self.model = MatrixFactorization.load(config.artifacts_dir(variant) / "mf.npz")
        self.ranking = config.best_params(variant)["ranking"]
        self.seen = self.dataset.ratings.csr()
        self.rng = np.random.default_rng()

    def random_user(self):
        return int(self.rng.choice(self.dataset.user_ids))

    def recommend(self, user_id, n=config.TOP_K):
        start = time.perf_counter()
        u = self.dataset.user_index(user_id)
        predicted = self.model.score_users(np.array([u]))[0]
        scores = rerank(predicted.copy(), self.model.item_counts, **self.ranking)
        scores[self.seen.indices[self.seen.indptr[u]:self.seen.indptr[u + 1]]] = -np.inf
        top = top_k(scores[None, :], n)[0]
        movies = self.dataset.movies.iloc[top]
        table = pd.DataFrame({
            "rank": np.arange(1, len(top) + 1),
            "title": movies["title"].to_numpy(),
            "year": movies["year"].astype(str).replace("0", "").to_numpy(),
            "genres": movies["genres"].str.replace("|", ", ").to_numpy(),
            "predicted": clip(predicted[top]).astype(float).round(2),
            "ratings": movies["n_ratings"].to_numpy(),
        })
        return table, (time.perf_counter() - start) * 1000

    def history(self, user_id, n=10):
        u = self.dataset.user_index(user_id)
        start, end = self.seen.indptr[u], self.seen.indptr[u + 1]
        items, ratings = self.seen.indices[start:end], self.seen.data[start:end]
        popularity = self.dataset.movies["n_ratings"].to_numpy()[items]
        order = np.lexsort((-popularity, -ratings))[:n]
        movies = self.dataset.movies.iloc[items[order]]
        table = pd.DataFrame({
            "title": movies["title"].to_numpy(),
            "year": movies["year"].astype(str).replace("0", "").to_numpy(),
            "genres": movies["genres"].str.replace("|", ", ").to_numpy(),
            "rating": ratings[order],
        })
        return table, len(items)


def measure_latency(variant="full", n_users=200):
    start = time.perf_counter()
    recommender = Recommender(variant)
    load_s = time.perf_counter() - start
    users = np.random.default_rng(config.SEED).choice(recommender.dataset.user_ids, n_users)
    recommender.recommend(int(users[0]))
    times = [recommender.recommend(int(user))[1] for user in users]
    return {"load_s": load_s, "mean_ms": float(np.mean(times)), "p95_ms": float(np.percentile(times, 95)),
            "users": n_users}
