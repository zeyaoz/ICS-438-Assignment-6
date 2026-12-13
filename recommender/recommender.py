#Serves recommendations for one user at a time from the trained model.

import time

import numpy as np
import pandas as pd

from . import config, data
from .evaluate import top_k
from .models import MatrixFactorization, clip, rerank


#Loads the data and the trained model once and then answers requests for single users.
class Recommender:
    #Loads the dataset, the trained model, and the tuned re-ranking settings.
    def __init__(self):
        self.dataset = data.load()
        self.model = MatrixFactorization.load(config.ARTIFACTS_DIR / "mf.npz")
        self.ranking_params = config.best_params()["ranking"]
        #The sparse matrix of all ratings lists the movies that each user has already rated.
        self.ratings_matrix = self.dataset.ratings.sparse_matrix()
        #Formats the display columns once here instead of on every request.
        #A missing year is stored as 0 and shown as a blank, and the genres are separated by commas.
        movies = self.dataset.movies
        self.movies_for_display = movies.assign(year=movies["year"].astype(str).replace("0", ""),
                                                genres=movies["genres"].str.replace("|", ", "))

    #Returns the top 10 movies for a user and the time that the request took in milliseconds.
    def recommend(self, user_id):
        start = time.perf_counter()
        user = self.dataset.user_index(user_id)
        #Predicts the user's rating for every movie at once.
        predicted = self.model.score_users(np.array([user]))[0]
        #Copies the predicted ratings, because rerank changes its input in place.
        scores = rerank(predicted.copy(), self.model.ratings_per_movie, **self.ranking_params)
        #Movies that the user has already rated are never recommended.
        scores[self.ratings_matrix[user].indices] = -np.inf
        top_movies = top_k(scores[None, :], config.TOP_K)[0]
        movies = self.movies_for_display.iloc[top_movies]
        #The table shows the predicted rating without the popularity bonus, clipped to the star range.
        table = pd.DataFrame({
            "rank": np.arange(1, len(top_movies) + 1),
            "title": movies["title"].to_numpy(),
            "year": movies["year"].to_numpy(),
            "genres": movies["genres"].to_numpy(),
            "predicted": clip(predicted[top_movies]).astype(float).round(2),
            "ratings": movies["n_ratings"].to_numpy(),
        })
        return table, (time.perf_counter() - start) * 1000


#Measures the model load time and the response time for random users.
def measure_latency(n_users=200):
    start = time.perf_counter()
    recommender = Recommender()
    load_seconds = time.perf_counter() - start
    user_ids = np.random.default_rng(config.SEED).choice(recommender.dataset.user_ids, n_users)
    #Sends one untimed request first, so one-time setup costs do not count toward the latency.
    recommender.recommend(int(user_ids[0]))
    milliseconds = [recommender.recommend(int(user_id))[1] for user_id in user_ids]
    return {"load_s": load_seconds, "mean_ms": float(np.mean(milliseconds)),
            "p95_ms": float(np.percentile(milliseconds, 95)), "users": n_users}
