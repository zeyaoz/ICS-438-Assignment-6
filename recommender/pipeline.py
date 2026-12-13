#Trains the final models and evaluates them on the test set.

import json

import numpy as np

from . import config, data
from .evaluate import ranking_metrics, rating_metrics, top_k
from .models import BiasBaseline, MatrixFactorization, rerank, rmse
from .recommender import measure_latency
from .split import split

#Labels the final ranking method in the results.
FINAL_RANKER = "MF + re-ranking"


#Trains the final bias baseline and matrix factorization models with the tuned parameters.
def train():
    dataset = data.load()
    #The split uses a fixed seed, so it matches the split of the experiments.
    train_set, validation_set, _ = split(dataset.ratings)
    params = config.best_params()
    folder = config.ARTIFACTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    print("Training bias baseline", params["bias"])
    BiasBaseline(**params["bias"]).fit(train_set).save(folder / "bias.npz")
    print("Training matrix factorization", params["mf"])
    MatrixFactorization(**params["mf"]).fit(train_set, validation_set).save(folder / "mf.npz")


#Evaluates the trained models on the test set and saves the results.
def evaluate():
    dataset = data.load()
    train_set, _, test_set = split(dataset.ratings)
    folder = config.ARTIFACTS_DIR
    params = config.best_params()
    bias_model = BiasBaseline.load(folder / "bias.npz")
    mf_model = MatrixFactorization.load(folder / "mf.npz")

    #Each rating model predicts the held-out test ratings.
    predictions = {
        "Global mean": np.full(len(test_set), train_set.rating.mean(), dtype=np.float32),
        "Bias baseline": bias_model.predict(test_set.user, test_set.movie),
        "Matrix factorization": mf_model.predict(test_set.user, test_set.movie),
    }
    #The most popular baseline gives every user the same ranking by number of training ratings.
    popularity = np.log1p(mf_model.ratings_per_movie).astype(np.float32)
    #Each ranking method turns a batch of users into one row of movie scores per user.
    scorers = {
        "Most popular": lambda users: np.tile(popularity, (len(users), 1)),
        "Bias baseline": bias_model.score_users,
        "MF predicted rating": mf_model.score_users,
        FINAL_RANKER: lambda users: rerank(mf_model.score_users(users), mf_model.ratings_per_movie,
                                           **params["ranking"]),
    }
    train_matrix = train_set.sparse_matrix()
    results = {
        "rating": {name: rating_metrics(predicted, test_set) for name, predicted in predictions.items()},
        "ranking": {name: ranking_metrics(scorer, train_matrix, test_set) for name, scorer in scorers.items()},
        "lists": list_statistics(mf_model, scorers, train_matrix, np.unique(test_set.user)),
        "by_activity": rmse_by_activity(predictions, train_set, test_set),
        "mf": {"params": params, "epochs": len(mf_model.history),
               "train_seconds": sum(epoch["seconds"] for epoch in mf_model.history), "history": mf_model.history},
        "latency": measure_latency(),
    }
    (folder / "evaluation.json").write_text(json.dumps(results, indent=2))
    print_summary(results)
    return results


#Measures how often the final lists share movies with the most popular lists.
#Also measures how often a recommended movie has a predicted rating below the liked threshold.
def list_statistics(mf_model, scorers, train_matrix, users, batch_size=256):
    n_shared = n_below = 0
    for start in range(0, len(users), batch_size):
        batch = users[start:start + batch_size]
        #Movies that the user rated in training are removed from both lists.
        rated = train_matrix[batch].nonzero()
        top_lists = []
        for name in ("Most popular", FINAL_RANKER):
            scores = scorers[name](batch)
            scores[rated] = -np.inf
            top_lists.append(top_k(scores, config.TOP_K))
        popular_lists, final_lists = top_lists
        #Counts the movies that appear in both lists of the same user.
        n_shared += sum(np.intersect1d(popular, final).size for popular, final in zip(popular_lists, final_lists))
        #The predicted ratings of the recommended movies come from the model without the popularity bonus.
        predicted = np.take_along_axis(mf_model.score_users(batch), final_lists, axis=1)
        n_below += np.count_nonzero(predicted < config.LIKE_THRESHOLD)
    n_recommended = len(users) * config.TOP_K
    return {"shared_with_most_popular": n_shared / n_recommended, "predicted_below_threshold": n_below / n_recommended}


#Computes the test RMSE for groups of users with different numbers of training ratings.
def rmse_by_activity(predictions, train_set, test_set):
    #Labels each test rating with the number of training ratings of its user.
    user_activity = np.bincount(train_set.user, minlength=train_set.n_users)[test_set.user]
    edges = [0, 25, 50, 100, 250, 500, 1000, np.inf]
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        in_group = (user_activity >= low) & (user_activity < high)
        if in_group.any():
            label = f"{low}+" if high == np.inf else f"{low}-{high - 1}"
            rmse_values = {name: rmse(predicted[in_group], test_set.rating[in_group])
                           for name, predicted in predictions.items()}
            rows.append({"bucket": label, "n_ratings": int(in_group.sum()), **rmse_values})
    return rows


#Prints a summary of the evaluation results.
def print_summary(results):
    print("\nRating prediction (test set)")
    for name, metrics in results["rating"].items():
        print(f"  {name:<26} RMSE {metrics['rmse']:.4f}   MAE {metrics['mae']:.4f}")
    print("\nTop-10 recommendation (test set)")
    for name, metrics in results["ranking"].items():
        print(f"  {name:<26} P@10 {metrics['precision']:.4f}  R@10 {metrics['recall']:.4f}  "
              f"NDCG@10 {metrics['ndcg']:.4f}  HR@10 {metrics['hit_rate']:.4f}  coverage {metrics['coverage']:.4f}")
    lists = results["lists"]
    print(f"\n{FINAL_RANKER}: {lists['shared_with_most_popular']:.1%} of recommended movies are also in the "
          f"most-popular list, {lists['predicted_below_threshold']:.1%} have a predicted rating below "
          f"{config.LIKE_THRESHOLD}")
    latency = results["latency"]
    print(f"\nModel load {latency['load_s']:.2f} s, recommendation latency {latency['mean_ms']:.1f} ms "
          f"(p95 {latency['p95_ms']:.1f} ms)")
