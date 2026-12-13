import json

import numpy as np

from . import config, data, plots
from .evaluate import ranking_metrics, rating_metrics, top_k
from .models import BiasBaseline, MatrixFactorization, rerank, rmse
from .recommender import measure_latency
from .split import split

FINAL_RATING_MODEL = "Matrix factorization"
FINAL_RANKER = "MF + re-ranking"


def train(variant="full"):
    ds = data.load(variant)
    train_set, val_set, _ = split(ds.ratings)
    params = config.best_params(variant)
    out = config.artifacts_dir(variant)
    out.mkdir(parents=True, exist_ok=True)
    print("Training bias baseline", params["bias"])
    BiasBaseline(**params["bias"]).fit(train_set).save(out / "bias.npz")
    print("Training matrix factorization", params["mf"])
    MatrixFactorization(**params["mf"]).fit(train_set, val_set).save(out / "mf.npz")


def evaluate(variant="full"):
    ds = data.load(variant)
    train_set, _, test_set = split(ds.ratings)
    out = config.artifacts_dir(variant)
    params = config.best_params(variant)
    bias = BiasBaseline.load(out / "bias.npz")
    mf = MatrixFactorization.load(out / "mf.npz")

    predictions = {
        "Global mean": np.full(len(test_set), train_set.r.mean(), dtype=np.float32),
        "Bias baseline": bias.predict(test_set.u, test_set.i),
        FINAL_RATING_MODEL: mf.predict(test_set.u, test_set.i),
    }
    popularity = np.log1p(mf.item_counts).astype(np.float32)
    scorers = {
        "Most popular": lambda users: np.tile(popularity, (len(users), 1)),
        "Bias baseline": bias.score_users,
        "MF predicted rating": mf.score_users,
        FINAL_RANKER: lambda users: rerank(mf.score_users(users), mf.item_counts, **params["ranking"]),
    }
    train_csr = train_set.csr()
    results = {
        "rating": {name: rating_metrics(pred, test_set) for name, pred in predictions.items()},
        "ranking": {name: ranking_metrics(fn, train_csr, test_set) for name, fn in scorers.items()},
        "lists": list_stats(mf, scorers, train_csr, np.unique(test_set.u)),
        "by_activity": by_activity(predictions, train_set, test_set),
        "mf": {"params": params, "epochs": len(mf.history),
               "train_seconds": sum(h["seconds"] for h in mf.history), "history": mf.history},
        "latency": measure_latency(variant),
    }
    (out / "evaluation.json").write_text(json.dumps(results, indent=2))
    report(results)
    figures = config.figures_dir(variant)
    plots.model_comparison(figures, results, FINAL_RATING_MODEL, FINAL_RANKER)
    plots.rmse_by_activity(figures, results["by_activity"], [FINAL_RATING_MODEL, "Bias baseline"])
    return results


def list_stats(mf, scorers, train_csr, users, batch_size=256):
    shared = below = 0
    for start in range(0, len(users), batch_size):
        batch = users[start:start + batch_size]
        seen = train_csr[batch].nonzero()
        tops = []
        for name in ("Most popular", FINAL_RANKER):
            scores = scorers[name](batch)
            scores[seen] = -np.inf
            tops.append(top_k(scores, config.TOP_K))
        popular, final = tops
        shared += sum(np.intersect1d(a, b).size for a, b in zip(popular, final))
        predicted = np.take_along_axis(mf.score_users(batch), final, axis=1)
        below += np.count_nonzero(predicted < config.LIKE_THRESHOLD)
    total = len(users) * config.TOP_K
    return {"shared_with_most_popular": shared / total, "predicted_below_threshold": below / total}


def by_activity(predictions, train_set, test_set):
    counts = np.bincount(train_set.u, minlength=train_set.n_users)[test_set.u]
    edges = [0, 25, 50, 100, 250, 500, 1000, np.inf]
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (counts >= low) & (counts < high)
        if mask.any():
            label = f"{low}+" if high == np.inf else f"{low}-{high - 1}"
            row = {name: rmse(pred[mask], test_set.r[mask]) for name, pred in predictions.items()}
            rows.append({"bucket": label, "n": int(mask.sum()), **row})
    return rows


def report(results):
    print("\nRating prediction (test set)")
    for name, m in results["rating"].items():
        print(f"  {name:<26} RMSE {m['rmse']:.4f}   MAE {m['mae']:.4f}")
    print("\nTop-10 recommendation (test set)")
    for name, m in results["ranking"].items():
        print(f"  {name:<26} P@10 {m['precision']:.4f}  R@10 {m['recall']:.4f}  NDCG@10 {m['ndcg']:.4f}  "
              f"HR@10 {m['hit_rate']:.4f}  coverage {m['coverage']:.4f}")
    lists = results["lists"]
    print(f"\n{FINAL_RANKER}: {lists['shared_with_most_popular']:.1%} of recommended movies are also in the "
          f"most-popular list, {lists['predicted_below_threshold']:.1%} have a predicted rating below "
          f"{config.LIKE_THRESHOLD}")
    latency = results["latency"]
    print(f"\nModel load {latency['load_s']:.2f} s, recommendation latency {latency['mean_ms']:.1f} ms "
          f"(p95 {latency['p95_ms']:.1f} ms)")
