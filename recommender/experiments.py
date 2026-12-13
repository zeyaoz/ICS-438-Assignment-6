import json
import time

import numba
import numpy as np
import pandas as pd

from . import config, data, plots
from .evaluate import ranking_metrics, top_k
from .models import BiasBaseline, MatrixFactorization, rerank, rmse, sgd_epoch
from .split import split

GRIDS = {
    "full": {"n_factors": (32, 64, 128, 256), "reg": (0.02, 0.03, 0.04, 0.05), "lr": (0.01, 0.02, 0.04),
             "popularity_weight": (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0), "min_support": (0, 20, 50, 100, 200)},
    "quick": {"n_factors": (16, 32, 64), "reg": (0.02, 0.08), "lr": (0.01,),
              "popularity_weight": (0.0, 0.1, 0.3, 0.5), "min_support": (0, 20, 50)},
}


def run(variant="full", quick=False):
    grid = GRIDS["quick" if quick else "full"]
    epochs = 12 if quick else 40
    out = config.artifacts_dir(variant)
    out.mkdir(parents=True, exist_ok=True)

    ds = data.load(variant)
    figures = config.figures_dir(variant)
    plots.dataset_overview(figures, ds)
    train, val, test = split(ds.ratings)
    results = {"dataset": dataset_stats(ds, train, val, test)}
    del ds, test
    results["efficiency"] = benchmark(variant, train, quick)

    results["bias_search"] = [
        {"reg": reg, "val_rmse": rmse(BiasBaseline(reg=reg).fit(train).predict(val.u, val.i), val.r)}
        for reg in (1, 2, 5, 10, 20)
    ]
    bias_reg = min(results["bias_search"], key=lambda row: row["val_rmse"])["reg"]

    params = {**config.MF_PARAMS, "n_epochs": epochs}
    runs, best_model, best_rmse = [], None, np.inf
    for key in ("n_factors", "reg", "lr"):
        for value in grid[key]:
            candidate = {**params, key: value}
            if any(run["params"] == candidate for run in runs):
                continue
            model, row = fit_mf(train, val, candidate, key)
            runs.append(row)
            if row["val_rmse"] < best_rmse:
                best_model, best_rmse = model, row["val_rmse"]
            del model
        params = min(runs, key=lambda run: run["val_rmse"])["params"]

    ablations = {"Tuned model": min(runs, key=lambda run: run["val_rmse"])}
    for name, change in (("No early stopping", {"patience": epochs}), ("No bias terms", {"use_bias": False}),
                         ("No learning-rate decay", {"lr_decay": 1.0})):
        model, ablations[name] = fit_mf(train, val, {**params, **change}, name)
        if name == "No early stopping":
            ablations[name]["val_rmse"] = ablations[name]["final_val_rmse"]
            results["learning_curve"] = model.history
        del model

    train_csr = train.csr()
    ranking_rows = []
    for weight in grid["popularity_weight"]:
        for support in grid["min_support"]:
            metrics = ranking_metrics(
                lambda users: rerank(best_model.score_users(users), best_model.item_counts, weight, support),
                train_csr, val)
            ranking_rows.append({"popularity_weight": weight, "min_support": support, **metrics})
            print(f"  popularity weight {weight:<5} min support {support:<4} NDCG@10 {metrics['ndcg']:.4f}  "
                  f"P@10 {metrics['precision']:.4f}  coverage {metrics['coverage']:.4f}")
    best_ranking = max(ranking_rows, key=lambda row: (round(row["ndcg"], 4), row["min_support"]))

    best = {
        "bias": {"reg": bias_reg},
        "mf": {key: params[key] for key in ("n_factors", "lr", "reg")},
        "ranking": {"popularity_weight": best_ranking["popularity_weight"],
                    "min_support": best_ranking["min_support"]},
    }
    results.update(mf_search=runs, ablations=ablations, ranking_search=ranking_rows, best_params=best)
    write(out / "experiments.json", results)
    write(out / "best_params.json", best)
    plots.learning_curve(figures, results["learning_curve"])
    plots.factor_tuning(figures, runs)
    plots.ranking_tuning(figures, ranking_rows)
    plots.efficiency(figures, results["efficiency"])
    print("\nBest parameters:", best)
    return results


def fit_mf(train, val, params, stage):
    print(f"\n[{stage}] {params}")
    model = MatrixFactorization(**params).fit(train, val)
    val_rmse = [h["val_rmse"] for h in model.history]
    row = {"stage": stage, "params": params, "val_rmse": min(val_rmse), "final_val_rmse": val_rmse[-1],
           "best_epoch": int(np.argmin(val_rmse)) + 1, "epochs": len(val_rmse),
           "seconds": sum(h["seconds"] for h in model.history)}
    return model, row


def dataset_stats(ds, train, val, test):
    per_user = np.bincount(ds.ratings.u, minlength=ds.ratings.n_users)
    per_movie = np.bincount(ds.ratings.i, minlength=ds.ratings.n_items)
    rated = np.sort(per_movie[per_movie > 0])[::-1]
    return {
        "users": ds.ratings.n_users,
        "movies": ds.ratings.n_items,
        "rated_movies": len(rated),
        "ratings": len(ds.ratings),
        "density": len(ds.ratings) / (ds.ratings.n_users * ds.ratings.n_items),
        "mean_rating": float(ds.ratings.r.mean()),
        "liked_share": float(np.mean(ds.ratings.r >= config.LIKE_THRESHOLD)),
        "ratings_per_user_min": int(per_user.min()),
        "ratings_per_user_median": float(np.median(per_user)),
        "ratings_per_user_max": int(per_user.max()),
        "ratings_per_movie_median": float(np.median(rated)),
        "movies_with_50_plus_ratings": int(np.sum(rated >= 50)),
        "top_1pct_movies_rating_share": float(rated[:len(rated) // 100].sum() / rated.sum()),
        "train_ratings": len(train),
        "val_ratings": len(val),
        "test_ratings": len(test),
        "val_users": len(np.unique(val.u)),
        "test_users": len(np.unique(test.u)),
    }


def benchmark(variant, train, quick):
    bench = {}
    csv = config.ML25M_DIR / "ratings.csv"
    if variant == "full" and not quick and csv.exists():
        start = time.perf_counter()
        df = pd.read_csv(csv)
        bench["csv_default_s"] = time.perf_counter() - start
        bench["csv_default_mb"] = df.memory_usage().sum() / 2**20
        del df
        start = time.perf_counter()
        df = data.read_ratings()
        bench["csv_pyarrow_s"] = time.perf_counter() - start
        bench["csv_pyarrow_mb"] = df.memory_usage().sum() / 2**20
        del df
    start = time.perf_counter()
    cached = data.load(variant)
    bench["npy_cache_s"] = time.perf_counter() - start
    bench["npy_cache_mb"] = sum(a.nbytes for a in (cached.ratings.u, cached.ratings.i, cached.ratings.r)) / 2**20
    del cached

    rng = np.random.default_rng(config.SEED)
    k = config.MF_PARAMS["n_factors"]
    order = rng.permutation(len(train))
    u, i, r = train.u[order], train.i[order], train.r[order]
    del order
    mu = float(r.mean())
    bu = np.zeros(train.n_users, dtype=np.float32)
    bi = np.zeros(train.n_items, dtype=np.float32)
    P = rng.standard_normal((train.n_users, k), dtype=np.float32) * 0.05
    Q = rng.standard_normal((train.n_items, k), dtype=np.float32) * 0.05
    n = 5_000 if quick else 20_000
    start = time.perf_counter()
    sgd_epoch.py_func(u[:n], i[:n], r[:n], mu, bu, bi, P, Q, 0.01, 0.04, 0.01, True, 1)
    bench["python_epoch_s"] = (time.perf_counter() - start) * len(r) / n
    sgd_epoch(u[:n], i[:n], r[:n], mu, bu, bi, P, Q, 0.01, 0.04, 0.01, True, 1)
    threads = numba.get_num_threads()
    start = time.perf_counter()
    sgd_epoch(u, i, r, mu, bu, bi, P, Q, 0.01, 0.04, 0.01, True, 1)
    bench["numba_1_thread_s"] = time.perf_counter() - start
    start = time.perf_counter()
    sgd_epoch(u, i, r, mu, bu, bi, P, Q, 0.01, 0.04, 0.01, True, threads)
    bench["numba_parallel_s"] = time.perf_counter() - start
    bench["threads"] = threads
    bench["n_factors"] = k

    scores = rng.standard_normal(train.n_items).astype(np.float32)
    bench["argsort_us"] = per_call(lambda: np.argsort(-scores)[:config.TOP_K])
    bench["argpartition_us"] = per_call(lambda: top_k(scores[None, :], config.TOP_K))
    print("Efficiency:", {key: round(value, 3) for key, value in bench.items()})
    return bench


def per_call(fn, repeat=300):
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    return (time.perf_counter() - start) / repeat * 1e6


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda x: x.item()))
