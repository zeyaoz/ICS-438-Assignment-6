#Runs the tuning experiments, the ablations, and the efficiency benchmarks for the report.

import json
import time

import numba
import numpy as np
import pandas as pd

from . import config, data
from .evaluate import ranking_metrics, top_k
from .models import BiasBaseline, MatrixFactorization, rerank, rmse, sgd_epoch
from .split import split

#Lists the regularization strengths tried for the bias baseline.
BIAS_GRID = (1, 2, 5, 10, 20)
#Lists the values tried for each parameter of the matrix factorization and of the re-ranking.
GRID = {"n_factors": (32, 64, 128, 256), "regularization": (0.02, 0.03, 0.04, 0.05),
        "learning_rate": (0.01, 0.02, 0.04), "popularity_weight": (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0),
        "min_ratings": (0, 20, 50, 100, 200)}
#Each tuning run trains for at most 40 epochs.
MAX_EPOCHS = 40


#Tunes the models on the validation set and saves the results and the best parameters.
def run():
    folder = config.ARTIFACTS_DIR
    folder.mkdir(parents=True, exist_ok=True)

    dataset = data.load()
    #The test set is only counted for the dataset statistics, and it is never used for tuning.
    train_set, validation_set, test_set = split(dataset.ratings)
    statistics = dataset_statistics(dataset.ratings, train_set, validation_set, test_set)
    #Frees the full dataset and the test set before the long training runs.
    del dataset, test_set
    efficiency = benchmark(train_set)

    bias_rows, bias_regularization = tune_bias(train_set, validation_set)
    mf_rows, mf_params, best_model = tune_matrix_factorization(train_set, validation_set)
    ablations, learning_curve = run_ablations(train_set, validation_set, mf_rows, mf_params)
    ranking_rows, best_ranking = tune_ranking(best_model, train_set, validation_set)

    #Saves the best parameters for training, evaluation, and the recommender.
    best_params = {
        "bias": {"regularization": bias_regularization},
        "mf": {key: mf_params[key] for key in ("n_factors", "learning_rate", "regularization")},
        "ranking": {key: best_ranking[key] for key in ("popularity_weight", "min_ratings")},
    }
    results = {"dataset": statistics, "efficiency": efficiency, "bias_search": bias_rows, "mf_search": mf_rows,
               "ablations": ablations, "learning_curve": learning_curve, "ranking_search": ranking_rows,
               "best_params": best_params}
    write_json(folder / "experiments.json", results)
    write_json(folder / "best_params.json", best_params)
    print("\nBest parameters:", best_params)
    return results


#Computes the dataset statistics that the report shows.
def dataset_statistics(ratings, train_set, validation_set, test_set):
    ratings_per_user = np.bincount(ratings.user, minlength=ratings.n_users)
    ratings_per_movie = np.bincount(ratings.movie, minlength=ratings.n_movies)
    #Counts only the rated movies, sorted from the most rated to the least rated.
    rated_movie_counts = np.sort(ratings_per_movie[ratings_per_movie > 0])[::-1]
    top_one_percent = rated_movie_counts[:len(rated_movie_counts) // 100]
    return {
        "users": ratings.n_users,
        "movies": ratings.n_movies,
        "rated_movies": len(rated_movie_counts),
        "ratings": len(ratings),
        "density": len(ratings) / (ratings.n_users * ratings.n_movies),
        "mean_rating": float(ratings.rating.mean()),
        "liked_share": float(np.mean(ratings.rating >= config.LIKE_THRESHOLD)),
        "ratings_per_user_min": int(ratings_per_user.min()),
        "ratings_per_user_median": float(np.median(ratings_per_user)),
        "ratings_per_user_max": int(ratings_per_user.max()),
        "ratings_per_movie_median": float(np.median(rated_movie_counts)),
        "movies_with_50_plus_ratings": int(np.sum(rated_movie_counts >= 50)),
        "top_1pct_movies_rating_share": float(top_one_percent.sum() / rated_movie_counts.sum()),
        "train_ratings": len(train_set),
        "validation_ratings": len(validation_set),
        "test_ratings": len(test_set),
        "validation_users": len(np.unique(validation_set.user)),
        "test_users": len(np.unique(test_set.user)),
    }


#Times data loading, one training epoch, and top-k selection for the report.
def benchmark(train_set):
    random_generator = np.random.default_rng(config.SEED)
    timings = {**time_loading(), **time_training(train_set, random_generator),
               **time_top_k(train_set.n_movies, random_generator)}
    print("Efficiency:", {key: round(value, 3) for key, value in timings.items()})
    return timings


#Times loading the ratings from the CSV file with default settings, with pyarrow, and from the binary cache.
def time_loading():
    timings = {}
    csv_path = config.ML25M_DIR / "ratings.csv"
    #Skips the CSV timings when the raw file has been deleted to save disk space.
    if csv_path.exists():
        for name, reader in (("csv_default", lambda: pd.read_csv(csv_path)), ("csv_pyarrow", data.read_ratings)):
            start = time.perf_counter()
            table = reader()
            timings[f"{name}_s"] = time.perf_counter() - start
            timings[f"{name}_mb"] = table.memory_usage().sum() / 2**20
            del table
    #The binary cache is the format that the pipeline actually loads.
    start = time.perf_counter()
    ratings = data.load().ratings
    timings["npy_cache_s"] = time.perf_counter() - start
    timings["npy_cache_mb"] = sum(array.nbytes for array in (ratings.user, ratings.movie, ratings.rating)) / 2**20
    return timings


#Times one training epoch in pure Python, in compiled code on one thread, and in compiled code on all threads.
def time_training(train_set, random_generator):
    #Shuffles the ratings and creates the starting weights like a real training run.
    n_factors = config.MF_PARAMS["n_factors"]
    order = random_generator.permutation(len(train_set))
    users, movies, ratings = train_set.user[order], train_set.movie[order], train_set.rating[order]
    del order
    global_mean = float(ratings.mean())
    user_bias = np.zeros(train_set.n_users, dtype=np.float32)
    movie_bias = np.zeros(train_set.n_movies, dtype=np.float32)
    user_factors = random_generator.standard_normal((train_set.n_users, n_factors), dtype=np.float32) * 0.05
    movie_factors = random_generator.standard_normal((train_set.n_movies, n_factors), dtype=np.float32) * 0.05
    #Every call uses a learning rate of 0.01, a regularization of 0.04, and a bias regularization of 0.01.
    shared_arguments = (global_mean, user_bias, movie_bias, user_factors, movie_factors, 0.01, 0.04, 0.01, True)

    timings = {}
    #A pure Python epoch would take hours, so the uncompiled kernel from py_func runs on a sample of the ratings.
    #The time for the sample is then scaled up to the full number of ratings.
    n_sample = 20_000
    start = time.perf_counter()
    sgd_epoch.py_func(users[:n_sample], movies[:n_sample], ratings[:n_sample], *shared_arguments, 1)
    timings["python_epoch_s"] = (time.perf_counter() - start) * len(ratings) / n_sample
    #Runs one short compiled call first, so the compile time is not part of the timings.
    sgd_epoch(users[:n_sample], movies[:n_sample], ratings[:n_sample], *shared_arguments, 1)
    #Times a full epoch with one thread and then with all threads to measure the parallel speedup.
    n_threads = numba.get_num_threads()
    start = time.perf_counter()
    sgd_epoch(users, movies, ratings, *shared_arguments, 1)
    timings["numba_1_thread_s"] = time.perf_counter() - start
    start = time.perf_counter()
    sgd_epoch(users, movies, ratings, *shared_arguments, n_threads)
    timings["numba_parallel_s"] = time.perf_counter() - start
    timings["threads"] = n_threads
    timings["n_factors"] = n_factors
    return timings


#Times picking the top movies from random scores with a full sort and with a partial sort.
def time_top_k(n_movies, random_generator):
    scores = random_generator.standard_normal(n_movies).astype(np.float32)
    return {"argsort_us": microseconds_per_call(lambda: np.argsort(-scores)[:config.TOP_K]),
            "argpartition_us": microseconds_per_call(lambda: top_k(scores[None, :], config.TOP_K))}


#Returns the average time of one call in microseconds.
def microseconds_per_call(call, repeats=300):
    start = time.perf_counter()
    for _ in range(repeats):
        call()
    return (time.perf_counter() - start) / repeats * 1e6


#Tunes the regularization of the bias baseline.
#Returns one result row per setting and the best regularization.
def tune_bias(train_set, validation_set):
    rows = []
    for regularization in BIAS_GRID:
        model = BiasBaseline(regularization=regularization).fit(train_set)
        predicted = model.predict(validation_set.user, validation_set.movie)
        rows.append({"regularization": regularization, "validation_rmse": rmse(predicted, validation_set.rating)})
    best_row = min(rows, key=lambda row: row["validation_rmse"])
    return rows, best_row["regularization"]


#Tunes the matrix factorization one parameter at a time, starting each search from the best values so far.
#Returns one result row per training run, the best parameters, and the best model.
def tune_matrix_factorization(train_set, validation_set):
    params = {**config.MF_PARAMS, "n_epochs": MAX_EPOCHS}
    rows, best_model, best_rmse = [], None, np.inf
    for key in ("n_factors", "regularization", "learning_rate"):
        for value in GRID[key]:
            candidate = {**params, key: value}
            #Skips a setting that an earlier search has already trained.
            if any(previous["params"] == candidate for previous in rows):
                continue
            model, row = fit_matrix_factorization(train_set, validation_set, candidate, key)
            rows.append(row)
            #Keeps only the best model so far in memory, because each model is large.
            if row["validation_rmse"] < best_rmse:
                best_model, best_rmse = model, row["validation_rmse"]
            del model
        #The best setting so far becomes the starting point for the next parameter.
        params = min(rows, key=lambda row: row["validation_rmse"])["params"]
    return rows, params, best_model


#Trains one matrix factorization model and summarizes the training run as a table row.
def fit_matrix_factorization(train_set, validation_set, params, stage):
    print(f"\n[{stage}] {params}")
    model = MatrixFactorization(**params).fit(train_set, validation_set)
    rmse_by_epoch = [epoch["validation_rmse"] for epoch in model.history]
    row = {"stage": stage, "params": params, "validation_rmse": min(rmse_by_epoch),
           "final_validation_rmse": rmse_by_epoch[-1], "best_epoch": int(np.argmin(rmse_by_epoch)) + 1,
           "epochs": len(rmse_by_epoch), "seconds": sum(epoch["seconds"] for epoch in model.history)}
    return model, row


#Retrains the tuned model with one part removed at a time to show how much each part helps.
#Returns the result rows and the learning curve of the run without early stopping.
def run_ablations(train_set, validation_set, mf_rows, mf_params):
    ablations = {"Tuned model": min(mf_rows, key=lambda row: row["validation_rmse"])}
    changes = {"No early stopping": {"patience": MAX_EPOCHS}, "No bias terms": {"use_bias": False},
               "No learning-rate decay": {"learning_rate_decay": 1.0}}
    learning_curve = None
    for name, change in changes.items():
        model, row = fit_matrix_factorization(train_set, validation_set, {**mf_params, **change}, name)
        #Without early stopping, the score is the validation RMSE after the last epoch.
        #The same run also provides the learning curve for the report.
        if name == "No early stopping":
            row["validation_rmse"] = row["final_validation_rmse"]
            learning_curve = model.history
        ablations[name] = row
        #Frees each model before the next one trains, because each model is large.
        del model
    return ablations, learning_curve


#Evaluates every re-ranking setting on the validation set with the best matrix factorization model.
#Returns one result row per setting and the best row.
def tune_ranking(model, train_set, validation_set):
    train_matrix = train_set.sparse_matrix()
    rows = []
    for weight in GRID["popularity_weight"]:
        for min_ratings in GRID["min_ratings"]:
            metrics = ranking_metrics(
                lambda users: rerank(model.score_users(users), model.ratings_per_movie, weight, min_ratings),
                train_matrix, validation_set)
            rows.append({"popularity_weight": weight, "min_ratings": min_ratings, **metrics})
            print(f"  popularity weight {weight:<5} min ratings {min_ratings:<4} NDCG@10 {metrics['ndcg']:.4f}  "
                  f"P@10 {metrics['precision']:.4f}  coverage {metrics['coverage']:.4f}")
    #The best setting has the highest NDCG at four decimals, and a tie goes to the larger minimum number of ratings.
    best_row = max(rows, key=lambda row: (round(row["ndcg"], 4), row["min_ratings"]))
    return rows, best_row


#Writes the results as JSON and turns NumPy numbers into plain Python numbers.
def write_json(path, results):
    path.write_text(json.dumps(results, indent=2, default=lambda number: number.item()))
