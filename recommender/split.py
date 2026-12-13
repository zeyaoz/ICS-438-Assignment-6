import numpy as np

from . import config


def split(ratings, n_val=config.N_VAL_USERS, n_test=config.N_TEST_USERS, frac=config.HOLDOUT_FRAC, seed=config.SEED):
    rng = np.random.default_rng(seed)
    counts = np.bincount(ratings.u, minlength=ratings.n_users)
    eligible = rng.permutation(np.flatnonzero(counts >= 5))
    n_val = min(n_val, len(eligible) // 10)
    n_test = min(n_test, len(eligible) // 10)
    group = np.zeros(ratings.n_users, dtype=np.int8)
    group[eligible[:n_val]] = 1
    group[eligible[n_val:n_val + n_test]] = 2

    sampled = np.flatnonzero(group[ratings.u] > 0)
    sampled = sampled[np.lexsort((rng.random(len(sampled)), ratings.u[sampled]))]
    users = ratings.u[sampled]
    rank = np.arange(len(sampled)) - np.searchsorted(users, users)
    hidden = sampled[rank < np.maximum(1, np.rint(frac * counts[users]))]

    fold = np.zeros(len(ratings), dtype=np.int8)
    fold[hidden] = group[ratings.u[hidden]]
    return ratings.subset(fold == 0), ratings.subset(fold == 1), ratings.subset(fold == 2)
