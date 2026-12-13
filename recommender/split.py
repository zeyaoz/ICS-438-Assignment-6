#This module splits the ratings into training, validation, and test sets.

import numpy as np

from . import config


#This function holds out part of the ratings of some users for validation and for testing.
#The split uses a fixed seed, so every step of the pipeline gets the same split.
def split(ratings):
    rng = np.random.default_rng(config.SEED)
    counts = np.bincount(ratings.u, minlength=ratings.n_users)
    #Only users with at least 5 ratings are eligible, so every held-out user keeps ratings in training.
    eligible = rng.permutation(np.flatnonzero(counts >= 5))
    #Each group gets at most a tenth of the eligible users, which matters for the small sample.
    n_val = min(config.N_VAL_USERS, len(eligible) // 10)
    n_test = min(config.N_TEST_USERS, len(eligible) // 10)
    #Group 1 holds the validation users, group 2 holds the test users, and group 0 holds everyone else.
    group = np.zeros(ratings.n_users, dtype=np.int8)
    group[eligible[:n_val]] = 1
    group[eligible[n_val:n_val + n_test]] = 2

    #The ratings of validation and test users are shuffled within each user.
    sampled = np.flatnonzero(group[ratings.u] > 0)
    sampled = sampled[np.lexsort((rng.random(len(sampled)), ratings.u[sampled]))]
    users = ratings.u[sampled]
    #The rank of a rating is its position among the shuffled ratings of its user.
    #The lowest ranks are held out, covering the holdout share of the user's ratings and always at least one.
    rank = np.arange(len(sampled)) - np.searchsorted(users, users)
    hidden = sampled[rank < np.maximum(1, np.rint(config.HOLDOUT_FRAC * counts[users]))]

    #Each held-out rating goes to the fold of its user's group, and every other rating stays in training.
    fold = np.zeros(len(ratings), dtype=np.int8)
    fold[hidden] = group[ratings.u[hidden]]
    return ratings.subset(fold == 0), ratings.subset(fold == 1), ratings.subset(fold == 2)
