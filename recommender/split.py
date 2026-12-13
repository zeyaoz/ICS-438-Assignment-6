#Splits the ratings into training, validation, and test sets.

import numpy as np

from . import config


#Holds out part of the ratings of some users for validation and for testing.
#Uses a fixed seed, so every step of the pipeline gets the same split.
def split(ratings):
    random_generator = np.random.default_rng(config.SEED)
    ratings_per_user = np.bincount(ratings.user, minlength=ratings.n_users)
    #Only users with at least 5 ratings are eligible, so every held-out user keeps ratings in training.
    eligible_users = random_generator.permutation(np.flatnonzero(ratings_per_user >= 5))
    n_validation, n_test = config.N_VALIDATION_USERS, config.N_TEST_USERS
    #Group 1 holds the validation users, group 2 holds the test users, and group 0 holds everyone else.
    group = np.zeros(ratings.n_users, dtype=np.int8)
    group[eligible_users[:n_validation]] = 1
    group[eligible_users[n_validation:n_validation + n_test]] = 2

    #Finds the ratings of the validation and test users and shuffles them within each user.
    candidates = np.flatnonzero(group[ratings.user] > 0)
    candidates = candidates[np.lexsort((random_generator.random(len(candidates)), ratings.user[candidates]))]
    users = ratings.user[candidates]
    #The rank of a rating is its position among the shuffled ratings of its user.
    #The lowest ranks are held out, covering the holdout fraction of the user's ratings and always at least one.
    rank = np.arange(len(candidates)) - np.searchsorted(users, users)
    held_out = candidates[rank < np.maximum(1, np.rint(config.HOLDOUT_FRACTION * ratings_per_user[users]))]

    #Puts each held-out rating into the fold of its user's group and keeps every other rating in training.
    fold = np.zeros(len(ratings), dtype=np.int8)
    fold[held_out] = group[ratings.user[held_out]]
    return ratings.subset(fold == 0), ratings.subset(fold == 1), ratings.subset(fold == 2)
