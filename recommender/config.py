#Defines the file locations, the fixed settings, and the default model parameters.

import json
from pathlib import Path

#All paths start at the project folder, so the code works from any working directory.
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
ML25M_DIR = RAW_DIR / "ml-25m"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"

#The MD5 checksum shows whether the downloaded zip file is complete and unchanged.
ML25M_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
ML25M_MD5 = "6b51fb2759a8657d3bfcbfc42b592ada"

#A fixed random seed makes the data split and the model initialization repeatable.
SEED = 42
#Ratings go from 0.5 to 5 stars, and a rating of 4 or more means that the user liked the movie.
RATING_MIN = 0.5
RATING_MAX = 5.0
LIKE_THRESHOLD = 4.0
#Each recommendation list has 10 movies.
TOP_K = 10
#Each of the 10,000 validation users and 10,000 test users has 20% of their ratings held out of training.
N_VALIDATION_USERS = 10_000
N_TEST_USERS = 10_000
HOLDOUT_FRACTION = 0.2

#Holds the tuned defaults for the bias baseline, the matrix factorization (MF) model, and the re-ranking.
#A best_params.json file from the experiments overrides them.
BIAS_PARAMS = {"regularization": 5.0}
MF_PARAMS = {"n_factors": 256, "learning_rate": 0.02, "regularization": 0.03}
RANKING_PARAMS = {"popularity_weight": 0.5, "min_ratings": 200}


#Returns the default parameters, updated with the tuned values when they exist.
def best_params():
    params = {"bias": BIAS_PARAMS, "mf": MF_PARAMS, "ranking": RANKING_PARAMS}
    path = ARTIFACTS_DIR / "best_params.json"
    if path.exists():
        params.update(json.loads(path.read_text()))
    return params
