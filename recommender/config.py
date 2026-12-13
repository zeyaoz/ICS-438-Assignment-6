#This module holds the file locations, the fixed settings, and the default model parameters.

import json
from pathlib import Path

#All paths start at the project folder, so the code works from any working directory.
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
ML25M_DIR = RAW_DIR / "ml-25m"

#The MD5 checksum is used to check that the downloaded zip file is complete and unchanged.
ML25M_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
ML25M_MD5 = "6b51fb2759a8657d3bfcbfc42b592ada"

#A fixed random seed makes the data split, the sample, and the model initialization repeatable.
SEED = 42
#Ratings go from 0.5 to 5 stars, and a rating of 4 or more means that the user liked the movie.
RATING_MIN = 0.5
RATING_MAX = 5.0
LIKE_THRESHOLD = 4.0
#Each recommendation list has 10 movies.
TOP_K = 10
#Each of the 10,000 validation users and 10,000 test users has 20% of their ratings held out of training.
N_VAL_USERS = 10_000
N_TEST_USERS = 10_000
HOLDOUT_FRAC = 0.2
#The sample dataset has 6,000 random users and is meant for quick test runs.
SAMPLE_USERS = 6_000

#These defaults are the tuned values, and a best_params.json file from the experiments overrides them.
BIAS_PARAMS = {"reg": 5.0}
MF_PARAMS = {"n_factors": 256, "lr": 0.02, "reg": 0.03}
RANKING_PARAMS = {"popularity_weight": 0.5, "min_support": 200}


#Each dataset variant keeps its processed arrays in its own folder.
def processed_dir(variant="full"):
    return ROOT / "data" / "processed" / variant


#Each dataset variant keeps its trained models and results in its own folder.
def artifacts_dir(variant="full"):
    return ROOT / "artifacts" / variant


#Figures from the full dataset go into the report, and figures from the sample stay with its results.
def figures_dir(variant="full"):
    return ROOT / "report" / "figures" if variant == "full" else artifacts_dir(variant) / "figures"


#This function returns the default parameters, updated with the tuned values when they exist.
def best_params(variant="full"):
    params = {"bias": BIAS_PARAMS, "mf": MF_PARAMS, "ranking": RANKING_PARAMS}
    path = artifacts_dir(variant) / "best_params.json"
    if path.exists():
        params.update(json.loads(path.read_text()))
    return params
