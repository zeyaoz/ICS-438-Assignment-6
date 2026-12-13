#This module downloads the MovieLens 25M dataset and stores it as compact NumPy arrays.

import hashlib
import shutil
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config


#This class holds ratings as parallel arrays of user indexes, movie indexes, and rating values.
@dataclass
class Ratings:
    u: np.ndarray
    i: np.ndarray
    r: np.ndarray
    n_users: int
    n_items: int

    #The length of a ratings set is its number of ratings.
    def __len__(self):
        return len(self.r)

    #This method returns only the ratings that the boolean mask selects.
    def subset(self, mask):
        return Ratings(self.u[mask], self.i[mask], self.r[mask], self.n_users, self.n_items)

    #This method builds a sparse matrix with one row per user and one column per movie.
    #The ratings must be sorted by user, which they are because prepare sorts them and subset keeps the order.
    def csr(self):
        indptr = np.concatenate(([0], np.cumsum(np.bincount(self.u, minlength=self.n_users))))
        return sp.csr_matrix((self.r, self.i, indptr), shape=(self.n_users, self.n_items))


#This class bundles the ratings with the movie table and the original MovieLens user IDs.
@dataclass
class Dataset:
    ratings: Ratings
    movies: pd.DataFrame
    user_ids: np.ndarray

    #This method turns a MovieLens user ID into a row index and raises KeyError for an unknown user.
    def user_index(self, user_id):
        #The user IDs are sorted, so a binary search finds the row.
        pos = int(np.searchsorted(self.user_ids, user_id))
        if pos >= len(self.user_ids) or self.user_ids[pos] != user_id:
            raise KeyError(f"User {user_id} does not exist")
        return pos


#This function downloads the dataset zip file if it is missing and then verifies its checksum.
def download():
    zip_path = config.RAW_DIR / "ml-25m.zip"
    if not zip_path.exists():
        #The requests library is imported here, so it is only needed when the file must be downloaded.
        import requests

        config.RAW_DIR.mkdir(parents=True, exist_ok=True)
        #The download is written to a temporary file first, so an interrupted download never looks complete.
        part = zip_path.with_suffix(".part")
        with requests.get(config.ML25M_URL, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(part, "wb") as f:
                for chunk in response.iter_content(1 << 20):
                    f.write(chunk)
        part.replace(zip_path)
    #The checksum is computed in 1 MB chunks, so the large file is never read into memory at once.
    md5 = hashlib.md5()
    with open(zip_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk)
    if md5.hexdigest() != config.ML25M_MD5:
        raise IOError(f"Checksum mismatch for {zip_path}. Delete it and run prepare again.")
    return zip_path


#This function extracts the two CSV files that the project uses from the zip file.
def extract(zip_path):
    config.ML25M_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        #The ratings file comes last, because prepare skips the extraction once that file exists.
        for name in ("movies.csv", "ratings.csv"):
            target = config.ML25M_DIR / name
            #Each file is written under a temporary name and renamed only when it is complete.
            part = target.with_suffix(".part")
            with archive.open(f"ml-25m/{name}") as src, open(part, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            part.replace(target)


#This function reads the movie table and moves the release year from each title into its own column.
def read_movies():
    movies = pd.read_csv(config.ML25M_DIR / "movies.csv")
    title = movies["title"].str.strip()
    #Most titles end with the year in parentheses, as in Toy Story (1995).
    #Titles without a year keep their full text, and their year is stored as 0.
    parts = title.str.extract(r"^(.*?)\s*\((\d{4})[^)]*\)$")
    movies["title"] = parts[0].fillna(title)
    movies["year"] = pd.to_numeric(parts[1], errors="coerce").fillna(0).astype(int)
    #Sorting by movie ID lets a binary search turn movie IDs into row indexes.
    return movies.sort_values("movieId").reset_index(drop=True)


#This function reads the 25 million ratings quickly with the pyarrow engine and compact data types.
def read_ratings():
    return pd.read_csv(
        config.ML25M_DIR / "ratings.csv",
        engine="pyarrow",
        usecols=["userId", "movieId", "rating"],
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
    )


#This function builds the processed arrays for a dataset variant, unless they already exist.
def prepare(variant="full"):
    out = config.processed_dir(variant)
    if (out / "r.npy").exists():
        return out
    #The sample is drawn from the processed full dataset instead of the CSV files.
    if variant == "sample":
        return prepare_sample(out)
    #The raw files are downloaded and extracted only when they are missing.
    if not (config.ML25M_DIR / "ratings.csv").exists():
        extract(download())
    movies = read_movies()
    df = read_ratings()
    #User IDs and movie IDs are replaced by consecutive row indexes that start at 0.
    user_ids, u = np.unique(df["userId"].to_numpy(), return_inverse=True)
    i = np.searchsorted(movies["movieId"].to_numpy(), df["movieId"].to_numpy())
    r = df["rating"].to_numpy()
    #The data frame is freed before sorting to lower the peak memory use.
    del df
    #The ratings are sorted by user and then by movie, which the sparse matrices rely on.
    order = np.lexsort((i, u))
    save(out, u[order].astype(np.int32), i[order].astype(np.int32), r[order], user_ids, movies)
    return out


#This function builds the sample dataset from all ratings of randomly chosen users.
def prepare_sample(out):
    full = load("full")
    rng = np.random.default_rng(config.SEED)
    chosen = np.sort(rng.choice(full.ratings.n_users, config.SAMPLE_USERS, replace=False))
    #The ratings of the chosen users are kept, and the users are renumbered from 0.
    mask = np.isin(full.ratings.u, chosen)
    u = np.searchsorted(chosen, full.ratings.u[mask]).astype(np.int32)
    #The movie table stays complete, so the movie indexes are the same as in the full dataset.
    save(out, u, full.ratings.i[mask], full.ratings.r[mask], full.user_ids[chosen], full.movies)
    return out


#This function writes the rating arrays and the movie table of a dataset variant to its folder.
def save(out, u, i, r, user_ids, movies):
    out.mkdir(parents=True, exist_ok=True)
    #The movie table also stores the number of ratings of each movie, which the recommender displays.
    movies = movies.assign(n_ratings=np.bincount(i, minlength=len(movies)))
    movies[["movieId", "title", "year", "genres", "n_ratings"]].to_csv(out / "movies.csv", index=False)
    #Binary NumPy files load much faster than parsing the CSV file again.
    for name, array in (("u", u), ("i", i), ("r", r), ("user_ids", user_ids)):
        np.save(out / f"{name}.npy", array)


#This function loads a prepared dataset variant from its folder.
def load(variant="full"):
    folder = config.processed_dir(variant)
    if not (folder / "r.npy").exists():
        raise FileNotFoundError(f"No processed data in {folder}. Run: python main.py prepare --data {variant}")
    movies = pd.read_csv(folder / "movies.csv")
    user_ids = np.load(folder / "user_ids.npy")
    u, i, r = (np.load(folder / f"{name}.npy") for name in ("u", "i", "r"))
    return Dataset(Ratings(u, i, r, len(user_ids), len(movies)), movies, user_ids)
