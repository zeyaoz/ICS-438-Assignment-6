#Downloads the MovieLens 25M dataset and stores it as compact NumPy arrays.

import hashlib
import shutil
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from . import config

#Large files are read and written in pieces of 1 MB, so they never have to fit in memory at once.
CHUNK_SIZE = 1 << 20


#Holds ratings as three parallel arrays that work like the columns of a table, with one entry per rating.
#The user and movie arrays hold row indexes, and the rating array holds the number of stars.
@dataclass
class Ratings:
    user: np.ndarray
    movie: np.ndarray
    rating: np.ndarray
    n_users: int
    n_movies: int

    #Returns the number of ratings.
    def __len__(self):
        return len(self.rating)

    #Returns only the ratings that the boolean mask selects.
    def subset(self, mask):
        return Ratings(self.user[mask], self.movie[mask], self.rating[mask], self.n_users, self.n_movies)

    #Builds a sparse matrix with one row per user and one column per movie.
    #The ratings must be sorted by user, which they are because prepare sorts them and subset keeps the order.
    def sparse_matrix(self):
        #Each user's row starts right after the ratings of all users before them.
        row_starts = np.concatenate(([0], np.cumsum(np.bincount(self.user, minlength=self.n_users))))
        return sparse.csr_matrix((self.rating, self.movie, row_starts), shape=(self.n_users, self.n_movies))


#Bundles the ratings with the movie table and the original MovieLens user IDs.
@dataclass
class Dataset:
    ratings: Ratings
    movies: pd.DataFrame
    user_ids: np.ndarray

    #Turns a MovieLens user ID into a row index and raises KeyError for an unknown user.
    def user_index(self, user_id):
        #The user IDs are sorted, so a binary search finds the row.
        index = int(np.searchsorted(self.user_ids, user_id))
        if index >= len(self.user_ids) or self.user_ids[index] != user_id:
            raise KeyError(f"User {user_id} does not exist")
        return index


#Downloads the dataset zip file if it is missing and then verifies its checksum.
def download():
    zip_path = config.RAW_DIR / "ml-25m.zip"
    if not zip_path.exists():
        #Imports requests only here, because it is only needed when the file must be downloaded.
        import requests

        config.RAW_DIR.mkdir(parents=True, exist_ok=True)
        #Writes the download to a temporary file first, so an interrupted download never looks complete.
        partial_path = zip_path.with_suffix(".part")
        with requests.get(config.ML25M_URL, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(partial_path, "wb") as file:
                for chunk in response.iter_content(CHUNK_SIZE):
                    file.write(chunk)
        partial_path.replace(zip_path)
    #Computes the checksum one piece at a time, so the large file is never read into memory at once.
    md5 = hashlib.md5()
    with open(zip_path, "rb") as file:
        for chunk in iter(lambda: file.read(CHUNK_SIZE), b""):
            md5.update(chunk)
    if md5.hexdigest() != config.ML25M_MD5:
        raise IOError(f"Checksum mismatch for {zip_path}. Delete it and run prepare again.")
    return zip_path


#Extracts the two CSV files that the project uses from the zip file.
def extract(zip_path):
    config.ML25M_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        #Extracts the ratings file last, because prepare skips the extraction once that file exists.
        for name in ("movies.csv", "ratings.csv"):
            target = config.ML25M_DIR / name
            #Writes each file under a temporary name and renames it only when it is complete.
            partial_path = target.with_suffix(".part")
            with archive.open(f"ml-25m/{name}") as source, open(partial_path, "wb") as destination:
                shutil.copyfileobj(source, destination, CHUNK_SIZE)
            partial_path.replace(target)


#Reads the movie table and moves the release year from each title into its own column.
def read_movies():
    movies = pd.read_csv(config.ML25M_DIR / "movies.csv")
    titles = movies["title"].str.strip()
    #Most titles end with the year in parentheses, as in Toy Story (1995).
    #Titles without a year keep their full text, and their year is stored as 0.
    title_and_year = titles.str.extract(r"^(.*?)\s*\((\d{4})[^)]*\)$")
    movies["title"] = title_and_year[0].fillna(titles)
    movies["year"] = pd.to_numeric(title_and_year[1], errors="coerce").fillna(0).astype(int)
    #Sorting by movie ID lets a binary search turn movie IDs into row indexes.
    return movies.sort_values("movieId").reset_index(drop=True)


#Reads the 25 million ratings quickly with the pyarrow engine and compact data types.
def read_ratings():
    return pd.read_csv(
        config.ML25M_DIR / "ratings.csv",
        engine="pyarrow",
        usecols=["userId", "movieId", "rating"],
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
    )


#Builds the processed arrays, unless they already exist.
def prepare():
    folder = config.PROCESSED_DIR
    if (folder / "rating.npy").exists():
        return folder
    #Downloads and extracts the raw files only when they are missing.
    if not (config.ML25M_DIR / "ratings.csv").exists():
        extract(download())
    movies = read_movies()
    raw_ratings = read_ratings()
    #Replaces the user IDs and movie IDs with consecutive row indexes that start at 0.
    #Each of the three arrays has one entry per rating, like the columns of the Ratings class.
    user_ids, user = np.unique(raw_ratings["userId"].to_numpy(), return_inverse=True)
    movie = np.searchsorted(movies["movieId"].to_numpy(), raw_ratings["movieId"].to_numpy())
    rating = raw_ratings["rating"].to_numpy()
    #Frees the data frame before sorting to lower the peak memory use.
    del raw_ratings
    #Sorts the ratings by user and then by movie, which the sparse matrices rely on.
    order = np.lexsort((movie, user))
    save(folder, user[order].astype(np.int32), movie[order].astype(np.int32), rating[order], user_ids, movies)
    return folder


#Writes the rating arrays and the movie table to the processed folder.
def save(folder, user, movie, rating, user_ids, movies):
    folder.mkdir(parents=True, exist_ok=True)
    #Adds the number of ratings of each movie to the movie table, because the recommender displays it.
    movies = movies.assign(n_ratings=np.bincount(movie, minlength=len(movies)))
    movies[["movieId", "title", "year", "genres", "n_ratings"]].to_csv(folder / "movies.csv", index=False)
    #Binary NumPy files load much faster than parsing the CSV file again.
    for name, array in (("user", user), ("movie", movie), ("rating", rating), ("user_ids", user_ids)):
        np.save(folder / f"{name}.npy", array)


#Loads the prepared dataset from the processed folder.
def load():
    folder = config.PROCESSED_DIR
    if not (folder / "rating.npy").exists():
        raise FileNotFoundError(f"No processed data in {folder}. Run: python main.py prepare")
    movies = pd.read_csv(folder / "movies.csv")
    user_ids = np.load(folder / "user_ids.npy")
    user, movie, rating = (np.load(folder / f"{name}.npy") for name in ("user", "movie", "rating"))
    return Dataset(Ratings(user, movie, rating, len(user_ids), len(movies)), movies, user_ids)
