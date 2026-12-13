import hashlib
import shutil
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config


@dataclass
class Ratings:
    u: np.ndarray
    i: np.ndarray
    r: np.ndarray
    n_users: int
    n_items: int

    def __len__(self):
        return len(self.r)

    def subset(self, mask):
        return Ratings(self.u[mask], self.i[mask], self.r[mask], self.n_users, self.n_items)

    def csr(self):
        indptr = np.concatenate(([0], np.cumsum(np.bincount(self.u, minlength=self.n_users))))
        return sp.csr_matrix((self.r, self.i, indptr), shape=(self.n_users, self.n_items))


@dataclass
class Dataset:
    ratings: Ratings
    movies: pd.DataFrame
    user_ids: np.ndarray

    def user_index(self, user_id):
        pos = int(np.searchsorted(self.user_ids, user_id))
        if pos >= len(self.user_ids) or self.user_ids[pos] != user_id:
            raise KeyError(f"User {user_id} does not exist")
        return pos


def download():
    zip_path = config.RAW_DIR / "ml-25m.zip"
    if not zip_path.exists():
        import requests

        config.RAW_DIR.mkdir(parents=True, exist_ok=True)
        part = zip_path.with_suffix(".part")
        with requests.get(config.ML25M_URL, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(part, "wb") as f:
                for chunk in response.iter_content(1 << 20):
                    f.write(chunk)
        part.replace(zip_path)
    md5 = hashlib.md5()
    with open(zip_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk)
    if md5.hexdigest() != config.ML25M_MD5:
        raise IOError(f"Checksum mismatch for {zip_path}. Delete it and run prepare again.")
    return zip_path


def extract(zip_path):
    config.ML25M_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for name in ("movies.csv", "ratings.csv"):
            target = config.ML25M_DIR / name
            part = target.with_suffix(".part")
            with archive.open(f"ml-25m/{name}") as src, open(part, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            part.replace(target)


def read_movies():
    movies = pd.read_csv(config.ML25M_DIR / "movies.csv")
    title = movies["title"].str.strip()
    parts = title.str.extract(r"^(.*?)\s*\((\d{4})[^)]*\)$")
    movies["title"] = parts[0].fillna(title)
    movies["year"] = pd.to_numeric(parts[1], errors="coerce").fillna(0).astype(int)
    return movies.sort_values("movieId").reset_index(drop=True)


def read_ratings():
    return pd.read_csv(
        config.ML25M_DIR / "ratings.csv",
        engine="pyarrow",
        usecols=["userId", "movieId", "rating"],
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
    )


def prepare(variant="full"):
    out = config.processed_dir(variant)
    if (out / "r.npy").exists():
        return out
    if variant == "sample":
        return prepare_sample(out)
    if not (config.ML25M_DIR / "ratings.csv").exists():
        extract(download())
    movies = read_movies()
    df = read_ratings()
    user_ids, u = np.unique(df["userId"].to_numpy(), return_inverse=True)
    i = np.searchsorted(movies["movieId"].to_numpy(), df["movieId"].to_numpy())
    r = df["rating"].to_numpy()
    del df
    order = np.lexsort((i, u))
    save(out, u[order].astype(np.int32), i[order].astype(np.int32), r[order], user_ids.astype(np.int32), movies)
    return out


def prepare_sample(out):
    full = load("full")
    rng = np.random.default_rng(config.SEED)
    chosen = np.sort(rng.choice(full.ratings.n_users, config.SAMPLE_USERS, replace=False))
    mask = np.isin(full.ratings.u, chosen)
    u = np.searchsorted(chosen, full.ratings.u[mask]).astype(np.int32)
    save(out, u, full.ratings.i[mask], full.ratings.r[mask], full.user_ids[chosen], full.movies)
    return out


def save(out, u, i, r, user_ids, movies):
    out.mkdir(parents=True, exist_ok=True)
    movies = movies.assign(n_ratings=np.bincount(i, minlength=len(movies)))
    movies[["movieId", "title", "year", "genres", "n_ratings"]].to_csv(out / "movies.csv", index=False)
    for name, array in (("u", u), ("i", i), ("r", r), ("user_ids", user_ids)):
        np.save(out / f"{name}.npy", array)


def load(variant="full"):
    folder = config.processed_dir(variant)
    if not (folder / "r.npy").exists():
        raise FileNotFoundError(f"No processed data in {folder}. Run: python main.py prepare --data {variant}")
    movies = pd.read_csv(folder / "movies.csv")
    user_ids = np.load(folder / "user_ids.npy")
    u, i, r = (np.load(folder / f"{name}.npy") for name in ("u", "i", "r"))
    return Dataset(Ratings(u, i, r, len(user_ids), len(movies)), movies, user_ids)
