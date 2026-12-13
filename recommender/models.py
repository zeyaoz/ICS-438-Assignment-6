import json
import time
from dataclasses import asdict, dataclass

import numba
import numpy as np
from numba import njit, prange

from . import config


@njit(parallel=True, fastmath=True, cache=True)
def sgd_epoch(u, i, r, mu, bu, bi, P, Q, lr, reg, reg_bias, use_bias, n_chunks):
    n = len(r)
    k = P.shape[1]
    size = (n + n_chunks - 1) // n_chunks
    squared_errors = np.zeros(n_chunks)
    for c in prange(n_chunks):
        total = 0.0
        for j in range(c * size, min(n, (c + 1) * size)):
            uu = u[j]
            ii = i[j]
            pred = mu + bu[uu] + bi[ii]
            for f in range(k):
                pred += P[uu, f] * Q[ii, f]
            err = r[j] - pred
            total += err * err
            if use_bias:
                bu[uu] += lr * (err - reg_bias * bu[uu])
                bi[ii] += lr * (err - reg_bias * bi[ii])
            for f in range(k):
                p = P[uu, f]
                q = Q[ii, f]
                P[uu, f] += lr * (err * q - reg * p)
                Q[ii, f] += lr * (err * p - reg * q)
        squared_errors[c] = total
    return np.sqrt(squared_errors.sum() / n)


@njit(parallel=True, fastmath=True, cache=True)
def predict_ratings(u, i, mu, bu, bi, P, Q):
    out = np.empty(len(u), dtype=np.float32)
    for j in prange(len(u)):
        pred = mu + bu[u[j]] + bi[i[j]]
        for f in range(P.shape[1]):
            pred += P[u[j], f] * Q[i[j], f]
        out[j] = pred
    return out


def clip(x):
    return np.clip(x, config.RATING_MIN, config.RATING_MAX)


def rmse(pred, true):
    return float(np.sqrt(np.mean(np.square(pred - true, dtype=np.float64))))


def rerank(scores, item_counts, popularity_weight=0.0, min_support=0):
    scores += np.float32(popularity_weight) * np.log1p(item_counts).astype(np.float32)
    scores[..., item_counts < min_support] = -np.inf
    return scores


class Model:
    arrays = ()

    def save(self, path):
        state = {name: getattr(self, name) for name in self.arrays}
        np.savez(path, mu=self.mu, params=json.dumps(asdict(self)), history=json.dumps(self.history), **state)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        model = cls(**json.loads(str(z["params"])))
        model.mu = float(z["mu"])
        model.history = json.loads(str(z["history"]))
        for name in cls.arrays:
            setattr(model, name, z[name])
        return model


@dataclass
class BiasBaseline(Model):
    reg: float
    n_iter: int = 10
    arrays = ("bu", "bi", "item_counts")

    def fit(self, train):
        self.mu = float(train.r.mean())
        self.item_counts = np.bincount(train.i, minlength=train.n_items)
        user_counts = np.bincount(train.u, minlength=train.n_users)
        residual = train.r - self.mu
        bu = np.zeros(train.n_users)
        bi = np.zeros(train.n_items)
        for _ in range(self.n_iter):
            bi = np.bincount(train.i, residual - bu[train.u], train.n_items) / (self.item_counts + self.reg)
            bu = np.bincount(train.u, residual - bi[train.i], train.n_users) / (user_counts + self.reg)
        self.bu = bu.astype(np.float32)
        self.bi = bi.astype(np.float32)
        self.history = []
        return self

    def predict(self, u, i):
        return clip(self.mu + self.bu[u] + self.bi[i])

    def score_users(self, users):
        return self.mu + self.bu[users, None] + self.bi


@dataclass
class MatrixFactorization(Model):
    n_factors: int
    lr: float
    reg: float
    reg_bias: float = 0.01
    n_epochs: int = 40
    lr_decay: float = 0.95
    init_std: float = 0.05
    use_bias: bool = True
    patience: int = 3
    seed: int = config.SEED
    arrays = ("bu", "bi", "P", "Q", "item_counts")

    def fit(self, train, val):
        rng = np.random.default_rng(self.seed)
        self.mu = float(train.r.mean())
        self.item_counts = np.bincount(train.i, minlength=train.n_items)
        self.bu = np.zeros(train.n_users, dtype=np.float32)
        self.bi = np.zeros(train.n_items, dtype=np.float32)
        self.P = rng.standard_normal((train.n_users, self.n_factors), dtype=np.float32) * self.init_std
        self.Q = rng.standard_normal((train.n_items, self.n_factors), dtype=np.float32) * self.init_std
        order = rng.permutation(len(train))
        u, i, r = train.u[order], train.i[order], train.r[order]
        del order

        self.history = []
        best_rmse, best_epoch, best_state = np.inf, 0, None
        lr = self.lr
        for epoch in range(1, self.n_epochs + 1):
            start = time.perf_counter()
            train_rmse = sgd_epoch(u, i, r, self.mu, self.bu, self.bi, self.P, self.Q, lr, self.reg,
                                   self.reg_bias, self.use_bias, numba.get_num_threads())
            seconds = time.perf_counter() - start
            val_rmse = rmse(self.predict(val.u, val.i), val.r)
            self.history.append({"epoch": epoch, "train_rmse": float(train_rmse), "val_rmse": val_rmse,
                                 "seconds": seconds})
            print(f"  epoch {epoch:2d}  train RMSE {train_rmse:.4f}  val RMSE {val_rmse:.4f}  {seconds:.2f}s")
            if val_rmse < best_rmse:
                best_rmse, best_epoch = val_rmse, epoch
                best_state = [a.copy() for a in (self.bu, self.bi, self.P, self.Q)]
            if epoch - best_epoch >= self.patience:
                break
            lr *= self.lr_decay
        if best_state is not None:
            self.bu, self.bi, self.P, self.Q = best_state
        return self

    def predict(self, u, i):
        return clip(predict_ratings(np.asarray(u), np.asarray(i), self.mu, self.bu, self.bi, self.P, self.Q))

    def score_users(self, users):
        return self.mu + self.bu[users, None] + self.bi + self.P[users] @ self.Q.T
