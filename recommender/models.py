#This module holds the rating models, their training code, and the popularity re-ranking.

import json
import time
from dataclasses import asdict, dataclass

import numba
import numpy as np
from numba import njit, prange

from . import config


#This kernel runs one epoch of stochastic gradient descent over all training ratings.
#The ratings are split into n_chunks blocks that run in parallel and update the shared weights without locks.
#This lock-free scheme is called Hogwild, and the occasional conflicting updates only add a little noise.
@njit(parallel=True, fastmath=True, cache=True)
def sgd_epoch(u, i, r, mu, bu, bi, P, Q, lr, reg, reg_bias, use_bias, n_chunks):
    n = len(r)
    k = P.shape[1]
    #Each chunk is a contiguous block of the shuffled ratings.
    size = (n + n_chunks - 1) // n_chunks
    squared_errors = np.zeros(n_chunks)
    for c in prange(n_chunks):
        total = 0.0
        for j in range(c * size, min(n, (c + 1) * size)):
            uu = u[j]
            ii = i[j]
            #The prediction is the global mean plus the two biases plus the dot product of the factor vectors.
            pred = mu + bu[uu] + bi[ii]
            for f in range(k):
                pred += P[uu, f] * Q[ii, f]
            err = r[j] - pred
            total += err * err
            #The biases stay at zero in the ablation that turns them off.
            if use_bias:
                bu[uu] += lr * (err - reg_bias * bu[uu])
                bi[ii] += lr * (err - reg_bias * bi[ii])
            #Both factor vectors take a regularized gradient step that uses their values from before the step.
            for f in range(k):
                p = P[uu, f]
                q = Q[ii, f]
                P[uu, f] += lr * (err * q - reg * p)
                Q[ii, f] += lr * (err * p - reg * q)
        #Each chunk stores its error total in its own slot, so the totals need no locking.
        squared_errors[c] = total
    #The training RMSE comes from the errors measured during the epoch, before each update.
    return np.sqrt(squared_errors.sum() / n)


#This kernel predicts the ratings of many user and movie pairs in parallel.
@njit(parallel=True, fastmath=True, cache=True)
def predict_ratings(u, i, mu, bu, bi, P, Q):
    out = np.empty(len(u), dtype=np.float32)
    for j in prange(len(u)):
        pred = mu + bu[u[j]] + bi[i[j]]
        for f in range(P.shape[1]):
            pred += P[u[j], f] * Q[i[j], f]
        out[j] = pred
    return out


#Predictions are clipped to the valid range of 0.5 to 5 stars.
def clip(x):
    return np.clip(x, config.RATING_MIN, config.RATING_MAX)


#The root mean squared error is averaged in double precision, which keeps it accurate over millions of ratings.
def rmse(pred, true):
    return float(np.sqrt(np.mean(np.square(pred - true, dtype=np.float64))))


#This function adds a popularity bonus to the scores and removes movies with too few ratings.
#The bonus is the popularity weight times the log of one plus the number of training ratings of the movie.
#The scores are changed in place and also returned.
def rerank(scores, item_counts, popularity_weight, min_support):
    scores += np.float32(popularity_weight) * np.log1p(item_counts).astype(np.float32)
    #The ellipsis makes this line work for a single row of scores and for a batch of rows.
    scores[..., item_counts < min_support] = -np.inf
    return scores


#This base class saves a model to one .npz file and loads it again.
class Model:
    #Each subclass lists the names of its learned arrays.
    arrays = ()

    #The dataclass fields are saved as JSON next to the arrays, the global mean, and the training history.
    #The fields are saved by name, so renaming a field breaks loading older model files.
    def save(self, path):
        state = {name: getattr(self, name) for name in self.arrays}
        np.savez(path, mu=self.mu, params=json.dumps(asdict(self)), history=json.dumps(self.history), **state)

    #This method rebuilds a model from a file that save wrote.
    @classmethod
    def load(cls, path):
        z = np.load(path)
        model = cls(**json.loads(str(z["params"])))
        model.mu = float(z["mu"])
        model.history = json.loads(str(z["history"]))
        for name in cls.arrays:
            setattr(model, name, z[name])
        return model


#This baseline predicts a rating as the global mean plus a user bias and a movie bias.
@dataclass
class BiasBaseline(Model):
    reg: float
    n_iter: int = 10
    arrays = ("bu", "bi", "item_counts")

    #This method fits the biases by alternating between all movie biases and all user biases.
    def fit(self, train):
        self.mu = float(train.r.mean())
        self.item_counts = np.bincount(train.i, minlength=train.n_items)
        user_counts = np.bincount(train.u, minlength=train.n_users)
        residual = train.r - self.mu
        bu = np.zeros(train.n_users)
        bi = np.zeros(train.n_items)
        #Each bias is the average residual of its ratings, with reg extra residuals of zero mixed in.
        #The extra zeros pull the biases of users and movies with few ratings toward zero.
        for _ in range(self.n_iter):
            bi = np.bincount(train.i, residual - bu[train.u], train.n_items) / (self.item_counts + self.reg)
            bu = np.bincount(train.u, residual - bi[train.i], train.n_users) / (user_counts + self.reg)
        self.bu = bu.astype(np.float32)
        self.bi = bi.astype(np.float32)
        #The baseline has no epochs, but an empty history keeps the saved files in the same format.
        self.history = []
        return self

    #This method predicts the ratings of pairs of user and movie indexes.
    def predict(self, u, i):
        return clip(self.mu + self.bu[u] + self.bi[i])

    #This method scores every movie for a batch of users and returns one row per user.
    def score_users(self, users):
        return self.mu + self.bu[users, None] + self.bi


#This model adds learned factor vectors for users and movies to the biases of the baseline.
@dataclass
class MatrixFactorization(Model):
    #The first three fields are tuned, and the final model keeps the default values of the others.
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

    #This method trains the model with SGD and keeps the weights of the epoch with the best validation RMSE.
    def fit(self, train, val):
        rng = np.random.default_rng(self.seed)
        self.mu = float(train.r.mean())
        self.item_counts = np.bincount(train.i, minlength=train.n_items)
        #The biases start at zero, and the factors start as small random numbers.
        self.bu = np.zeros(train.n_users, dtype=np.float32)
        self.bi = np.zeros(train.n_items, dtype=np.float32)
        self.P = rng.standard_normal((train.n_users, self.n_factors), dtype=np.float32) * self.init_std
        self.Q = rng.standard_normal((train.n_items, self.n_factors), dtype=np.float32) * self.init_std
        #The ratings are stored sorted by user, so they are shuffled once before training.
        order = rng.permutation(len(train))
        u, i, r = train.u[order], train.i[order], train.r[order]
        del order

        self.history = []
        best_rmse, best_epoch, best_state = np.inf, 0, None
        lr = self.lr
        for epoch in range(1, self.n_epochs + 1):
            start = time.perf_counter()
            #Each call is one pass over all training ratings, with one chunk for each available thread.
            train_rmse = sgd_epoch(u, i, r, self.mu, self.bu, self.bi, self.P, self.Q, lr, self.reg,
                                   self.reg_bias, self.use_bias, numba.get_num_threads())
            seconds = time.perf_counter() - start
            val_rmse = rmse(self.predict(val.u, val.i), val.r)
            self.history.append({"epoch": epoch, "train_rmse": float(train_rmse), "val_rmse": val_rmse,
                                 "seconds": seconds})
            print(f"  epoch {epoch:2d}  train RMSE {train_rmse:.4f}  val RMSE {val_rmse:.4f}  {seconds:.2f}s")
            #A copy of the weights is kept whenever the validation RMSE improves.
            if val_rmse < best_rmse:
                best_rmse, best_epoch = val_rmse, epoch
                best_state = [a.copy() for a in (self.bu, self.bi, self.P, self.Q)]
            #Training stops early once the validation RMSE has not improved for patience epochs in a row.
            if epoch - best_epoch >= self.patience:
                break
            #The learning rate shrinks a little after every epoch.
            lr *= self.lr_decay
        #The weights from the best epoch replace the weights from the last epoch.
        if best_state is not None:
            self.bu, self.bi, self.P, self.Q = best_state
        return self

    #This method predicts the ratings of pairs of user and movie indexes with the compiled kernel.
    def predict(self, u, i):
        return clip(predict_ratings(u, i, self.mu, self.bu, self.bi, self.P, self.Q))

    #This method scores every movie for a batch of users with one matrix multiplication.
    def score_users(self, users):
        return self.mu + self.bu[users, None] + self.bi + self.P[users] @ self.Q.T
