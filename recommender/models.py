#Defines the matrix factorization model, its training code, and the popularity re-ranking.

import json
import time
from dataclasses import asdict, dataclass

import numba
import numpy as np
from numba import njit, prange

from . import config


#Runs one epoch of stochastic gradient descent (SGD) over all training ratings.
#Splits the ratings into n_chunks blocks that run in parallel and update the shared weights without locks.
#The lock-free scheme is called Hogwild, and the occasional conflicting updates only add a little noise.
@njit(parallel=True, fastmath=True, cache=True)
def sgd_epoch(users, movies, ratings, global_mean, user_bias, movie_bias, user_factors, movie_factors,
              learning_rate, regularization, bias_regularization, use_bias, n_chunks):
    n_ratings = len(ratings)
    n_factors = user_factors.shape[1]
    #Each chunk is a contiguous block of the shuffled ratings.
    chunk_size = (n_ratings + n_chunks - 1) // n_chunks
    absolute_errors = np.zeros(n_chunks)
    for chunk in prange(n_chunks):
        total = 0.0
        for index in range(chunk * chunk_size, min(n_ratings, (chunk + 1) * chunk_size)):
            user = users[index]
            movie = movies[index]
            #The prediction is the global mean plus the two biases plus the dot product of the factor vectors.
            prediction = global_mean + user_bias[user] + movie_bias[movie]
            for factor in range(n_factors):
                prediction += user_factors[user, factor] * movie_factors[movie, factor]
            error = ratings[index] - prediction
            total += abs(error)
            #The biases stay at zero in the ablation that turns them off.
            if use_bias:
                user_bias[user] += learning_rate * (error - bias_regularization * user_bias[user])
                movie_bias[movie] += learning_rate * (error - bias_regularization * movie_bias[movie])
            #Both factor vectors take a regularized gradient step that uses their values from before the step.
            for factor in range(n_factors):
                user_factor = user_factors[user, factor]
                movie_factor = movie_factors[movie, factor]
                user_factors[user, factor] += learning_rate * (error * movie_factor - regularization * user_factor)
                movie_factors[movie, factor] += learning_rate * (error * user_factor - regularization * movie_factor)
        #Each chunk stores its error total in its own slot, so the totals need no locking.
        absolute_errors[chunk] = total
    #The training MAE comes from the errors measured during the epoch, before each update.
    return absolute_errors.sum() / n_ratings


#Predicts the ratings of many user and movie pairs in parallel.
@njit(parallel=True, fastmath=True, cache=True)
def predict_ratings(users, movies, global_mean, user_bias, movie_bias, user_factors, movie_factors):
    predictions = np.empty(len(users), dtype=np.float32)
    for index in prange(len(users)):
        user = users[index]
        movie = movies[index]
        prediction = global_mean + user_bias[user] + movie_bias[movie]
        for factor in range(user_factors.shape[1]):
            prediction += user_factors[user, factor] * movie_factors[movie, factor]
        predictions[index] = prediction
    return predictions


#Clips predicted ratings to the valid range of 0.5 to 5 stars.
def clip(predictions):
    return np.clip(predictions, config.RATING_MIN, config.RATING_MAX)


#Returns the mean absolute error (MAE), which is how far the predicted ratings are from the actual ratings on average.
#Averages in double precision, which keeps the result accurate over millions of ratings.
def mae(predicted, actual):
    return float(np.mean(np.abs(predicted - actual, dtype=np.float64)))


#Adds a popularity bonus to the scores and removes movies with too few ratings.
#The bonus is the popularity weight times the log of one plus the number of training ratings of the movie.
#Changes the scores in place and also returns them.
def rerank(scores, ratings_per_movie, popularity_weight, min_ratings):
    scores += np.float32(popularity_weight) * np.log1p(ratings_per_movie).astype(np.float32)
    #The ellipsis makes the line work for a single row of scores and for a batch of rows.
    scores[..., ratings_per_movie < min_ratings] = -np.inf
    return scores


#Predicts a rating as the global mean plus a user bias, a movie bias, and the match of two factor vectors.
@dataclass
class MatrixFactorization:
    #The first three fields are tuned, and the final model keeps the default values of the others.
    n_factors: int
    learning_rate: float
    regularization: float
    bias_regularization: float = 0.01
    n_epochs: int = 40
    learning_rate_decay: float = 0.95
    initial_std: float = 0.05
    use_bias: bool = True
    patience: int = 3
    seed: int = config.SEED
    #Lists the learned arrays that save writes to the model file and load reads back.
    array_names = ("user_bias", "movie_bias", "user_factors", "movie_factors", "ratings_per_movie")

    #Trains the model with SGD and keeps the weights of the epoch with the best validation MAE.
    def fit(self, train_set, validation_set):
        random_generator = np.random.default_rng(self.seed)
        self.global_mean = float(train_set.rating.mean())
        self.ratings_per_movie = np.bincount(train_set.movie, minlength=train_set.n_movies)
        #The biases start at zero, and the factors start as small random numbers.
        self.user_bias = np.zeros(train_set.n_users, dtype=np.float32)
        self.movie_bias = np.zeros(train_set.n_movies, dtype=np.float32)
        user_shape, movie_shape = (train_set.n_users, self.n_factors), (train_set.n_movies, self.n_factors)
        self.user_factors = random_generator.standard_normal(user_shape, dtype=np.float32) * self.initial_std
        self.movie_factors = random_generator.standard_normal(movie_shape, dtype=np.float32) * self.initial_std
        #Shuffles the ratings once before training, because they are stored sorted by user.
        order = random_generator.permutation(len(train_set))
        users, movies, ratings = train_set.user[order], train_set.movie[order], train_set.rating[order]
        del order

        self.history = []
        best_mae, best_epoch, best_weights = np.inf, 0, None
        learning_rate = self.learning_rate
        for epoch in range(1, self.n_epochs + 1):
            start = time.perf_counter()
            #Each call is one pass over all training ratings, with one chunk for each available thread.
            train_mae = sgd_epoch(users, movies, ratings, self.global_mean, self.user_bias, self.movie_bias,
                                  self.user_factors, self.movie_factors, learning_rate, self.regularization,
                                  self.bias_regularization, self.use_bias, numba.get_num_threads())
            seconds = time.perf_counter() - start
            validation_mae = mae(self.predict(validation_set.user, validation_set.movie), validation_set.rating)
            self.history.append({"epoch": epoch, "train_mae": float(train_mae),
                                 "validation_mae": validation_mae, "seconds": seconds})
            print(f"  epoch {epoch:2d}  train MAE {train_mae:.4f}  validation MAE {validation_mae:.4f}  "
                  f"{seconds:.2f}s")
            #Keeps a copy of the weights whenever the validation MAE improves.
            if validation_mae < best_mae:
                best_mae, best_epoch = validation_mae, epoch
                weights = (self.user_bias, self.movie_bias, self.user_factors, self.movie_factors)
                best_weights = [array.copy() for array in weights]
            #Stops early once the validation MAE has not improved for patience epochs in a row.
            if epoch - best_epoch >= self.patience:
                break
            #Shrinks the learning rate a little after every epoch.
            learning_rate *= self.learning_rate_decay
        #Replaces the weights from the last epoch with the weights from the best epoch.
        if best_weights is not None:
            self.user_bias, self.movie_bias, self.user_factors, self.movie_factors = best_weights
        return self

    #Predicts the ratings of pairs of user and movie indexes with the compiled kernel.
    def predict(self, users, movies):
        return clip(predict_ratings(users, movies, self.global_mean, self.user_bias, self.movie_bias,
                                    self.user_factors, self.movie_factors))

    #Scores every movie for a batch of users with one matrix multiplication.
    def score_users(self, users):
        return (self.global_mean + self.user_bias[users, None] + self.movie_bias
                + self.user_factors[users] @ self.movie_factors.T)

    #Saves the dataclass fields as JSON next to the global mean, the training history, and the learned arrays.
    #The fields are saved by name, so renaming a field breaks loading older model files.
    def save(self, path):
        arrays = {name: getattr(self, name) for name in self.array_names}
        np.savez(path, global_mean=self.global_mean, params=json.dumps(asdict(self)),
                 history=json.dumps(self.history), **arrays)

    #Rebuilds a model from a file that save wrote.
    @classmethod
    def load(cls, path):
        saved = np.load(path)
        model = cls(**json.loads(str(saved["params"])))
        model.global_mean = float(saved["global_mean"])
        model.history = json.loads(str(saved["history"]))
        for name in cls.array_names:
            setattr(model, name, saved[name])
        return model
