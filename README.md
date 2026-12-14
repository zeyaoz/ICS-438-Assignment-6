# Movie Recommendation on MovieLens 25M with Matrix Factorization and Popularity-Aware Re-ranking

**Author:** [Your Name] &nbsp;·&nbsp; **Course:** ICS 438, Final Assignment (Assignment 6), Project 1: Movie Recommender &nbsp;·&nbsp; December 2026

> **Abstract.** This project builds a movie recommender for MovieLens 25M (25 million ratings from 162,541 users). Given a user ID, it suggests ten movies the user has not rated but will probably like. A matrix-factorization model, written from scratch, learns a 256-number profile for every user and every movie from ratings alone. Movies are then ranked by predicted rating plus a small popularity bonus. To test it, we hid 20% of the ratings of 10,000 users. The model predicts those ratings with an average error of 0.57 stars, against 0.85 stars for always guessing the average rating. On average, 1.55 of the ten recommendations are hidden movies the user liked (rated 4 stars or more), 31% more than when recommending the most popular movies, and 62% of users get at least one. Training takes under two minutes on a laptop, and the GUI returns recommendations in about 4&nbsp;ms.

## 1. Introduction & Problem Statement

The objective of this project is a system that takes a MovieLens user ID and returns ten movies the user has not rated yet and is likely to rate highly. Two questions hide inside that task. The first is *how much* the user would like a given movie, which is a rating-prediction problem and can be measured directly by hiding ratings the user really gave and predicting them. The second is *which ten* of roughly 60,000 unseen movies to show, which is a ranking problem: a good list must contain movies the user would both watch and enjoy. The system is evaluated on both questions.

The solution is a collaborative-filtering pipeline built from scratch. Ratings are parsed once into compact binary arrays. A biased matrix-factorization model learns a 256-dimensional taste vector for every user and every movie with parallel stochastic gradient descent, so a predicted rating is the user's and movie's average tendency plus the agreement of their vectors. To produce the top-10 list, every unseen movie is scored by its predicted rating plus a popularity prior, rarely rated movies are filtered out, and the best ten are returned with their predicted ratings. Hyper-parameters are tuned on validation users and the final numbers are reported on separate test users. Users interact with the system through a command-line interface or a Tkinter GUI. Recommendations come purely from rating behavior; genres are only displayed and tags are not used.

## 2. Data and Technology Stack

### 2.1 Dataset

The system uses the full **MovieLens 25M** dataset released by GroupLens in December 2019 [1]. Two of its files are needed: `ratings.csv` (one row per rating with the fields `userId`, `movieId`, `rating`, `timestamp`) and `movies.csv` (`movieId`, `title` with the release year in parentheses, pipe-separated `genres`). Ratings use a 0.5–5.0 star scale in half-star steps and were collected between 1995 and 2019. The tag and tag-genome files are not used.

*Table 1. MovieLens 25M as used by the system.*

| Property | Value |
|---|---|
| Files used (size) | `ratings.csv` (678 MB) and `movies.csv` (3 MB), from `ml-25m.zip` (262 MB) |
| Ratings | 25,000,095 |
| Users | 162,541, each with at least 20 ratings (median 71, maximum 32,202) |
| Movies | 62,423 in `movies.csv`, 59,047 of them with at least one rating |
| Rating scale | 0.5–5.0 stars in half-star steps, though 70% of ratings are whole stars; mean 3.53; 49.8% of ratings are 4.0 or higher |
| Density | 0.25% of the user × movie matrix is filled |
| Popularity skew | the median rated movie has 6 ratings; 13,176 movies have 50 or more; the most-rated 1% of movies hold 48% of all ratings |

Two characteristics shape the design (Table 1). The rating matrix is only 0.25% dense, so it must be stored sparsely and the model must generalize from few observations per movie. Popularity is heavily skewed: the most-rated 1% of movies collect 48% of all ratings, while the median rated movie has only 6 ratings. Rare movies therefore have unreliable estimates, which matters when choosing which movies to recommend (Section 3.5).

### 2.2 Technology stack

| Tool | Role in the system |
|---|---|
| Python 3.14 (Anaconda) | Implementation language for every module |
| NumPy | Compact arrays for 25M ratings, fast counting and sorting, BLAS matrix products for scoring all movies at once |
| pandas + PyArrow | Multi-threaded, typed CSV parsing; movie metadata tables |
| SciPy (sparse) | Compressed sparse row (CSR) user × movie matrices for user histories, masking seen movies and computing metrics |
| Numba | JIT-compiled, multi-threaded SGD training and prediction kernels (the core learning algorithm) |
| Tkinter | Desktop GUI (part of the Python standard library) |
| requests | Dataset download over certificate-verified HTTPS |

No recommender library (such as Surprise, implicit or LightFM) is used. The model, its training loop, the evaluation metrics and the ranking logic are all implemented in the project's own modules.

## 3. System Design & Implementation

The code is a small Python package, `recommender/`, run through `main.py` with the commands `prepare`, `experiments`, `train`, `evaluate`, `recommend` and `gui` (see the appendix). The steps below follow the data from the download to a recommendation:

**Data path:** download `ml-25m.zip` → read and cache the ratings → hide some ratings of validation and test users → tune the settings on the validation users → train the final model → evaluate it on the test users → recommend through the CLI or the GUI

### 3.1 Getting the data (`data.py`)

The command `python main.py prepare` gets the data automatically. If `ml-25m.zip` is not already in `data/raw/`, it is downloaded from the GroupLens website (`https://files.grouplens.org/datasets/movielens/ml-25m.zip`) with the `requests` library. The 262 MB file comes over HTTPS with certificate checking and is written to disk in 1 MB pieces, so it never has to fit in memory. Its MD5 checksum is then compared with the value GroupLens publishes, and `prepare` stops with an error rather than use a damaged file. Only `ratings.csv` and `movies.csv` are unzipped, into `data/raw/ml-25m/`. Each file is written under a temporary name and renamed when it is complete, so an interrupted run never leaves a broken file behind.

### 3.2 Reading and caching the ratings (`data.py`)

Reading the 678 MB `ratings.csv` is slow, so it happens only once. The file is read with pandas' fast PyArrow engine, keeping only the user, movie and rating columns as compact 32-bit numbers (timestamps are not used). MovieLens IDs have gaps, so users and movies are renumbered 0, 1, 2 and so on, which lets the IDs be used directly as positions in arrays. The ratings are then sorted by user, so that each user's ratings sit next to each other and can be found quickly, and saved as binary NumPy (`.npy`) files. Later runs load these files in about half a second instead of reading the CSV again. The movie table also gets each movie's release year (taken from its title) and number of ratings, which are shown next to every recommendation.

### 3.3 Hiding ratings for evaluation (`split.py`)

To measure quality, some real ratings are hidden and the system has to predict them. With a fixed random seed, 10,000 validation users and 10,000 different test users are picked. For each of them, a random 20% of their ratings (at least one) is hidden, and the other 80% stay in training so that the model still learns their taste. All ratings of the other 142,541 users are training data. This gives 24,379,697 training, 305,419 validation and 314,979 test ratings. The validation users guide every tuning decision, and the test users are used only once, for the final results in Section 4. A hidden rating of 4.0 or more counts as a movie the user liked. Predicted ratings are scored by the mean absolute error (MAE), the average miss in stars, and top-10 lists by the simple counts defined with Table 4.

### 3.4 The rating model: matrix factorization (`models.py`)

The model learns from ratings alone, with matrix factorization [3]. Every user and every movie gets a profile of 256 numbers, called latent factors. Nobody chooses these numbers: they start as small random values and are learned from the ratings. Each user also gets a bias, one number for how generously they rate, and each movie gets a bias for how well liked it is in general. A predicted rating is the average of all ratings, plus the user's bias, plus the movie's bias, plus a match score that is high when the user's and the movie's profiles line up.

Training goes through all 24 million training ratings up to 40 times, and each pass is called an epoch. For each rating, the model makes a prediction, sees how far off it is, and nudges the user's and the movie's numbers to make that miss smaller (stochastic gradient descent, SGD). Bigger misses get bigger corrections, which means that training minimizes the squared error; the results in this report still use MAE, because it reads directly in stars. Three settings control training and are tuned in Section 5.2: the profile size *k* (256), the learning rate η (0.02), which sets how big each correction is, and the regularization λ (0.03), which keeps the numbers small so that the model does not simply memorize the training ratings. The corrections shrink by 5% after every epoch. After each epoch the model predicts the validation ratings, and training stops early if that error has not improved for three epochs; the best epoch is kept.

The training loop is compiled to fast machine code with Numba and runs on all CPU threads at once. Each thread works through its own share of the ratings and updates the shared numbers without waiting for the others (the "Hogwild" approach [2]). Two threads rarely change the same user or movie at the same moment, so this changes the results by only a few ten-thousandths of a star. The trained model is saved as one file, `mf.npz`.

### 3.5 From predictions to ten recommendations (`models.py`, `recommender.py`)

Sorting movies by predicted rating alone works poorly. Movies with only a few ratings get unreliable predictions, often from a handful of enthusiastic fans, and a well-liked but little-watched film is rarely one the user will actually watch (Section 4.3). So the system ranks movies for a user in three steps:

1. Predict the user's rating for all 62,423 movies at once, with one NumPy matrix operation.
2. Add a popularity bonus that grows with the movie's number of ratings, but more and more slowly. The popularity weight β sets the size of the bonus; tuning on the validation users chose 0.5 (Section 5.3).
3. Skip movies with fewer than 200 ratings and movies the user has already rated, then take the ten highest scores. `np.argpartition` finds the top ten without sorting all the movies, and only those ten are sorted.

With this bonus, the 200-rating minimum almost never changes a list (1 of 9,844 validation lists), so it is kept mainly as a safeguard. Each recommendation is shown with its predicted rating (kept between 0.5 and 5 stars), year, genres and number of ratings, so that the user sees both why it ranks high and how well known it is.

### 3.6 Serving: command line and GUI (`recommender.py`, `main.py`, `gui.py`)

The `Recommender` class loads the cached ratings, the movie table and the trained model once, which takes about 0.4&nbsp;s, and then answers each request in about 4&nbsp;ms. `python main.py recommend --user 1` prints the ten recommendations as a table with the response time; each command starts a new process, so it also pays the loading time. `python main.py gui` opens a window with a user ID box, a Recommend button and a table of the ten recommendations, and it shows the response time of each request. The model loads in the background, so the window appears immediately and the button turns on when loading is done. An unknown user ID gives an error message instead of a crash.

## 4. Results and Analysis

All test-set numbers in this section come from one run of `python main.py evaluate` on the 10,000 test users. Their 314,979 hidden ratings were not used for training or for any tuning decision. Validation numbers, the user-1 examples, timings and memory measurements come from the tuning run, the training log and separate checks, as noted where they appear.

### 4.1 Rating prediction

*Table 2. Accuracy on the 314,979 hidden test ratings. MAE is the average distance between the predicted and the actual rating, in stars.*

| Predictor | MAE (stars) |
|---|---|
| Always guess the average rating (3.53) | 0.8457 |
| **Matrix factorization, *k* = 256 (final)** | **0.5740** |

Matrix factorization misses a hidden rating by 0.57 stars on average, 32% less than always guessing the average rating (0.85 stars). On the validation users, whose ratings guided the tuning, the same model misses by 0.5664 stars (from the training log). The test error is only 0.008 stars higher, so the tuning did not overfit the validation users by much.

*Table 3. Test MAE grouped by the number of training ratings of the user. Each row covers the hidden test ratings of the test users in that group.*

| Training ratings of the user | Hidden test ratings | Always guess the average | Matrix factorization |
|---|---|---|---|
| Fewer than 25 | 9,432 | 0.9233 | 0.6710 |
| 25–49 | 22,658 | 0.8998 | 0.6279 |
| 50–99 | 39,623 | 0.8722 | 0.5940 |
| 100–249 | 79,624 | 0.8483 | 0.5762 |
| 250–499 | 65,983 | 0.8148 | 0.5615 |
| 500–999 | 58,439 | 0.8255 | 0.5530 |
| 1,000 or more | 39,220 | 0.8460 | 0.5473 |

Table 3 shows how accuracy depends on how much a user has rated. The model beats guessing the average in every group, and its error falls steadily as users rate more: from 0.671 stars for users with fewer than 25 training ratings to 0.547 stars for users with 1,000 or more. A taste profile needs many ratings to be estimated well, so users with few ratings get less accurate predictions. This is the usual cold-start weakness of collaborative filtering.

### 4.2 Top-10 recommendations

*Table 4. Top-10 quality for the 9,846 test users who have at least one hidden rating of 4.0 or more. A hit is a recommended movie that the user rated 4.0 or higher in the hidden set. P@10 (precision) is the share of the ten recommendations that are hits, R@10 (recall) is the share of the user's liked hidden movies that are recommended, and HR@10 (hit rate) is the share of users with at least one hit. Coverage is the share of the 58,841 movies with training ratings that appear in at least one list. The last column is the average number of training ratings of the recommended movies.*

| Ranking method | P@10 | R@10 | HR@10 | Coverage | Avg. ratings of a recommended movie |
|---|---|---|---|---|---|
| Most popular unseen movies | 0.1181 | 0.1007 | 55.8% | 0.11% | 62,629 |
| MF predicted rating only | 0.0421 | 0.0407 | 28.3% | 7.51% | 9,657 |
| **MF + re-ranking (final)** | **0.1547** | **0.1233** | **62.3%** | **0.93%** | **51,744** |

The final system finds at least one movie the user rated 4.0 or higher among its ten recommendations for 62% of these 9,846 users, and on average 1.55 of their ten recommendations are such hits. That is 31% better precision and 22% better recall than recommending the most popular unseen movies, and 3.7 times the precision of ranking by predicted rating alone. These numbers understate usefulness: a recommendation only counts if the user happens to have rated that movie in the hidden 20% of their ratings, so a good movie the user has not seen yet counts as a miss.

### 4.3 Why the results are good or bad

**What works.** The model predicts hidden ratings far better than guessing the average, for users with few and with many ratings alike (Tables 2 and 3), and the re-ranked lists beat the most-popular list on every top-10 metric (Table 4). For example, user 1's favorites are art-house and cult films (Pulp Fiction, Requiem for a Dream, In the Mood for Love). The final list holds acclaimed, mostly dark dramas and thrillers (Fight Club, American Beauty, The Usual Suspects, Memento), each with a predicted rating between 4.4 and 4.95. The most-popular list for the same user would instead include Jurassic Park and Forrest Gump, which the model predicts at 3.1 and 3.4 stars.

**Why ranking by predicted rating fails.** For user 1, the raw ranking includes a Soviet TV mini-series with 136 training ratings and The Heart of the World (2000) with 32, predicted at 4.70 and 4.66. Such rare titles get high but unreliable predictions, but they explain only part of the failure: removing every movie with fewer than 200 ratings raises validation precision@10 only from 0.040 to 0.062 (Section 5.3). The larger problem is exposure. Ranking by predicted rating favors well-liked but less-watched films (9,657 training ratings on average, against 51,744 in the final lists), and users rarely have hidden ratings for those, so test precision@10 is only 0.042.

**What the popularity prior costs.** The prior that fixes these lists also makes them conservative. Of the final recommendations, 46% also appear in the user's most-popular list, only 0.93% of the movies with training ratings appear in any evaluated user's list, and 15.4% of the recommended movies have a predicted rating below 4.0. The prior trades some predicted enjoyment for movies the user is likely to want to watch.

**What the metrics cannot see.** Hidden ratings exist only for movies users chose to watch, so offline evaluation rewards popular movies: the most-popular list already finds a liked movie for 56% of users without any personalization. Part of the measured gain from the prior is this bias, and only an online test with real users could separate the two. The hold-out is also random rather than chronological, so the model sometimes learns from ratings made after the ones it predicts, which flatters every method in Tables 2 to 4.

### 4.4 How to improve

1. **Learn what users watch, not only how they rate.** Training on implicit feedback as well (for example weighted alternating least squares or Bayesian personalized ranking on the "rated / not rated" matrix) would learn each user's exposure to movies instead of one global popularity weight.
2. **Tune for the intended trade-off.** If confident predictions matter most, the predicted-rating floor of Section 5.4 lowers the share of below-4.0 recommendations from about 15% to 4% and almost triples coverage, at a 3.5% cost in precision (measured on validation users). If diversity matters, a diversity-aware re-ranker or a per-user β would broaden the lists.
3. **Evaluate in time order.** Hiding each test user's most recent ratings measures the real "what next" task, and timestamps could become features (recent taste, movie age).
4. **Handle cold start.** Users with few ratings could lean more on biases and popularity. New movies could use the tag genome as one signal next to ratings.
5. **Use stronger models.** Options include larger *k* with more regularization, implicit-feedback extensions such as SVD++, or an ensemble with a neighborhood model.

### 4.5 Response time and resources

- **Response time.** Loading the cached ratings and the 232 MB model takes 0.39 s. A recommendation then takes 3.6 ms on average (95th percentile 4.0 ms over 200 random users). The first query after start-up is slower (up to about 50 ms) while memory pages are loaded.
- **Training.** Training the final model takes under two minutes: its 40 epochs take 82 s in total (about 2 s each on average; epoch times vary with background load, see Section 5.4), plus loading the data, checking the validation users after each epoch and saving the model. The complete tuning run takes just under half an hour, and the test evaluation takes about 26 s.
- **Memory.** Peak memory (working set) is 2.6 GiB for the tuning run and 1.7 GiB for training and evaluation. The tuning peak most likely comes from its benchmark that loads the CSV with pandas defaults (a 763 MiB data frame on top of the training data), not from training itself.

## 5. Optimization to the System

### 5.1 System efficiency

*Table 5. Efficiency measurements from `python main.py experiments` (laptop with an Intel i7-13650HX, 14 cores / 20 threads, 16 GB RAM, other applications open). Memory is in MiB (mebibytes of 1,048,576 bytes each).*

| Step | Straightforward version | Optimized version | Gain |
|---|---|---|---|
| Load the 25M ratings | `pd.read_csv` with defaults: 20.5 s, 763 MiB | PyArrow engine, 3 columns, 32-bit types: 2.7 s, 286 MiB. Binary `.npy` cache: 0.49 s | 41× faster, 2.7× less memory |
| One SGD epoch over 24.4M ratings (*k* = 256) | Pure Python: about 9,200 s (2.5 hours, extrapolated from 20,000 ratings) | Numba, 1 thread: 7.3 s. Numba, 20 threads (Hogwild): 1.2 s | about 7,500× |
| Top 10 of 62,423 scores | Full `np.argsort`: 1.09 ms | `np.argpartition`, then sort only 10: 0.11 ms | 10× |

Each optimization (Table 5) removes a bottleneck that would otherwise have blocked the next step:

- **Compact, typed data.** A rating takes 12 bytes (int32 user, int32 movie, float32 rating) instead of 32 bytes for pandas' default 64-bit columns. Parsing only the needed columns with the multi-threaded PyArrow reader is 7.5× faster, and the binary cache loads the ratings in half a second on every later run.
- **Compiled, parallel training.** The SGD loop is inherently sequential per rating and cannot be vectorized with NumPy, so Numba compiles it. Splitting the shuffled ratings across 20 threads gave a further 6.0×, well short of 20×. The ratings are cut into 20 equal chunks, so an epoch waits for its slowest thread: a thread on one of the 8 slower efficiency cores, or one that shares a core with another program, holds up the whole epoch.
- **No dense matrices.** A dense user × movie score matrix would need 38 GiB. Evaluation scores 256 users at a time (61 MiB per batch) with one BLAS matrix product, and the service scores one user with a matrix–vector product.
- **Sort once.** Sorting all ratings by user at preparation time makes the CSR matrix free to build, turns the train/validation/test split into a single `lexsort`, and lets the service read a user's history as a contiguous slice.
- **Partial sorting.** Only the best ten of 62,423 scores matter, so a linear-time partition replaces a full sort.

### 5.2 Model tuning

Hyper-parameters were tuned by coordinate descent on validation MAE. One parameter is varied over a grid while the others stay fixed, the best value is kept, and the search moves on to the next parameter. Every run trains for up to 40 epochs with early stopping. The search starts from the defaults in `config.py` (*k* = 256, η = 0.02, λ = 0.03), which came from an earlier search, and re-tests each parameter around them (Table 6). It confirmed all three values.

*Table 6. Tuning results. Each row changes one hyper-parameter while the others stay at the chosen values (k = 256, η = 0.02, λ = 0.03). The chosen value is in bold.*

| Parameter | Validation MAE for each value tried |
|---|---|
| Latent factors *k* | 32: 0.5720 · 64: 0.5697 · 128: 0.5679 · **256: 0.5666** |
| Regularization λ | 0.02: 0.5716 (overfits, stopped after 14 epochs) · **0.03: 0.5666** · 0.04: 0.5704 · 0.05: 0.5791 |
| Learning rate η | 0.01: 0.5694 · **0.02: 0.5666** · 0.04: 0.5704 |

More latent factors keep helping, but less each time: each doubling of *k* lowered validation MAE by 0.0023, then 0.0017, then 0.0013. The average time per epoch was 0.64, 0.98, 0.73 and 3.10 s for *k* = 32, 64, 128 and 256. These averages are distorted by background load (Section 5.4): *k* = 64 was slower than *k* = 128, and *k* = 256 epochs took either about 1.2 s or about 3.5 s. We stopped at *k* = 256. Doubling again would roughly double the time per epoch and add 0.4–0.7 GiB (the larger factor matrices and their best-epoch copies) to the 1.7 GiB that training already needs, on a laptop with only about 2 GB free, for an expected gain of about 0.001.

*Table 7. Ablations of the final configuration (validation MAE, all from the tuning run). The final model, retrained with the same settings by `python main.py train`, reached 0.5664; differences of a few ten-thousandths are run-to-run noise.*

| Variant | Validation MAE | Change |
|---|---|---|
| Tuned configuration (tuning run) | 0.5666 | – |
| Constant learning rate (no 5% decay per epoch) | 0.5756 | +0.0090. Overfits after epoch 18 and stops at epoch 21 |
| No bias terms (only the average rating plus the profile match) | 0.5705 | +0.0039 |
| No early stopping (all 40 epochs, last epoch kept) | 0.5668 | +0.0002, within run-to-run noise |

The learning-rate decay matters most (Table 7): with a constant rate the model starts memorizing the training ratings after 18 epochs. With the decay, the rate in epoch 20 is about 38% of its starting value, and over the remaining 20 epochs validation MAE improves by only 0.003. Early stopping never triggered for the final configuration, because the decaying rate makes training converge before it overfits. It did stop the aggressive settings (λ = 0.02 after 14 epochs, constant rate after 21). It saves time and keeps the best epoch, so it stays as a safety net. The separate user and movie biases are cheap and remove 0.004 stars of error that the latent factors would otherwise have to absorb.

### 5.3 Ranking optimization

*Table 8. Validation results of the re-ranking grid for each popularity weight β, without a support filter and with the filter that keeps only movies with at least 200 ratings. The filters with 20, 50 and 100 ratings lie between these two. Coverage is the share of the 58,841 movies with training ratings that appear in at least one list. The chosen setting is in bold.*

| Popularity weight β | P@10, no filter | P@10, ≥ 200 ratings | Coverage, no filter | Coverage, ≥ 200 ratings |
|---|---|---|---|---|
| 0 (predicted rating only) | 0.0396 | 0.0622 | 7.48% | 5.66% |
| 0.05 | 0.0965 | 0.1011 | 6.01% | 4.74% |
| 0.1 | 0.1259 | 0.1266 | 4.20% | 3.72% |
| 0.2 | 0.1457 | 0.1457 | 2.22% | 2.20% |
| 0.3 | 0.1513 | 0.1513 | 1.47% | 1.47% |
| **0.5** | 0.1529 | **0.1529** | 0.85% | **0.85%** |
| 0.75 | 0.1507 | 0.1507 | 0.57% | 0.57% |
| 1 | 0.1486 | 0.1486 | 0.43% | 0.43% |

The popularity prior is the most effective single change in the project (Table 8). On the validation users, precision@10 rises from 0.040 without it to 0.153 at β = 0.5, then falls slightly as the lists move toward the most-popular list (0.149 at β = 1). The price is diversity: the share of the movies with training ratings that appear in at least one list drops from 7.5% to 0.85%. The support filter helps mainly when the prior is weak or absent (precision 0.040 → 0.062 with at least 200 ratings at β = 0). From β = 0.2 on, the prior already keeps almost all rare movies out of the top ten, so the filter no longer changes precision@10 at four decimals. The tie is broken towards the largest filter (200 ratings) as a safeguard; it can only matter for users who have already rated most popular films. The final system therefore uses β = 0.5 and at least 200 ratings.

### 5.4 Failed attempts and dead ends

- **Ranking by predicted rating alone.** The model with the lowest rating error produced the weakest MF lists (validation precision@10 0.040). Its highest predictions include movies few people have seen, such as a TV series with 136 training ratings for user 1, and users rarely have a hidden rating for those.
- **Support filter as the fix.** Removing movies with fewer than 200 ratings helped (0.062), but it closed only about a fifth of the gap to the popularity prior.
- **Strong popularity weights.** β = 0.75 and 1 lowered validation precision@10 slightly (0.151, 0.149) and cut coverage further (0.57%, 0.43%), pushing the lists toward the most-popular list.
- **A predicted-rating floor.** In a one-off check that is not part of the repository's code, we re-ranked the final model's validation lists so that movies with a predicted rating below 4.0 come after all others. It cut such movies from 14.5% to 4.2% of the lists and almost tripled coverage (0.85% → 2.51%), but lowered precision@10 by 3.5% (0.1532 → 0.1478). Our selection rule (highest validation precision) rejects it, although it is a reasonable choice when confident predictions matter more (Section 4.4).
- **Other learning rates and regularization strengths.** η = 0.01 and 0.04, λ = 0.02 (overfits) and λ ≥ 0.04 (underfits) were all worse (Table 6).
- **Constant learning rate and no biases.** Both are measurably worse (Table 7).
- **Pure Python and single-threaded training.** The literal SGD loop would need about 2.5 hours per epoch. Even compiled, one thread needs 7.3 s per epoch, which would have made each 40-epoch run at *k* = 256 take about 5 minutes.
- **Timing on a busy machine.** Epoch times depend strongly on the state of the laptop, which had other applications open. The same *k* = 256 epoch took either about 1.2 s or about 3.5 s, in long stretches: in the final training run, epochs 24–33 took about 3.5 s and most others about 1.2 s. We did not isolate the cause; since every epoch waits for its slowest thread (Section 5.1), one disturbed thread is enough. Tuning timings come from the tuning run, and training and serving timings from the final `train` and `evaluate` runs. All of them are upper bounds for an idle machine.

## 6. Learning and Challenges

### 6.1 What we learned

- **Accurate ratings and good recommendations are different goals.** The model with the lowest rating error produced poor top-10 lists until the ranking step accounted for how reliable and how widely watched each movie is. Offline top-N metrics reward movies the user actually rated, which builds in a preference for popular films; reporting coverage next to precision makes that trade-off visible instead of hidden.
- **The evaluation protocol is part of the system.** Separating validation users (for every tuning decision) from test users (touched once) kept the reported numbers honest. Sorting the folds by user also made the protocol cheap to compute.
- **Data engineering decides what is feasible on a laptop.** Compact types, a binary cache and sparse matrices cut loading from 20.5 s and 763 MiB to 0.49 s and 286 MiB, and avoid the 38 GiB a dense rating matrix would need.
- **Lock-free parallel SGD works well on sparse data.** Numba made it possible to keep a plain, readable training loop while getting compiled, multi-core speed.

### 6.2 Challenges

- **Memory pressure.** The development laptop has 16 GB of RAM, of which only about 2 GB was free with other applications open. Everything was designed to avoid dense user × movie or movie × movie matrices, and evaluation scores users in batches of 256. The largest job, the tuning run, peaks at 2.6 GiB, more than was free, so memory had to be reclaimed from other programs; training and evaluation peak at 1.7 GiB.
- **Download trust.** The Windows certificate store did not trust the certificate chain of `files.grouplens.org`. Instead of disabling verification, the download uses `requests` with the Mozilla CA bundle and an MD5 check.
- **Choosing the ranking objective.** Deciding how to turn rating predictions into a top-10 list (and how to evaluate it fairly) took more iteration than the model itself. The popularity prior and the support filter came out of that analysis.
- **Non-determinism.** Lock-free parallel updates make runs differ slightly (by a few ten-thousandths of a star in MAE). Seeds fix the split and the initialization, and conclusions are drawn only from differences larger than that noise.
- **Evaluation cost.** Scoring 62,423 movies for the 9,844 evaluated validation users is 614M predictions per configuration. Batched BLAS products and linear-time top-k selection keep one evaluation to about 5–7 seconds, which made the 40-setting re-ranking grid affordable.
- **Invisible progress.** A tuning run takes half an hour. Python 3.14 buffers redirected output in 128 KB blocks, so the log of the first run stayed empty until the end. Switching standard output to line buffering made progress visible.

## References

[1] F. M. Harper and J. A. Konstan. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems* 5(4), 2015.

[2] B. Recht, C. Ré, S. Wright and F. Niu. Hogwild!: A Lock-Free Approach to Parallelizing Stochastic Gradient Descent. *Advances in Neural Information Processing Systems 24*, 2011.

[3] Y. Koren, R. Bell and C. Volinsky. Matrix Factorization Techniques for Recommender Systems. *IEEE Computer* 42(8), 2009.

## Appendix: Running the system

```
pip install -r requirements.txt
python main.py prepare        # download ml-25m.zip (262 MB, MD5 checked) and build the binary cache
python main.py experiments    # hyper-parameter search, ablations, efficiency benchmarks (about 30 min)
python main.py train          # train the final model with the best parameters
python main.py evaluate       # test-set metrics and latency
python main.py recommend --user 1
python main.py gui
```

`prepare` must run first, and `train` must run before `evaluate`, `recommend` and `gui`. `experiments` is optional, because `config.py` already holds the tuned parameters. A run of `experiments` saves its own choice to `artifacts/best_params.json`, which then takes precedence. Python 3.10 or newer is required; the GUI also needs Tkinter, which ships with the standard Python installers and Anaconda.

| File | Purpose |
|---|---|
| `main.py` | Command-line entry point |
| `recommender/config.py` | Paths, constants, default hyper-parameters |
| `recommender/data.py` | Download, CSV parsing, binary cache |
| `recommender/split.py` | Validation/test split |
| `recommender/models.py` | Matrix factorization, re-ranking |
| `recommender/evaluate.py` | MAE and top-10 metrics |
| `recommender/experiments.py` | Tuning, ablations, efficiency benchmarks |
| `recommender/pipeline.py` | Training and test evaluation |
| `recommender/recommender.py` | Recommendation service used by the CLI and the GUI |
| `recommender/gui.py` | Tkinter GUI |
