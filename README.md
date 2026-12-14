# Movie Recommendation on MovieLens 25M with Matrix Factorization and Popularity-Aware Re-ranking

**Author:** [Your Name] &nbsp;·&nbsp; **Course:** ICS 438, Final Assignment (Assignment 6), Project 1: Movie Recommender &nbsp;·&nbsp; December 2026 &nbsp;·&nbsp; [PDF version](report/report.pdf)

> **Abstract.** This project builds a movie recommender for MovieLens 25M (25 million ratings from 162,541 users). Given a user ID, it suggests ten movies the user has not rated but will probably like. A matrix-factorization model, written from scratch, learns a 256-number profile for every user and every movie from ratings alone. Movies are then ranked by predicted rating plus a small popularity bonus. To test it, we hid 20% of the ratings of 10,000 users. The model predicts them with a typical error of 0.76 stars (RMSE), 12.6% less than a baseline built from average ratings. The top-10 lists score 0.201 on NDCG@10, which rewards putting the hidden movies a user liked near the top. That is 30% better than recommending the most popular movies. Training takes under three minutes on a laptop, and the GUI returns recommendations in about 9&nbsp;ms.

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

Two characteristics shape the design (Table 1). The rating matrix is only 0.25% dense, so it must be stored sparsely and the model must generalize from few observations per movie. Popularity is heavily skewed: the most-rated 1% of movies collect 48% of all ratings, while the median rated movie has only 6 ratings. Rare movies therefore have unreliable estimates, which matters when choosing which movies to recommend (Section 3.6).

### 2.2 Technology stack

| Tool | Role in the system |
|---|---|
| Python 3.14 (Anaconda) | Implementation language for every module |
| NumPy | Compact arrays for 25M ratings, vectorized bias fitting, BLAS matrix products for scoring all movies at once |
| pandas + PyArrow | Multi-threaded, typed CSV parsing; movie metadata tables |
| SciPy (sparse) | Compressed sparse row (CSR) user × movie matrices for user histories, masking seen movies and computing metrics |
| Numba | JIT-compiled, multi-threaded SGD training and prediction kernels (the core learning algorithm) |
| Tkinter | Desktop GUI (part of the Python standard library) |
| requests | Dataset download over certificate-verified HTTPS |

No recommender library (such as Surprise, implicit or LightFM) is used. The model, its training loop, the evaluation metrics and the ranking logic are all implemented in the project's own modules.

## 3. System Design & Implementation

The code is a small package, `recommender/`, driven by `main.py` with the commands `prepare`, `experiments`, `train`, `evaluate`, `recommend` and `gui` (see the appendix). The steps below follow the data from the source file to a query result:

**Data path:** `ml-25m.zip` (download, MD5 check) → `ratings.csv` + `movies.csv` → typed parse and ID re-indexing → `.npy` cache and movie table → train / validation / test split → tuning on validation users (`best_params.json`) → final training (`bias.npz`, `mf.npz`) → evaluation on test users → recommender service (score, re-rank, filter, top 10) → CLI / GUI

### 3.1 Acquisition (`data.download`, `data.extract`)

*Why:* the pipeline must be reproducible on a fresh machine. *How:* the command `python main.py prepare` acquires the data automatically. If `ml-25m.zip` is not already in `data/raw/`, it is downloaded from the GroupLens website (`https://files.grouplens.org/datasets/movielens/ml-25m.zip`) with the `requests` library. The 262 MB file is streamed over HTTPS with certificate verification and written to disk in 1 MB pieces, so it never has to fit in memory. Its MD5 checksum is then compared with the value GroupLens publishes, and `prepare` stops with an error instead of using a corrupted file. Only `ratings.csv` and `movies.csv` are extracted, into `data/raw/ml-25m/`. Each member is opened by its known name and written to a fixed path, so a malformed archive cannot write elsewhere on disk. Files are written under a temporary name and renamed when complete, so an interrupted run never leaves a truncated file behind.

### 3.2 Parsing, re-indexing and caching (`data.prepare`, `data.load`)

*Why:* the raw CSV is slow to parse and memory-hungry with pandas' default 64-bit types, and MovieLens IDs are sparse integers that cannot index arrays directly. *How:* the ratings are parsed with pandas' PyArrow engine, reading only `userId`, `movieId` and `rating` as int32/int32/float32 (timestamps are not used by the model). User IDs are mapped to 0 … 162,540 with `np.unique`, and movie IDs are mapped by binary search to the row of the movie in `movies.csv` (sorted by `movieId`). All ratings are sorted by (user, movie) with `np.lexsort` and saved as `.npy` files. Because each user's ratings are now contiguous, the CSR row pointer is just a cumulative count, and the user × movie sparse matrix is built without copying the data. The movie table is enriched with the release year (parsed from the title, where present) and each movie's number of ratings in the full dataset, which are shown next to every recommendation. Subsequent runs load the ratings from this cache in about 0.26 s instead of parsing the CSV.

### 3.3 Evaluation split (`split.split`)

*Why:* the assignment asks to sample test users, redact some of their ratings and predict them, and hyper-parameters must be tuned without touching the test set. *How:* with a fixed seed, 10,000 **validation** users and 10,000 disjoint **test** users are sampled. For each of them, a random 20% of their ratings (at least one) is hidden; their remaining 80% stay in training so the model knows their taste. All ratings of the other 142,541 users are training data. This yields 24,379,697 training, 305,419 validation and 314,979 test ratings. The validation fold drives early stopping, the hyper-parameter search and the re-ranking settings. The test fold is used once, for the final numbers in Section 4. For top-10 evaluation, a hidden rating of 4.0 or more counts as a relevant ("liked") movie. Rating predictions are scored by the mean absolute error (MAE): the average distance, in stars, between a predicted and an actual hidden rating. Top-10 lists are scored by the simple counts defined with Table 4.

### 3.4 Baseline predictor (`models.BiasBaseline`)

*Why:* much of the variance in ratings comes from generous or strict users and from universally loved or disliked movies, so this is the reference any personalized model must beat (and part of the full model). *How:* the prediction is <i>r̂<sub>ui</sub> = μ + b<sub>u</sub> + b<sub>i</sub></i>, where μ is the global mean. The biases minimize the squared error with an L2 penalty λ<sub>0</sub>. Fixing one set of biases gives the other in closed form, for example <i>b<sub>i</sub> = Σ<sub>u</sub> (r<sub>ui</sub> − μ − b<sub>u</sub>) / (λ<sub>0</sub> + n<sub>i</sub>)</i>, so ten alternating sweeps are computed with `np.bincount` over all 24M training ratings in about 10 seconds. The shrinkage term λ<sub>0</sub> pulls the bias of a movie with few ratings towards zero.

### 3.5 Biased matrix factorization (`models.MatrixFactorization`)

*Why:* biases cannot express that a particular user loves, for example, dark crime dramas. Matrix factorization (MF) [3] adds a learned *k*-dimensional vector <i>p<sub>u</sub></i> per user and <i>q<sub>i</sub></i> per movie, and their dot product captures this interaction:

<p align="center"><i>r̂<sub>ui</sub> = μ + b<sub>u</sub> + b<sub>i</sub> + p<sub>u</sub><sup>⊤</sup>q<sub>i</sub></i>, &nbsp; minimizing &nbsp; <i>Σ<sub>(u,i)∈train</sub> [(r<sub>ui</sub> − r̂<sub>ui</sub>)<sup>2</sup> + λ(‖p<sub>u</sub>‖<sup>2</sup> + ‖q<sub>i</sub>‖<sup>2</sup>) + λ<sub>b</sub>(b<sub>u</sub><sup>2</sup> + b<sub>i</sub><sup>2</sup>)]</i></p>

*How:* the loss is minimized with stochastic gradient descent (SGD). For each training rating with error <i>e = r<sub>ui</sub> − r̂<sub>ui</sub></i> and learning rate η, the updates are <i>b<sub>u</sub> += η(e − λ<sub>b</sub>b<sub>u</sub>)</i>, <i>b<sub>i</sub> += η(e − λ<sub>b</sub>b<sub>i</sub>)</i>, <i>p<sub>u</sub> += η(e·q<sub>i</sub> − λp<sub>u</sub>)</i> and <i>q<sub>i</sub> += η(e·p<sub>u</sub> − λq<sub>i</sub>)</i>. The bias penalty λ<sub>b</sub> is fixed at 0.01; λ and η are tuned (Section 5.2). The training loop is the function `sgd_epoch`, compiled to machine code by Numba. The ratings are shuffled once, cut into as many chunks as there are CPU threads, and the chunks are processed in parallel without locks (the "Hogwild" scheme [2]). Each update touches only one user row and one movie row, so two threads rarely write to the same row at the same moment, and the occasional lost update only adds noise in the fourth decimal of RMSE. The factor vectors are initialized from N(0, 0.05²) and the biases at zero; all parameters are float32. The learning rate decays by 5% per epoch. After every epoch, a second parallel kernel predicts the validation ratings. Training stops when validation MAE has not improved for three epochs, and the parameters of the best epoch are restored. The trained model is saved as a single `.npz` file. The model is trained on squared error because its gradient gives the simple update rules above, but every result is reported as MAE, which reads directly in stars.

### 3.6 From predictions to ten recommendations (`models.rerank`, `Recommender.recommend`)

*Why:* sorting all movies by predicted rating is the obvious approach, but it favors films few people watch. Estimates for a movie with a handful of ratings are unreliable, and the few people who rated it are often enthusiasts, so such movies can reach the top of a user's list. More generally, a well-liked but little-watched film is unlikely to be one the user will actually watch (Section 4.3). *How:* for user *u*, predicted ratings for all 62,423 movies are computed with a single matrix–vector product, <i>μ + b<sub>u</sub> + b + Q p<sub>u</sub></i>, where <i>b</i> is the vector of all movie biases and <i>Q</i> the matrix of all movie vectors. Each movie's ranking score is then

<p align="center"><i>s<sub>ui</sub> = r̂<sub>ui</sub> + β · ln(1 + n<sub>i</sub>)</i>, &nbsp; keeping only movies with <i>n<sub>i</sub> ≥ m<sub>min</sub></i> that the user has not rated,</p>

where <i>n<sub>i</sub></i> is the movie's number of training ratings and β is the popularity weight. The popularity term acts as a proxy for how likely the user is to want to watch the film, and the support filter removes movies whose estimates are unreliable. β is tuned on validation NDCG@10 (Section 5.3), which selected β = 0.5. At that weight the filter no longer changes any validation list, so <i>m<sub>min</sub></i> = 200 is kept only as a safeguard. Already-rated movies are excluded using the user's row of the CSR matrix. The ten best scores are found with `np.argpartition` (linear time) and only those ten are sorted. Each recommendation is shown with its predicted rating (clipped to 0.5–5), year, genres and number of ratings in the full dataset, so the user sees both why it ranks high and how well-known it is.

### 3.7 Serving: service, CLI and GUI (`recommender.py`, `main.py`, `gui.py`)

*Why:* loading the ratings and the 232 MB model takes about 1 s, so a long-lived service object should pay that cost once and each query only the cost of scoring. *How:* the `Recommender` class loads the cached ratings, the movie table and the trained model once (about 1 s), then answers a query in about 9 ms. `python main.py recommend --user 1` prints the ten recommendations as a table, together with the response time. Each CLI call is a new process, so it pays the 1 s load and a cold first query (about 75 ms). `python main.py gui` opens a Tkinter window with a user ID field, a Recommend button and a table of the ten recommendations, and its status line shows the response time of each query. The model loads in a background thread, so the window appears immediately and the button is enabled once loading has finished. An invalid user ID produces an error dialog in the GUI and a short message in the CLI instead of a crash.

## 4. Results and Analysis

All test-set numbers in this section come from one run of `python main.py evaluate` on the 10,000 test users. Their 314,979 hidden ratings were not used for training or for any tuning decision. Validation numbers, the user-1 examples, timings and memory measurements come from the tuning run, the training log and separate checks, as noted where they appear.

### 4.1 Rating prediction

*Table 2. Accuracy on the 314,979 hidden test ratings.*

| Model | RMSE | MAE | RMSE reduction vs. global mean |
|---|---|---|---|
| Global mean (predicts μ for every rating) | 1.0706 | 0.8457 | – |
| Bias baseline (μ + <i>b<sub>u</sub></i> + <i>b<sub>i</sub></i>) | 0.8691 | 0.6641 | 18.8% |
| **Matrix factorization, *k* = 256 (final)** | **0.7600** | **0.5743** | **29.0%** |

Matrix factorization misses a hidden rating by 0.57 stars on average (MAE 0.574; the RMSE of 0.760 weights large misses more). It cuts the RMSE of the bias baseline by 12.6%, so the learned taste vectors capture individual preferences beyond "this user rates generously" and "this movie is well liked". Test RMSE is 0.007 higher than the validation RMSE of the same model (0.7530, from the training log). However, the bias baseline, which has almost nothing tuned, shows a larger gap between the two user groups (0.8547 on validation, 0.8691 on test). This suggests that the gap comes mostly from harder test users rather than from overfitting to the validation set.

*Table 3. Test RMSE grouped by the number of training ratings of the user. Each row covers the hidden test ratings of the test users in that group. The last column is the reduction of the bias baseline's RMSE by matrix factorization.*

| Training ratings of the user | Hidden test ratings | Bias baseline | Matrix factorization | Reduction |
|---|---|---|---|---|
| Fewer than 25 | 9,432 | 0.9528 | 0.8790 | 7.7% |
| 25–49 | 22,658 | 0.9113 | 0.8299 | 8.9% |
| 50–99 | 39,623 | 0.8880 | 0.7896 | 11.1% |
| 100–249 | 79,624 | 0.8751 | 0.7638 | 12.7% |
| 250–499 | 65,983 | 0.8561 | 0.7411 | 13.4% |
| 500–999 | 58,439 | 0.8503 | 0.7318 | 13.9% |
| 1,000 or more | 39,220 | 0.8398 | 0.7201 | 14.3% |

Table 3 shows who benefits. For users with fewer than 25 training ratings, matrix factorization improves on the bias baseline by 0.074 (0.879 vs. 0.953). For users with 1,000 or more, it improves by 0.120 (0.720 vs. 0.840), and the gain grows with every step in between. A taste vector needs many ratings to be estimated, while a user bias is reliable after a handful, so light users gain less. This is the usual cold-start weakness of collaborative filtering.

### 4.2 Top-10 recommendations

*Table 4. Top-10 quality for the 9,846 test users who have at least one hidden rating of 4.0 or more. A hit is a recommended movie that the user rated 4.0 or higher in the hidden set. P@10 (precision) is the share of the ten recommendations that are hits, and R@10 (recall) the share of the user's liked hidden movies that are recommended. NDCG@10 (normalized discounted cumulative gain) weights a hit at rank r by 1/log<sub>2</sub>(r + 1) and divides by the best possible score, so it rewards hits near the top [4]. HR@10 is the share of users with at least one hit. Coverage is the share of the 58,841 movies with training ratings that appear in at least one list. The last column is the average number of training ratings of the recommended movies.*

| Ranking method | P@10 | R@10 | NDCG@10 | HR@10 | Coverage | Avg. ratings of a recommended movie |
|---|---|---|---|---|---|---|
| Most popular unseen movies | 0.1181 | 0.1007 | 0.1546 | 55.8% | 0.11% | 62,629 |
| Bias baseline (μ + <i>b<sub>u</sub></i> + <i>b<sub>i</sub></i>) | 0.0094 | 0.0110 | 0.0086 | 9.2% | 0.03% | 5,399 |
| MF predicted rating only | 0.0409 | 0.0389 | 0.0564 | 27.6% | 7.56% | 9,200 |
| **MF + re-ranking (final)** | **0.1554** | **0.1237** | **0.2009** | **62.2%** | **0.93%** | **51,575** |

The final system finds at least one movie the user rated 4.0 or higher among its ten recommendations for 62% of these 9,846 users, and on average 1.6 of their ten recommendations are such hits. That is 30% better on NDCG@10 and 32% better on precision than recommending the most popular unseen movies, and 3.6 times the NDCG of ranking by predicted rating alone. These numbers understate usefulness: a recommendation only counts if the user happens to have rated that movie in the hidden 20% of their ratings, so a good movie the user has not seen yet counts as a miss.

### 4.3 Why the results are good or bad

**What works.** The latent factors carry real personal signal (Tables 2 and 3), and the re-ranked lists beat a strong popularity baseline on every top-10 metric (Table 4). For example, user 1's favorites are art-house and cult films (Pulp Fiction, Requiem for a Dream, In the Mood for Love). The final list holds acclaimed, mostly dark dramas and thrillers (Fight Club, American Beauty, The Usual Suspects, Memento), each with a predicted rating of 4.4–4.9. The most-popular list for the same user would instead include Jurassic Park and Forrest Gump, which the model predicts at 3.1 and 3.5 stars.

**Why ranking by predicted rating fails.** For user 1, the raw ranking includes a Soviet TV mini-series with 136 training ratings and an anime film with 65, both predicted at 4.7. Such rare titles get high but unreliable predictions, but they explain only part of the failure: removing every movie with fewer than 200 ratings raises validation NDCG@10 only from 0.055 to 0.081 (Section 5.3). The larger problem is exposure. Ranking by predicted rating favors well-liked but less-watched films (9,200 training ratings on average, against 51,575 in the final lists), and users rarely have hidden ratings for those, so test NDCG@10 is only 0.056. The bias-only ranking is worse (0.009). It shows every user the same niche, highly rated titles, such as Planet Earth II, Band of Brothers and Twin Peaks.

**What the popularity prior costs.** The prior that fixes these lists also makes them conservative. Of the final recommendations, 45% also appear in the user's most-popular list, only 0.93% of the movies with training ratings appear in any evaluated user's list, and 15.5% of the recommended movies have a predicted rating below 4.0. The prior trades some predicted enjoyment for movies the user is likely to want to watch.

**What the metrics cannot see.** Hidden ratings exist only for movies users chose to watch, so offline evaluation rewards popular movies: the most-popular baseline scores 0.155 NDCG@10 without any personalization. Part of the measured gain from the prior is this bias, and only an online test with real users could separate the two. The hold-out is also random rather than chronological, so the model sometimes learns from ratings made after the ones it predicts, which flatters every method in Tables 2 to 4.

### 4.4 How to improve

1. **Learn what users watch, not only how they rate.** Training on implicit feedback as well (for example weighted alternating least squares or Bayesian personalized ranking on the "rated / not rated" matrix) would learn each user's exposure to movies instead of one global popularity weight.
2. **Tune for the intended trade-off.** If confident predictions matter most, the predicted-rating floor of Section 5.4 lowers the share of below-4.0 recommendations from 15% to 5% and triples coverage, at a 3% cost in NDCG (measured on validation users). If diversity matters, a diversity-aware re-ranker or a per-user β would broaden the lists.
3. **Evaluate in time order.** Hiding each test user's most recent ratings measures the real "what next" task, and timestamps could become features (recent taste, movie age).
4. **Handle cold start.** Users with few ratings could lean more on biases and popularity. New movies could use the tag genome as one signal next to ratings.
5. **Use stronger models.** Options include larger *k* with more regularization, implicit-feedback extensions such as SVD++, or an ensemble with a neighborhood model.

### 4.5 Response time and resources

- **Response time.** Loading the cached ratings and the 232 MB model takes 1.05 s. A recommendation then takes 9.0 ms on average (95th percentile 9.8 ms over 200 random users). The first query after start-up takes 50–75 ms while memory pages are loaded.
- **Training.** The final model trains in 2.8 minutes (data loading, bias baseline, 40 epochs at about 3.4 s, saving; epoch times vary with background load, see Section 5.4). The complete tuning run takes 29 minutes, and the test evaluation takes about a minute.
- **Memory.** Peak memory (working set) is 2.6 GiB for the tuning run and 1.7 GiB for training and evaluation. The tuning peak most likely comes from its benchmark that loads the CSV with pandas defaults (a 763 MiB data frame on top of the training data), not from training itself.

## 5. Optimization to the System

### 5.1 System efficiency

*Table 5. Efficiency measurements from `python main.py experiments` (laptop with an Intel i7-13650HX, 14 cores / 20 threads, 16 GB RAM, other applications open). Memory is in MiB (2<sup>20</sup> bytes).*

| Step | Straightforward version | Optimized version | Gain |
|---|---|---|---|
| Load the 25M ratings | `pd.read_csv` with defaults: 6.5 s, 763 MiB | PyArrow engine, 3 columns, 32-bit types: 1.3 s, 286 MiB. Binary `.npy` cache: 0.26 s | 24× faster, 2.7× less memory |
| One SGD epoch over 24.4M ratings (*k* = 256) | Pure Python: about 23,800 s (6.6 hours, extrapolated from 20,000 ratings) | Numba, 1 thread: 21.8 s. Numba, 20 threads (Hogwild): 3.8 s (1.3–1.5 s in parts of the tuning run) | about 6,300× |
| Top 10 of 62,423 scores | Full `np.argsort`: 5.3 ms | `np.argpartition`, then sort only 10: 0.47 ms | 11× |

Each optimization (Table 5) removes a bottleneck that would otherwise have blocked the next step:

- **Compact, typed data.** A rating takes 12 bytes (int32 user, int32 movie, float32 rating) instead of 32 bytes for pandas' default 64-bit columns. Parsing only the needed columns with the multi-threaded PyArrow reader is 4.8× faster, and the binary cache loads the ratings in a quarter of a second on every later run.
- **Compiled, parallel training.** The SGD loop is inherently sequential per rating and cannot be vectorized with NumPy, so Numba compiles it. Splitting the shuffled ratings across 20 threads gave a further 5.8× in the benchmark, well short of 20×. In long stretches of the same tuning run, a *k* = 256 epoch took about 1.4 s, about 15× faster than one thread, so the benchmark caught the machine in a slow period (Section 5.4). The ratings are cut into 20 equal chunks, so an epoch waits for its slowest thread: a thread on one of the 8 slower efficiency cores, or one that shares a core with another program, holds up the whole epoch.
- **No dense matrices.** A dense user × movie score matrix would need 38 GiB. Evaluation scores 256 users at a time (61 MiB per batch) with one BLAS matrix product, and the service scores one user with a matrix–vector product.
- **Sort once.** Sorting all ratings by user at preparation time makes the CSR matrix free to build, turns the train/validation/test split into a single `lexsort`, and lets the service read a user's history as a contiguous slice.
- **Partial sorting.** Only the best ten of 62,423 scores matter, so a linear-time partition replaces a full sort.

### 5.2 Model tuning

Hyper-parameters were tuned by coordinate descent on validation RMSE. One parameter is varied over a grid while the others stay fixed, the best value is kept, and the search moves on to the next parameter. Every run trains for up to 40 epochs with early stopping. A first pass started from *k* = 128, η = 0.01, λ = 0.04 and ended at *k* = 256, η = 0.02, λ = 0.03, lowering validation RMSE from 0.7669 to 0.7530. Those values are now the defaults in `config.py`. A second pass (Table 6) re-tested each parameter around them, including a learning rate twice as large as any in the first grid. It confirmed the same setting.

*Table 6. Second tuning pass. Each row changes one hyper-parameter while the others stay at the chosen values (k = 256, η = 0.02, λ = 0.03). The chosen value is in bold.*

| Parameter | Validation RMSE for each value tried |
|---|---|
| Latent factors *k* | 32: 0.7594 · 64: 0.7567 · 128: 0.7545 · **256: 0.7529** |
| Regularization λ | 0.02: 0.7599 (overfits, stopped after 14 epochs) · **0.03: 0.7529** · 0.04: 0.7558 · 0.05: 0.7653 |
| Learning rate η | 0.01: 0.7550 · **0.02: 0.7529** · 0.04: 0.7583 |
| Bias-baseline λ<sub>0</sub> | 1: 0.8549 · 2: 0.8547 · **5: 0.8547** · 10: 0.8552 · 20: 0.8568 |

More latent factors keep helping, but less each time: each doubling of *k* lowered validation RMSE by 0.0027, then 0.0022, then 0.0016. The average time per epoch was 0.24, 0.33, 0.91 and 3.25 s for *k* = 32, 64, 128 and 256. The last value is inflated by the slow periods described in Section 5.4; other *k* = 256 epochs took about 1.4 s. We stopped at *k* = 256. Doubling again would roughly double the time per epoch and add 0.4–0.7 GiB (the larger factor matrices and their best-epoch copies) to the 1.7 GiB that training already needs, on a laptop with only about 2 GB free, for an expected gain of about 0.001.

*Table 7. Ablations of the final configuration (validation RMSE, all from the tuning run). The final model, retrained with the same settings by `python main.py train`, reached 0.7530; differences of 0.0001 are run-to-run noise.*

| Variant | Validation RMSE | Change |
|---|---|---|
| Tuned configuration (tuning run) | 0.7529 | – |
| Constant learning rate (no 5% decay per epoch) | 0.7633 | +0.0104. Overfits after epoch 13 and stops at epoch 16 |
| No bias terms (only μ + <i>p<sub>u</sub><sup>⊤</sup>q<sub>i</sub></i>) | 0.7574 | +0.0045 |
| No early stopping (all 40 epochs, last epoch kept) | 0.7530 | +0.0001, within run-to-run noise |

The learning-rate decay matters most (Table 7): with a constant rate the model starts memorizing the training ratings after 13 epochs. With the decay, the rate in epoch 20 is about 38% of its starting value, and over the remaining 20 epochs validation RMSE improves by only 0.002. Early stopping never triggered for the final configuration, because the decaying rate makes training converge before it overfits. It did stop the aggressive settings (λ = 0.02 after 14 epochs, constant rate after 16) and once ended a run on a noisy plateau (*k* = 128 at epoch 35, best epoch 32). It saves time and keeps the best epoch, so it stays as a safety net. The separate user and movie biases are cheap and remove 0.004 RMSE that the latent factors would otherwise have to absorb.

### 5.3 Ranking optimization

*Table 8. Validation results of the re-ranking grid for each popularity weight β, without a support filter and with the filter that keeps only movies with at least 200 ratings. The filters with 20, 50 and 100 ratings lie between these two. Coverage is the share of the 58,841 movies with training ratings that appear in at least one list. The chosen setting is in bold.*

| Popularity weight β | NDCG@10, no filter | NDCG@10, ≥ 200 ratings | Coverage, no filter | Coverage, ≥ 200 ratings |
|---|---|---|---|---|
| 0 (predicted rating only) | 0.0547 | 0.0807 | 7.45% | 5.65% |
| 0.05 | 0.1284 | 0.1338 | 6.03% | 4.76% |
| 0.1 | 0.1650 | 0.1658 | 4.20% | 3.72% |
| 0.2 | 0.1886 | 0.1886 | 2.22% | 2.19% |
| 0.3 | 0.1952 | 0.1952 | 1.48% | 1.48% |
| **0.5** | 0.1984 | **0.1984** | 0.85% | **0.85%** |
| 0.75 | 0.1972 | 0.1972 | 0.57% | 0.57% |
| 1 | 0.1944 | 0.1944 | 0.43% | 0.43% |

The popularity prior is the most effective single change in the project (Table 8). On the validation users, NDCG@10 rises from 0.055 without it to 0.198 at β = 0.5, then falls slightly as the lists move toward the most-popular list (0.194 at β = 1). The price is diversity: the share of the movies with training ratings that appear in at least one list drops from 7.5% to 0.85%. The support filter helps mainly when the prior is weak or absent (NDCG 0.055 → 0.081 with at least 200 ratings at β = 0). From β = 0.2 on, the prior already keeps almost all rare movies out of the top ten, so the filter changes NDCG@10 by less than 0.0001, and at β = 0.5 every filter produces exactly the same validation lists. The tie is broken towards the largest filter (200 ratings) as a safeguard; it can only matter for users who have already rated most popular films. The final system therefore uses β = 0.5 and at least 200 ratings.

### 5.4 Failed attempts and dead ends

- **Ranking by predicted rating alone.** The model with the best RMSE produced the weakest MF lists (validation NDCG@10 0.055). Its highest predictions include movies few people have seen, such as a TV series with 136 training ratings for user 1, and users rarely have a hidden rating for those.
- **Support filter as the fix.** Removing movies with fewer than 200 ratings helped (0.081), but it closed less than a fifth of the gap to the popularity prior.
- **Strong popularity weights.** β = 0.75 and 1 lowered validation NDCG@10 slightly (0.197, 0.194) and cut coverage further (0.57%, 0.43%), pushing the lists toward the most-popular list.
- **A predicted-rating floor.** In a one-off check that is not part of the repository's code, we re-ranked the final model's validation lists so that movies with a predicted rating below 4.0 come after all others. It cut such movies from 15.4% to 5.0% of the lists and tripled coverage (0.85% → 2.49%), but lowered NDCG@10 by 3.3% (0.1989 → 0.1923). Our selection rule (highest validation NDCG) rejects it, although it is a reasonable choice when confident predictions matter more (Section 4.4).
- **Other learning rates and regularization strengths.** η = 0.04, λ = 0.02 (overfits) and λ ≥ 0.04 (underfits) were all worse (Table 6). In the first pass, λ = 0.05 and 0.06 underfit (0.7764 and 0.7870), and η = 0.005 had not converged after 40 epochs (0.7726).
- **Constant learning rate and no biases.** Both are measurably worse (Table 7).
- **Bias-only ranking.** Ranking by μ + <i>b<sub>u</sub></i> + <i>b<sub>i</sub></i> gives every user the same niche, highly rated titles, such as Planet Earth II, Band of Brothers and Twin Peaks (test NDCG@10 0.009, Table 4).
- **Pure Python and single-threaded training.** The literal SGD loop would need about 6.6 hours per epoch. Even compiled, one thread needs 22 s per epoch, which would have made each 40-epoch run at *k* = 256 take about 15 minutes.
- **Timing on a busy machine.** Epoch times depend strongly on the state of the laptop. The first tuning pass ran while other heavy jobs used the CPU, and epoch times for a single configuration varied between 1.5 s and 5.7 s, so first-pass timings are not used. The second pass was not clean either: with other desktop applications keeping about 2.5 cores busy, the same *k* = 256 epoch took either about 1.4 s or about 3.3 s, in long stretches. We did not isolate the cause; since every epoch waits for its slowest thread (Section 5.1), one disturbed thread is enough. Tuning timings come from the second pass, and training and serving timings from the final `train` and `evaluate` runs. All of them are upper bounds for an idle machine.

## 6. Learning and Challenges

### 6.1 What we learned

- **Accurate ratings and good recommendations are different goals.** The model with the lowest RMSE produced poor top-10 lists until the ranking step accounted for how reliable and how widely watched each movie is. Offline top-N metrics reward movies the user actually rated, which builds in a preference for popular films; reporting coverage next to precision makes that trade-off visible instead of hidden.
- **The evaluation protocol is part of the system.** Separating validation users (for every tuning decision) from test users (touched once) kept the reported numbers honest. Sorting the folds by user also made the protocol cheap to compute.
- **Data engineering decides what is feasible on a laptop.** Compact types, a binary cache and sparse matrices cut loading from 6.5 s and 763 MiB to 0.26 s and 286 MiB, and avoid the 38 GiB a dense rating matrix would need.
- **Lock-free parallel SGD works well on sparse data.** Numba made it possible to keep a plain, readable training loop while getting compiled, multi-core speed.

### 6.2 Challenges

- **Memory pressure.** The development laptop has 16 GB of RAM, of which only about 2 GB was free with other applications open. Everything was designed to avoid dense user × movie or movie × movie matrices, and evaluation scores users in batches of 256. The largest job, the tuning run, peaks at 2.6 GiB, more than was free, so memory had to be reclaimed from other programs; training and evaluation peak at 1.7 GiB.
- **Download trust.** The Windows certificate store did not trust the certificate chain of `files.grouplens.org`. Instead of disabling verification, the download uses `requests` with the Mozilla CA bundle and an MD5 check.
- **Choosing the ranking objective.** Deciding how to turn rating predictions into a top-10 list (and how to evaluate it fairly) took more iteration than the model itself. The popularity prior and the support filter came out of that analysis.
- **Non-determinism.** Lock-free parallel updates make runs differ slightly (in the fourth decimal of RMSE). Seeds fix the split and the initialization, and conclusions are drawn only from differences larger than that noise.
- **Evaluation cost.** Scoring 62,423 movies for the 9,844 evaluated validation users is 614M predictions per configuration. Batched BLAS products and linear-time top-k selection keep one evaluation to about 15 seconds, which made the 40-setting re-ranking grid affordable.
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
python main.py train          # train the final models with the best parameters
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
| `recommender/models.py` | Bias baseline, matrix factorization, re-ranking |
| `recommender/evaluate.py` | MAE and top-10 metrics |
| `recommender/experiments.py` | Tuning, ablations, efficiency benchmarks |
| `recommender/pipeline.py` | Training and test evaluation |
| `recommender/recommender.py` | Recommendation service used by the CLI and the GUI |
| `recommender/gui.py` | Tkinter GUI |
| `report/report.pdf` | This report as a PDF |
