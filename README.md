# Movie Recommendation on MovieLens 25M with Matrix Factorization and Popularity-Aware Re-ranking

**Author:** [Your Name] &nbsp;·&nbsp; **Course:** ICS 438, Final Assignment (Assignment 6), Project 1: Movie Recommender &nbsp;·&nbsp; December 2026 &nbsp;·&nbsp; [PDF version](report/report.pdf)

> **Abstract.** This project builds a movie recommender for MovieLens 25M (25 million ratings by 162,541 users) that returns ten unseen movies a user is likely to rate highly. A biased matrix-factorization model with 256 latent factors is implemented from scratch and trained by lock-free parallel stochastic gradient descent compiled with Numba, and its predicted ratings are re-ranked with a tuned popularity prior. On 10,000 held-out test users, the model predicts hidden ratings with an RMSE of 0.760, 12.6% below a bias baseline. Its top-10 lists reach an NDCG@10 of 0.201, 30% above a most-popular baseline and 3.6 times the score of ranking by predicted rating alone. Training takes under three minutes on a laptop, and a recommendation takes about 9&nbsp;ms through a command-line interface or a Tkinter GUI. The report describes the data path, the efficiency and tuning work including failed attempts, and the remaining limitations.

## 1. Introduction & Problem Statement

The objective of this project is a system that takes a MovieLens user ID and returns ten movies the user has not rated yet and is likely to rate highly. Two questions hide inside that task. The first is *how much* the user would like a given movie, which is a rating-prediction problem and can be measured directly by hiding ratings the user really gave and predicting them. The second is *which ten* of roughly 60,000 unseen movies to show, which is a ranking problem: a good list must contain movies the user would both watch and enjoy. The system is evaluated on both questions.

The solution is a collaborative-filtering pipeline built from scratch. Ratings are parsed once into compact binary arrays. A biased matrix-factorization model learns a 256-dimensional taste vector for every user and every movie with parallel stochastic gradient descent, so a predicted rating is the user's and movie's average tendency plus the agreement of their vectors. To produce the top-10 list, every unseen movie is scored by its predicted rating plus a popularity prior, rarely-rated movies are filtered out, and the best ten are returned with their predicted ratings. Hyper-parameters are tuned on validation users and the final numbers are reported on separate test users. Users interact with the system through a command-line interface or a Tkinter GUI. Recommendations come purely from rating behavior; genres are only displayed and tags are not used.

**Data path:** `ratings.csv` → typed parse and re-indexing → binary `.npy` cache → train / validation / test split → training (bias baseline, matrix factorization) → tuning on validation users → evaluation on test users → recommender service (score, filter, top-10) → CLI / GUI

## 2. Data and Technology Stack

### 2.1 Dataset

The system uses the full **MovieLens 25M** dataset released by GroupLens in December 2019. Two of its files are needed: `ratings.csv` (one row per rating with the fields `userId`, `movieId`, `rating`, `timestamp`) and `movies.csv` (`movieId`, `title` with the release year in parentheses, pipe-separated `genres`). Ratings use a 0.5–5.0 star scale in half-star steps and were collected between 1995 and 2019. The tag and tag-genome files are not used.

*Table 1. MovieLens 25M as used by the system.*

| Property | Value |
|---|---|
| Files used (size) | `ratings.csv` (678 MB) and `movies.csv` (3 MB), from `ml-25m.zip` (262 MB) |
| Ratings | 25,000,095 |
| Users | 162,541, each with at least 20 ratings (median 71, maximum 32,202) |
| Movies | 62,423 in `movies.csv`, 59,047 of them with at least one rating |
| Rating scale | 0.5–5.0 stars in half-star steps; mean 3.53; 49.8% of ratings are 4.0 or higher |
| Density | 0.25% of the user × movie matrix is filled |
| Popularity skew | the median rated movie has 6 ratings; 13,176 movies have 50 or more; the most-rated 1% of movies hold 48% of all ratings |

<p align="center"><img src="report/figures/dataset_overview.png" width="640"></p>

*Figure 1. Left: ratings are skewed towards 3–4 stars, with whole stars far more common than half stars. Right: movie popularity has an extreme long tail (log–log axes); a few thousand movies receive most ratings while tens of thousands have only a handful.*

Two characteristics shape the design. The rating matrix is only 0.25% dense, so it must be stored sparsely and the model must generalize from few observations per movie. Popularity is heavily skewed: the most-rated 1% of movies collect 48% of all ratings, while the median rated movie has only 6 ratings. Rare movies therefore have unreliable estimates, which matters when choosing which movies to recommend (Section 3.6).

### 2.2 Technology stack

| Tool | Role in the system |
|---|---|
| Python 3.14 (Anaconda) | Implementation language for every module |
| NumPy | Compact arrays for 25M ratings, vectorized bias fitting, BLAS matrix products for scoring all movies at once |
| pandas + PyArrow | Multi-threaded, typed CSV parsing; movie metadata tables |
| SciPy (sparse) | CSR user × movie matrices for user histories, masking seen movies and computing metrics |
| Numba | JIT-compiled, multi-threaded SGD training and prediction kernels (the core learning algorithm) |
| Matplotlib | Figures for the analysis in this report |
| Tkinter | Desktop GUI (part of the Python standard library) |
| requests | Dataset download over certificate-verified HTTPS |

No recommender library (such as Surprise, implicit or LightFM) is used. The model, its training loop, the evaluation metrics and the ranking logic are all implemented in the project's own modules.

## 3. System Design & Implementation

The code is a small package, `recommender/`, driven by `main.py` with the commands `prepare`, `experiments`, `train`, `evaluate`, `recommend` and `gui` (see the appendix). The steps below follow the data from the source file to a query result.

### 3.1 Acquisition (`data.download`, `data.extract`)

*Why:* the pipeline must be reproducible on a fresh machine. *How:* `ml-25m.zip` (262 MB) is streamed over HTTPS with certificate verification, and its MD5 checksum is compared with the published value before use. Only `ratings.csv` and `movies.csv` are extracted. Each member is opened by its known name and written to a fixed path, so a malformed archive cannot write elsewhere on disk.

### 3.2 Parsing, re-indexing and caching (`data.prepare`, `data.load`)

*Why:* the raw CSV is slow to parse and memory-hungry with pandas' default 64-bit types, and MovieLens IDs are sparse integers that cannot index arrays directly. *How:* the ratings are parsed with pandas' PyArrow engine, reading only `userId`, `movieId` and `rating` as int32/int32/float32 (timestamps are not used by the model). User IDs are mapped to 0 … 162,540 with `np.unique`, and movie IDs are mapped by binary search to the row of the movie in `movies.csv` (sorted by `movieId`). All ratings are sorted by (user, movie) with `np.lexsort` and saved as `.npy` files. Because each user's ratings are now contiguous, the CSR row pointer is just a cumulative count, and the user × movie sparse matrix is built without copying the data. The movie table is enriched with the release year (parsed from the title) and each movie's number of ratings, which are shown next to every recommendation. Subsequent runs load the cache in about 0.26 s instead of parsing the CSV.

### 3.3 Evaluation split (`split.split`)

*Why:* the assignment asks to sample test users, redact some of their ratings and predict them, and hyper-parameters must be tuned without touching the test set. *How:* with a fixed seed, 10,000 **validation** users and 10,000 disjoint **test** users are sampled. For each of them, a random 20% of their ratings (at least one) is hidden; their remaining 80% stay in training so the model knows their taste. All ratings of the other 142,541 users are training data. This yields 24,379,697 training, 305,419 validation and 314,979 test ratings. The validation fold drives early stopping, the hyper-parameter search and the re-ranking settings. The test fold is used once, for the final numbers in Section 4. For top-10 evaluation, a hidden rating of 4.0 or more counts as a relevant ("liked") movie.

### 3.4 Baseline predictor (`models.BiasBaseline`)

*Why:* much of the variance in ratings comes from generous or strict users and from universally loved or disliked movies, so this is the reference any personalized model must beat (and part of the full model). *How:* the prediction is <i>r̂<sub>ui</sub> = μ + b<sub>u</sub> + b<sub>i</sub></i>, where μ is the global mean. The biases minimize the squared error with an L2 penalty λ. Fixing one set of biases gives the other in closed form, for example <i>b<sub>i</sub> = Σ<sub>u</sub> (r<sub>ui</sub> − μ − b<sub>u</sub>) / (λ + n<sub>i</sub>)</i>, so ten alternating sweeps are computed with `np.bincount` over all 24M training ratings in about 10 seconds. The shrinkage term λ pulls the bias of a movie with few ratings towards zero.

### 3.5 Biased matrix factorization (`models.MatrixFactorization`)

*Why:* biases cannot express that a particular user loves, for example, dark crime dramas. Matrix factorization adds a learned *k*-dimensional vector <i>p<sub>u</sub></i> per user and <i>q<sub>i</sub></i> per movie, and their dot product captures this interaction:

<p align="center"><i>r̂<sub>ui</sub> = μ + b<sub>u</sub> + b<sub>i</sub> + p<sub>u</sub><sup>⊤</sup>q<sub>i</sub></i>, &nbsp; minimizing &nbsp; <i>Σ<sub>(u,i)∈train</sub> (r<sub>ui</sub> − r̂<sub>ui</sub>)<sup>2</sup> + λ(‖p<sub>u</sub>‖<sup>2</sup> + ‖q<sub>i</sub>‖<sup>2</sup>) + λ<sub>b</sub>(b<sub>u</sub><sup>2</sup> + b<sub>i</sub><sup>2</sup>)</i></p>

*How:* the loss is minimized with stochastic gradient descent. For each training rating with error <i>e = r<sub>ui</sub> − r̂<sub>ui</sub></i> and learning rate η, the updates are <i>b<sub>u</sub> += η(e − λ<sub>b</sub>b<sub>u</sub>)</i>, <i>b<sub>i</sub> += η(e − λ<sub>b</sub>b<sub>i</sub>)</i>, <i>p<sub>u</sub> += η(e·q<sub>i</sub> − λp<sub>u</sub>)</i> and <i>q<sub>i</sub> += η(e·p<sub>u</sub> − λq<sub>i</sub>)</i>. The training loop is the function `sgd_epoch`, compiled to machine code by Numba. The ratings are shuffled once, cut into as many chunks as there are CPU threads, and the chunks are processed in parallel without locks (the "Hogwild" scheme). Each update touches only one user row and one movie row, so two threads rarely write to the same row at the same moment, and the occasional lost update only adds noise in the fourth decimal of RMSE. Parameters are float32 and initialized from N(0, 0.05²). The learning rate decays by 5% per epoch. After every epoch, a second parallel kernel predicts the validation ratings. Training stops when validation RMSE has not improved for three epochs, and the parameters of the best epoch are restored. The trained model is saved as a single `.npz` file.

### 3.6 From predictions to ten recommendations (`models.rerank`, `Recommender.recommend`)

*Why:* sorting all movies by predicted rating is the obvious approach, but it favors obscure films. The model is uncertain about a movie with a handful of ratings, and the few people who rated it are often enthusiasts, so such movies float to the top of everyone's list. They are also unlikely to be movies the user will actually watch. *How:* for user *u*, predicted ratings for all 62,423 movies are computed with a single matrix–vector product, <i>μ + b<sub>u</sub> + b + Q p<sub>u</sub></i>. Each movie's ranking score is then

<p align="center"><i>s<sub>ui</sub> = r̂<sub>ui</sub> + β · ln(1 + n<sub>i</sub>)</i>, &nbsp; keeping only movies with <i>n<sub>i</sub> ≥ m<sub>min</sub></i> that the user has not rated,</p>

where <i>n<sub>i</sub></i> is the movie's number of training ratings. The popularity prior β acts as a proxy for how likely the user is to want to watch the film, and the support filter removes movies whose estimates are unreliable. Both settings are tuned on validation NDCG@10 (Section 5.3), which selected β = 0.5 and <i>m<sub>min</sub></i> = 200. Already-rated movies are excluded using the user's row of the CSR matrix. The ten best scores are found with `np.argpartition` (linear time) and only those ten are sorted. Each recommendation is shown with its predicted rating (clipped to 0.5–5), year, genres and number of ratings, so the user sees both why it ranks high and how well-known it is.

### 3.7 Serving: service, CLI and GUI (`recommender.py`, `main.py`, `gui.py`)

The `Recommender` class loads the cached ratings, the movie table and the trained model once (about 1 s), then answers a query in about 9 ms. `python main.py recommend --user 1` prints the user's highest-rated movies followed by the ten recommendations. `python main.py gui` opens the Tkinter window in Figure 2. The model loads in a background thread so the window appears immediately, and invalid user IDs produce an error dialog instead of a crash.

<p align="center"><img src="report/figures/gui.png" width="680"></p>

*Figure 2. The Tkinter GUI for user 1 on the full dataset. Top: the ten recommendations with their predicted rating and number of ratings. Bottom: the user's highest-rated movies, so the recommendations can be judged against the user's taste.*

## 4. Results and Analysis

All numbers in this section come from one run of `python main.py evaluate` on the 10,000 test users. Their 314,979 hidden ratings were not used for training or for any tuning decision.

<p align="center"><img src="report/figures/model_comparison.png" width="680"></p>

*Figure 3. Test results of the final system (blue) and the baselines (gray). Left: rating prediction error. Right: quality of the top-10 lists.*

### 4.1 Rating prediction

*Table 2. Accuracy on the 314,979 hidden test ratings.*

| Model | RMSE | MAE | RMSE reduction vs. global mean |
|---|---|---|---|
| Global mean (predicts μ for every rating) | 1.0706 | 0.8457 | – |
| Bias baseline (μ + <i>b<sub>u</sub></i> + <i>b<sub>i</sub></i>) | 0.8691 | 0.6641 | 18.8% |
| **Matrix factorization, *k* = 256 (final)** | **0.7600** | **0.5743** | **29.0%** |

Matrix factorization predicts a hidden rating with a typical error of about three quarters of a star (RMSE 0.760, MAE 0.574). It cuts the RMSE of the bias baseline by 12.6%, so the learned taste vectors capture individual preferences beyond "this user rates generously" and "this movie is well liked". Test RMSE is 0.007 higher than the validation RMSE of the same model (0.7530). However, the bias baseline, which has almost nothing tuned, shows a larger gap between the two user groups (0.8547 on validation, 0.8691 on test). The difference therefore comes from harder test users, not from a model overfitted to the validation set.

<p align="center"><img src="report/figures/rmse_by_activity.png" width="560"></p>

*Figure 4. Test RMSE grouped by the number of training ratings of the user.*

Figure 4 shows who benefits. For users with fewer than 25 training ratings, matrix factorization improves on the bias baseline by 0.074 (0.879 vs. 0.953). For users with 1,000 or more, it improves by 0.120 (0.720 vs. 0.840). A taste vector needs many ratings to be estimated, while a user bias is reliable after a handful, so light users gain less. This is the usual cold-start weakness of collaborative filtering.

### 4.2 Top-10 recommendations

*Table 3. Top-10 quality for the 9,846 test users who have at least one hidden rating of 4.0 or more. A hit is a recommended movie that the user rated 4.0 or higher in the hidden set. HR@10 is the share of users with at least one hit. Coverage is the share of rated movies that appear in at least one user's list. The last column is the average number of training ratings of the recommended movies.*

| Ranking method | P@10 | R@10 | NDCG@10 | HR@10 | Coverage | Avg. ratings of a recommended movie |
|---|---|---|---|---|---|---|
| Most popular unseen movies | 0.1181 | 0.1007 | 0.1546 | 55.8% | 0.11% | 62,629 |
| Bias baseline (μ + <i>b<sub>u</sub></i> + <i>b<sub>i</sub></i>) | 0.0094 | 0.0110 | 0.0086 | 9.2% | 0.03% | 5,399 |
| MF predicted rating only | 0.0409 | 0.0389 | 0.0564 | 27.6% | 7.56% | 9,200 |
| **MF + re-ranking (final)** | **0.1554** | **0.1237** | **0.2009** | **62.2%** | **0.93%** | **51,575** |

The final system finds at least one movie the user rated 4.0 or higher among its ten recommendations for 62% of test users, and on average 1.6 of the ten recommendations are such hits. That is 30% better on NDCG@10 and 32% better on precision than recommending the most popular unseen movies, and 3.6 times the NDCG of ranking by predicted rating alone. These numbers understate usefulness: a recommendation only counts if the user happens to have rated that movie in the hidden 20% of their ratings, so a good movie the user has not seen yet counts as a miss.

### 4.3 Why the results are good or bad

**What works.** The latent factors carry real personal signal (Table 2, Figure 4), and the re-ranked lists beat a strong popularity baseline on every top-10 metric. Figure 2 shows a typical case. User 1's favorites are art-house and cult films (Pulp Fiction, Requiem for a Dream, In the Mood for Love). The final list holds acclaimed, mostly dark dramas and thrillers (Fight Club, American Beauty, The Usual Suspects, Memento), each with a predicted rating of 4.4–4.9. The most-popular list for the same user would instead include Jurassic Park and Forrest Gump, which the model predicts at 3.1 and 3.5 stars.

**Why ranking by predicted rating fails.** For user 1, the raw ranking includes a Soviet TV mini-series with 136 ratings and an anime film with 65, both predicted at 4.7. Movies with few ratings get confident but unreliable estimates, and users rarely have a hidden rating for them, so NDCG@10 is only 0.056. The bias-only ranking is worse (0.009). It shows every user the same niche, highly rated titles, such as Planet Earth II, Band of Brothers and Twin Peaks.

**What the popularity prior costs.** The prior that fixes these lists also makes them conservative. 45% of the final recommendations also appear in the user's most-popular list, only 0.93% of the catalog appears in any test user's list, and 15.5% of the recommended movies have a predicted rating below 4.0. The prior trades some predicted enjoyment for movies the user is likely to want to watch.

**What the metrics cannot see.** Hidden ratings exist only for movies users chose to watch, so offline evaluation rewards popular movies: the most-popular baseline scores 0.155 NDCG@10 without any personalization. Part of the measured gain from the prior is this bias, and only an online test with real users could separate the two. The hold-out is also random rather than chronological, so the model sometimes learns from ratings made after the ones it predicts, which flatters every method in Tables 2 and 3.

### 4.4 How to improve

1. **Learn what users watch, not only how they rate.** Training on implicit feedback as well (for example weighted alternating least squares or BPR on the "rated / not rated" matrix) would learn each user's exposure to movies instead of one global popularity weight.
2. **Tune for the intended trade-off.** If confident predictions matter most, the predicted-rating floor of Section 5.4 lowers the share of below-4.0 recommendations from 15% to 5% and triples coverage, at a 3% cost in NDCG. If diversity matters, a diversity-aware re-ranker or a per-user β would broaden the lists.
3. **Evaluate in time order.** Hiding each test user's most recent ratings measures the real "what next" task, and timestamps could become features (recent taste, movie age).
4. **Handle cold start.** Users with few ratings could lean more on biases and popularity. New movies could use the tag genome as one signal next to ratings.
5. **Use stronger models.** Options include larger *k* with more regularization, implicit-feedback extensions such as SVD++, or an ensemble with a neighbourhood model.

### 4.5 Response time and resources

- **Response time.** Loading the cached ratings and the 232 MB model takes 1.05 s. A recommendation then takes 9.0 ms on average (95th percentile 9.8 ms over 200 random users). The first query after start-up takes 50–75 ms while memory pages are loaded.
- **Training.** The final model trains in 2.8 minutes (data loading, bias baseline, 40 epochs at about 3.4 s, saving). The complete tuning run takes 29 minutes, and the test evaluation takes about a minute.
- **Memory.** Peak memory is 2.6 GB for the tuning run, which keeps the best model while training the next one, and 1.7 GB for training and evaluation.

## 5. Optimization to the System

### 5.1 System efficiency

*Table 4. Efficiency measurements from `python main.py experiments` (laptop with an Intel i7-13650HX, 14 cores / 20 threads, 16 GB RAM, other applications open).*

| Step | Straightforward version | Optimized version | Gain |
|---|---|---|---|
| Load the 25M ratings | `pd.read_csv` with defaults: 6.5 s, 763 MB | PyArrow engine, 3 columns, 32-bit types: 1.3 s, 286 MB. Binary `.npy` cache: 0.26 s | 24× faster, 2.7× less memory |
| One SGD epoch over 24.4M ratings (*k* = 256) | Pure Python: about 23,800 s (6.6 hours, extrapolated from 20,000 ratings) | Numba, 1 thread: 21.8 s. Numba, 20 threads (Hogwild): 3.8 s | about 6,300× |
| Top 10 of 62,423 scores | Full `np.argsort`: 5.3 ms | `np.argpartition`, then sort only 10: 0.47 ms | 11× |

<p align="center"><img src="report/figures/efficiency.png" width="680"></p>

*Figure 5. The two largest efficiency gains. Left: loading the ratings. Right: one training epoch (log scale).*

Each optimization removes a bottleneck that would otherwise have blocked the next step:

- **Compact, typed data.** A rating takes 12 bytes (int32 user, int32 movie, float32 rating) instead of 32 bytes for pandas' default 64-bit columns. Parsing only the needed columns with the multi-threaded PyArrow reader is 4.8× faster, and the binary cache makes every later run start in a quarter of a second.
- **Compiled, parallel training.** The SGD loop is inherently sequential per rating and cannot be vectorized with NumPy, so Numba compiles it. Splitting the shuffled ratings across 20 threads gives a further 5.8×, not 20×: each update reads and writes two rows of 1 KB at random places in memory, so the kernel is limited by memory bandwidth, and only 6 of the 14 cores are performance cores.
- **No dense matrices.** A dense user × movie score matrix would need 40 GB. Evaluation scores 256 users at a time (64 MB per batch) with one BLAS matrix product, and the service scores one user with a matrix–vector product.
- **Sort once.** Sorting all ratings by user at preparation time makes the CSR matrix free to build, turns the train/validation/test split into a single `lexsort`, and lets the service read a user's history as a contiguous slice.
- **Partial sorting.** Only the best ten of 62,423 scores matter, so a linear-time partition replaces a full sort.

### 5.2 Model tuning

Hyper-parameters were tuned by coordinate descent on validation RMSE. One parameter is varied over a grid while the others stay fixed, the best value is kept, and the search moves on to the next parameter. Every run trains for up to 40 epochs with early stopping. A first pass started from *k* = 128, η = 0.01, λ = 0.04 and ended at *k* = 256, η = 0.02, λ = 0.03, lowering validation RMSE from 0.7669 to 0.7530. Those values are now the defaults in `config.py`. A second pass (Table 5) re-tested each parameter around them, including a learning rate twice as large as any in the first grid. It confirmed the same setting.

*Table 5. Second tuning pass. Each row changes one hyper-parameter while the others stay at the chosen values (k = 256, η = 0.02, λ = 0.03). The chosen value is in bold.*

| Parameter | Validation RMSE for each value tried |
|---|---|
| Latent factors *k* | 32: 0.7594 · 64: 0.7567 · 128: 0.7545 · **256: 0.7529** |
| Regularization λ | 0.02: 0.7599 (overfits, stopped after 14 epochs) · **0.03: 0.7529** · 0.04: 0.7558 · 0.05: 0.7653 |
| Learning rate η | 0.01: 0.7550 · **0.02: 0.7529** · 0.04: 0.7583 |
| Bias-baseline λ | 1: 0.8549 · 2: 0.8547 · **5: 0.8547** · 10: 0.8552 · 20: 0.8568 |

<p align="center"><img src="report/figures/factor_tuning.png" width="640"></p>

*Figure 6. More latent factors keep helping, but less each time (−0.0027, −0.0022, then −0.0016 per doubling), while the time per epoch grows faster than the number of factors.*

We stopped at *k* = 256. Doubling again would add about 0.7 GB to the 2.6 GB peak memory of a tuning run, on a laptop with only about 2 GB free, for an expected gain of about 0.001.

*Table 6. Ablations of the final configuration (validation RMSE).*

| Variant | Validation RMSE | Change |
|---|---|---|
| Final model | 0.7529 | – |
| Constant learning rate (no 5% decay per epoch) | 0.7633 | +0.0104. Overfits after epoch 13 and stops at epoch 16 |
| No bias terms (only μ + <i>p<sub>u</sub><sup>⊤</sup>q<sub>i</sub></i>) | 0.7574 | +0.0044 |
| No early stopping (all 40 epochs, last epoch kept) | 0.7530 | +0.0001, within run-to-run noise |

<p align="center"><img src="report/figures/learning_curve.png" width="560"></p>

*Figure 7. Training and validation RMSE of the final configuration over 40 epochs. After epoch 20, when the decayed learning rate is down to about a third of its starting value, validation RMSE improves by only 0.002 more.*

The learning-rate decay matters most: with a constant rate the model starts memorizing the training ratings after 13 epochs. Early stopping never triggered for the final configuration, because the decaying rate makes training converge before it overfits. It did stop the aggressive settings (λ = 0.02 after 14 epochs, constant rate after 16), which saves time and keeps their best epoch, so it stays as a safety net. The separate user and movie biases are cheap and remove 0.004 RMSE that the latent factors would otherwise have to absorb.

### 5.3 Ranking optimization

<p align="center"><img src="report/figures/ranking_tuning.png" width="680"></p>

*Figure 8. Validation NDCG@10 (left) and catalog coverage (right) for every combination of popularity weight β and minimum number of ratings.*

The popularity prior is the most effective single change in the project. On the validation users, NDCG@10 rises from 0.055 without it to 0.198 at β = 0.5, then falls slightly as the lists converge on the most-popular list (0.194 at β = 1). The price is diversity: the share of the catalog that appears in at least one list drops from 7.5% to 0.85%. The support filter helps mainly when the prior is weak or absent (NDCG 0.055 → 0.081 with at least 200 ratings at β = 0). From β = 0.2 on, the prior already keeps rare movies out of the top ten, and all filters give practically the same result. Ties are broken towards the larger filter, which costs nothing on validation and protects users whose remaining candidates are unusual. The final system therefore uses β = 0.5 and at least 200 ratings.

### 5.4 Failed attempts and dead ends

- **Ranking by predicted rating alone.** The model with the best RMSE produced the weakest MF lists (validation NDCG@10 0.055). Its highest predictions include movies few people have seen, such as a TV series with 136 ratings for user 1, and users rarely have a hidden rating for those.
- **Support filter as the fix.** Removing movies with fewer than 200 ratings helped (0.081), but it closed less than a fifth of the gap to the popularity prior.
- **Strong popularity weights.** β ≥ 0.75 lowered NDCG and cut coverage further. The system degenerates into a most-popular list.
- **A predicted-rating floor.** We tried ranking movies with a predicted rating below 4.0 after all others, in a separate check on the validation users with the final model that is not part of `experiments.py`. It cut such movies from 15.4% to 5.0% of the lists and tripled coverage (0.85% → 2.49%), but lowered NDCG@10 by 3.3% (0.1989 → 0.1923). Our selection rule (highest validation NDCG) rejects it, although it is a reasonable choice when confident predictions matter more (Section 4.4).
- **Other learning rates and regularization strengths.** η = 0.04, λ = 0.02 (overfits) and λ ≥ 0.04 (underfits) were all worse (Table 5). In the first pass, λ = 0.05 and 0.06 underfit (0.7764 and 0.7870), and η = 0.005 had not converged after 40 epochs (0.7726).
- **Constant learning rate and no biases.** Both are measurably worse (Table 6).
- **Bias-only ranking.** Ranking by μ + <i>b<sub>u</sub></i> + <i>b<sub>i</sub></i> gives every user the same niche, highly rated titles, such as Planet Earth II, Band of Brothers and Twin Peaks (test NDCG@10 0.009, Table 3).
- **Pure Python and single-threaded training.** The literal SGD loop would need about 6.6 hours per epoch. Even compiled, one thread needs 22 s per epoch, which would have made each 40-epoch run at *k* = 256 take about 15 minutes.
- **Timing on a busy machine.** The first tuning pass ran while other heavy jobs used the CPU, and epoch times for a single configuration varied between 1.5 s and 5.7 s. Those timings are therefore not used. All timings in this report come from the second pass, which ran with only ordinary desktop applications open.

## 6. Learning and Challenges

### 6.1 What we learned

- **Accurate ratings and good recommendations are different goals.** The model with the lowest RMSE produced poor top-10 lists until the ranking step accounted for how reliable and how widely watched each movie is. Offline top-N metrics reward movies the user actually rated, which builds in a preference for popular films; reporting coverage next to precision makes that trade-off visible instead of hidden.
- **The evaluation protocol is part of the system.** Separating validation users (for every tuning decision) from test users (touched once) kept the reported numbers honest. Sorting the folds by user also made the protocol cheap to compute.
- **Data engineering decides what is feasible on a laptop.** Compact types, a binary cache and sparse matrices turned a dataset that strains a 16 GB machine into one that loads in under a second.
- **Lock-free parallel SGD works well on sparse data.** Numba made it possible to keep a plain, readable training loop while getting compiled, multi-core speed.

### 6.2 Challenges

- **Memory pressure.** The development laptop has 16 GB of RAM, of which only about 2 GB was free with other applications open. Everything was designed to avoid dense user × movie or movie × movie matrices, and evaluation scores users in batches of 256. The largest job, the tuning run, peaks at 2.6 GB; training and evaluation peak at 1.7 GB.
- **Download trust.** The Windows certificate store did not trust the certificate chain of `files.grouplens.org`. Instead of disabling verification, the download uses `requests` with the Mozilla CA bundle and an MD5 check.
- **Choosing the ranking objective.** Deciding how to turn rating predictions into a top-10 list (and how to evaluate it fairly) took more iteration than the model itself. The popularity prior and the support filter came out of that analysis.
- **Non-determinism.** Lock-free parallel updates make runs differ slightly (in the fourth decimal of RMSE). Seeds fix the split and the initialization, and conclusions are drawn only from differences larger than that noise.
- **Evaluation cost.** Scoring 62,423 movies for 10,000 users is 624M predictions per configuration. Batched BLAS products and linear-time top-k selection keep one evaluation to about 15 seconds, which made the 40-setting re-ranking grid affordable.
- **Invisible progress.** A tuning run takes half an hour. Python 3.14 buffers redirected output in 128 KB blocks, so the log of the first run stayed empty until the end. Switching standard output to line buffering made progress visible.

## Appendix: Running the system

```
pip install -r requirements.txt
python main.py prepare        # download ml-25m.zip (262 MB, MD5 checked) and build the binary cache
python main.py experiments    # hyper-parameter search, ablations, efficiency benchmarks (about 30 min)
python main.py train          # train the final models with the best parameters
python main.py evaluate       # test-set metrics, latency and figures
python main.py recommend --user 1
python main.py gui
python main.py all            # prepare, experiments, train, evaluate
```

Add `--data sample` to any command to work on a 6,000-user subset (about a minute end to end) and `--quick` to shrink the experiment grids. Python 3.10 or newer is required; Tkinter ships with the standard Python installers and Anaconda.

| File | Purpose |
|---|---|
| `main.py` | Command-line entry point |
| `recommender/config.py` | Paths, constants, default hyper-parameters |
| `recommender/data.py` | Download, CSV parsing, binary cache |
| `recommender/split.py` | Validation/test split |
| `recommender/models.py` | Bias baseline, matrix factorization, re-ranking |
| `recommender/evaluate.py` | RMSE/MAE and top-10 metrics |
| `recommender/experiments.py` | Tuning, ablations, efficiency benchmarks |
| `recommender/pipeline.py` | Training and test evaluation |
| `recommender/recommender.py` | Recommendation service used by the CLI and the GUI |
| `recommender/gui.py` | Tkinter GUI |
| `recommender/plots.py` | Figures for this report |
| `report/report.pdf` | This report as a PDF |
