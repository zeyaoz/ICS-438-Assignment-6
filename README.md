# Movie Recommendation on MovieLens 25M with Matrix Factorization and Popularity-Aware Re-ranking

**Author:** ⟦AUTHOR⟧ &nbsp;·&nbsp; **Course:** ICS 438, Final Assignment (Assignment 6), Project 1: Movie Recommender &nbsp;·&nbsp; December 2026 &nbsp;·&nbsp; [PDF version](report/report.pdf)

> **Abstract.** ⟦ABSTRACT⟧

## 1. Introduction & Problem Statement

The objective of this project is a system that takes a MovieLens user ID and returns ten movies the user has not rated yet and is likely to rate highly. Two questions hide inside that task. The first is *how much* the user would like a given movie, which is a rating-prediction problem and can be measured directly by hiding ratings the user really gave and predicting them. The second is *which ten* of roughly 60,000 unseen movies to show, which is a ranking problem: a good list must contain movies the user would both watch and enjoy. The system is evaluated on both questions.

The solution is a collaborative-filtering pipeline built from scratch. Ratings are parsed once into compact binary arrays. A biased matrix-factorization model learns a ⟦K⟧-dimensional taste vector for every user and every movie with parallel stochastic gradient descent, so a predicted rating is the user's and movie's average tendency plus the agreement of their vectors. To produce the top-10 list, every unseen movie is scored by its predicted rating plus a small popularity prior, rarely-rated movies are filtered out, and the best ten are returned with their predicted ratings. Hyper-parameters are tuned on validation users and the final numbers are reported on separate test users. Users interact with the system through a command-line interface or a Tkinter GUI. Recommendations come purely from rating behaviour; genres are only displayed and tags are not used.

**Data path:** `ratings.csv` → typed parse and re-indexing → binary `.npy` cache → train / validation / test split → training (bias baseline, matrix factorization) → tuning on validation users → evaluation on test users → recommender service (score, filter, top-10) → CLI / GUI

## 2. Data and Technology Stack

### 2.1 Dataset

The system uses the full **MovieLens 25M** dataset released by GroupLens in December 2019. Two of its files are needed: `ratings.csv` (one row per rating with the fields `userId`, `movieId`, `rating`, `timestamp`) and `movies.csv` (`movieId`, `title` with the release year in parentheses, pipe-separated `genres`). Ratings use a 0.5–5.0 star scale in half-star steps and were collected between 1995 and 2019. The tag and tag-genome files are not used.

⟦DATASET_TABLE⟧

<p align="center"><img src="report/figures/dataset_overview.png" width="640"></p>

*Figure 1. Left: ratings are skewed towards 3–4 stars, with whole stars far more common than half stars. Right: movie popularity has an extreme long tail (log–log axes); a few thousand movies receive most ratings while tens of thousands have only a handful.*

Two characteristics shape the design. The rating matrix is only ⟦DENSITY⟧ dense, so it must be stored sparsely and the model must generalise from few observations per movie. Popularity is heavily skewed: the most-rated 1% of movies collect ⟦TOP1⟧ of all ratings, while the median rated movie has only ⟦MEDIAN_MOVIE⟧ ratings. Rare movies therefore have unreliable estimates, which matters when choosing which movies to recommend (Section 3.6).

### 2.2 Technology stack

| Tool | Role in the system |
|---|---|
| Python 3.14 (Anaconda) | Implementation language for every module |
| NumPy | Compact arrays for 25M ratings, vectorised bias fitting, BLAS matrix products for scoring all movies at once |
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

*Why:* the raw CSV is slow to parse and memory-hungry with pandas' default 64-bit types, and MovieLens IDs are sparse integers that cannot index arrays directly. *How:* the ratings are parsed with pandas' PyArrow engine, reading only `userId`, `movieId` and `rating` as int32/int32/float32 (timestamps are not used by the model). User IDs are mapped to 0 … 162,540 with `np.unique`, and movie IDs are mapped by binary search to the row of the movie in `movies.csv` (sorted by `movieId`). All ratings are sorted by (user, movie) with `np.lexsort` and saved as `.npy` files. Because each user's ratings are now contiguous, the CSR row pointer is just a cumulative count, and the user × movie sparse matrix is built without copying the data. The movie table is enriched with the release year (parsed from the title), each movie's rating count and its mean rating, which are used for display. Subsequent runs load the cache in ⟦NPY_LOAD⟧ instead of parsing the CSV.

### 3.3 Evaluation split (`split.split`)

*Why:* the assignment asks to sample test users, redact some of their ratings and predict them, and hyper-parameters must be tuned without touching the test set. *How:* with a fixed seed, 10,000 **validation** users and 10,000 disjoint **test** users are sampled. For each of them, a random 20% of their ratings (at least one) is hidden; their remaining 80% stay in training so the model knows their taste. All ratings of the other ⟦OTHER_USERS⟧ users are training data. This yields ⟦TRAIN_N⟧ training, ⟦VAL_N⟧ validation and ⟦TEST_N⟧ test ratings. The validation fold drives early stopping, the hyper-parameter search and the re-ranking settings. The test fold is used once, for the final numbers in Section 4. For top-10 evaluation, a hidden rating of 4.0 or more counts as a relevant ("liked") movie.

### 3.4 Baseline predictor (`models.BiasBaseline`)

*Why:* much of the variance in ratings comes from generous or strict users and from universally loved or disliked movies, so this is the reference any personalised model must beat (and part of the full model). *How:* the prediction is <i>r̂<sub>ui</sub> = μ + b<sub>u</sub> + b<sub>i</sub></i>, where μ is the global mean. The biases minimise the squared error with an L2 penalty λ. Fixing one set of biases gives the other in closed form, for example <i>b<sub>i</sub> = Σ<sub>u</sub> (r<sub>ui</sub> − μ − b<sub>u</sub>) / (λ + n<sub>i</sub>)</i>, so ten alternating sweeps are computed with `np.bincount` over all 24M training ratings in a few seconds. The shrinkage term λ pulls the bias of a movie with few ratings towards zero.

### 3.5 Biased matrix factorization (`models.MatrixFactorization`)

*Why:* biases cannot express that a particular user loves, for example, dark crime dramas. Matrix factorization adds a learned *k*-dimensional vector <i>p<sub>u</sub></i> per user and <i>q<sub>i</sub></i> per movie, and their dot product captures this interaction:

<p align="center"><i>r̂<sub>ui</sub> = μ + b<sub>u</sub> + b<sub>i</sub> + p<sub>u</sub><sup>⊤</sup>q<sub>i</sub></i>, &nbsp; minimising &nbsp; <i>Σ<sub>(u,i)∈train</sub> (r<sub>ui</sub> − r̂<sub>ui</sub>)<sup>2</sup> + λ(‖p<sub>u</sub>‖<sup>2</sup> + ‖q<sub>i</sub>‖<sup>2</sup>) + λ<sub>b</sub>(b<sub>u</sub><sup>2</sup> + b<sub>i</sub><sup>2</sup>)</i></p>

*How:* the loss is minimised with stochastic gradient descent. For each training rating with error <i>e = r<sub>ui</sub> − r̂<sub>ui</sub></i> and learning rate η, the updates are <i>b<sub>u</sub> += η(e − λ<sub>b</sub>b<sub>u</sub>)</i>, <i>b<sub>i</sub> += η(e − λ<sub>b</sub>b<sub>i</sub>)</i>, <i>p<sub>u</sub> += η(e·q<sub>i</sub> − λp<sub>u</sub>)</i> and <i>q<sub>i</sub> += η(e·p<sub>u</sub> − λq<sub>i</sub>)</i>. The training loop is the function `sgd_epoch`, compiled to machine code by Numba. The ratings are shuffled once, cut into as many chunks as there are CPU threads, and the chunks are processed in parallel without locks (the "Hogwild" scheme). Each update touches only one user row and one movie row of a large sparse problem, so simultaneous writes to the same row are rare and do not harm convergence. Parameters are float32 and initialised from N(0, 0.05²). The learning rate decays by 5% per epoch. After every epoch, a second parallel kernel predicts the validation ratings. Training stops when validation RMSE has not improved for three epochs, and the parameters of the best epoch are restored. The trained model is saved as a single `.npz` file.

### 3.6 From predictions to ten recommendations (`models.rerank`, `Recommender.recommend`)

*Why:* sorting all movies by predicted rating is the obvious approach, but it favours obscure films. The model is uncertain about a movie with a handful of ratings, and the few people who rated it are often enthusiasts, so such movies float to the top of everyone's list. They are also unlikely to be movies the user will actually watch. *How:* for user *u*, predicted ratings for all 62,423 movies are computed with a single matrix–vector product, <i>μ + b<sub>u</sub> + b + Q p<sub>u</sub></i>. Each movie's ranking score is then

<p align="center"><i>s<sub>ui</sub> = r̂<sub>ui</sub> + β · ln(1 + n<sub>i</sub>)</i>, &nbsp; keeping only movies with <i>n<sub>i</sub> ≥ m<sub>min</sub></i> that the user has not rated,</p>

where <i>n<sub>i</sub></i> is the movie's number of training ratings. The popularity prior β acts as a proxy for how likely the user is to want to watch the film, and the support filter removes movies whose estimates are unreliable. Both settings are tuned on validation NDCG@10 (Section 5). Already-rated movies are excluded using the user's row of the CSR matrix. The ten best scores are found with `np.argpartition` (linear time) and only those ten are sorted. Each recommendation is shown with its predicted rating (clipped to 0.5–5), year, genres and number of ratings, so the user sees both why it ranks high and how well-known it is.

### 3.7 Serving: service, CLI and GUI (`recommender.py`, `main.py`, `gui.py`)

The `Recommender` class loads the cached ratings, the movie table and the trained model once (⟦LOAD_S⟧), then answers queries in ⟦LATENCY⟧ on average. `python main.py recommend --user 123` prints the user's highest-rated movies followed by the ten recommendations. `python main.py gui` opens the Tkinter window in Figure 2. The model loads in a background thread so the window appears immediately, and invalid user IDs produce an error dialog instead of a crash.

⟦GUI_FIGURE⟧

## 4. Results and Analysis

⟦RESULTS⟧

## 5. Optimization to the System

⟦OPTIMIZATION⟧

## 6. Learning and Challenges

### 6.1 What we learned

- **Accurate ratings and good recommendations are different goals.** The model with the lowest RMSE produced poor top-10 lists until the ranking step accounted for how reliable and how widely watched each movie is. Offline top-N metrics reward movies the user actually rated, which builds in a preference for popular films; reporting coverage next to precision makes that trade-off visible instead of hidden.
- **The evaluation protocol is part of the system.** Separating validation users (for every tuning decision) from test users (touched once) kept the reported numbers honest. Sorting the folds by user also made the protocol cheap to compute.
- **Data engineering decides what is feasible on a laptop.** Compact types, a binary cache and sparse matrices turned a dataset that strains a 16 GB machine into one that loads in under a second.
- **Lock-free parallel SGD works well on sparse data.** Numba made it possible to keep a plain, readable training loop while getting compiled, multi-core speed.

### 6.2 Challenges

- **Memory pressure.** The development laptop has 16 GB of RAM, of which only about 2 GB was free with other applications open. Everything was designed to avoid dense user × movie or movie × movie matrices, evaluation scores users in batches of 256, and peak usage stays around 1–2 GB.
- **Download trust.** The Windows certificate store did not trust the certificate chain of `files.grouplens.org`. Instead of disabling verification, the download uses `requests` with the Mozilla CA bundle and an MD5 check.
- **Choosing the ranking objective.** Deciding how to turn rating predictions into a top-10 list (and how to evaluate it fairly) took more iteration than the model itself. The popularity prior and the support filter came out of that analysis.
- **Non-determinism.** Lock-free parallel updates make runs differ slightly (in the fourth decimal of RMSE). Seeds fix the split and the initialisation, and conclusions are drawn only from differences larger than that noise.
- **Evaluation cost.** Scoring 62,423 movies for 10,000 users is 624M predictions per configuration. Batched BLAS products and linear-time top-k selection keep one evaluation within seconds, which made the 40-setting re-ranking grid affordable.

## Appendix: Running the system

```
pip install -r requirements.txt
python main.py prepare        # download ml-25m.zip (262 MB, MD5 checked) and build the binary cache
python main.py experiments    # hyper-parameter search, ablations, efficiency benchmarks (about 30 min)
python main.py train          # train the final models with the best parameters
python main.py evaluate       # test-set metrics, latency and figures
python main.py recommend --user 123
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
