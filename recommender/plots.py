#This module draws the figures for the report in one consistent style.

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator, PercentFormatter

#The Agg backend draws figures straight to files without opening any windows.
plt.switch_backend("Agg")

#All figures share these colors, and gray is used for results that are not highlighted.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
BLUE = SERIES[0]
INK = "#191919"
MUTED = "#666666"
NEUTRAL = "#b4b4b4"

#These settings give every figure light grid lines, no top or right border, and left-aligned titles.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "text.color": INK,
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e7e7e7",
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "legend.labelcolor": MUTED,
    "lines.linewidth": 2,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


#This function saves a figure to the folder and closes it to free its memory.
def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / name)
    plt.close(fig)


#This function draws a horizontal bar chart with the value printed at the end of each bar.
#When a highlight label is given, only that bar is blue and the other bars are gray.
def bars(ax, labels, values, fmt, highlight=None):
    y = np.arange(len(labels))
    colors = [BLUE if highlight in (None, label) else NEUTRAL for label in labels]
    ax.barh(y, values, height=0.5, color=colors)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.22)
    for yi, value in zip(y, values):
        ax.annotate(fmt.format(value), (value, yi), xytext=(4, 0), textcoords="offset points", va="center")


#This function draws the distribution of rating values and the long tail of movie popularity.
def dataset_overview(folder, ds):
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 2.6))
    values, counts = np.unique(ds.ratings.r, return_counts=True)
    left.bar(values, counts / 1e6, width=0.32, color=BLUE)
    left.set_xticks(np.arange(1, 6))
    left.grid(axis="x", visible=False)
    left.set_title("Rating distribution")
    left.set_xlabel("Rating")
    left.set_ylabel("Ratings (millions)")
    per_movie = np.sort(np.bincount(ds.ratings.i))[::-1]
    per_movie = per_movie[per_movie > 0]
    right.plot(np.arange(1, len(per_movie) + 1), per_movie, color=BLUE)
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_title("Long tail of movie popularity")
    right.set_xlabel("Movie rank by number of ratings")
    right.set_ylabel("Number of ratings")
    save(fig, folder, "dataset_overview.png")


#This function draws the training and validation RMSE of each epoch and marks the best epoch.
def learning_curve(folder, history):
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(epochs, [h["train_rmse"] for h in history], color=SERIES[0], label="Training RMSE")
    ax.plot(epochs, [h["val_rmse"] for h in history], color=SERIES[1], label="Validation RMSE")
    best = min(history, key=lambda h: h["val_rmse"])
    #The label goes on the side of the vertical line that has more room.
    late = best["epoch"] > len(history) / 2
    ax.axvline(best["epoch"], color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.annotate(f"Best epoch {best['epoch']}: validation RMSE {best['val_rmse']:.4f}", (best["epoch"], 1),
                xycoords=("data", "axes fraction"), xytext=(-5 if late else 5, -10), textcoords="offset points",
                ha="right" if late else "left", color=MUTED)
    ax.set_title("Matrix factorization learning curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSE")
    ax.legend(loc="lower left")
    save(fig, folder, "learning_curve.png")


#This function shows how the validation RMSE and the training time change with the number of factors.
def factor_tuning(folder, runs):
    rows = sorted((run for run in runs if run["stage"] == "n_factors"), key=lambda run: run["params"]["n_factors"])
    x = [run["params"]["n_factors"] for run in rows]
    #Each panel has a title, its values, a label format, and a label offset above or below the points.
    panels = [("Validation RMSE", [run["val_rmse"] for run in rows], "{:.4f}", 6),
              ("Seconds per training epoch (average)", [run["seconds"] / run["epochs"] for run in rows], "{:.2f} s",
               -6)]
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.6))
    for ax, (title, y, fmt, dy) in zip(axes, panels):
        ax.plot(x, y, color=BLUE, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, [str(v) for v in x])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.margins(x=0.15, y=0.25)
        for xi, yi in zip(x, y):
            ax.annotate(fmt.format(yi), (xi, yi), xytext=(8, dy), textcoords="offset points",
                        va="bottom" if dy > 0 else "top")
        ax.set_title(title)
        ax.set_xlabel("Latent factors (k)")
    fig.tight_layout(w_pad=4)
    save(fig, folder, "factor_tuning.png")


#This function draws the validation NDCG and the coverage for every re-ranking setting.
def ranking_tuning(folder, rows):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    supports = sorted({row["min_support"] for row in rows})
    for ax, metric, title in zip(axes, ("ndcg", "coverage"),
                                 ("Validation NDCG@10", "Coverage: share of rated movies in any list")):
        for color, support in zip(SERIES, supports):
            points = sorted((row["popularity_weight"], row[metric]) for row in rows if row["min_support"] == support)
            label = "no support filter" if support == 0 else f"min. {support} ratings"
            ax.plot(*zip(*points), color=color, marker="o", markersize=5, markeredgecolor="white", label=label)
        ax.set_title(title)
        ax.set_xlabel("Popularity weight β")
    axes[0].legend()
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    fig.tight_layout(w_pad=4)
    save(fig, folder, "ranking_tuning.png")


#This function draws the loading and training benchmarks as bar charts.
def efficiency(folder, bench):
    panels = []
    #The loading panel appears only when the CSV timings were measured.
    if "csv_default_s" in bench:
        panels.append(("Loading the 25M ratings (seconds)",
                       ["CSV, pandas defaults", "CSV, pyarrow + compact types", "Binary .npy cache"],
                       [bench["csv_default_s"], bench["csv_pyarrow_s"], bench["npy_cache_s"]], "{:.2f} s", False))
    #The training panel uses a log scale, because pure Python is thousands of times slower than Numba.
    panels.append(("One SGD training epoch (seconds, log scale)",
                   ["Pure Python (estimated)", "Numba, 1 thread", f"Numba, {bench['threads']} threads"],
                   [bench["python_epoch_s"], bench["numba_1_thread_s"], bench["numba_parallel_s"]], "{:,.1f} s",
                   True))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 2.2))
    for ax, (title, labels, values, fmt, log) in zip(np.atleast_1d(axes), panels):
        bars(ax, labels, values, fmt)
        if log:
            ax.set_xscale("log")
        ax.set_title(title)
    fig.tight_layout(w_pad=4)
    save(fig, folder, "efficiency.png")


#This function compares the test RMSE and the test NDCG@10 of all models and highlights the final ones.
def model_comparison(folder, results, rating_highlight, ranking_highlight):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 2.6), gridspec_kw={"width_ratios": [1, 1.25]})
    rating = results["rating"]
    bars(left, list(rating), [m["rmse"] for m in rating.values()], "{:.4f}", rating_highlight)
    left.set_title("Test RMSE (lower is better)")
    ranking = results["ranking"]
    bars(right, list(ranking), [m["ndcg"] for m in ranking.values()], "{:.4f}", ranking_highlight)
    right.set_title("Test NDCG@10 (higher is better)")
    fig.tight_layout(w_pad=4)
    save(fig, folder, "model_comparison.png")


#This function draws the test RMSE of two models for users with different numbers of training ratings.
def rmse_by_activity(folder, rows, names):
    fig, ax = plt.subplots(figsize=(6, 2.8))
    x = np.arange(len(rows))
    #The first model is drawn in blue and the second model in gray.
    for color, name in zip((BLUE, NEUTRAL), names):
        ax.plot(x, [row[name] for row in rows], color=color, marker="o", markersize=6, markeredgecolor="white",
                label=name)
    ax.set_xticks(x, [row["bucket"] for row in rows])
    ax.grid(axis="x", visible=False)
    ax.set_title("Test RMSE by how many movies the user has rated")
    ax.set_xlabel("Training ratings of the user")
    ax.set_ylabel("RMSE")
    ax.legend()
    save(fig, folder, "rmse_by_activity.png")
