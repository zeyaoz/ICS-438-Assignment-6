import argparse
import sys

from recommender import config, data, experiments, pipeline
from recommender.recommender import Recommender

COMMANDS = ["prepare", "experiments", "train", "evaluate", "recommend", "gui", "all"]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    parser = argparse.ArgumentParser(description="Movie recommender for the MovieLens 25M dataset")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--data", choices=["full", "sample"], default="full")
    parser.add_argument("--user", type=int)
    parser.add_argument("-n", type=int, default=config.TOP_K)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.n <= 100:
        parser.error("-n must be between 1 and 100")

    if args.command in ("prepare", "all"):
        data.prepare("full")
        data.prepare(args.data)
    if args.command in ("experiments", "all"):
        experiments.run(args.data, args.quick)
    if args.command in ("train", "all"):
        pipeline.train(args.data)
    if args.command in ("evaluate", "all"):
        pipeline.evaluate(args.data)
    if args.command == "recommend":
        recommend(args)
    if args.command == "gui":
        from recommender import gui

        gui.run(args.data)


def recommend(args):
    recommender = Recommender(args.data)
    user_id = args.user if args.user is not None else recommender.random_user()
    try:
        history, n_rated = recommender.history(user_id)
    except KeyError:
        sys.exit(f"User {user_id} does not exist in the {args.data} data.")
    table, ms = recommender.recommend(user_id, args.n)
    print(f"User {user_id} has rated {n_rated} movies. Highest rated:")
    print(history.to_string(index=False))
    print(f"\nTop {args.n} recommendations ({ms:.1f} ms):")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
