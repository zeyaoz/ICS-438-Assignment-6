#This script is the command line entry point that runs each step of the movie recommender.

import argparse
import sys

from recommender import config, data, experiments, pipeline
from recommender.recommender import Recommender


#This function reads the command line arguments and runs the requested steps in order.
def main():
    #UTF-8 output keeps foreign movie titles from causing errors when the output goes to a file.
    #Line buffering prints each progress message as soon as it is written.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    #The command picks the step to run, and the options pick the dataset, user, list length, and quick mode.
    parser = argparse.ArgumentParser(description="Movie recommender for the MovieLens 25M dataset")
    parser.add_argument("command", choices=["prepare", "experiments", "train", "evaluate", "recommend", "gui", "all"])
    parser.add_argument("--data", choices=["full", "sample"], default="full")
    parser.add_argument("--user", type=int)
    parser.add_argument("-n", type=int, default=config.TOP_K)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.n <= 100:
        parser.error("-n must be between 1 and 100")

    #Each step reads the files that the step before it wrote, so the "all" command runs them in order.
    #The sample is drawn from the full dataset, so the full dataset is always prepared first.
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
        #Tkinter is imported only here, so the other commands also work on Python installations without it.
        from recommender.gui import App

        App(args.data).mainloop()


#This function prints the highest-rated movies of a user and the recommendations for that user.
def recommend(args):
    recommender = Recommender(args.data)
    #A random user is chosen when no user ID is given.
    user_id = args.user if args.user is not None else recommender.random_user()
    #An unknown user ID ends the program with a short message instead of a traceback.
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
