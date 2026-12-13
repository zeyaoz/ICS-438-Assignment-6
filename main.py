#This script is the command line entry point that runs each step of the movie recommender.

import argparse
import sys

from recommender import config, data, experiments, pipeline
from recommender.recommender import Recommender


#This function reads the command line arguments and runs the requested step.
def main():
    #UTF-8 output keeps foreign movie titles from causing errors when the output goes to a file.
    #Line buffering prints each progress message as soon as it is written.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    #The command picks the step to run, and the recommend command also needs a user ID.
    parser = argparse.ArgumentParser(description="Movie recommender for the MovieLens 25M dataset")
    parser.add_argument("command", choices=["prepare", "experiments", "train", "evaluate", "recommend", "gui"])
    parser.add_argument("--user", type=int)
    args = parser.parse_args()
    if args.command == "recommend" and args.user is None:
        parser.error("the recommend command needs a user ID, for example --user 1")

    #The prepare step must run first, because every other step reads the prepared data.
    #The train step must run before evaluate, recommend, and gui, because they load the trained models.
    if args.command == "prepare":
        data.prepare()
    elif args.command == "experiments":
        experiments.run()
    elif args.command == "train":
        pipeline.train()
    elif args.command == "evaluate":
        pipeline.evaluate()
    elif args.command == "recommend":
        recommend(args.user)
    else:
        #Tkinter is imported only here, so the other commands also work on Python installations without it.
        from recommender.gui import App

        App().mainloop()


#This function prints the recommendations for one user.
def recommend(user_id):
    recommender = Recommender()
    #An unknown user ID ends the program with a short message instead of a traceback.
    try:
        table, ms = recommender.recommend(user_id)
    except KeyError:
        sys.exit(f"User {user_id} does not exist in the dataset.")
    print(f"Top {config.TOP_K} recommendations for user {user_id} ({ms:.1f} ms):")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
