#This module is a small Tkinter window that shows the recommendations and the top-rated movies of a user.

import threading
import tkinter as tk
from tkinter import messagebox, ttk

from .recommender import Recommender

#These dictionaries give each table column and its width in pixels.
RECOMMENDATION_COLUMNS = {"rank": 50, "title": 460, "year": 60, "genres": 340, "predicted": 80, "ratings": 80}
HISTORY_COLUMNS = {"title": 460, "year": 60, "genres": 340, "rating": 80}


#This class is the main window of the graphical interface.
class App(tk.Tk):
    #The constructor builds the window and starts loading the model in the background.
    def __init__(self, variant):
        super().__init__()
        self.title("Movie Recommender - MovieLens 25M")
        self.geometry("1150x640")
        #These stay empty until the background thread has loaded the model or failed to load it.
        self.recommender = None
        self.error = None

        #The top bar holds the user ID field, the two buttons, and the status text.
        bar = ttk.Frame(self, padding=10)
        bar.pack(fill="x")
        ttk.Label(bar, text="User ID:").pack(side="left")
        self.user = tk.StringVar()
        entry = ttk.Entry(bar, textvariable=self.user, width=12)
        entry.pack(side="left", padx=6)
        #Pressing Enter in the user ID field works like the Recommend button.
        entry.bind("<Return>", lambda event: self.show())
        self.buttons = [ttk.Button(bar, text="Recommend", command=self.show),
                        ttk.Button(bar, text="Random user", command=self.random_user)]
        #The buttons stay disabled until the model has loaded.
        for button in self.buttons:
            button.pack(side="left", padx=3)
            button.state(["disabled"])
        self.status = ttk.Label(bar, text="Loading model...")
        self.status.pack(side="right")

        #The recommendations table sits above the table of the user's highest-rated movies.
        self.recommendations = self.table("Top 10 recommendations", RECOMMENDATION_COLUMNS)
        self.history = self.table("Highest-rated movies of this user", HISTORY_COLUMNS)

        #Loading takes a moment, so it runs in a background thread while the window stays responsive.
        threading.Thread(target=self.load, args=(variant,), daemon=True).start()
        #The window checks every 200 milliseconds whether the loading has finished.
        self.after(200, self.check_loaded)

    #This method creates a titled table with the given columns and returns it.
    def table(self, title, columns):
        frame = ttk.LabelFrame(self, text=title, padding=6)
        frame.pack(fill="both", expand=True, padx=10, pady=5)
        tree = ttk.Treeview(frame, columns=list(columns), show="headings", height=10)
        for name, width in columns.items():
            tree.heading(name, text=name.capitalize())
            tree.column(name, width=width, anchor="w" if name in ("title", "genres") else "center")
        tree.pack(fill="both", expand=True)
        return tree

    #This method runs in the background thread and stores either the recommender or the error.
    def load(self, variant):
        try:
            self.recommender = Recommender(variant)
        except Exception as error:
            self.error = error

    #This method runs on the main thread, because Tkinter widgets must only be changed from that thread.
    #It enables the buttons after a successful load, shows the error after a failed load, or checks again later.
    def check_loaded(self):
        if self.recommender is not None:
            for button in self.buttons:
                button.state(["!disabled"])
            user_ids = self.recommender.dataset.user_ids
            self.status.config(text=f"Ready. {len(user_ids):,} users, e.g. user ID {user_ids[0]}.")
        elif self.error is not None:
            self.status.config(text="Could not load the model.")
            messagebox.showerror("Could not load the model", str(self.error))
        else:
            self.after(200, self.check_loaded)

    #This method fills in a random user ID and shows the results for that user.
    def random_user(self):
        self.user.set(str(self.recommender.random_user()))
        self.show()

    #This method shows the recommendations and the rating history of the user ID in the entry field.
    def show(self):
        #The Enter key still works before the model has loaded, so such early requests are ignored.
        if self.recommender is None:
            return
        #Text that is not a number and an ID that does not exist both lead to the same error message.
        try:
            user_id = int(self.user.get())
            recommendations, ms = self.recommender.recommend(user_id)
            history, n_rated = self.recommender.history(user_id)
        except (ValueError, KeyError):
            messagebox.showerror("Unknown user", f"'{self.user.get()}' is not a valid user ID.")
            return
        fill(self.recommendations, recommendations)
        fill(self.history, history)
        self.status.config(text=f"User {user_id} rated {n_rated} movies - recommended in {ms:.1f} ms")


#This function replaces the rows of a table widget with the rows of a data frame.
def fill(tree, table):
    tree.delete(*tree.get_children())
    for row in table.itertuples(index=False):
        tree.insert("", "end", values=list(row))
