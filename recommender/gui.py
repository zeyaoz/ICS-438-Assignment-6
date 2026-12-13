import threading
import tkinter as tk
from tkinter import messagebox, ttk

from .recommender import Recommender

RECOMMENDATION_COLUMNS = {"rank": 50, "title": 460, "year": 60, "genres": 340, "predicted": 80, "ratings": 80}
HISTORY_COLUMNS = {"title": 460, "year": 60, "genres": 340, "rating": 80}


class App(tk.Tk):
    def __init__(self, variant):
        super().__init__()
        self.title("Movie Recommender - MovieLens 25M")
        self.geometry("1150x640")
        self.recommender = None
        self.loaded = {}

        bar = ttk.Frame(self, padding=10)
        bar.pack(fill="x")
        ttk.Label(bar, text="User ID:").pack(side="left")
        self.user = tk.StringVar()
        entry = ttk.Entry(bar, textvariable=self.user, width=12)
        entry.pack(side="left", padx=6)
        entry.bind("<Return>", lambda event: self.show())
        self.buttons = [ttk.Button(bar, text="Recommend", command=self.show),
                        ttk.Button(bar, text="Random user", command=self.random_user)]
        for button in self.buttons:
            button.pack(side="left", padx=3)
            button.state(["disabled"])
        self.status = ttk.Label(bar, text="Loading model...")
        self.status.pack(side="right")

        self.recommendations = self.table("Top 10 recommendations", RECOMMENDATION_COLUMNS)
        self.history = self.table("Highest-rated movies of this user", HISTORY_COLUMNS)

        threading.Thread(target=self.load, args=(variant,), daemon=True).start()
        self.after(200, self.check_loaded)

    def table(self, title, columns):
        frame = ttk.LabelFrame(self, text=title, padding=6)
        frame.pack(fill="both", expand=True, padx=10, pady=5)
        tree = ttk.Treeview(frame, columns=list(columns), show="headings", height=10)
        for name, width in columns.items():
            tree.heading(name, text=name.capitalize())
            tree.column(name, width=width, anchor="w" if name in ("title", "genres") else "center")
        tree.pack(fill="both", expand=True)
        return tree

    def load(self, variant):
        try:
            self.loaded["recommender"] = Recommender(variant)
        except Exception as error:
            self.loaded["error"] = error

    def check_loaded(self):
        if "recommender" in self.loaded:
            self.recommender = self.loaded["recommender"]
            for button in self.buttons:
                button.state(["!disabled"])
            user_ids = self.recommender.dataset.user_ids
            self.status.config(text=f"Ready. {len(user_ids):,} users, e.g. user ID {user_ids[0]}.")
        elif "error" in self.loaded:
            self.status.config(text="Could not load the model.")
            messagebox.showerror("Could not load the model", str(self.loaded["error"]))
        else:
            self.after(200, self.check_loaded)

    def random_user(self):
        self.user.set(str(self.recommender.random_user()))
        self.show()

    def show(self):
        if self.recommender is None:
            return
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


def fill(tree, table):
    tree.delete(*tree.get_children())
    for row in table.itertuples(index=False):
        tree.insert("", "end", values=list(row))


def run(variant="full"):
    App(variant).mainloop()
