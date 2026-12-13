#Shows the 10 recommendations for a user in a small Tkinter window.

import threading
import tkinter as tk
from tkinter import messagebox, ttk

from .recommender import Recommender

#Maps each table column to its width in pixels.
COLUMN_WIDTHS = {"rank": 50, "title": 460, "year": 60, "genres": 340, "predicted": 80, "ratings": 80}


#Builds the main window, which shows the recommendations for the entered user ID.
class App(tk.Tk):
    #Builds the window and starts loading the model in the background.
    def __init__(self):
        super().__init__()
        self.title("Movie Recommender - MovieLens 25M")
        #The recommender and the error stay None until the background thread finishes or fails to load the model.
        self.recommender = None
        self.error = None

        #The top bar holds the user ID field, the button, and the status text.
        top_bar = ttk.Frame(self, padding=10)
        top_bar.pack(fill="x")
        ttk.Label(top_bar, text="User ID:").pack(side="left")
        self.user_id_text = tk.StringVar()
        user_id_entry = ttk.Entry(top_bar, textvariable=self.user_id_text, width=12)
        user_id_entry.pack(side="left", padx=6)
        #Pressing Enter in the user ID field works like the Recommend button.
        user_id_entry.bind("<Return>", lambda event: self.show_recommendations())
        #The button stays disabled until the model has loaded.
        self.recommend_button = ttk.Button(top_bar, text="Recommend", command=self.show_recommendations)
        self.recommend_button.pack(side="left", padx=3)
        self.recommend_button.state(["disabled"])
        self.status_label = ttk.Label(top_bar, text="Loading model...")
        self.status_label.pack(side="right")

        #The table below the bar has one row for each recommended movie.
        table_frame = ttk.LabelFrame(self, text="Top 10 recommendations", padding=6)
        table_frame.pack(fill="both", expand=True, padx=10, pady=5)
        self.table = ttk.Treeview(table_frame, columns=list(COLUMN_WIDTHS), show="headings", height=10)
        for name, width in COLUMN_WIDTHS.items():
            self.table.heading(name, text=name.capitalize())
            self.table.column(name, width=width, anchor="w" if name in ("title", "genres") else "center")
        self.table.pack(fill="both", expand=True)

        #Loads the model in a background thread, so the window stays responsive in the meantime.
        threading.Thread(target=self.load_recommender, daemon=True).start()
        #Checks every 200 milliseconds whether the loading has finished.
        self.after(200, self.check_loaded)

    #Runs in the background thread and stores either the recommender or the error.
    def load_recommender(self):
        try:
            self.recommender = Recommender()
        except Exception as error:
            self.error = error

    #Runs on the main thread, because Tkinter widgets must only be changed from that thread.
    #Enables the button after a successful load, shows the error after a failed load, or checks again later.
    def check_loaded(self):
        if self.recommender is not None:
            self.recommend_button.state(["!disabled"])
            user_ids = self.recommender.dataset.user_ids
            self.status_label.config(text=f"Ready. {len(user_ids):,} users, e.g. user ID {user_ids[0]}.")
        elif self.error is not None:
            self.status_label.config(text="Could not load the model.")
            messagebox.showerror("Could not load the model", str(self.error))
        else:
            self.after(200, self.check_loaded)

    #Shows the recommendations for the user ID in the entry field.
    def show_recommendations(self):
        #Ignores requests before the model has loaded, which the Enter key can still send.
        if self.recommender is None:
            return
        #Text that is not a number and an ID that does not exist both lead to the same error message.
        try:
            user_id = int(self.user_id_text.get())
            recommendations, milliseconds = self.recommender.recommend(user_id)
        except (ValueError, KeyError):
            messagebox.showerror("Unknown user", f"'{self.user_id_text.get()}' is not a valid user ID.")
            return
        #Replaces the rows of the previous user with the new recommendations.
        self.table.delete(*self.table.get_children())
        for row in recommendations.itertuples(index=False):
            self.table.insert("", "end", values=list(row))
        self.status_label.config(text=f"User {user_id}: recommended in {milliseconds:.1f} ms")
