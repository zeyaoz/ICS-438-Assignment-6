#This module is a small Tkinter window that shows the 10 recommendations for a user.

import threading
import tkinter as tk
from tkinter import messagebox, ttk

from .recommender import Recommender

#This dictionary gives each table column and its width in pixels.
COLUMNS = {"rank": 50, "title": 460, "year": 60, "genres": 340, "predicted": 80, "ratings": 80}


#This class is the main window of the graphical interface.
class App(tk.Tk):
    #The constructor builds the window and starts loading the model in the background.
    def __init__(self):
        super().__init__()
        self.title("Movie Recommender - MovieLens 25M")
        #These stay empty until the background thread has loaded the model or failed to load it.
        self.recommender = None
        self.error = None

        #The top bar holds the user ID field, the button, and the status text.
        bar = ttk.Frame(self, padding=10)
        bar.pack(fill="x")
        ttk.Label(bar, text="User ID:").pack(side="left")
        self.user = tk.StringVar()
        entry = ttk.Entry(bar, textvariable=self.user, width=12)
        entry.pack(side="left", padx=6)
        #Pressing Enter in the user ID field works like the Recommend button.
        entry.bind("<Return>", lambda event: self.show())
        #The button stays disabled until the model has loaded.
        self.button = ttk.Button(bar, text="Recommend", command=self.show)
        self.button.pack(side="left", padx=3)
        self.button.state(["disabled"])
        self.status = ttk.Label(bar, text="Loading model...")
        self.status.pack(side="right")

        #The table below the bar has one row for each recommended movie.
        frame = ttk.LabelFrame(self, text="Top 10 recommendations", padding=6)
        frame.pack(fill="both", expand=True, padx=10, pady=5)
        self.table = ttk.Treeview(frame, columns=list(COLUMNS), show="headings", height=10)
        for name, width in COLUMNS.items():
            self.table.heading(name, text=name.capitalize())
            self.table.column(name, width=width, anchor="w" if name in ("title", "genres") else "center")
        self.table.pack(fill="both", expand=True)

        #Loading takes a moment, so it runs in a background thread while the window stays responsive.
        threading.Thread(target=self.load, daemon=True).start()
        #The window checks every 200 milliseconds whether the loading has finished.
        self.after(200, self.check_loaded)

    #This method runs in the background thread and stores either the recommender or the error.
    def load(self):
        try:
            self.recommender = Recommender()
        except Exception as error:
            self.error = error

    #This method runs on the main thread, because Tkinter widgets must only be changed from that thread.
    #It enables the button after a successful load, shows the error after a failed load, or checks again later.
    def check_loaded(self):
        if self.recommender is not None:
            self.button.state(["!disabled"])
            user_ids = self.recommender.dataset.user_ids
            self.status.config(text=f"Ready. {len(user_ids):,} users, e.g. user ID {user_ids[0]}.")
        elif self.error is not None:
            self.status.config(text="Could not load the model.")
            messagebox.showerror("Could not load the model", str(self.error))
        else:
            self.after(200, self.check_loaded)

    #This method shows the recommendations for the user ID in the entry field.
    def show(self):
        #The Enter key still works before the model has loaded, so such early requests are ignored.
        if self.recommender is None:
            return
        #Text that is not a number and an ID that does not exist both lead to the same error message.
        try:
            user_id = int(self.user.get())
            recommendations, ms = self.recommender.recommend(user_id)
        except (ValueError, KeyError):
            messagebox.showerror("Unknown user", f"'{self.user.get()}' is not a valid user ID.")
            return
        #The rows of the previous user are replaced by the new recommendations.
        self.table.delete(*self.table.get_children())
        for row in recommendations.itertuples(index=False):
            self.table.insert("", "end", values=list(row))
        self.status.config(text=f"User {user_id}: recommended in {ms:.1f} ms")
