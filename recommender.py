"""Point-in-time retrieval and ranking features for NYC dining venues."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags

FOOD = r"restaurant|coffee shop|café|cafe|bakery|pizza place|burger joint|ice cream shop|sandwich place|diner|sushi|steakhouse|taco place|noodle house"
FEATURES = ["cosine_sum", "visits", "recent_visits", "user_visits", "category_share", "days_since_visit"]


def load_events(path=Path("data/nyc.csv")):
    df = pd.read_csv(path, encoding="latin1", usecols=["userId", "venueId", "venueCategory", "utcTimestamp"])
    df = df[df.venueCategory.str.contains(FOOD, case=False, na=False)].copy()
    df["time"] = pd.to_datetime(df.utcTimestamp, format="%a %b %d %H:%M:%S %z %Y")
    return df.sort_values("time", kind="stable")


class Snapshot:
    def __init__(self, events, cutoff):
        self.cutoff = pd.Timestamp(cutoff, tz="UTC")
        past = events[events.time < self.cutoff].copy()
        self.venues, items = np.unique(past.venueId, return_inverse=True)
        _, users = np.unique(past.userId, return_inverse=True)
        binary = csr_matrix((np.ones(len(items)), (items, users)))
        binary.data[:] = 1
        norms = np.sqrt(binary.sum(axis=1).A1)
        self.matrix = (diags(1 / norms) @ binary).tocsr()
        self.visits = np.bincount(items)
        recent = past.time >= self.cutoff - pd.Timedelta(days=30)
        self.recent = np.bincount(items[recent], minlength=len(self.venues))
        self.popular = np.argsort(-self.recent, kind="stable")
        past["item"] = items
        categories = past.drop_duplicates("item").set_index("item").venueCategory
        self.categories = categories.reindex(range(len(self.venues))).to_numpy()
        self.history = {}
        for user, rows in past.groupby("userId"):
            ids = rows.item.to_numpy()
            days = ((self.cutoff - rows.time).dt.total_seconds() / 86400).to_numpy()
            self.history[int(user)] = (ids, days)

    def candidates(self, user):
        history, days = self.history.get(user, (np.array([], dtype=int), []))
        scores = np.zeros(len(self.venues))
        if len(history):
            profile = np.asarray(self.matrix[history[-20:]].sum(axis=0)).ravel()
            scores = self.matrix @ profile
        # Resolve similarity ties using recent popularity and then venue ID.
        ordered = self.popular[np.argsort(-scores[self.popular], kind="stable")]
        ids = ordered[:100]
        counts = np.bincount(history, minlength=len(self.venues))
        elapsed = np.full(len(self.venues), 999.)
        np.minimum.at(elapsed, history, days)
        cats, freq = np.unique(self.categories[history], return_counts=True)
        shares = dict(zip(cats, freq / max(1, len(history))))
        features = np.column_stack((scores[ids], self.visits[ids], self.recent[ids], counts[ids],
                                    [shares.get(c, 0.) for c in self.categories[ids]], elapsed[ids]))
        return ids, features

    def recommend(self, model, user, k):
        if user not in self.history:
            ids = self.popular[:k]
        else:
            ids, features = self.candidates(user)
            scores = model.predict(features, num_threads=1)
            ids = ids[np.argsort(-scores, kind="stable")[:k]]
        return [{"venue_id": str(self.venues[i]), "category": str(self.categories[i])} for i in ids]
