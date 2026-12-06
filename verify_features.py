"""Verify all persisted warm user/venue feature rows against the pandas snapshot."""
import numpy as np
from compare_batch import Batch, TEST, load_events


def verify(events, cutoff=TEST):
    batch = Batch(events, cutoff)
    ref = batch.snapshot
    for user, (history, days) in ref.history.items():
        group = batch.features[user]
        ids = np.array([batch.index[v] for v in group.index])
        counts = np.bincount(history, minlength=len(ref.venues))
        minimum = np.full(len(ref.venues), 999.)
        np.minimum.at(minimum, history, days)
        unique, freq = np.unique(ref.categories[history], return_counts=True)
        share = dict(zip(unique, freq / len(history)))
        values = [ref.visits[ids], ref.recent[ids], counts[ids], minimum[ids],
                  [share[ref.categories[i]] for i in ids]]
        for field, expected in zip(["visits","recent_visits","user_visits","days_since_visit","category_share"], values):
            np.testing.assert_allclose(group[field], expected)
    print("Verified all historical user/venue feature rows", len(ref.history))


if __name__ == "__main__":
    verify(load_events())
