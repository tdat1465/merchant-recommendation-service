"""Compare fixed-budget retrieval methods and publish the validation winner."""
from contextlib import closing
import json
from atomic_publish import replace_pointer
import sqlite3
import time
import uuid
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from train import queries, load_events, TEST, OUT

METHODS = ("cosine", "als", "hybrid")


class Batch:
    def __init__(self, events, date):
        self.snapshot, self.targets = queries(events, date)
        root = OUT / "spark" / date
        table = pd.read_parquet(root / "features")
        self.features = {int(u): g.set_index("venueId") for u, g in table.groupby("userId")}
        self.venue = table.drop_duplicates("venueId").set_index("venueId")
        self.als = pd.read_parquet(root / "als").sort_values("position").groupby("userId").venueId.agg(list)
        self.index = dict(zip(self.snapshot.venues, range(len(self.snapshot.venues))))

    def rows(self, user, method):
        snap = self.snapshot
        cf, _ = snap.candidates(user)
        cosine = list(snap.venues[cf])
        als = self.als.get(user, [])
        if method == "hybrid":
            order = dict.fromkeys(v for pair in zip(cosine, als) for v in pair)
            venues = list(dict.fromkeys([*order, *cosine]))[:100]
        else:
            venues = als if method == "als" and len(als) else cosine
        if user not in self.features:
            return venues, None
        personal = self.features[user]
        subset = personal.reindex(venues)
        global_rows = self.venue.loc[venues]
        preferences = personal.drop_duplicates("category").set_index("category").category_share
        positions = np.arange(len(venues))
        features = np.column_stack((positions, global_rows.visits,
            global_rows.recent_visits, subset.user_visits.fillna(0),
            global_rows.category.map(preferences).fillna(0), subset.days_since_visit.fillna(999)))
        return venues, features

    def ranked(self, user, method, model):
        venues, features = self.rows(user, method)
        if features is None:
            return venues
        scores = model.predict(features, num_threads=1)
        return np.asarray(venues)[np.argsort(-scores, kind="stable")].tolist()


def metrics(batch, method, model):
    hits, gains = [], []
    for user, target in batch.targets:
        venues = batch.ranked(user, method, model)
        hits.append(target in venues)
        gains.append(1 / np.log2(2 + venues.index(target)) if target in venues[:10] else 0)
    return dict(users=len(hits), recall100=float(np.mean(hits)), ndcg10=float(np.mean(gains)))


def publish(batch, method, model, date, fail=False):
    version = uuid.uuid4().hex
    path = OUT / (version + ".db")
    full_lists = 0
    try:
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE lists(user INTEGER PRIMARY KEY, items TEXT)")
            for user in [-1, *batch.snapshot.history]:
                venues = batch.ranked(user, method, model)
                full_lists += int(user != -1 and len(venues) >= 10)
                items = [dict(venue_id=str(v), category=batch.venue.at[v,"category"]) for v in venues]
                conn.execute("INSERT INTO lists VALUES (?,?)", (user, json.dumps(items)))
            if fail:
                raise RuntimeError("Injected publication failure")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    metadata = dict(version=version, method=method, as_of=date, users=len(batch.snapshot.history),
                    top10_coverage=full_lists / len(batch.snapshot.history), published_at=time.time())
    tmp = OUT / (version + ".json")
    tmp.write_text(json.dumps(metadata))
    replace_pointer(tmp, OUT / "current.json")


def main():
    events = load_events()
    train = [Batch(events, f"2012-{m:02}-01") for m in range(7,12)]
    valid, test = Batch(events, "2012-12-01"), Batch(events, TEST)
    models, report = {}, {}
    for method in METHODS:
        rows, labels, groups = [], [], []
        for batch in train:
            for user,target in batch.targets:
                venues, features = batch.rows(user, method)
                if features is not None and target in venues:
                    rows.append(features)
                    labels.extend(np.asarray(venues) == target)
                    groups.append(len(venues))
        dataset = lgb.Dataset(np.vstack(rows), label=np.asarray(labels,dtype=int), group=groups)
        model = lgb.train(dict(objective="lambdarank", verbosity=-1, num_threads=2, num_leaves=7,
                               learning_rate=.05, seed=42), dataset, num_boost_round=50)
        models[method] = model
        report[method] = {"validation": metrics(valid,method,model)}
    winner = max(METHODS,key=lambda m:report[m]["validation"]["ndcg10"])
    for method in METHODS:
        report[method]["test"] = metrics(test,method,models[method])
    publish(test,winner,models[winner],TEST)
    previous = (OUT / "current.json").read_bytes()
    try:
        publish(test,winner,models[winner],TEST,fail=True)
    except RuntimeError:
        assert previous == (OUT / "current.json").read_bytes()
    Path("spark-results.json").write_text(json.dumps(dict(winner=winner,methods=report),indent=2))


if __name__ == "__main__":
    main()
