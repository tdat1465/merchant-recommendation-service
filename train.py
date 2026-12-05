"""Run rolling training windows, select ranker size on validation, evaluate once on test."""
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from fetch import fetch
from recommender import FEATURES, Snapshot, load_events

TEST = "2013-01-01"
OUT = Path("artifacts")


def queries(events, cutoff):
    snap = Snapshot(events, cutoff)
    end = snap.cutoff + pd.DateOffset(months=1)
    future = events[(events.time >= snap.cutoff) & (events.time < end)]
    targets = future.drop_duplicates("userId")
    return snap, list(zip(targets.userId, targets.venueId))


def evaluate(snap, targets, model):
    results = []
    for user, target in targets:
        ids, features = snap.candidates(user)
        ranked = ids
        count = len(snap.history[user][0]) if user in snap.history else 0
        if count:
            scores = model.predict(features, num_threads=1)
            ranked = ids[np.argsort(-scores, kind="stable")]
        row = {"history": count, "recall100": int(target in snap.venues[ids])}
        for label, order in [("popular", snap.popular), ("item_cf", ids), ("ranker", ranked)]:
            match = np.flatnonzero(snap.venues[order[:10]] == target)
            row[label] = float(1 / np.log2(2 + match[0])) if len(match) else 0.
        results.append(row)
    frame = pd.DataFrame(results)
    report = {}
    for label, subset in [("all", frame), ("cold", frame[frame.history == 0]),
                          ("1_to_5", frame[frame.history.between(1, 5)]), ("6_plus", frame[frame.history > 5])]:
        report[label] = {"users": len(subset), **subset.drop(columns="history").mean().round(6).to_dict()} if len(subset) else {"users": 0}
    return report


def main():
    fetch()
    events = load_events()
    rows, labels, groups = [], [], []
    for month in range(7, 12):
        snapshot, targets = queries(events, f"2012-{month:02}-01")
        for user, target in targets:
            if user not in snapshot.history:
                continue
            ids, features = snapshot.candidates(user)
            y = snapshot.venues[ids] == target
            if y.any():
                rows.append(features)
                labels.extend(y.astype(int))
                groups.append(len(ids))
    data = lgb.Dataset(np.vstack(rows), label=labels, group=groups, feature_name=FEATURES, free_raw_data=False)
    valid, targets = queries(events, "2012-12-01")
    trials = {}
    best = -1
    for trees in (20, 50):
        model = lgb.train(dict(objective="lambdarank", verbosity=-1, num_threads=2, num_leaves=7,
                               learning_rate=.05, seed=42, deterministic=True, force_col_wise=True), data, num_boost_round=trees)
        report = evaluate(valid, targets, model)
        trials[str(trees)] = report["all"]["ranker"]
        if trials[str(trees)] > best:
            best, chosen, winner = trials[str(trees)], trees, model
    test, targets = queries(events, TEST)
    result = dict(events=len(events), users=int(events.userId.nunique()), venues=int(events.venueId.nunique()),
                  training_groups=len(groups), validation_ndcg10=trials, selected_trees=chosen,
                  test=evaluate(test, targets, winner))
    OUT.mkdir(exist_ok=True)
    winner.save_model(str(OUT / "ranker.txt"))
    Path("results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
