from atomic_publish import read_pointer
from contextlib import asynccontextmanager, closing
import json
import sqlite3
import time
from datetime import datetime, timezone
from fastapi import FastAPI, Query
from lightgbm import Booster
from recommender import Snapshot, load_events
from train import OUT, TEST


@asynccontextmanager
async def lifespan(app):
    if not (OUT / "current.json").exists():
        app.state.snapshot = Snapshot(load_events(), TEST)
        app.state.model = Booster(model_file=str(OUT / "ranker.txt"))
    yield


app = FastAPI(title="Merchant Recommendation Service", lifespan=lifespan)


@app.get("/recommendations/{user_id}")
def recommend(user_id: int, k: int = Query(10, ge=1, le=100)):
    pointer = OUT / "current.json"
    if pointer.exists():
        meta = json.loads(read_pointer(pointer))
        uri = (OUT / (meta["version"] + ".db")).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            row = conn.execute("SELECT user, items FROM lists WHERE user = ?", (user_id,)).fetchone()
            if row is None:
                row = conn.execute("SELECT user, items FROM lists WHERE user = -1").fetchone()
        return {"strategy": "popular" if row[0] == -1 else "ranker", "as_of": meta["as_of"],
                "model_version": meta["version"], "items": json.loads(row[1])[:k]}
    snapshot = app.state.snapshot
    return {"strategy": "ranker" if user_id in snapshot.history else "popular",
            "as_of": TEST, "items": snapshot.recommend(app.state.model, user_id, k)}


@app.get("/health")
def health():
    pointer = OUT / "current.json"
    if not pointer.exists():
        return {"mode": "on_demand", "as_of": TEST}
    meta = json.loads(read_pointer(pointer))
    return {"mode": "batch", **meta, "snapshot_age_days": (datetime.now(timezone.utc).date() - datetime.fromisoformat(meta["as_of"]).date()).days,
            "seconds_since_publish": time.time() - meta["published_at"]}
