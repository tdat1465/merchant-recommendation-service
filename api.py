from contextlib import asynccontextmanager
from fastapi import FastAPI, Query
from lightgbm import Booster
from recommender import Snapshot, load_events
from train import OUT, TEST


@asynccontextmanager
async def lifespan(app):
    app.state.snapshot = Snapshot(load_events(), TEST)
    app.state.model = Booster(model_file=str(OUT / "ranker.txt"))
    yield


app = FastAPI(title="Merchant Recommendation Service", lifespan=lifespan)


@app.get("/recommendations/{user_id}")
def recommend(user_id: int, k: int = Query(10, ge=1, le=100)):
    snapshot = app.state.snapshot
    return {"strategy": "ranker" if user_id in snapshot.history else "popular",
            "as_of": TEST, "items": snapshot.recommend(app.state.model, user_id, k)}
