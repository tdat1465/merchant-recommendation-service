"""Sequential loopback HTTP benchmark. Start the API before running."""
import json
import platform
import time
import random
import sys
import numpy as np
import requests
from train import TEST
from recommender import Snapshot, load_events


def main(base="http://127.0.0.1:8765"):
    snapshot = Snapshot(load_events(), TEST)
    rng = random.Random(42)
    users = sorted(snapshot.history)
    with requests.Session() as client:
        def query(user):
            response = client.get(f"{base}/recommendations/{user}", timeout=10)
            response.raise_for_status()
            payload = response.json()
            assert len({i["venue_id"] for i in payload["items"]}) == 10
            return payload
        assert query(-1)["strategy"] == "popular"
        assert query(users[0])["strategy"] == "ranker"
        assert client.get(f"{base}/recommendations/-1?k=0").status_code == 422
        for user in rng.choices(users, k=25):
            query(user)
        samples = []
        for user in rng.choices(users, k=500):
            start = time.perf_counter()
            query(user)
            samples.append(1000 * (time.perf_counter() - start))
    print(json.dumps(dict(requests=len(samples), concurrency=1, warmup=25, python=platform.python_version(),
                          cpu=platform.processor(), p50_ms=round(float(np.percentile(samples, 50)), 3),
                          p95_ms=round(float(np.percentile(samples, 95)), 3)), indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
