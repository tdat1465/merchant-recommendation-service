# Merchant Recommendation Service

Predict the next dining venue a user will check into in New York City. A two-stage recommender retrieves 100 candidates and ranks them with LightGBM LambdaRank. FastAPI serves the top venues from the January 2013 benchmark snapshot.

## Offline results

One prediction per active user at January 1, 2013 UTC. The target is their first matching check-in that month. Repeat visits are eligible. Previously unseen venues count as misses.

| History before prediction | Users | Candidate Recall@100 | Popular NDCG@10 | Item-CF NDCG@10 | LambdaRank NDCG@10 |
|---|---:|---:|---:|---:|---:|
| All | 617 | .3728 | .0045 | .1573 | .2060 |
| No visits | 3 | .0000 | .0000 | .0000 | .0000 |
| 1 to 5 visits | 13 | .1538 | .0000 | .1255 | .1154 |
| 6 or more | 601 | .3794 | .0047 | .1588 | .2090 |

Most test users have at least six visits. The smaller cohorts give little evidence about cold-start quality. Retrieval includes the target for only 37.3% of users, which limits the reranker. These are offline check-in metrics. Purchases and recommendation impressions are unavailable.

## Reproduce

Tested on Windows with Python 3.14. From a clean virtual environment:

```sh
python -m pip install -r requirements.txt
python train.py
python -m uvicorn api:app --host 127.0.0.1 --port 8765
```

Training downloads and verifies the NYC CSV, writes the fitted model under artifacts/ and regenerates [results.json](results.json). The API loads the model and rebuilds its feature snapshot at startup. Visit http://127.0.0.1:8765/docs or request:

```sh
curl "http://127.0.0.1:8765/recommendations/470?k=10"
```

Responses include the strategy, snapshot date, venue IDs and categories. An unknown ID receives the most visited venues from the preceding 30 days. In another terminal run `python benchmark.py` to exercise both serving paths, check parameter validation and measure local HTTP latency.

One local run on an Intel family 6 model 154 CPU with one Uvicorn worker, concurrency 1, a persistent connection, 25 warm-up queries and 500 random known-user requests yielded **1.99 ms p50 and 3.46 ms p95**. Timings include client JSON parsing and vary by machine.

## Method

- Select NYC food venues by category name with the explicit expression in [recommender.py](recommender.py). The full filtered dataset contains 38,113 check-ins, 1,075 users and 8,873 venues. The category filter is heuristic.
- At each monthly cutoff, build features exclusively from earlier events. Sample the first future check-in per active user as the target. July through November 2012 provide five training windows. December selects between 20 and 50 boosting rounds by end-to-end NDCG@10. January is held out. The selected model has 50 trees.
- Represent each venue by a binary vector of past users. Retrieve by summed item cosine similarity to the user's latest 20 check-ins, with ties broken by recent popularity. Repeats are retained. Compare against the standalone 30-day popularity baseline.
- Train on the 1,157 warm-user candidate groups that contain the target. Features cover similarity, total and recent venue visits, personal visit count, category preference and days since the last visit. Evaluate all eligible test users, including retrieval failures. With one target per query, Recall@100 is the fraction of users whose target is retrieved.
- API and evaluation share the snapshot, candidate generation and feature code. The API serves a fixed historical snapshot for reproducibility.

## Data credit

Dingqi Yang, Daqing Zhang, Vincent W. Zheng and Zhiyong Yu, *Modeling User Activity Preference by Leveraging User Spatial Temporal Characteristics in LBSNs*, IEEE Transactions on Systems, Man, and Cybernetics: Systems, 2015. [Authors' dataset page](https://sites.google.com/site/yangdingqi/home/foursquare-dataset) · [NYC CSV mirror](https://github.com/turnoworks/MLA_METROPOLIS). Raw records and user histories are excluded from this repository.

See [Spark batch pipeline](SPARK.md) for the PySpark SQL and MLlib ALS experiment and versioned batch serving.
