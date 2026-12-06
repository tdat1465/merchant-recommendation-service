# Spark batch recommendation

The batch path uses PySpark SQL for historical features, Spark MLlib implicit ALS for retrieval, and LightGBM for reranking. FastAPI reads immutable SQLite snapshots and switches versions using an atomically replaced JSON pointer.

## Run

Install the main requirements and PyArrow 22 for Python evaluation. For the Spark job use a Linux Spark 3.5.0 environment with NumPy, Java and spark-submit. Commands run from the repository root.

```bash
python fetch.py
spark-submit --master 'local[2]' spark_snapshot.py --as-of 2012-07-01 2012-08-01 2012-09-01 2012-10-01 2012-11-01 2012-12-01 2013-01-01
python verify_features.py
python compare_batch.py
python -m uvicorn api:app --port 8765
# in another shell
python benchmark.py
```

Each cutoff excludes all events at or after midnight UTC. Only historical venues appear in ALS factors. Repeated visits are eligible. The hybrid alternates candidates from cosine and ALS, removes duplicates and caps the list at 100. Unknown users receive the popularity list. All three rerankers use the same settings and six features: retrieval position, venue visits, recent venue visits, personal visits, category share and days since last visit. Retrieval position replaces the old pipeline's raw similarity, so use the cosine row in this experiment as the matched baseline.

Training uses July through November. December NDCG@10 selects a retrieval method. January reports performance on all active users, including users whose target is absent from the candidates. This January benchmark was previously inspected during development of the original project.

Publication stores up to 100 results per historical user to preserve the endpoint's k parameter. The default response returns ten. A failed writer cannot switch the pointer. GET /health reports batch coverage, model version, snapshot age and last publication time. Old snapshots remain available for requests in progress. The batch is a historical replay. A fresh publication timestamp does not imply fresh event data.

For a single-cutoff capacity experiment, add --all-venues and use a separate --output directory. This includes non-dining NYC check-ins and measures offline runtime only. Spark runs locally with two worker threads.
## Recorded run

On 617 January users, cosine / ALS / hybrid obtained Recall@100 of 0.3728 / 0.2804 / 0.3809 and NDCG@10 of 0.2031 / 0.1655 / 0.2035. December selected cosine (0.2061 NDCG@10). See [full results](spark-results.json).

All five historical aggregates matched the pandas reference across 1,072 warm users. Appending a February dining event left every January feature and ALS candidate row unchanged. The published snapshot supplied ten unique recommendations for all 1,072 known users. An injected write failure left the prior publication pointer intact.

Loopback HTTP, one worker, one client, 25 warm-ups and 500 sequential queries: p50 1.840 ms, p95 2.538 ms. The original on-demand run measured p95 3.461 ms on the same machine in a separate session.

Single-cutoff capacity runs, WSL2, Spark 3.5.0 local[2], Java 8, Intel family 6 model 154. The dining-only replay processed 34,133 historical check-ins in 63.95 s; the all-category NYC replay processed 204,450 in 53.96 s. Peak RSS reported by GNU time for the timed command was 1,121,752 and 1,122,008 KiB respectively. These single runs include JVM startup and use different category filters; elapsed times are descriptive, not a scaling speedup. All categories are included only in the capacity run.
