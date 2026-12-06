"""Build point-in-time dining features and implicit ALS candidates with spark-submit."""
import argparse
from pathlib import Path
from pyspark.sql import SparkSession, Window, functions as F
from pyspark.ml.recommendation import ALS
FOOD = r"restaurant|coffee shop|café|cafe|bakery|pizza place|burger joint|ice cream shop|sandwich place|diner|sushi|steakhouse|taco place|noodle house"


def snapshot(events, cutoff, destination):
    past = events.where(F.col("time") < F.to_timestamp(F.lit(cutoff))).cache()
    users = past.groupBy("userId", "venueId").agg(
        F.count("*").alias("user_visits"), F.max("time").alias("last_visit"))
    venues = past.groupBy("venueId").agg(
        F.count("*").alias("visits"),
        F.sum((F.col("time") >= F.date_sub(F.to_date(F.lit(cutoff)), 30)).cast("int")).alias("recent_visits"),
        F.min_by("venueCategory", "time").alias("category"))
    pairs = users.join(venues, "venueId")
    category = Window.partitionBy("userId", "category")
    pairs = pairs.withColumn("category_share", F.sum("user_visits").over(category) /
                             F.sum("user_visits").over(Window.partitionBy("userId")))
    pairs = pairs.withColumn("days_since_visit", (F.to_timestamp(F.lit(cutoff)).cast("long") -
                                                  F.col("last_visit").cast("long")) / 86400)
    pairs.write.mode("overwrite").parquet(destination + "/features")
    mapping = venues.select("venueId").withColumn("item", F.row_number().over(Window.orderBy("venueId")))
    ratings = users.join(mapping, "venueId").select("userId", "item", "user_visits").orderBy("userId", "item").cache()
    model = ALS(userCol="userId", itemCol="item", ratingCol="user_visits", implicitPrefs=True,
                rank=12, maxIter=6, alpha=8., regParam=.1, seed=42, numUserBlocks=2, numItemBlocks=2).fit(ratings)
    candidates = model.recommendForAllUsers(100).select("userId", F.posexplode("recommendations").alias("position", "rec"))
    candidates.select("userId", "position", "rec.item", "rec.rating").join(mapping, "item").write.mode(
        "overwrite").parquet(destination + "/als")
    ratings.unpersist()
    past.unpersist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", nargs="+", required=True)
    parser.add_argument("--input", default="data/nyc.csv")
    parser.add_argument("--output", default="artifacts/spark")
    parser.add_argument("--all-venues", action="store_true", help="Run a separate all-category capacity benchmark")
    args = parser.parse_args()
    spark = SparkSession.builder.appName("Dining snapshot").config("spark.sql.session.timeZone", "UTC").getOrCreate()
    spark.conf.set("spark.sql.legacy.timeParserPolicy", "LEGACY")
    spark.conf.set("spark.sql.shuffle.partitions", 4)
    events = spark.read.option("header", True).option("encoding", "ISO-8859-1").csv(args.input)
    if not args.all_venues:
        events = events.filter(F.lower("venueCategory").rlike(FOOD))
    events = events.withColumn("userId", F.col("userId").cast("int"))
    events = events.withColumn("time", F.to_timestamp("utcTimestamp", "EEE MMM dd HH:mm:ss Z yyyy")).cache()
    if events.where(F.col("time").isNull()).count():
        raise ValueError("Invalid event timestamps")
    for cutoff in args.as_of:
        snapshot(events, cutoff, str(Path(args.output) / cutoff))
    spark.stop()
