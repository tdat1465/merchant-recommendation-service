import json,time
from pathlib import Path
from pyspark.sql import SparkSession,Window,functions as F
spark=SparkSession.builder.appName("mapping-benchmark").getOrCreate()
venues=spark.read.option("header",True).csv("data/nyc.csv").select("venueId").distinct().cache()
count=venues.count()
results={}
for name in ["global_window","partitioned_index"]:
 start=time.perf_counter()
 if name=="global_window":
  df=venues.withColumn("item",F.row_number().over(Window.orderBy("venueId")))
 else:
  df=spark.createDataFrame(venues.repartition(4,"venueId").sortWithinPartitions("venueId").rdd.map(lambda row:row.venueId).zipWithIndex().map(lambda x:(x[0],x[1]+1)),["venueId","item"])
 df.write.mode("overwrite").parquet("artifacts/mapping-"+name)
 check=spark.read.parquet("artifacts/mapping-"+name)
 assert check.count()==count and check.select("item").distinct().count()==count
 results[name]=dict(seconds=time.perf_counter()-start,venues=count,plan=df._jdf.queryExecution().executedPlan().toString())
Path("mapping-results.json").write_text(json.dumps(results,indent=2))
spark.stop()
