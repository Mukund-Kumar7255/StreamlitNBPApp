from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark import StorageLevel
import os


spark_tmp_dir = r"G:\MLPROJECT\FULLDATATRAINING\tmp"
source_path = r"G:\MLPROJECT\FULLDATATRAINING\ALS_TrainingData_10Chunks"
output_path = r"G:\MLPROJECT\FULLDATATRAINING\ALS_Recommendations"
metrics_path = r"G:\MLPROJECT\FULLDATATRAINING\ALS_Chunk_Metrics"
train_fraction = 0.8
recommendations_per_customer = 4

os.environ["SPARK_LOCAL_DIRS"] = spark_tmp_dir
os.environ["TMPDIR"] = spark_tmp_dir
os.environ["TEMP"] = spark_tmp_dir
os.makedirs(spark_tmp_dir, exist_ok=True)

spark = (
    SparkSession.builder
    .appName("TrainALSAndSaveRecommendations")
    .master("local[2]")
    .config("spark.driver.memory", "24g")
    .config("spark.executor.memory", "24g")
    .config("spark.driver.maxResultSize", "4g")
    .config("spark.executor.cores", "4")
        .config("spark.sql.shuffle.partitions", "1000")
        .config("spark.default.parallelism", "1000")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "false")
        .config("spark.memory.fraction", "0.7")
    .config("spark.local.dir", spark_tmp_dir)
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("Reading ALS chunks...")
raw_training_data = spark.read.parquet(source_path)

required_columns = {"CustomerId", "ProductId", "Rating"}
missing_columns = required_columns - set(raw_training_data.columns)
if missing_columns:
    raise ValueError(
        f"Missing required column(s): {sorted(missing_columns)}. "
        f"Available columns: {raw_training_data.columns}"
    )

print("Preparing one global train/test split...")

training_data = (
    raw_training_data
        .select(
            F.col("CustomerId").cast("int").alias("userId"),
            F.col("ProductId").cast("int").alias("itemId"),
            F.col("Rating").cast("float").alias("rating"),
        )
        .where(
            F.col("userId").isNotNull()
            & F.col("itemId").isNotNull()
            & F.col("rating").isNotNull()
            & (F.col("rating") > 0)
        )
        .dropDuplicates(["userId", "itemId"])
        .repartition(2000, "userId")
        .persist(StorageLevel.DISK_ONLY)
)

total_count = training_data.count()
train_data, test_data = training_data.randomSplit(
    [train_fraction, 1.0 - train_fraction],
    seed=42,
)
train_count = train_data.count()
test_count = test_data.count()

als = ALS(
    userCol="userId",
    itemCol="itemId",
    ratingCol="rating",
    rank=10,
    maxIter=5,
    regParam=0.1,
    alpha=20.0,
    numUserBlocks=4000,
    numItemBlocks=4000,
    blockSize=128,
    intermediateStorageLevel="DISK_ONLY",
    finalStorageLevel="DISK_ONLY",
    implicitPrefs=True,
    coldStartStrategy="drop",
    nonnegative=True,
    seed=42,
)

print(f"Training global ALS model: train={train_count}, test={test_count}")
model = als.fit(train_data)

recommendations = (
    model.recommendForAllUsers(recommendations_per_customer)
    .select(
        F.col("userId").alias("CustomerId"),
        F.explode("recommendations").alias("recommendation"),
    )
    .select(
        "CustomerId",
        F.col("recommendation.itemId").alias("ProductId"),
        F.col("recommendation.rating").alias("PredictedRating"),
    )
)

recommendations.write.mode("overwrite").option(
    "compression", "snappy"
).parquet(output_path)

test_items = test_data.groupBy("userId").agg(
    F.collect_set("itemId").alias("test_items")
)
ranked_recommendations = (
    model.recommendForAllUsers(recommendations_per_customer)
    .select(
        "userId",
        F.posexplode("recommendations").alias("position", "recommendation"),
    )
    .select(
        "userId",
        (F.col("position") + 1).alias("position"),
        F.col("recommendation.itemId").alias("itemId"),
    )
    .join(test_items, on="userId", how="inner")
    .withColumn("relevant", F.array_contains("test_items", F.col("itemId")))
)

per_user_metrics = ranked_recommendations.groupBy("userId").agg(
    F.sum(F.col("relevant").cast("double")).alias("relevant_count"),
    F.count("itemId").alias("recommended_count"),
    F.max(F.col("relevant").cast("int")).alias("hit"),
    F.sum(
        F.when(
            F.col("relevant"),
            1.0 / F.log2(F.col("position").cast("double") + 1.0),
        ).otherwise(0.0)
    ).alias("dcg"),
    F.size(F.first("test_items")).alias("test_item_count"),
)

metrics_data = per_user_metrics.select(
    F.avg(F.col("relevant_count") / F.col("recommended_count")).alias("precision_at_k"),
    F.avg(F.col("relevant_count") / F.col("test_item_count")).alias("recall_at_k"),
    F.avg(F.col("hit")).alias("hit_rate_at_k"),
    F.avg(F.col("dcg")).alias("dcg_at_k"),
    F.lit(recommendations_per_customer).alias("k"),
    F.lit(total_count).alias("total_count"),
    F.lit(train_count).alias("train_count"),
    F.lit(test_count).alias("test_count"),
)
metrics_data.write.mode("overwrite").parquet(metrics_path)

print(f"Recommendations written to: {output_path}")
print(f"Metrics written to: {metrics_path}")
print(f"Recommendations per customer: {recommendations_per_customer}")
print("Recommendation columns: CustomerId, ProductId, PredictedRating")

spark.stop()