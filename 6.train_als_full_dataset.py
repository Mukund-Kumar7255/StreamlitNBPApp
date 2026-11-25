from datetime import datetime
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.ml.recommendation import ALS
from pyspark import StorageLevel
import os


def create_spark_session(tmp_dir: str) -> SparkSession:
    os.environ["SPARK_LOCAL_DIRS"] = tmp_dir
    os.environ["TMPDIR"] = tmp_dir
    os.environ["TEMP"] = tmp_dir
    os.makedirs(tmp_dir, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("ALS_Full_Dataset_Training")
        .config("spark.driver.memory", "20g")
        .config("spark.executor.memory", "20g")
        .config("spark.driver.maxResultSize", "8g")
        .config("spark.executor.cores", "8")
        .config("spark.sql.shuffle.partitions", "300")
        .config("spark.default.parallelism", "300")
        .config("spark.local.dir", tmp_dir)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.kryos.unsafeConfig", "true")
        .config("spark.rdd.compress", "true")
        .config("spark.shuffle.compress", "true")
        .config("spark.broadcast.compress", "true")
        .config("spark.memory.fraction", "0.6")
        .config("spark.memory.storageFraction", "0.3")
        .config("spark.sql.inMemoryColumnarStorage.compressed", "true")
        .config("spark.reducer.maxSizeInFlight", "48m")
        .config("spark.shuffle.file.buffer", "16k")
        .config("spark.shuffle.spill.compress", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def read_training_data(spark: SparkSession, source_path: str) -> DataFrame:
    df = spark.read.parquet(source_path)

    required = {"CustomerId", "ProductId", "Rating"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}. "
            f"Available columns: {df.columns}"
        )

    return (
        df.select(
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
        .repartition(400, "userId")
        .persist(StorageLevel.DISK_ONLY)
    )


def build_model() -> ALS:
    # ULTRA-optimized for 24-26 crore on limited memory (20GB)
    # Prioritizes stability over accuracy
    return ALS(
        userCol="userId",
        itemCol="itemId",
        ratingCol="rating",
        rank=3,              # ↓ VERY LOW (only 3 latent factors)
        maxIter=4,           # ↓ MINIMAL (just 4 iterations)
        regParam=0.0001,     # Very low (large data, minimal overfitting)
        alpha=1.0,
        implicitPrefs=False,
        coldStartStrategy="drop",
        nonnegative=True,
        seed=42,
        numUserBlocks=500,   # ↑ MANY blocks (spread computation)
        numItemBlocks=500,   # ↑ MANY blocks
        finalRDDStorageLevel=StorageLevel.MEMORY_AND_DISK_SER,
    )


def flatten_recommendations(model, top_k: int) -> DataFrame:
    return (
        model.recommendForAllUsers(top_k)
        .select(
            F.col("userId").alias("CustomerId"),
            F.posexplode("recommendations").alias("rank_pos", "rec"),
        )
        .select(
            "CustomerId",
            (F.col("rank_pos") + 1).alias("Rank"),
            F.col("rec.itemId").alias("RecommendedProductId"),
            F.col("rec.rating").alias("Score"),
        )
        .orderBy("CustomerId", "Rank")
    )


def save_recommendations(df: DataFrame, output_path: str):
    (
        df.repartition(200, "CustomerId")
        .write
        .mode("overwrite")
        .option("compression", "snappy")
        .parquet(output_path)
    )


def main():
    tmp_dir = r"G:\MLPROJECT\FULLDATATRAINING\tmp"
    source_path = r"G:\MLPROJECT\FULLDATATRAINING\ALS_TrainingData_10Chunks"
    recommendation_path = r"G:\MLPROJECT\FULLDATATRAINING\ALS_Recommendations_FullDataset"

    start_time = datetime.now()
    print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    spark = create_spark_session(tmp_dir)
    spark.sparkContext.setCheckpointDir(tmp_dir)

    full_df = read_training_data(spark, source_path)
    row_count = full_df.count()
    print(f"Rows in full dataset: {row_count}")
    print(f"Dataset cached with DISK_ONLY storage level")

    model = build_model()
    print("Starting model training on full dataset (this may take a while)...")
    try:
        fitted_model = model.fit(full_df)
        print("Model training completed successfully!")
    except Exception as e:
        print(f"Model training failed: {str(e)}")
        spark.stop()
        raise

    print("Generating recommendations...")
    recommendations = flatten_recommendations(fitted_model, top_k=4)
    save_recommendations(recommendations, recommendation_path)

    recommendations.show(20, truncate=False)
    print(f"Total recommendations: {recommendations.count()}")
    
    full_df.unpersist()
    
    end_time = datetime.now()
    print(f"End time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total runtime: {end_time - start_time}")
    print(f"Full dataset ALS model trained and recommendations saved to: {recommendation_path}")

    spark.stop()


if __name__ == "__main__":
    main()
