from datetime import datetime
from pyspark.sql import SparkSession, DataFrame, Window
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
        .appName("ALS_All_Chunks_Training_With_Timing")
        .config("spark.driver.memory", "16g")
        .config("spark.executor.memory", "16g")
        .config("spark.driver.maxResultSize", "6g")
        .config("spark.executor.cores", "8")
        .config("spark.sql.shuffle.partitions", "400")
        .config("spark.default.parallelism", "400")
        .config("spark.local.dir", tmp_dir)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.kryos.unsafeConfig", "true")
        .config("spark.rdd.compress", "true")
        .config("spark.shuffle.compress", "true")
        .config("spark.broadcast.compress", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def read_chunk_data(spark: SparkSession, source_path: str) -> DataFrame:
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
        .repartition(200, "userId")
        .persist(StorageLevel.DISK_ONLY)
    )


def build_model() -> ALS:
    return ALS(
        userCol="userId",
        itemCol="itemId",
        ratingCol="rating",
        rank=20,
        maxIter=15,
        regParam=0.05,
        alpha=40.0,
        implicitPrefs=False,
        coldStartStrategy="drop",
        nonnegative=True,
        seed=42,
    )


def get_recommendations(model, top_k: int = 10) -> DataFrame:
    """Generate candidate recommendations and keep ALS score for final ranking."""
    return (
        model.recommendForAllUsers(top_k)
        .select(
            F.col("userId").alias("CustomerId"),
            F.posexplode("recommendations").alias("rank_pos", "rec"),
        )
        .select(
            "CustomerId",
            (F.col("rank_pos") + 1).alias("RawRank"),
            F.col("rec.itemId").alias("RecommendedProductId"),
            F.col("rec.rating").alias("Score"),
        )
        .orderBy("CustomerId", "RawRank")
    )


def filter_known_items(recommendations: DataFrame, training_df: DataFrame) -> DataFrame:
    """Remove already-owned products and keep exactly 4 new products per customer."""
    user_history = (
        training_df
        .groupBy("userId")
        .agg(F.collect_set("itemId").alias("owned_items"))
        .withColumnRenamed("userId", "CustomerId")
    )

    filtered_recs = (
        recommendations
        .join(user_history, on="CustomerId", how="left")
        .withColumn("owned_items", F.coalesce(F.col("owned_items"), F.array()))
        .filter(~F.array_contains(F.col("owned_items"), F.col("RecommendedProductId")))
        .drop("owned_items")
    )

    # Re-rank the remaining candidate products by score and keep only the top 4
    # per customer. This ensures each customer gets up to 4 new recommendations,
    # even when they already own multiple products.
    reranked = (
        filtered_recs
        .withColumn(
            "Rank",
            F.row_number().over(
                Window.partitionBy("CustomerId")
                .orderBy(F.desc("Score"), F.asc("RecommendedProductId"))
            )
        )
        .filter(F.col("Rank") <= 4)
        .orderBy("CustomerId", "Rank")
    )

    return reranked


def normalize_scores(recommendations: DataFrame) -> DataFrame:
    """Normalize recommendation scores to 0-1 range"""
    stats = recommendations.agg(
        F.min("Score").alias("score_min"),
        F.max("Score").alias("score_max")
    ).collect()[0]

    score_min = stats["score_min"]
    score_max = stats["score_max"]

    if score_min is None or score_max is None or score_min == score_max:
        return recommendations.withColumn("Score", F.lit(0.5))

    return recommendations.withColumn(
        "Score",
        ((F.col("Score") - F.lit(score_min)) / F.lit(score_max - score_min)).cast("float")
    )


def process_single_chunk(spark, chunk_id: int, base_chunk_path: str, output_base_path: str) -> DataFrame:
    """Process a single chunk and return recommendations"""
    chunk_start = datetime.now()
    print(f"\n[CHUNK {chunk_id}] Start time: {chunk_start.strftime('%Y-%m-%d %H:%M:%S')}")
    
    chunk_path = f"{base_chunk_path}/chunk_id={chunk_id}"
    
    try:
        # Read chunk data
        df = read_chunk_data(spark, chunk_path)
        row_count = df.count()
        print(f"[CHUNK {chunk_id}] Rows read: {row_count:,}")

        # Train ALS model
        print(f"[CHUNK {chunk_id}] Training ALS model...")
        model = build_model()
        fitted_model = model.fit(df)
        print(f"[CHUNK {chunk_id}] Model trained successfully")

        # Generate more candidates than 4 so that some owned products can be removed
        # and the final result still keeps exactly 4 new recommendations per customer.
        print(f"[CHUNK {chunk_id}] Generating recommendations...")
        recommendations = get_recommendations(fitted_model, top_k=10)

        # Remove products already owned by the customer and then keep the top 4
        # based on the recommendation score.
        print(f"[CHUNK {chunk_id}] Filtering known items and keeping top 4 per customer...")
        recommendations = filter_known_items(recommendations, df)
        
        # Normalize scores to 0-1
        print(f"[CHUNK {chunk_id}] Normalizing scores...")
        recommendations = normalize_scores(recommendations)

        # Add chunk identifier
        recommendations_with_chunk = recommendations.withColumn("ChunkId", F.lit(chunk_id))
        
        # Save chunk output
        chunk_output_path = f"{output_base_path}/chunk_{chunk_id}"
        print(f"[CHUNK {chunk_id}] Saving recommendations to: {chunk_output_path}")
        (
            recommendations_with_chunk.repartition(50, "CustomerId")
            .write
            .mode("overwrite")
            .option("compression", "snappy")
            .parquet(chunk_output_path)
        )
        
        rec_count = recommendations_with_chunk.count()
        print(f"[CHUNK {chunk_id}] ✓ Saved {rec_count:,} recommendations")
        
        # Cleanup
        df.unpersist()
        
        chunk_end = datetime.now()
        chunk_duration = chunk_end - chunk_start
        print(f"[CHUNK {chunk_id}] ✓ Completed in {chunk_duration}")
        
        return recommendations_with_chunk
        
    except Exception as e:
        print(f"[CHUNK {chunk_id}] ✗ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def main():
    tmp_dir = r"G:\MLPROJECT\FULLDATATRAINING\tmp"
    base_chunk_path = r"G:\MLPROJECT\FULLDATATRAINING\ALS_TrainingData_10Chunks"
    output_base_path = r"G:\MLPROJECT\FULLDATATRAINING\ALS_Recommendations_AllChunks"
    final_merged_output = r"G:\MLPROJECT\FULLDATATRAINING\ALS_Recommendations_Merged_AllChunks"
    
    os.makedirs(output_base_path, exist_ok=True)
    os.makedirs(final_merged_output, exist_ok=True)

    overall_start = datetime.now()
    print(f"\n{'='*80}")
    print(f"Overall start time: {overall_start.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")

    spark = create_spark_session(tmp_dir)
    spark.sparkContext.setCheckpointDir(tmp_dir)

    # Process all chunks
    all_recommendations = []
    for chunk_id in range(10):
        print(f"{'='*80}")
        print(f"Processing chunk {chunk_id}...")
        print(f"{'='*80}")
        
        chunk_recs = process_single_chunk(spark, chunk_id, base_chunk_path, output_base_path)
        if chunk_recs is not None:
            all_recommendations.append(chunk_recs)

    # Merge all chunk recommendations
    print(f"\n{'='*80}")
    print("MERGE PHASE: Merging all chunk recommendations...")
    print(f"{'='*80}\n")
    
    if all_recommendations:
        merged_df = all_recommendations[0]
        for chunk_recs in all_recommendations[1:]:
            merged_df = merged_df.union(chunk_recs)
        
        print(f"Total recommendations before merge: {sum([rec.count() for rec in all_recommendations]):,}")
        total_merged = merged_df.count()
        print(f"Total merged recommendations: {total_merged:,}")
        
        # Save merged recommendations
        print(f"\nSaving merged recommendations to: {final_merged_output}")
        (
            merged_df.repartition(200, "CustomerId")
            .write
            .mode("overwrite")
            .option("compression", "snappy")
            .parquet(final_merged_output)
        )
        
        print(f"✓ Merged recommendations saved successfully!")
        
        # Validation: Check recommendations per customer
        print("\n[VALIDATION] Checking recommendations per customer:")
        recs_per_customer = merged_df.groupBy("CustomerId").count()
        recs_count_dist = recs_per_customer.groupBy("count").count()
        recs_count_dist.show(truncate=False)
        
        total_customers = recs_per_customer.count()
        customers_with_4 = recs_per_customer.filter(F.col("count") == 4).count()
        customers_with_less_than_4 = recs_per_customer.filter(F.col("count") < 4).count()
        
        print(f"\n[VALIDATION] Total unique customers: {total_customers:,}")
        print(f"[VALIDATION] Customers with exactly 4 recommendations: {customers_with_4:,}")
        print(f"[VALIDATION] Customers with less than 4: {customers_with_less_than_4:,}")
        
        print("\n[SAMPLE] Showing sample recommendations:")
        merged_df.orderBy("CustomerId", "Rank").show(30, truncate=False)
    else:
        print("✗ No recommendations generated!")

    overall_end = datetime.now()
    overall_duration = overall_end - overall_start
    
    print(f"\n{'='*80}")
    print(f"Overall end time: {overall_end.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total duration: {overall_duration}")
    print(f"{'='*80}\n")
    
    print(f"Individual chunk outputs: {output_base_path}")
    print(f"Merged output: {final_merged_output}")

    spark.stop()


if __name__ == "__main__":
    main()
