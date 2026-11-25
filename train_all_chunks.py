"""
Train ALS model on each chunk individually using separate subprocesses.
Each chunk gets its own JVM to avoid SparkContext conflicts.
Then merge all results.
"""
import sys
from datetime import datetime
from pyspark.sql import SparkSession, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.ml.recommendation import ALS
from pyspark import StorageLevel
import os
import subprocess


# ============================================================================
# CHUNK PROCESSING FUNCTIONS
# ============================================================================

def create_chunk_spark_session(tmp_dir: str, chunk_id: int) -> SparkSession:
    """Create Spark session for processing a single chunk"""
    os.environ["SPARK_LOCAL_DIRS"] = tmp_dir
    os.environ["TMPDIR"] = tmp_dir
    os.environ["TEMP"] = tmp_dir
    os.makedirs(tmp_dir, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName(f"ALS_Chunk_{chunk_id}")
        .config("spark.driver.memory", "8g")
        .config("spark.executor.memory", "8g")
        .config("spark.driver.maxResultSize", "3g")
        .config("spark.executor.cores", "4")
        .config("spark.sql.shuffle.partitions", "100")
        .config("spark.default.parallelism", "100")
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


def read_chunk_data(spark: SparkSession, chunk_path: str) -> DataFrame:
    """Read and validate chunk data"""
    df = spark.read.parquet(chunk_path)

    required = {"CustomerId", "ProductId", "Rating"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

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
        .repartition(100, "userId")
        .persist(StorageLevel.DISK_ONLY)
    )


def build_model() -> ALS:
    """Build ALS recommendation model"""
    return ALS(
        userCol="userId",
        itemCol="itemId",
        ratingCol="rating",
        rank=12,
        maxIter=15,
        regParam=0.05,
        alpha=40.0,
        implicitPrefs=False,
        coldStartStrategy="drop",
        nonnegative=True,
        seed=42,
    )


def get_recommendations(model, top_k: int = 4) -> DataFrame:
    """Generate top-k recommendations per user"""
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


def filter_known_items(recommendations: DataFrame, training_df: DataFrame) -> DataFrame:
    """Remove products customer already owns and keep top 4 by score"""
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
    
    # Re-rank by score (not old rank) and keep top 4
    reranked = (
        filtered_recs
        .withColumn(
            "Rank",
            F.row_number().over(
                F.Window.partitionBy("CustomerId").orderBy(F.desc("Score"))
            )
        )
        .filter(F.col("Rank") <= 4)  # Keep only top 4 per customer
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
        return recommendations.withColumn("Score", F.lit(0.0))

    return recommendations.withColumn(
        "Score",
        ((F.col("Score") - F.lit(score_min)) / F.lit(score_max - score_min)).cast("float")
    )


def process_chunk(chunk_id: int, base_chunk_path: str, output_base_path: str, tmp_dir: str) -> bool:
    """Process a single chunk - returns True if successful"""
    chunk_start = datetime.now()
    print(f"\n[CHUNK {chunk_id}] Start time: {chunk_start.strftime('%Y-%m-%d %H:%M:%S')}")
    
    spark = None
    try:
        # Create isolated Spark session for this chunk
        spark = create_chunk_spark_session(tmp_dir, chunk_id)
        
        chunk_path = f"{base_chunk_path}/chunk_id={chunk_id}"
        
        # Read chunk data
        df = read_chunk_data(spark, chunk_path)
        row_count = df.count()
        print(f"[CHUNK {chunk_id}] Rows read: {row_count:,}")

        # Train ALS model
        print(f"[CHUNK {chunk_id}] Training ALS model...")
        model = build_model()
        fitted_model = model.fit(df)
        print(f"[CHUNK {chunk_id}] Model trained successfully")

        # Generate recommendations (request 20 to ensure 4+ remain after filtering)
        print(f"[CHUNK {chunk_id}] Generating recommendations...")
        recommendations = get_recommendations(fitted_model, top_k=20)
        
        # Filter out products user already owns
        print(f"[CHUNK {chunk_id}] Filtering known items...")
        recommendations = filter_known_items(recommendations, df)
        
        # Normalize scores to 0-1
        print(f"[CHUNK {chunk_id}] Normalizing scores...")
        recommendations = normalize_scores(recommendations)

        # Add chunk identifier
        recommendations_with_chunk = recommendations.withColumn(
            "ChunkId", F.lit(chunk_id)
        )
        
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
        
        rec_count = recommendations.count()
        print(f"[CHUNK {chunk_id}] Saved {rec_count:,} recommendations")
        
        # Cleanup
        df.unpersist()
        
        chunk_end = datetime.now()
        chunk_duration = chunk_end - chunk_start
        print(f"[CHUNK {chunk_id}] ✓ Completed successfully in {chunk_duration}")
        
        return True
        
    except Exception as e:
        print(f"[CHUNK {chunk_id}] ✗ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        # Always stop Spark to release JVM resources
        if spark is not None:
            try:
                spark.stop()
                print(f"[CHUNK {chunk_id}] Spark session stopped")
            except Exception as e:
                print(f"[CHUNK {chunk_id}] Warning stopping Spark: {e}")


# ============================================================================
# MERGE FUNCTIONS
# ============================================================================

def create_merge_spark_session(tmp_dir: str) -> SparkSession:
    """Create Spark session for merging recommendations only"""
    os.environ["SPARK_LOCAL_DIRS"] = tmp_dir
    os.environ["TMPDIR"] = tmp_dir
    os.environ["TEMP"] = tmp_dir
    os.makedirs(tmp_dir, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("ALS_Merge_Recommendations")
        .config("spark.driver.memory", "8g")
        .config("spark.executor.memory", "8g")
        .config("spark.driver.maxResultSize", "3g")
        .config("spark.executor.cores", "4")
        .config("spark.sql.shuffle.partitions", "100")
        .config("spark.default.parallelism", "100")
        .config("spark.local.dir", tmp_dir)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def main():
    tmp_dir = r"G:\MLPROJECT\FULLDATATRAINING\tmp"
    base_chunk_path = r"G:\MLPROJECT\FULLDATATRAINING\ALS_TrainingData_10Chunks"
    output_base_path = r"G:\MLPROJECT\FULLDATATRAINING\ALS_Recommendations_AllChunks"
    
    os.makedirs(output_base_path, exist_ok=True)

    overall_start = datetime.now()
    print(f"\n{'='*80}")
    print(f"Overall start time: {overall_start.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")

    # Process each chunk in its own subprocess (separate JVM)
    chunk_results = []
    
    for chunk_id in range(10):
        print(f"[LAUNCHER] Processing chunk {chunk_id}...")
        success = process_chunk(chunk_id, base_chunk_path, output_base_path, tmp_dir)
        chunk_results.append(success)

    # Merge all completed chunk recommendations
    print(f"\n{'='*80}")
    print("MERGE PHASE: Starting merge of all completed chunks...")
    print(f"{'='*80}\n")
    
    spark = None
    try:
        spark = create_merge_spark_session(tmp_dir)
        
        # Load all chunk outputs
        merged_recommendations = None
        successful_chunks = []
        
        for chunk_id in range(10):
            if chunk_results[chunk_id]:
                chunk_output_path = f"{output_base_path}/chunk_{chunk_id}"
                try:
                    df = spark.read.parquet(chunk_output_path)
                    if merged_recommendations is None:
                        merged_recommendations = df
                    else:
                        merged_recommendations = merged_recommendations.union(df)
                    successful_chunks.append(chunk_id)
                    print(f"[MERGE] ✓ Merged chunk {chunk_id}")
                except Exception as e:
                    print(f"[MERGE] ✗ Could not read chunk {chunk_id}: {e}")

        # Save merged recommendations
        if merged_recommendations is not None:
            output_path = f"{output_base_path}/all_chunks"
            print(f"\n[MERGE] Saving merged recommendations to: {output_path}")
            (
                merged_recommendations.repartition(200, "CustomerId")
                .write
                .mode("overwrite")
                .option("compression", "snappy")
                .parquet(output_path)
            )

            # Show sample
            total_recs = merged_recommendations.count()
            print(f"[MERGE] ✓ Total recommendations saved: {total_recs:,}\n")
            print("Sample of recommendations:")
            merged_recommendations.show(20, truncate=False)
        else:
            print("[MERGE] ✗ No successful chunks to merge!")
            
    except Exception as e:
        print(f"[MERGE] ✗ Error during merge: {str(e)}")
        import traceback
        traceback.print_exc()
        
    finally:
        if spark is not None:
            try:
                spark.stop()
            except Exception:
                pass

    overall_end = datetime.now()
    overall_duration = overall_end - overall_start
    
    print(f"\n{'='*80}")
    print(f"Overall end time: {overall_end.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total duration: {overall_duration}")
    print(f"{'='*80}\n")
    
    # Summary report
    successful = sum(chunk_results)
    print(f"SUMMARY REPORT:")
    print(f"  Total chunks: 10")
    print(f"  Successful: {successful}")
    print(f"  Failed: {10 - successful}\n")
    
    for chunk_id, success in enumerate(chunk_results):
        status = "✓" if success else "✗"
        print(f"    Chunk {chunk_id}: {status}")
    
    print()
    if successful == 10:
        print(f"✓ All chunks completed successfully!")
        print(f"✓ Recommendations saved to: {output_base_path}/all_chunks")
    else:
        print(f"⚠ Warning: Only {successful}/10 chunks completed successfully")
        if successful > 0:
            print(f"✓ Partial results saved to: {output_base_path}/all_chunks")


if __name__ == "__main__":
    main()
