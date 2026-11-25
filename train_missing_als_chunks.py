from datetime import datetime
import importlib.util
import os
import sys

from pyspark.sql import DataFrame, SparkSession


BASE_DIR = r"G:\MLPROJECT\FULLDATATRAINING"
TMP_DIR = os.path.join(BASE_DIR, "tmp")
TRAINING_DATA_PATH = os.path.join(BASE_DIR, "ALS_TrainingData_10Chunks")
RECOMMENDATIONS_PATH = os.path.join(BASE_DIR, "ALS_Recommendations")
MERGED_OUTPUT_PATH = os.path.join(BASE_DIR, "ALS_Recommendations_Merged")
SOURCE_SCRIPT = os.path.join(BASE_DIR, "7.train_als_first_chunk_with_timing.py")
DEFAULT_CHUNKS = (4, 8)
TOTAL_CHUNKS = 10


def load_training_functions():
    spec = importlib.util.spec_from_file_location("als_training", SOURCE_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load training script: {SOURCE_SCRIPT}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_chunk_ids():
    values = sys.argv[1:]
    if not values:
        return list(DEFAULT_CHUNKS)

    try:
        chunk_ids = sorted({int(value) for value in values})
    except ValueError as exc:
        raise ValueError("Chunk IDs must be integers, for example: 4 8") from exc

    invalid = [chunk_id for chunk_id in chunk_ids if chunk_id < 0 or chunk_id >= TOTAL_CHUNKS]
    if invalid:
        raise ValueError(f"Chunk IDs must be between 0 and {TOTAL_CHUNKS - 1}: {invalid}")

    return chunk_ids


def merge_available_chunks(spark: SparkSession, chunk_ids):
    available_paths = [
        os.path.join(RECOMMENDATIONS_PATH, f"chunk_{chunk_id}")
        for chunk_id in range(TOTAL_CHUNKS)
        if os.path.isdir(os.path.join(RECOMMENDATIONS_PATH, f"chunk_{chunk_id}"))
    ]

    if not available_paths:
        print("No chunk recommendation directories are available to merge.")
        return

    print(f"Merging {len(available_paths)} available chunk outputs...")
    merged_df = spark.read.parquet(*available_paths)
    merged_count = merged_df.count()
    print(f"Total recommendations in merged output: {merged_count:,}")

    (
        merged_df.repartition(200, "CustomerId")
        .write
        .mode("overwrite")
        .option("compression", "snappy")
        .parquet(MERGED_OUTPUT_PATH)
    )
    print(f"Merged parquet saved to: {MERGED_OUTPUT_PATH}")


def main():
    chunk_ids = parse_chunk_ids()
    training = load_training_functions()

    for chunk_id in chunk_ids:
        chunk_path = os.path.join(TRAINING_DATA_PATH, f"chunk_id={chunk_id}")
        if not os.path.isdir(chunk_path):
            raise FileNotFoundError(f"Training data for chunk {chunk_id} was not found: {chunk_path}")

    os.makedirs(RECOMMENDATIONS_PATH, exist_ok=True)
    os.makedirs(MERGED_OUTPUT_PATH, exist_ok=True)

    start_time = datetime.now()
    print(f"Training chunks: {chunk_ids}")
    print(f"Started: {start_time:%Y-%m-%d %H:%M:%S}")

    spark = training.create_spark_session(TMP_DIR)
    spark.sparkContext.setCheckpointDir(TMP_DIR)

    try:
        for chunk_id in chunk_ids:
            training.process_single_chunk(
                spark,
                chunk_id,
                TRAINING_DATA_PATH,
                RECOMMENDATIONS_PATH,
            )

        merge_available_chunks(spark, chunk_ids)
    finally:
        spark.stop()

    print(f"Finished: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"Chunk parquet outputs: {RECOMMENDATIONS_PATH}")


if __name__ == "__main__":
    main()
