import argparse
import os

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

BASE_DIR = r"G:\MLPROJECT\FULLDATATRAINING"
DEFAULT_INPUT_PATH = os.path.join(BASE_DIR, "CustomerDataWithNBPRecommendations")
DEFAULT_OUTPUT_PATH = os.path.join(BASE_DIR, "CustomerDataWithFinalScore")
TMP_DIR = os.path.join(BASE_DIR, "tmp")

ALS_WEIGHT = 0.45
LIFT_WEIGHT = 0.30
SUPPORT_WEIGHT = 0.15
CONFIDENCE_WEIGHT = 0.10


def create_spark_session():
    os.environ["SPARK_LOCAL_DIRS"] = TMP_DIR
    os.environ["TMPDIR"] = TMP_DIR
    os.environ["TEMP"] = TMP_DIR
    os.makedirs(TMP_DIR, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("CalculateFinalWeightedRecommendationScore")
        .config("spark.driver.memory", "16g")
        .config("spark.executor.memory", "16g")
        .config("spark.driver.maxResultSize", "6g")
        .config("spark.sql.shuffle.partitions", "400")
        .config("spark.default.parallelism", "400")
        .config("spark.local.dir", TMP_DIR)
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def read_input(spark, input_path):
    data = spark.read.parquet(input_path)
    required = {
        "CustomerId",
        "RecommendedProductId",
        "Score",
        "Rank",
        "support",
        "confidence",
        "lift",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(
            f"Input parquet is missing columns: {sorted(missing)}. "
            f"Available columns: {data.columns}"
        )
    return data


def min_max_scale(column_name, partition_col="CustomerId"):
    window_spec = Window.partitionBy(partition_col)
    min_col = F.min(F.col(column_name)).over(window_spec)
    max_col = F.max(F.col(column_name)).over(window_spec)
    range_col = max_col - min_col

    return F.when(
        range_col == 0,
        F.lit(0.0),
    ).otherwise(
        (F.col(column_name) - min_col) / range_col
    )


def calculate_final_score(data):
    score_min_max = min_max_scale("Score")
    lift_min_max = min_max_scale("lift")
    support_min_max = min_max_scale("support")
    confidence_min_max = min_max_scale("confidence")

    return (
        data
        .withColumn("ALS_Score_Normalized", score_min_max)
        .withColumn("Lift_Normalized", lift_min_max)
        .withColumn("Support_Normalized", support_min_max)
        .withColumn("Confidence_Normalized", confidence_min_max)
        .withColumn(
            "FinalScore",
            (
                F.col("ALS_Score_Normalized") * F.lit(ALS_WEIGHT)
                + F.col("Lift_Normalized") * F.lit(LIFT_WEIGHT)
                + F.col("Support_Normalized") * F.lit(SUPPORT_WEIGHT)
                + F.col("Confidence_Normalized") * F.lit(CONFIDENCE_WEIGHT)
            )
            .cast("double"),
        )
    )


def rerank_recommendations(data):
    window = (
        Window.partitionBy("CustomerId")
        .orderBy(F.col("FinalScore").desc(), F.col("Score").desc(), F.col("RecommendedProductId").asc())
    )

    return (
        data.withColumn("OriginalRank", F.col("Rank"))
        .withColumn("FinalRank", F.row_number().over(window))
        .withColumn("Rank", F.col("FinalRank"))
        .orderBy("CustomerId", "Rank")
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    spark = create_spark_session()
    try:
        input_data = read_input(spark, args.input)

        scored_data = calculate_final_score(input_data)
        final_data = rerank_recommendations(scored_data)

        final_data.write.mode("overwrite").option("compression", "snappy").parquet(args.output)

        print(f"Input rows: {input_data.count():,}")
        print(f"Output rows: {final_data.count():,}")
        print(f"Weighted score output saved to: {args.output}")

        final_data.select(
            *input_data.columns,
            "ALS_Score_Normalized",
            "Lift_Normalized",
            "Support_Normalized",
            "Confidence_Normalized",
            "FinalScore",
            "OriginalRank",
        ).orderBy("CustomerId", "Rank").show(20, truncate=False)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
