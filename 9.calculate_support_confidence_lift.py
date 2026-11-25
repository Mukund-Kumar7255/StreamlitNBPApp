import argparse
import os

from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DecimalType


BASE_DIR = r"G:\MLPROJECT\FULLDATATRAINING"
DEFAULT_MERGED_DATA_PATH = os.path.join(BASE_DIR, "CustomerDataWithALSRecommendations")
DEFAULT_OUTPUT_PATH = os.path.join(BASE_DIR, "ALS_Recommendation_Metrics")
TMP_DIR = os.path.join(BASE_DIR, "tmp")


def create_spark_session():
    os.environ["SPARK_LOCAL_DIRS"] = TMP_DIR
    os.environ["TMPDIR"] = TMP_DIR
    os.environ["TEMP"] = TMP_DIR
    os.makedirs(TMP_DIR, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("ALSRecommendationSupportConfidenceLift")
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


def read_merged_data(spark, path):
    merged_data = spark.read.parquet(path)
    required = {"CustomerId", "ProductsOwned", "RecommendedProductId"}
    missing = required - set(merged_data.columns)
    if missing:
        raise ValueError(
            f"Merged data is missing columns {sorted(missing)}. "
            f"Available columns: {merged_data.columns}"
        )

    return (
        merged_data.withColumn("CustomerId", F.col("CustomerId").cast("long"))
        .withColumn("RecommendedProductId", F.col("RecommendedProductId").cast("long"))
        .withColumn("ProductsOwned", F.when(F.col("ProductsOwned").isNull(), F.array()).otherwise(F.col("ProductsOwned")))
    )


def calculate_metrics(spark, merged_data_path, output_path):
    merged_data = read_merged_data(spark, merged_data_path).persist(StorageLevel.DISK_ONLY)

    total_customers = merged_data.select("CustomerId").distinct().count()
    if total_customers == 0:
        raise ValueError("The evaluation dataset contains no customers.")

    customer_owned_products = (
        merged_data
        .select(
            "CustomerId",
            F.explode_outer("ProductsOwned").alias("ExistingProductId"),
        )
        .where(F.col("ExistingProductId").isNotNull())
        .withColumn("ExistingProductId", F.col("ExistingProductId").cast("long"))
        .dropDuplicates(["CustomerId", "ExistingProductId"])
        .persist(StorageLevel.DISK_ONLY)
    )

    recommended_products = (
        merged_data
        .select(
            "CustomerId",
            F.col("RecommendedProductId").alias("RecommendedProductId"),
        )
        .where(F.col("RecommendedProductId").isNotNull())
        .dropDuplicates(["CustomerId", "RecommendedProductId"])
        .persist(StorageLevel.DISK_ONLY)
    )

    existing_product_counts = (
        customer_owned_products.groupBy("ExistingProductId")
        .agg(F.countDistinct("CustomerId").alias("customers_with_existing_product"))
    )

    recommended_product_counts = (
        recommended_products.groupBy("RecommendedProductId")
        .agg(F.countDistinct("CustomerId").alias("customers_with_recommended_product"))
    )

    pair_customers = (
        customer_owned_products.alias("owned")
        .join(
            recommended_products.alias("recommended"),
            on="CustomerId",
            how="inner",
        )
        .select(
            F.col("owned.CustomerId").alias("CustomerId"),
            F.col("owned.ExistingProductId").alias("ExistingProductId"),
            F.col("recommended.RecommendedProductId").alias("RecommendedProductId"),
        )
        .where(F.col("ExistingProductId") != F.col("RecommendedProductId"))
        .dropDuplicates(["CustomerId", "ExistingProductId", "RecommendedProductId"])
    )

    pair_counts = (
        pair_customers.groupBy("ExistingProductId", "RecommendedProductId")
        .agg(F.countDistinct("CustomerId").alias("customers_with_both"))
    )

    pair_metrics = (
        pair_counts
        .join(existing_product_counts, on="ExistingProductId", how="left")
        .join(recommended_product_counts, on="RecommendedProductId", how="left")
        .withColumn(
            "support",
            F.col("customers_with_both") / F.lit(float(total_customers)),
        )
        .withColumn(
            "confidence",
            F.col("customers_with_both") / F.col("customers_with_existing_product"),
        )
        .withColumn(
            "recommended_product_support",
            F.col("customers_with_recommended_product") / F.lit(float(total_customers)),
        )
        .withColumn(
            "lift",
            F.when(
                F.col("recommended_product_support") > 0,
                F.col("confidence") / F.col("recommended_product_support"),
            ).otherwise(F.lit(None).cast("double")),
        )
        .withColumn("support", F.col("support").cast(DecimalType(30, 15)))
        .withColumn("confidence", F.col("confidence").cast(DecimalType(30, 15)))
        .withColumn("lift", F.col("lift").cast(DecimalType(30, 15)))
        .select(
            "ExistingProductId",
            "RecommendedProductId",
            "customers_with_both",
            "customers_with_existing_product",
            "customers_with_recommended_product",
            "recommended_product_support",
            "support",
            "confidence",
            "lift",
        )
    )

    recommendation_metrics = (
        pair_metrics
        .groupBy("RecommendedProductId")
        .agg(
            F.avg("support").alias("support"),
            F.avg("confidence").alias("confidence"),
            F.avg("lift").alias("lift"),
        )
        .withColumn(
            "support",
            F.when(F.col("support").isNull(), F.lit(0.0)).otherwise(F.col("support")),
        )
        .withColumn(
            "confidence",
            F.when(F.col("confidence").isNull(), F.lit(0.0)).otherwise(F.col("confidence")),
        )
        .withColumn(
            "lift",
            F.when(F.col("lift").isNull(), F.lit(0.0)).otherwise(F.col("lift")),
        )
    )

    final_output = (
        merged_data
        .join(
            recommendation_metrics,
            on="RecommendedProductId",
            how="left",
        )
        .select(
            *merged_data.columns,
            "support",
            "confidence",
            "lift",
        )
    )

    total_recommendations = recommended_products.count()
    output_count = final_output.count()

    os.makedirs(output_path, exist_ok=True)
    final_output.write.mode("overwrite").option("compression", "snappy").parquet(output_path)

    print(f"Evaluation customers: {total_customers:,}")
    print(f"Recommendations evaluated: {total_recommendations:,}")
    print(f"Rows written to output: {output_count:,}")
    print(f"Metrics saved to: {output_path}")

    recommended_products.unpersist()
    customer_owned_products.unpersist()
    merged_data.unpersist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged-data", default=DEFAULT_MERGED_DATA_PATH)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    spark = create_spark_session()
    try:
        calculate_metrics(spark, args.merged_data, args.output)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
