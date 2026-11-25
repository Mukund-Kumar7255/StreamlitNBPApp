import argparse
import os

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F


BASE_DIR = r"G:\MLPROJECT\FULLDATATRAINING"
CUSTOMER_DATA_PATH = os.path.join(BASE_DIR, "FullCustomerDataWithUcp")
RECOMMENDATIONS_PATH = os.path.join(BASE_DIR, "ALS_Recommendations_Merged")
OUTPUT_PATH = os.path.join(BASE_DIR, "CustomerDataWithALSRecommendations")
TMP_DIR = os.path.join(BASE_DIR, "tmp")


def create_spark_session():
    os.environ["SPARK_LOCAL_DIRS"] = TMP_DIR
    os.environ["TMPDIR"] = TMP_DIR
    os.environ["TEMP"] = TMP_DIR
    os.makedirs(TMP_DIR, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("MergeCustomerDataWithALSRecommendations")
        .config("spark.driver.memory", "16g")
        .config("spark.executor.memory", "16g")
        .config("spark.driver.maxResultSize", "6g")
        .config("spark.executor.cores", "8")
        .config("spark.sql.shuffle.partitions", "400")
        .config("spark.default.parallelism", "400")
        .config("spark.local.dir", TMP_DIR)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def merge_data(spark, customer_data_path, recommendations_path, output_path):
    customer_data = spark.read.parquet(customer_data_path)
    recommendations = spark.read.parquet(recommendations_path)

    if "CustomerId" not in customer_data.columns:
        raise ValueError(
            f"Customer data must contain CustomerId. Available columns: {customer_data.columns}"
        )
    if "CustomerId" not in recommendations.columns:
        raise ValueError(
            f"Recommendations must contain CustomerId. Available columns: {recommendations.columns}"
        )

    # Keep only one master row per customer. Otherwise, if the customer data repeats
    # once for each owned product, the left join will explode the recommendation rows.
    customer_data = (
        customer_data.withColumn("CustomerId", F.col("CustomerId").cast("long"))
        .dropDuplicates(["CustomerId"])
    )

    recommendations = recommendations.withColumn(
        "CustomerId", F.col("CustomerId").cast("long")
    )

    # Keep only the top 4 recommendation rows per customer.
    # This ensures a customer with multiple owned products still gets exactly 4 rows total.
    recommendations = (
        recommendations
        .dropDuplicates(["CustomerId", "RecommendedProductId"])
        .withColumn(
            "Rank",
            F.row_number().over(
                Window.partitionBy("CustomerId")
                .orderBy(F.desc("Score"), F.asc("RecommendedProductId"))
            ),
        )
        .filter(F.col("Rank") <= 4)
    )

    customer_columns = customer_data.columns
    recommendation_columns = [
        column_name
        for column_name in recommendations.columns
        if column_name != "CustomerId" and column_name not in customer_columns
    ]

    merged = (
        customer_data.alias("customer")
        .join(
            recommendations.select("CustomerId", *recommendation_columns).alias("recommendation"),
            on="CustomerId",
            how="left",
        )
        .select(
            "CustomerId",
            *[
                F.col(f"customer.{column_name}").alias(column_name)
                for column_name in customer_columns
                if column_name != "CustomerId"
            ],
            *[
                F.col(f"recommendation.{column_name}").alias(column_name)
                for column_name in recommendation_columns
            ],
        )
    )

    customer_count = customer_data.select("CustomerId").distinct().count()
    recommendation_count = recommendations.select("CustomerId").distinct().count()
    merged_count = merged.count()

    print(f"Customers in UCP data: {customer_count:,}")
    print(f"Distinct customers in recommendations: {recommendation_count:,}")
    print(f"Rows in merged output: {merged_count:,}")

    (
        merged.repartition(200, "CustomerId")
        .write
        .mode("overwrite")
        .option("compression", "snappy")
        .parquet(output_path)
    )

    print(f"Merged parquet saved to: {output_path}")
    print("Each customer keeps exactly 4 recommendation rows total.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--customer-data", default=CUSTOMER_DATA_PATH)
    parser.add_argument("--recommendations", default=RECOMMENDATIONS_PATH)
    parser.add_argument("--output", default=OUTPUT_PATH)
    args = parser.parse_args()

    spark = create_spark_session()
    try:
        merge_data(spark, args.customer_data, args.recommendations, args.output)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
