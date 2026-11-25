import argparse
import os

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

BASE_DIR = r"G:\MLPROJECT\FULLDATATRAINING"
DEFAULT_INPUT_PATH = os.path.join(BASE_DIR, "CustomerDataWithFinalScore")
DEFAULT_OUTPUT_PATH = os.path.join(BASE_DIR, "CustomerDataWithVertical345Candidates")
TMP_DIR = os.path.join(BASE_DIR, "tmp")
TOTAL_AMOUNT_COLUMN = "MailParcel_TotalAmount"
BASE_AMOUNT_COLUMN = "MailParcel_BaseAmount"
POSB_PRODUCT_CODES = {
    "RD": "41",
    "TD": "60",
    "PPF": "39",
    "NSC": "18",
    "SB": "46",
}
PLI_PRODUCT_CODES = {
    "SANTOSH": "68",
    "SURAKSHA": "69",
    "SUMANGAL": "65",
    "SUVIDHA": "67",
}
PRODUCT_CATEGORIES = {
    **{code: "POSB" for code in POSB_PRODUCT_CODES.values()},
    **{code: "PLI" for code in PLI_PRODUCT_CODES.values()},
}


def validate_product_codes():
    placeholders = [
        code
        for code in (*POSB_PRODUCT_CODES.values(), *PLI_PRODUCT_CODES.values())
        if not code or code.startswith("YOUR_")
    ]
    if placeholders:
        raise ValueError(
            "Replace the placeholder values in POSB_PRODUCT_CODES and "
            "PLI_PRODUCT_CODES with product master codes before running."
        )


def create_spark_session():
    os.environ["SPARK_LOCAL_DIRS"] = TMP_DIR
    os.environ["TMPDIR"] = TMP_DIR
    os.environ["TEMP"] = TMP_DIR
    os.makedirs(TMP_DIR, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("BuildVertical345Candidates")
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


def read_customer_amounts(
    spark: SparkSession, input_path: str, row_limit: int = 100_000
) -> DataFrame:
    data = spark.read.parquet(input_path)
    required = {
        "CustomerId",
        "VerticalsOwned",
        "ProductsOwned",
        TOTAL_AMOUNT_COLUMN,
        BASE_AMOUNT_COLUMN,
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(
            f"Input parquet is missing columns: {sorted(missing)}. "
            f"Available columns: {data.columns}"
        )

    has_target_vertical = F.exists(
        F.col("VerticalsOwned"),
        lambda vertical_id: vertical_id.cast("int").isin(3, 4, 5),
    )
    amount_rows = data.filter(F.coalesce(has_target_vertical, F.lit(False)))
    if row_limit:
        amount_rows = amount_rows.limit(row_limit)

    amount_rows = amount_rows.select(
            "CustomerId",
            F.coalesce(
                F.transform(
                    "ProductsOwned",
                    lambda product_id: product_id.cast("long"),
                ),
                F.array().cast("array<long>"),
            ).alias("_OwnedProductIds"),
            *[
                F.col(TOTAL_AMOUNT_COLUMN)
                .cast("double")
                .alias("mailparcel_total_amount"),
                F.col(BASE_AMOUNT_COLUMN)
                .cast("double")
                .alias("mailparcel_base_amount"),
            ],
        )

    return amount_rows.groupBy("CustomerId").agg(
        F.max("mailparcel_total_amount").alias("mailparcel_total_amount"),
        F.max("mailparcel_base_amount").alias("mailparcel_base_amount"),
        F.array_distinct(
            F.flatten(F.collect_list("_OwnedProductIds"))
        ).alias("_OwnedProductIds"),
    )


def calculate_quantiles(data: DataFrame, column_name: str):
    quantiles = data.approxQuantile(column_name, [0.25, 0.50, 0.75], 0.01)
    if len(quantiles) != 3:
        raise ValueError(
            f"Cannot calculate P25/P50/P75 for {column_name}: "
            "the vertical 3/4/5 input has no non-null values for this amount column."
        )
    return quantiles


def add_amount_segment(data, amount_column, prefix, q25, q50, q75):
    return data.withColumn(
        f"{prefix}_segment",
        F.when(F.col(amount_column).isNull(), F.lit("UNKNOWN"))
        .when(F.col(amount_column) <= 0, F.lit("NO_AMOUNT"))
        .when(F.col(amount_column) <= q25, F.lit("P0_P25"))
        .when(F.col(amount_column) <= q50, F.lit("P25_P50"))
        .when(F.col(amount_column) <= q75, F.lit("P50_P75"))
        .otherwise(F.lit("P75_P100")),
    )


def build_recommendation_candidates(customer_amounts: DataFrame) -> DataFrame:
    total_q25, total_q50, total_q75 = calculate_quantiles(
        customer_amounts, "mailparcel_total_amount"
    )
    base_q25, base_q50, base_q75 = calculate_quantiles(
        customer_amounts, "mailparcel_base_amount"
    )

    print("Total amount percentiles:")
    print(f"P25: {total_q25}")
    print(f"P50: {total_q50}")
    print(f"P75: {total_q75}")
    print("Base amount percentiles:")
    print(f"P25: {base_q25}")
    print(f"P50: {base_q50}")
    print(f"P75: {base_q75}")

    segmented = add_amount_segment(
        customer_amounts,
        "mailparcel_total_amount",
        "total",
        total_q25,
        total_q50,
        total_q75,
    )
    segmented = add_amount_segment(
        segmented,
        "mailparcel_base_amount",
        "base",
        base_q25,
        base_q50,
        base_q75,
    ).withColumn("recommendation_segment", F.col("total_segment"))

    product_catalog = customer_amounts.sparkSession.createDataFrame(
        [
            (int(product_code), category)
            for product_code, category in PRODUCT_CATEGORIES.items()
        ],
        ["RecommendedProductId", "ProductCategory"],
    )
    percentile_segments = ("P0_P25", "P25_P50", "P50_P75", "P75_P100")
    segment_sizes = (
        segmented.filter(F.col("recommendation_segment").isin(*percentile_segments))
        .groupBy("recommendation_segment")
        .agg(F.countDistinct("CustomerId").alias("CustomersInSegment"))
    )
    product_frequency = (
        segmented.select(
            "CustomerId",
            "recommendation_segment",
            F.explode("_OwnedProductIds").alias("RecommendedProductId"),
        )
        .filter(
            F.col("RecommendedProductId").isin(
                *[int(product_code) for product_code in PRODUCT_CATEGORIES]
            )
        )
        .groupBy("recommendation_segment", "RecommendedProductId")
        .agg(F.countDistinct("CustomerId").alias("CustomersOwningProduct"))
    )
    product_frequency = (
        segment_sizes.crossJoin(product_catalog)
        .join(
            product_frequency,
            on=["recommendation_segment", "RecommendedProductId"],
            how="left",
        )
        .fillna({"CustomersOwningProduct": 0})
        .withColumn(
            "OwnershipRate",
            F.col("CustomersOwningProduct") / F.col("CustomersInSegment"),
        )
    )

    product_rank_window = Window.partitionBy(
        "recommendation_segment", "ProductCategory"
    ).orderBy(
        F.col("CustomersOwningProduct").desc(),
        F.col("RecommendedProductId").asc(),
    )
    selected_products = (
        product_frequency.withColumn(
            "_CategoryRank", F.row_number().over(product_rank_window)
        )
        .filter(F.col("_CategoryRank") <= 2)
        .withColumn(
            "Rank",
            F.when(F.col("ProductCategory") == "POSB", F.col("_CategoryRank"))
            .otherwise(F.col("_CategoryRank") + F.lit(2)),
        )
    )
    selected_products = selected_products.withColumn(
        "_Candidate",
        F.struct(
            F.col("Rank"),
            F.col("RecommendedProductId"),
            F.col("ProductCategory"),
        ),
    )
    recommendations_by_segment = selected_products.groupBy(
        "recommendation_segment"
    ).agg(F.sort_array(F.collect_list("_Candidate")).alias("_SelectedCandidates"))

    candidate_rows = (
        segmented.join(recommendations_by_segment, on="recommendation_segment", how="left")
        .select(
            "CustomerId",
            "_OwnedProductIds",
            "mailparcel_total_amount",
            "mailparcel_base_amount",
            "total_segment",
            "base_segment",
            "recommendation_segment",
            F.explode_outer("_SelectedCandidates").alias("_Candidate"),
        )
        .select(
            "CustomerId",
            "_OwnedProductIds",
            "mailparcel_total_amount",
            "mailparcel_base_amount",
            "total_segment",
            "base_segment",
            "recommendation_segment",
            F.col("_Candidate.RecommendedProductId").alias("RecommendedProductId"),
            F.col("_Candidate.ProductCategory").alias("ProductCategory"),
            F.col("_Candidate.Rank").alias("Rank"),
        )
        .withColumn("FinalRank", F.col("Rank"))
        .withColumn(
            "OwnsRecommendedProduct",
            F.array_contains(
                F.col("_OwnedProductIds"),
                F.col("RecommendedProductId").cast("long"),
            ),
        )
    )

    return (
        candidate_rows.join(
            product_frequency,
            on=["recommendation_segment", "RecommendedProductId", "ProductCategory"],
            how="left",
        )
        .drop("_OwnedProductIds", "OwnsRecommendedProduct", "_Candidate")
    )


def main():
    parser = argparse.ArgumentParser(
        description="Create vertical 3/4/5 amount segments and product candidates."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--limit",
        type=int,
        default=100_000,
        help="Maximum vertical 3/4/5 source rows; use 0 for all matching rows.",
    )
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or a positive integer")
    validate_product_codes()

    spark = create_spark_session()
    try:
        customer_amounts = read_customer_amounts(spark, args.input, args.limit)
        candidates = build_recommendation_candidates(customer_amounts)

        print("Recommendation segment distribution:")
        candidates.groupBy("recommendation_segment").count().orderBy(
            "recommendation_segment"
        ).show(truncate=False)
        print("Product ownership frequency and rate by segment:")
        candidates.select(
            "recommendation_segment",
            "Rank",
            "RecommendedProductId",
            "ProductCategory",
            "CustomersInSegment",
            "CustomersOwningProduct",
            "OwnershipRate",
        ).dropDuplicates(
            ["recommendation_segment", "RecommendedProductId", "ProductCategory"]
        ).orderBy(
            "recommendation_segment", "Rank"
        ).show(100, truncate=False)

        candidates.write.mode("overwrite").option("compression", "snappy").parquet(
            args.output
        )
        print(f"Customer-product recommendation rows written: {candidates.count():,}")
        print(f"Vertical 3/4/5 recommendations saved to: {args.output}")
        candidates.show(20, truncate=False)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()