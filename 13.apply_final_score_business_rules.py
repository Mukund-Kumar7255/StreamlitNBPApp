import argparse
import os

from pyspark.sql import SparkSession
from pyspark.sql import Window
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

BASE_DIR = r"G:\MLPROJECT\FULLDATATRAINING"
DEFAULT_INPUT_PATH = os.path.join(BASE_DIR, "CustomerDataWithFinalScore")
DEFAULT_OUTPUT_PATH = os.path.join(BASE_DIR, "CustomerDataWithBusinessRules")
TMP_DIR = os.path.join(BASE_DIR, "tmp")

PRODUCT_RANKS = {53: 1, 16: 2, 60: 3, 18: 4}
CHILD_NOMINEE_PRODUCT_RANKS = {59: 1, 39: 2, 41: 3, 18: 4}
MINOR_CUSTOMER_PRODUCT_RANKS = {66: 1, 39: 2, 41: 3, 60: 4}
PRODUCT_METRIC_COLUMNS = (
    "Score",
    "support",
    "confidence",
    "lift",
    "ALS_Score_Normalized",
    "Lift_Normalized",
    "Support_Normalized",
    "Confidence_Normalized",
    "FinalScore",
)
BALANCE_TIER_RANKS = [
    (lambda balance: balance < 50_000, {46: 1, 41: 2}),
    (lambda balance: (balance >= 50_000) & (balance < 200_000), {41: 1, 60: 2, 39: 3}),
    (lambda balance: (balance >= 200_000) & (balance <= 500_000), {60: 1, 18: 2, 39: 3, 16: 4}),
    (lambda balance: (balance > 500_000) & (balance <= 1_000_000), {60: 1, 18: 2, 16: 3}),
    (lambda balance: balance > 1_000_000, {60: 1, 18: 2, 16: 3}),
]
VERTICAL_345_CANDIDATES = {
    "P0_P25": [41, 60, 68, 69],
    "P25_P50": [41, 39, 68, 65],
    "P50_P75": [60, 18, 68, 69],
    "P75_P100": [39, 60, 65, 67],
}

def create_spark_session():
    os.environ["SPARK_LOCAL_DIRS"] = TMP_DIR
    os.environ["TMPDIR"] = TMP_DIR
    os.environ["TEMP"] = TMP_DIR
    os.makedirs(TMP_DIR, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("ApplyFinalScoreBusinessRules")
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


def apply_business_rules(data: DataFrame) -> DataFrame:
    required = {
        "CustomerId",
        "Age",
        "Nominee1_Age",
        "Nominee1_Relation",
        "SumAssuredAmount",
        "VerticalsOwned",
        "MailParcel_TotalAmount",
        "MailParcel_BaseAmount",
        "RecommendedProductId",
        "FinalRank",
        "Rank",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(
            f"Input parquet is missing columns: {sorted(missing)}. "
            f"Available columns: {data.columns}"
        )
    original_columns = data.columns
    age = F.col("Age").cast("double")
    nominee_age = F.col("Nominee1_Age").cast("double")
    nominee_relation = F.lower(F.trim(F.col("Nominee1_Relation").cast("string")))
    total_amount = F.col("MailParcel_TotalAmount").cast("double")
    base_amount = F.col("MailParcel_BaseAmount").cast("double")

    has_vertical_1_to_5 = F.coalesce(
        F.exists(
            F.col("VerticalsOwned"),
            lambda vertical_id: vertical_id.cast("int").isin(1, 2, 3, 4, 5),
        ),
        F.lit(False),
    )
    percentile_population = (
        data.filter(has_vertical_1_to_5)
        .groupBy("CustomerId")
        .agg(
            F.max(total_amount).alias("_PercentileTotalAmount"),
            F.max(base_amount).alias("_PercentileBaseAmount"),
        )
    )
    total_quantiles = percentile_population.approxQuantile(
        "_PercentileTotalAmount", [0.25, 0.50, 0.75], 0.01
    )
    base_quantiles = percentile_population.approxQuantile(
        "_PercentileBaseAmount", [0.25, 0.50, 0.75], 0.01
    )
    if len(total_quantiles) != 3 or len(base_quantiles) != 3:
        raise ValueError(
            "Cannot calculate vertical 3/4/5 amount percentiles: "
            "MailParcel_TotalAmount and MailParcel_BaseAmount must each contain "
            "non-null values for the vertical 3/4/5 customer population."
        )
    total_q25, total_q50, total_q75 = total_quantiles
    base_q25, base_q50, base_q75 = base_quantiles

    vertical_amounts = percentile_population.select(
        "CustomerId",
        F.when(F.col("_PercentileTotalAmount").isNull(), F.lit("UNKNOWN"))
        .when(F.col("_PercentileTotalAmount") <= 0, F.lit("NO_AMOUNT"))
        .when(F.col("_PercentileTotalAmount") <= total_q25, F.lit("P0_P25"))
        .when(F.col("_PercentileTotalAmount") <= total_q50, F.lit("P25_P50"))
        .when(F.col("_PercentileTotalAmount") <= total_q75, F.lit("P50_P75"))
        .otherwise(F.lit("P75_P100")).alias("_VerticalSegment"),
        F.when(F.col("_PercentileBaseAmount").isNull(), F.lit("UNKNOWN"))
        .when(F.col("_PercentileBaseAmount") <= 0, F.lit("NO_AMOUNT"))
        .when(F.col("_PercentileBaseAmount") <= base_q25, F.lit("P0_P25"))
        .when(F.col("_PercentileBaseAmount") <= base_q50, F.lit("P25_P50"))
        .when(F.col("_PercentileBaseAmount") <= base_q75, F.lit("P50_P75"))
        .otherwise(F.lit("P75_P100")).alias("_BaseSegment"),
    )
    data = data.join(vertical_amounts, on="CustomerId", how="left")

    child_nominee_rule = (nominee_age < 10) & (nominee_relation == "daughter")
    minor_customer_rule = (
        (age < 18)
        | (
            (nominee_age < 18)
            & (
                (nominee_relation == "son")
                | ((nominee_relation == "daughter") & (nominee_age > 9))
            )
        )
    )
    senior_rule = (age >= 55) | (
        (nominee_age >= 55) & nominee_relation.isin("mother", "father")
    )
    existing_rule_eligible = child_nominee_rule | minor_customer_rule | senior_rule
    ranked = data.withColumn(
        "_ExistingRuleEligible",
        F.coalesce(existing_rule_eligible, F.lit(False)),
    )
    ranked = ranked.withColumn(
        "_OriginalRecommendedProductId", F.col("RecommendedProductId")
    )
    ranked = ranked.withColumn("_ChildNomineeRule", F.coalesce(child_nominee_rule, F.lit(False)))
    ranked = ranked.withColumn("_MinorCustomerRule", F.coalesce(minor_customer_rule, F.lit(False)))
    ranked = ranked.withColumn("_SeniorRule", F.coalesce(senior_rule, F.lit(False)))
    customer_rank_window = (
        Window.partitionBy("CustomerId")
        .orderBy(
            F.col("FinalRank").asc_nulls_last(),
            F.col("RecommendedProductId").asc_nulls_last(),
        )
    )
    ranked = ranked.withColumn(
        "_BusinessRuleRowNumber", F.row_number().over(customer_rank_window)
    )
    other_rows_window = customer_rank_window
    vertical_candidate_array = F.lit(None).cast("array<long>")
    for segment, product_ids in VERTICAL_345_CANDIDATES.items():
        vertical_candidate_array = F.when(
            F.col("_VerticalSegment") == segment,
            F.array(*[F.lit(product_id).cast("long") for product_id in product_ids]),
        ).otherwise(vertical_candidate_array)
    ranked = ranked.withColumn("_VerticalCandidateProducts", vertical_candidate_array)
    vertical_rule_applies = (
        ~F.col("_ExistingRuleEligible")
        & F.col("_VerticalCandidateProducts").isNotNull()
    )
    ranked = ranked.withColumn(
        "_VerticalRuleEligible", F.coalesce(vertical_rule_applies, F.lit(False))
    )
    recommended_product_id = F.col("RecommendedProductId").cast("long")
    child_target_rank = F.lit(None).cast("int")
    for product_id, rank in CHILD_NOMINEE_PRODUCT_RANKS.items():
        child_target_rank = F.when(
            recommended_product_id == product_id,
            F.lit(rank),
        ).otherwise(child_target_rank)
    minor_customer_target_rank = F.lit(None).cast("int")
    for product_id, rank in MINOR_CUSTOMER_PRODUCT_RANKS.items():
        minor_customer_target_rank = F.when(
            recommended_product_id == product_id,
            F.lit(rank),
        ).otherwise(minor_customer_target_rank)
    existing_target_rank = (
        F.when(F.col("_MinorCustomerRule"), minor_customer_target_rank)
        .when(F.col("_ChildNomineeRule"), child_target_rank)
    )
    senior_rule_applies = (
        F.col("_SeniorRule")
        & ~F.col("_MinorCustomerRule")
        & ~F.col("_ChildNomineeRule")
    )
    child_nominee_product_id = F.lit(None).cast("long")
    for product_id, rank in CHILD_NOMINEE_PRODUCT_RANKS.items():
        child_nominee_product_id = F.when(
            F.col("_BusinessRuleRowNumber") == rank,
            F.lit(product_id),
        ).otherwise(child_nominee_product_id)
    senior_product_id = F.lit(None).cast("long")
    for product_id, rank in PRODUCT_RANKS.items():
        senior_product_id = F.when(
            F.col("_BusinessRuleRowNumber") == rank,
            F.lit(product_id),
        ).otherwise(senior_product_id)
    minor_customer_product_id = F.lit(None).cast("long")
    for product_id, rank in MINOR_CUSTOMER_PRODUCT_RANKS.items():
        minor_customer_product_id = F.when(
            F.col("_BusinessRuleRowNumber") == rank,
            F.lit(product_id),
        ).otherwise(minor_customer_product_id)
    non_target_rank = F.row_number().over(other_rows_window) + F.lit(4)
    balance = F.col("SumAssuredAmount").cast("double")
    balance_rule_eligible = (
        ~F.col("_SeniorRule")
        & ~F.col("_ChildNomineeRule")
        & ~F.col("_MinorCustomerRule")
        & ~F.col("_VerticalRuleEligible")
        & balance.isNotNull()
        & (balance >= 0)
    )
    balance_target_rank = F.lit(None).cast("int")
    for balance_condition, product_ranks in BALANCE_TIER_RANKS:
        condition = balance_condition(balance)
        for product_id, rank in product_ranks.items():
            balance_target_rank = F.when(
                condition & (recommended_product_id == product_id),
                F.lit(rank),
            ).otherwise(balance_target_rank)

    result = (
        ranked
        .withColumn(
            "RecommendedProductId",
            F.when(
                F.col("_ChildNomineeRule") & (F.col("_BusinessRuleRowNumber") <= 4),
                child_nominee_product_id.cast(
                    data.schema["RecommendedProductId"].dataType
                ),
            ).when(
                senior_rule_applies & (F.col("_BusinessRuleRowNumber") <= 4),
                senior_product_id.cast(data.schema["RecommendedProductId"].dataType),
            ).when(
                F.col("_MinorCustomerRule") & (F.col("_BusinessRuleRowNumber") <= 4),
                minor_customer_product_id.cast(
                    data.schema["RecommendedProductId"].dataType
                ),
            ).when(
                F.col("_VerticalRuleEligible")
                & (F.col("_BusinessRuleRowNumber") <= 4),
                F.element_at(
                    F.col("_VerticalCandidateProducts"),
                    F.col("_BusinessRuleRowNumber"),
                ).cast(data.schema["RecommendedProductId"].dataType),
            ).otherwise(F.col("RecommendedProductId")),
        )
        .withColumn(
            "_UpdatedRank",
            F.when(
                F.col("_ChildNomineeRule") & (F.col("_BusinessRuleRowNumber") <= 4),
                F.col("_BusinessRuleRowNumber"),
            ).when(
                senior_rule_applies & (F.col("_BusinessRuleRowNumber") <= 4),
                F.col("_BusinessRuleRowNumber"),
            ).when(
                F.col("_MinorCustomerRule")
                & (F.col("_BusinessRuleRowNumber") <= 4),
                F.col("_BusinessRuleRowNumber"),
            ).when(
                F.col("_VerticalRuleEligible")
                & (F.col("_BusinessRuleRowNumber") <= 4),
                F.col("_BusinessRuleRowNumber"),
            ).when(
                F.col("_ExistingRuleEligible") & existing_target_rank.isNotNull(),
                existing_target_rank,
            ).when(
                F.col("_ExistingRuleEligible"),
                non_target_rank,
            ).when(
                balance_rule_eligible & balance_target_rank.isNotNull(),
                balance_target_rank,
            ).otherwise(F.col("FinalRank")),
        )
        .withColumn(
            "FinalRank",
            F.when(
                F.col("_ExistingRuleEligible")
                | F.col("_VerticalRuleEligible")
                | balance_rule_eligible,
                F.col("_UpdatedRank"),
            ).otherwise(F.col("FinalRank")),
        )
        .withColumn(
            "Rank",
            F.when(
                F.col("_ExistingRuleEligible")
                | F.col("_VerticalRuleEligible")
                | balance_rule_eligible,
                F.col("_UpdatedRank"),
            ).otherwise(F.col("Rank")),
        )
        .withColumn(
            "_ProductChanged",
            (
                F.col("_ChildNomineeRule")
                | senior_rule_applies
                | F.col("_MinorCustomerRule")
                | F.col("_VerticalRuleEligible")
            )
            & (F.col("_BusinessRuleRowNumber") <= 4)
            & (
                F.col("_OriginalRecommendedProductId").cast("long")
                != F.col("RecommendedProductId").cast("long")
            ),
        )
        .select(
            *[
                F.when(F.col("_ProductChanged"), F.lit(None).cast(data.schema[column].dataType))
                .otherwise(F.col(column))
                .alias(column)
                if column in PRODUCT_METRIC_COLUMNS and column in data.columns
                else F.col(column)
                for column in data.columns
            ],
            "_ExistingRuleEligible",
            "_ChildNomineeRule",
            "_MinorCustomerRule",
            "_SeniorRule",
            "_BusinessRuleRowNumber",
            "_OriginalRecommendedProductId",
            "_UpdatedRank",
            "_ProductChanged",
            "_VerticalSegment",
            "_BaseSegment",
            "_VerticalCandidateProducts",
            "_VerticalRuleEligible",
        )
        .filter(~balance_rule_eligible | balance_target_rank.isNotNull())
        .drop(
            "_ExistingRuleEligible",
            "_ChildNomineeRule",
            "_MinorCustomerRule",
            "_SeniorRule",
            "_BusinessRuleRowNumber",
            "_OriginalRecommendedProductId",
            "_UpdatedRank",
            "_ProductChanged",
        )
    )
    return result.select(*original_columns)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum distinct customers to process; default 0 processes all customers and verticals.",
    )
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or a positive integer")

    spark = create_spark_session()
    try:
        input_data = spark.read.parquet(args.input)
        if args.limit:
            selected_customers = (
                input_data.select("CustomerId")
                .distinct()
                .limit(args.limit)
            )
            input_data = input_data.join(selected_customers, on="CustomerId", how="inner")
        final_data = apply_business_rules(input_data)
        final_data.write.mode("overwrite").option("compression", "snappy").parquet(
            args.output
        )

        print(f"Input rows processed: {input_data.count():,}")
        print(f"Output rows: {final_data.count():,}")
        print(f"Business-rule output saved to: {args.output}")
        final_data.show(20, truncate=False)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()