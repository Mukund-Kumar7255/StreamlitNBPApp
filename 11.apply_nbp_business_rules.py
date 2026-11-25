import argparse
import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BASE_DIR = r"G:\MLPROJECT\FULLDATATRAINING"
DEFAULT_INPUT_PATH = os.path.join(BASE_DIR, "ALS_Recommendation_Metrics")
DEFAULT_OUTPUT_PATH = os.path.join(BASE_DIR, "CustomerDataWithNBPRecommendations")
DEFAULT_SSA_PRODUCT_ID = 59
DEFAULT_SCSS_PRODUCT_ID = 53
DEFAULT_BJB_PRODUCT_ID = 66
TMP_DIR = os.path.join(BASE_DIR, "tmp")


def create_spark_session():
    os.environ["SPARK_LOCAL_DIRS"] = TMP_DIR
    os.environ["TMPDIR"] = TMP_DIR
    os.environ["TEMP"] = TMP_DIR
    os.makedirs(TMP_DIR, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("ApplyNBPBusinessRules")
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
        "ProductsOwned",
        "RecommendedProductId",
        "Rank",
        "Nominee1_Relation",
        "Nominee1_Age",
        "Age",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(
            f"Input parquet is missing columns: {sorted(missing)}. "
            f"Available columns: {data.columns}"
        )

    return data


def apply_rules(
    spark,
    input_path,
    output_path,
    ssa_product_id,
    scss_product_id,
    bjb_product_id,
):
    data = read_input(spark, input_path)

    # Build one business-rule record per customer without changing the input data.
    customer_rules = (
        data.select(
            "CustomerId",
            "ProductsOwned",
            "Nominee1_Relation",
            "Nominee1_Age",
            "Age",
        )
        .dropDuplicates(["CustomerId"])
        .withColumn(
            "OwnedProductIds",
            F.coalesce(
                F.transform(
                    "ProductsOwned",
                    lambda product_id: product_id.cast("long"),
                ),
                F.array().cast("array<long>"),
            ),
        )
        .withColumn(
            "NomineeRelationNormalized",
            F.lower(F.trim(F.col("Nominee1_Relation").cast("string"))),
        )
        .withColumn("NomineeAgeValue", F.col("Nominee1_Age").cast("double"))
        .withColumn("CustomerAgeValue", F.col("Age").cast("double"))
        .withColumn(
            "SSAEligible",
            F.coalesce(
                (
                    (F.col("NomineeRelationNormalized") == "daughter")
                    & (F.col("NomineeAgeValue") < 10)
                    & ~F.array_contains("OwnedProductIds", F.lit(ssa_product_id))
                ),
                F.lit(False),
            ),
        )
        .withColumn(
            "SCSSEligible",
            F.coalesce(
                (
                    (
                        (F.col("CustomerAgeValue") >= 55)
                        | (
                            (F.col("NomineeAgeValue") >= 55)
                            & F.col("NomineeRelationNormalized").isin("mother", "father")
                        )
                    )
                    & ~F.array_contains("OwnedProductIds", F.lit(scss_product_id))
                ),
                F.lit(False),
            ),
        )
        .withColumn(
            "BJBEligible",
            F.coalesce(
                (
                    (
                        (
                            (F.col("NomineeRelationNormalized") == "daughter")
                            & (F.col("NomineeAgeValue") > 9)
                            & (F.col("NomineeAgeValue") < 18)
                        )
                        |
                        (
                            # F.col("NomineeRelationNormalized").isin(
                            #     "son", "daughter", "child"
                            # )
                            (F.col("NomineeAgeValue") < 18)
                        )
                    )
                    & ~F.array_contains("OwnedProductIds", F.lit(bjb_product_id))
                ),
                F.lit(False),
            ),
        )
        .withColumn(
            "BusinessRuleProductId",
            F.when(F.col("SSAEligible"), F.lit(ssa_product_id))
             .when(F.col("SCSSEligible"), F.lit(scss_product_id))
             .when(F.col("BJBEligible"), F.lit(bjb_product_id)),
        )
        .select(
            "CustomerId",
            "SSAEligible",
            "SCSSEligible",
            "BJBEligible",
            "BusinessRuleProductId",
        )
    )

    replacement_type = data.schema["RecommendedProductId"].dataType
    rule_counts = customer_rules.select(
        F.sum(F.col("SSAEligible").cast("int")).alias("ssa_eligible"),
        F.sum(F.col("BJBEligible").cast("int")).alias("bjb_eligible"),
        F.sum(
            (F.col("BusinessRuleProductId") == F.lit(ssa_product_id)).cast("int")
        ).alias("ssa_matches"),
        F.sum(
            (F.col("BusinessRuleProductId") == F.lit(bjb_product_id)).cast("int")
        ).alias("bjb_matches"),
    ).first()
    print(f"SSA eligible customers: {rule_counts['ssa_eligible'] or 0:,}")
    print(f"BJB eligible customers: {rule_counts['bjb_eligible'] or 0:,}")
    print(f"SSA eligible customers: {rule_counts['ssa_matches'] or 0:,}")
    print(f"BJB eligible customers: {rule_counts['bjb_matches'] or 0:,}")

    output = (
        data.alias("input")
        .join(customer_rules.alias("rules"), on="CustomerId", how="left")
        .select(
            *[
                (
                    F.when(
                        (F.col("input.Rank").cast("int") == 1)
                        & F.col("rules.BusinessRuleProductId").isNotNull(),
                        F.col("rules.BusinessRuleProductId").cast(replacement_type),
                    )
                    .otherwise(F.col(f"input.{column_name}"))
                    .alias(column_name)
                    if column_name == "RecommendedProductId"
                    else F.col(f"input.{column_name}")
                )
                for column_name in data.columns
            ]
        )
    )

    output.write.mode("overwrite").option("compression", "snappy").parquet(output_path)
    print(f"NBP rank-one output saved to: {output_path}")
    print(f"SSA product ID: {ssa_product_id}")
    print(f"SCSS product ID: {scss_product_id}")
    print(f"BJB product ID: {bjb_product_id}")
    print(f"Customers written: {output.select('CustomerId').distinct().count():,}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--ssa-product-id", type=int, default=DEFAULT_SSA_PRODUCT_ID)
    parser.add_argument("--scss-product-id", type=int, default=DEFAULT_SCSS_PRODUCT_ID)
    parser.add_argument("--bjb-product-id", type=int, default=DEFAULT_BJB_PRODUCT_ID)
    args = parser.parse_args()

    spark = create_spark_session()
    try:
        apply_rules(
            spark,
            args.input,
            args.output,
            args.ssa_product_id,
            args.scss_product_id,
            args.bjb_product_id,
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
