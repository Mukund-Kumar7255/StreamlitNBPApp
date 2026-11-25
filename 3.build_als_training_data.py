from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import os


# ============================================================
# 1. SPARK TEMP DIRECTORY
# ============================================================

spark_tmp_dir = r"G:\MLPROJECT\FULLDATATRAINING\tmp"

os.environ["SPARK_LOCAL_DIRS"] = spark_tmp_dir
os.environ["TMPDIR"] = spark_tmp_dir
os.environ["TEMP"] = spark_tmp_dir

os.makedirs(spark_tmp_dir, exist_ok=True)


# ============================================================
# 2. INPUT / OUTPUT PATH
# ============================================================

source_path = (
    r"G:\MLPROJECT\FULLDATATRAINING\FullCustomerDataWithUcp"
)

output_path = (
    r"G:\MLPROJECT\FULLDATATRAINING\ALS_TrainingData"
)


# ============================================================
# 3. ALS CONFIGURATION
# ============================================================

alpha = 30.0


# ============================================================
# 4. CREATE SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("BuildALSTrainingData_BinaryImplicit")
    .config("spark.driver.memory", "12g")
    .config("spark.executor.memory", "12g")
    .config("spark.driver.maxResultSize", "4g")
    .config("spark.executor.cores", "4")
    .config("spark.sql.shuffle.partitions", "200")
    .config("spark.default.parallelism", "200")
    .config("spark.local.dir", spark_tmp_dir)
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ============================================================
# 5. READ CUSTOMER UCP
# ============================================================

print("Reading customer products from Parquet...")

customer_data = spark.read.parquet(source_path)

print("Available columns:")
print(customer_data.columns)


# ============================================================
# 6. CHECK REQUIRED COLUMN
# ============================================================

required_columns = {"CustomerId"}

missing_columns = (
    required_columns - set(customer_data.columns)
)

if missing_columns:

    raise ValueError(
        f"Missing required column(s): "
        f"{sorted(missing_columns)}. "
        f"Available columns: "
        f"{customer_data.columns}"
    )


# ============================================================
# 7. CREATE CUSTOMER-PRODUCT INTERACTIONS
# ============================================================
#
# Preferred structure:
#
# CustomerId | ProductId
#
# Every observed customer-product interaction
# will receive Rating = 1.0
#

if "ProductPurchaseCounts" in customer_data.columns:

    print(
        "Using ProductPurchaseCounts..."
    )

    interactions = (

        customer_data

        .select(
            F.col("CustomerId")
            .cast("long")
            .alias("CustomerId"),

            F.explode(
                "ProductPurchaseCounts"
            ).alias("product")
        )

        .select(

            F.col("CustomerId"),

            F.col("product.itemId")
            .cast("long")
            .alias("ProductId")
        )
    )


elif "ProductsOwned" in customer_data.columns:

    print(
        "Using ProductsOwned..."
    )

    interactions = (

        customer_data

        .select(
            F.col("CustomerId")
            .cast("long")
            .alias("CustomerId"),

            F.explode(
                "ProductsOwned"
            )
            .alias("ProductIdRaw")
        )

        .withColumn(
            "ProductId",
            F.col("ProductIdRaw").cast("long")
        )

        .drop("ProductIdRaw")
    )


else:

    raise ValueError(
        "Parquet must contain either "
        "'ProductsOwned' or "
        "'ProductPurchaseCounts'."
    )


# ============================================================
# 8. REMOVE NULL VALUES
# ============================================================

interactions = (

    interactions

    .where(
        F.col("CustomerId").isNotNull()
        &
        F.col("ProductId").isNotNull()
    )
)


# ============================================================
# 9. REMOVE DUPLICATE CUSTOMER-PRODUCT PAIRS
# ============================================================
#
# If customer 1001 owns Product 10 multiple times,
# we keep only one interaction:
#
# 1001 | 10
#
# because this is binary implicit feedback.
#

interactions = (

    interactions

    .dropDuplicates(
        [
            "CustomerId",
            "ProductId"
        ]
    )
)


# ============================================================
# 10. ASSIGN RATING = 1.0
# ============================================================
#
# IMPORTANT:
#
# This is NOT a traditional 1-to-5 rating.
#
# With implicitPrefs=True:
#
# 1.0 = observed interaction / ownership
#
# ============================================================

print(
    "Assigning Rating = 1.0 "
    "to every observed customer-product interaction..."
)

training_data = (

    interactions

    .withColumn(
        "Rating",
        F.lit(1.0).cast("double")
    )

    .select(
        "CustomerId",
        "ProductId",
        "Rating"
    )
)


# ============================================================
# 11. SHOW SAMPLE
# ============================================================

print(
    "\nSample ALS training data:"
)

training_data.show(
    20,
    truncate=False
)


# ============================================================
# 12. COUNT INTERACTIONS
# ============================================================

print(
    "\nCounting total Customer-Product interactions..."
)

total_interactions = (
    training_data.count()
)

print(
    f"Total Customer-Product interactions: "
    f"{total_interactions}"
)


# ============================================================
# 13. CHECK RATING
# ============================================================

print(
    "\nRating statistics:"
)

training_data.select(
    F.min("Rating").alias("MinRating"),
    F.max("Rating").alias("MaxRating"),
    F.avg("Rating").alias("AverageRating"),
    F.count("*").alias("InteractionCount")
).show()


# ============================================================
# 14. WRITE PARQUET
# ============================================================

print(
    "\nWriting ALS training data to Parquet..."
)

(
    training_data

    .repartition(
        200,
        "CustomerId"
    )

    .write

    .mode("overwrite")

    .option(
        "compression",
        "snappy"
    )

    .parquet(
        output_path
    )
)


# ============================================================
# 15. FINAL MESSAGE
# ============================================================

print(
    "\n=============================================="
)

print(
    "ALS TRAINING DATA CREATED SUCCESSFULLY"
)

print(
    "=============================================="
)

print(
    f"Output path: {output_path}"
)

print(
    "Output columns:"
)

print(
    "CustomerId | ProductId | Rating"
)

print(
    "Rating value: 1.0"
)

print(
    "Interpretation: "
    "Observed customer-product interaction"
)

print(
    "ALS type: Implicit Feedback"
)

print(
    f"Recommended alpha: {alpha}"
)


# ============================================================
# 16. STOP SPARK
# ============================================================

spark.stop()