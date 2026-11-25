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
os.environ["TMP"] = spark_tmp_dir

os.makedirs(spark_tmp_dir, exist_ok=True)


# ============================================================
# 2. CREATE SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("AllCustomerData_CustomerLevel_Parquet")

    .config("spark.driver.memory", "12g")
    .config("spark.executor.memory", "12g")
    .config("spark.driver.maxResultSize", "4g")

    .config("spark.executor.cores", "4")

    .config("spark.sql.shuffle.partitions", "200")
    .config("spark.default.parallelism", "200")

    .config("spark.local.dir", spark_tmp_dir)

    .config(
        "spark.serializer",
        "org.apache.spark.serializer.KryoSerializer"
    )

    .config(
        "spark.sql.adaptive.enabled",
        "true"
    )

    .config(
        "spark.sql.adaptive.coalescePartitions.enabled",
        "true"
    )

    .config(
        "spark.sql.adaptive.skewJoin.enabled",
        "true"
    )

    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ============================================================
# 3. SQL SERVER CONNECTION
# ============================================================

jdbc_url = (
    "jdbc:sqlserver://prodpowerbi;"
    "databaseName=UCP;"
    "integratedSecurity=true;"
    "encrypt=true;"
    "trustServerCertificate=true"
)

driver = "com.microsoft.sqlserver.jdbc.SQLServerDriver"


# ============================================================
# 4. READ ALLCUSTOMERDATA
# ============================================================

print("Reading AllCustomerData...")

df = (
    spark.read
    .format("jdbc")
    .option("url", jdbc_url)
    .option("dbtable", "dbo.AllCustomerData")
    .option("driver", driver)
    .option("fetchsize", "10000")
    .load()
)

print("Data loaded successfully.")


# ============================================================
# 5. GET ALL COLUMNS DYNAMICALLY
# ============================================================

all_columns = df.columns

print("\nColumns found in AllCustomerData:")
for col_name in all_columns:
    print(col_name)

print(f"\nTotal columns: {len(all_columns)}")


# ============================================================
# 6. CHECK CUSTOMER ID
# ============================================================

if "CustomerId" not in all_columns:
    raise Exception(
        "CustomerId column does not exist in AllCustomerData"
    )


# ============================================================
# 7. BUILD AGGREGATION DYNAMICALLY
# ============================================================

aggregation_expressions = []


for column_name in all_columns:

    # --------------------------------------------------------
    # CustomerId
    # --------------------------------------------------------

    if column_name == "CustomerId":
        continue


    # --------------------------------------------------------
    # ProductId
    #
    # Multiple products for one customer become an array.
    # --------------------------------------------------------

    elif column_name == "ProductId":

        aggregation_expressions.append(
            F.sort_array(
                F.collect_set(F.col(column_name))
            ).alias("ProductsOwned")
        )


    # --------------------------------------------------------
    # VerticalId
    #
    # Multiple verticals for one customer become an array.
    # --------------------------------------------------------

    elif column_name == "VerticalId":

        aggregation_expressions.append(
            F.sort_array(
                F.collect_set(F.col(column_name))
            ).alias("VerticalsOwned")
        )


    # --------------------------------------------------------
    # All remaining columns
    #
    # Keep one representative non-null value.
    # --------------------------------------------------------

    else:

        aggregation_expressions.append(
            F.first(
                F.col(column_name),
                ignorenulls=True
            ).alias(column_name)
        )


# ============================================================
# 8. GROUP BY CUSTOMER
# ============================================================

print("\nCreating one row per CustomerId...")

customer_df = (
    df
    .groupBy("CustomerId")
    .agg(*aggregation_expressions)
)


# ============================================================
# 9. ADD NUMBER OF PRODUCTS
# ============================================================

customer_df = customer_df.withColumn(
    "NumberOfProducts",
    F.size(F.col("ProductsOwned"))
)


# ============================================================
# 10. ADD NUMBER OF VERTICALS
# ============================================================

customer_df = customer_df.withColumn(
    "NumberOfVerticals",
    F.size(F.col("VerticalsOwned"))
)


# ============================================================
# 11. PUT CUSTOMERID FIRST
# ============================================================

remaining_columns = [
    c for c in customer_df.columns
    if c != "CustomerId"
]

customer_df = customer_df.select(
    "CustomerId",
    *remaining_columns
)


# ============================================================
# 12. PRINT FINAL SCHEMA
# ============================================================

print("\n==============================================")
print("FINAL SCHEMA")
print("==============================================")

customer_df.printSchema()


# ============================================================
# 13. SHOW SAMPLE
# ============================================================

print("\nSample customer-level records:")

customer_df.show(
    10,
    truncate=False
)


# ============================================================
# 14. COUNT UNIQUE CUSTOMERS
# ============================================================

print("\nCounting final customer-level records...")

final_count = customer_df.count()

print(
    f"Final number of customer rows: {final_count}"
)


# ============================================================
# 15. SAVE TO PARQUET
# ============================================================

output_path = (
    r"G:\MLPROJECT\FULLDATATRAINING\FullCustomerDataWithUcp"
)

print("\nSaving Parquet...")

(
    customer_df
    .repartition(200)
    .write
    .mode("overwrite")
    .option("compression", "snappy")
    .parquet(output_path)
)


# ============================================================
# 16. COMPLETED
# ============================================================

print("\n==============================================")
print("PARQUET CREATION COMPLETED")
print("==============================================")

print(f"Output: {output_path}")
print(f"Customers: {final_count}")
print(f"Columns: {len(customer_df.columns)}")


# ============================================================
# 17. STOP SPARK
# ============================================================

spark.stop()