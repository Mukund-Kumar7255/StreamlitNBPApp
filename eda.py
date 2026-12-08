from pyspark.sql import SparkSession

# ---------------------------------------------------------
# 1. Create Spark Session
# ---------------------------------------------------------
spark = (
    SparkSession.builder
    .appName("ParquetRowCountAndSample")
    .config("spark.driver.memory", "16g")
    .config("spark.executor.memory", "16g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ---------------------------------------------------------
# 2. Parquet Path
# ---------------------------------------------------------
parquet_path = r"G:\MLPROJECT\FULLDATATRAINING\CustomerDataWithBusinessRules_10k"


# ---------------------------------------------------------
# 3. Read Parquet
# ---------------------------------------------------------
print("\nReading Parquet data...")

df = spark.read.parquet(parquet_path)


# ---------------------------------------------------------
# 4. Display Schema
# ---------------------------------------------------------
print("\n========== SCHEMA ==========")

df.printSchema()


# ---------------------------------------------------------
# 5. Count Total Rows
# ---------------------------------------------------------
print("\nCounting total rows...")

total_rows = df.count()

print("\n========== TOTAL ROWS ==========")
print(f"Total rows: {total_rows:,}")


# ---------------------------------------------------------
# 6. Display 30 Sample Records
# ---------------------------------------------------------
print("\n========== 30 SAMPLE RECORDS ==========")

df.show(10, truncate=False)


# ---------------------------------------------------------
# 7. Display Column Names
# ---------------------------------------------------------
print("\n========== COLUMNS ==========")

print("Total columns:", len(df.columns))
print("Columns:", df.columns)


# ---------------------------------------------------------
# 8. Stop Spark
# ---------------------------------------------------------
spark.stop()