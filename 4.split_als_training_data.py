from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import os


spark_tmp_dir = r"G:\MLPROJECT\FULLDATATRAINING\tmp"
source_path = r"G:\MLPROJECT\FULLDATATRAINING\ALS_TrainingData"
output_path = r"G:\MLPROJECT\FULLDATATRAINING\ALS_Training_Chunks"
number_of_chunks = 10

os.environ["SPARK_LOCAL_DIRS"] = spark_tmp_dir
os.environ["TMPDIR"] = spark_tmp_dir
os.environ["TEMP"] = spark_tmp_dir
os.makedirs(spark_tmp_dir, exist_ok=True)

spark = (
    SparkSession.builder
    .appName("SplitALSTrainingDataIntoChunks")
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

print("Reading full ALS training data...")
training_data = spark.read.parquet(source_path)

required_columns = {"CustomerId", "ProductId", "Rating"}
missing_columns = required_columns - set(training_data.columns)
if missing_columns:
    raise ValueError(
        f"Missing required column(s): {sorted(missing_columns)}. "
        f"Available columns: {training_data.columns}"
    )

print(f"Writing data into {number_of_chunks} chunks...")

# Partition by CustomerId so all products owned by one customer remain in
# the same ALS training chunk.
chunked_data = (
    training_data
    .dropDuplicates(["CustomerId", "ProductId"])
    .repartition(number_of_chunks, "CustomerId")
    .withColumn("chunk_id", F.spark_partition_id())
)

(
    chunked_data
    .write
    .mode("overwrite")
    .option("compression", "snappy")
    .partitionBy("chunk_id")
    .parquet(output_path)
)

print(f"Ten ALS chunks written to: {output_path}")
print("Chunk directories: chunk_id=0 through chunk_id=9")

spark.stop()
