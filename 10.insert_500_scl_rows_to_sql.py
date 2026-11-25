import argparse
from datetime import datetime, timezone
import json
import os
import re

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, MapType, NumericType, StructType


BASE_DIR = r"G:\MLPROJECT\FULLDATATRAINING"
DEFAULT_SOURCE_PATH = os.path.join(BASE_DIR, "CustomerDataWithFinalScore")
# DEFAULT_SOURCE_PATH = os.path.join(BASE_DIR, "CustomerDataWithFinalScore")
DEFAULT_TABLE = "dbo.RecommendedProductsForUcp"
TMP_DIR = os.path.join(BASE_DIR, "tmp")
TRACKER_FILE = os.path.join(TMP_DIR, "batch_insert_tracker.json")
JDBC_URL = (
    "jdbc:sqlserver://prodpowerbi;databaseName=RecommendedProduct;"
    "integratedSecurity=true;encrypt=true;trustServerCertificate=true"
)
JDBC_DRIVER = "com.microsoft.sqlserver.jdbc.SQLServerDriver"


def create_spark_session():
    os.environ["SPARK_LOCAL_DIRS"] = TMP_DIR
    os.environ["TMPDIR"] = TMP_DIR
    os.environ["TEMP"] = TMP_DIR
    os.makedirs(TMP_DIR, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("Insert500SCLRowsToSQLServer")
        .config("spark.driver.memory", "72g")
        .config("spark.executor.memory", "72g")
        .config("spark.driver.memoryOverhead", "8g")
        .config("spark.executor.memoryOverhead", "8g")
        .config("spark.driver.maxResultSize", "8g")
        .config("spark.sql.shuffle.partitions", "96")
        .config("spark.local.dir", TMP_DIR)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def make_jdbc_compatible(df):
    """Convert Spark complex columns to JSON strings before JDBC writing."""
    selected_columns = []
    for field in df.schema.fields:
        if isinstance(field.dataType, (ArrayType, MapType, StructType)):
            selected_columns.append(F.to_json(F.col(field.name)).alias(field.name))
        else:
            selected_columns.append(F.col(field.name))
    return df.select(*selected_columns)


def sql_table_exists(spark, table_name):
    """Check whether the requested SQL Server table already exists."""
    if "." in table_name:
        schema_name, object_name = table_name.split(".", 1)
    else:
        schema_name, object_name = "dbo", table_name

    existence_query = (
        "(SELECT 1 AS table_exists "
        "FROM INFORMATION_SCHEMA.TABLES "
        f"WHERE TABLE_SCHEMA = '{schema_name}' "
        f"AND TABLE_NAME = '{object_name}') AS table_check"
    )

    return (
        spark.read.format("jdbc")
        .option("url", JDBC_URL)
        .option("dbtable", existence_query)
        .option("driver", JDBC_DRIVER)
        .load()
        .limit(1)
        .count()
        > 0
    )


def align_to_sql_table(spark, df, table_name):
    """Match source columns and order to the existing SQL Server table."""
    if not sql_table_exists(spark, table_name):
        print(
            f"Table {table_name} does not exist. "
            "Spark JDBC will create it from the source schema."
        )
        return df

    table_schema = (
        spark.read.format("jdbc")
        .option("url", JDBC_URL)
        .option("dbtable", f"(SELECT TOP 0 * FROM {table_name}) AS target_schema")
        .option("driver", JDBC_DRIVER)
        .load()
    )

    source_columns = set(df.columns)
    selected_columns = []
    missing_columns = []

    for field in table_schema.schema.fields:
        if field.name in source_columns:
            selected_columns.append(F.col(field.name).cast(field.dataType).alias(field.name))
        else:
            missing_columns.append(field.name)
            selected_columns.append(F.lit(None).cast(field.dataType).alias(field.name))

    if missing_columns:
        print(f"Missing source columns added as NULL: {missing_columns}")

    return df.select(*selected_columns)


def sql_identifier(identifier):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", identifier):
        raise ValueError(f"Unsafe SQL identifier: {identifier}")
    return f"[{identifier}]"


def qualified_sql_identifier(table_name):
    parts = table_name.split(".", 1)
    if len(parts) == 1:
        parts.insert(0, "dbo")
    return ".".join(sql_identifier(part) for part in parts)


def execute_sql(spark, statement):
    connection = spark._jvm.java.sql.DriverManager.getConnection(JDBC_URL)
    try:
        sql_statement = connection.createStatement()
        try:
            sql_statement.execute(statement)
        finally:
            sql_statement.close()
    finally:
        connection.close()


def merge_batch_into_sql(spark, batch_df, table_name, batch_id):
    staging_table = f"dbo.__recommendation_load_{os.getpid()}_{batch_id}"
    staging_identifier = qualified_sql_identifier(staging_table)
    target_identifier = qualified_sql_identifier(table_name)
    column_list = ", ".join(sql_identifier(column) for column in batch_df.columns)
    source_list = ", ".join(f"source.{sql_identifier(column)}" for column in batch_df.columns)

    try:
        batch_df.write.format("jdbc").option("url", JDBC_URL).option(
            "dbtable", staging_table
        ).option("driver", JDBC_DRIVER).option("batchsize", "10000").option(
            "numPartitions", "50"
        ).mode("overwrite").save()

        merge_statement = f"""
            MERGE {target_identifier} AS target
            USING {staging_identifier} AS source
              ON target.[CustomerId] = source.[CustomerId]
             AND target.[RecommendedProductId] = source.[RecommendedProductId]
             AND target.[Rank] = source.[Rank]
            WHEN NOT MATCHED BY TARGET THEN
              INSERT ({column_list}) VALUES ({source_list});
        """
        execute_sql(spark, merge_statement)
    finally:
        execute_sql(spark, f"DROP TABLE IF EXISTS {staging_identifier}")


def load_tracker():
    if not os.path.exists(TRACKER_FILE):
        return {"last_customer_id": None, "batch_id": 0, "batches": []}

    try:
        with open(TRACKER_FILE, "r", encoding="utf-8") as tracker_file:
            tracker = json.load(tracker_file)
            tracker.setdefault("batches", [])
            return tracker
    except json.JSONDecodeError:
        return {"last_customer_id": None, "batch_id": 0, "batches": []}


def save_tracker(
    last_customer_id,
    batch_id,
    batch_start_time,
    batch_end_time=None,
    status="RUNNING",
    rows_inserted=None,
):
    tracker = load_tracker()
    batch_records = tracker.setdefault("batches", [])
    current_batch = next(
        (record for record in batch_records if record["batch_id"] == batch_id),
        None,
    )
    if current_batch is None:
        current_batch = {"batch_id": batch_id}
        batch_records.append(current_batch)

    current_batch.update(
        {
            "start_time_utc": batch_start_time,
            "end_time_utc": batch_end_time,
            "status": status,
            "rows_inserted": rows_inserted,
        }
    )
    if batch_end_time is not None:
        start = datetime.fromisoformat(batch_start_time)
        end = datetime.fromisoformat(batch_end_time)
        current_batch["duration_seconds"] = (end - start).total_seconds()

    if status == "COMPLETED":
        tracker["last_customer_id"] = last_customer_id
        tracker["batch_id"] = batch_id

    os.makedirs(os.path.dirname(TRACKER_FILE), exist_ok=True)
    with open(TRACKER_FILE, "w", encoding="utf-8") as tracker_file:
        json.dump(tracker, tracker_file, indent=2)


def insert_rows(
    spark,
    source_path,
    table_name,
    batch_size=1000000,
    row_limit=None,
    order_columns=None,
    from_start=False,
):
    if not os.path.isdir(source_path):
        raise FileNotFoundError(
            f"Source parquet directory was not found: {source_path}\n"
            "Run 11.apply_nbp_business_rules.py or pass the correct path with --source."
        )

    source_df = spark.read.parquet(source_path)

    if "CustomerId" not in source_df.columns:
        raise ValueError("The parquet source must contain a CustomerId column for batch tracking.")

    customer_id_type = source_df.schema["CustomerId"].dataType
    if not isinstance(customer_id_type, NumericType):
        raise TypeError(
            "CustomerId must be numeric for efficient resumable range batching. "
            f"Found: {customer_id_type.simpleString()}"
        )

    required_columns = {"CustomerId"}
    if "RecommendedProductId" in source_df.columns:
        required_columns.add("RecommendedProductId")
    if "Rank" in source_df.columns:
        required_columns.add("Rank")

    missing_columns = required_columns - set(source_df.columns)
    if missing_columns:
        print(
            f"Warning: source parquet is missing optional columns: {sorted(missing_columns)}. "
            f"Proceeding with the available schema."
        )

    recommendation_key = ["CustomerId", "RecommendedProductId", "Rank"]
    if not set(recommendation_key).issubset(source_df.columns):
        raise ValueError(
            "The source parquet must contain CustomerId, RecommendedProductId, and Rank "
            "to prevent duplicate inserts."
        )
    source_df = source_df.dropDuplicates(recommendation_key)
    print(f"Using idempotent recommendation key: {recommendation_key}")

    tracker = load_tracker()
    if from_start:
        tracker = {"last_customer_id": None, "batch_id": 0, "batches": []}
        print("Starting from the beginning; saved tracker state is being ignored.")

    last_customer_id = tracker.get("last_customer_id")
    batch_id = int(tracker.get("batch_id", 0))

    print(f"Tracker state: last_customer_id={last_customer_id}, batch_id={batch_id}")

    if last_customer_id is not None:
        source_df = source_df.filter(F.col("CustomerId") > F.lit(last_customer_id))
        print(f"Resuming from CustomerId > {last_customer_id}")

    if row_limit is not None:
        source_df = source_df.limit(row_limit)
        print(f"Processing at most {row_limit:,} rows in this run")

    source_stats = source_df.agg(
        F.count(F.lit(1)).alias("row_count"),
        F.min("CustomerId").alias("min_customer_id"),
        F.max("CustomerId").alias("max_customer_id"),
    ).collect()[0]
    remaining_rows = source_stats["row_count"]
    min_customer_id = source_stats["min_customer_id"]
    max_customer_id = source_stats["max_customer_id"]

    if remaining_rows == 0:
        print("No more rows to insert. All data has been processed.")
        return

    planned_batches = (remaining_rows + batch_size - 1) // batch_size
    id_span = int(max_customer_id) - int(min_customer_id) + 1
    range_width = max(1, (id_span + planned_batches - 1) // planned_batches)
    table_exists = sql_table_exists(spark, table_name)
    prepared_df = align_to_sql_table(spark, make_jdbc_compatible(source_df), table_name)

    print(
        f"Processing {remaining_rows:,} rows in up to {planned_batches:,} CustomerId ranges "
        f"of approximately {range_width:,} IDs"
    )

    current_start = int(min_customer_id)
    processed_rows = 0
    while current_start <= int(max_customer_id) and processed_rows < remaining_rows:
        current_end = min(current_start + range_width, int(max_customer_id) + 1)
        batch_df = prepared_df.filter(
            (F.col("CustomerId") >= current_start)
            & (F.col("CustomerId") < current_end)
        )

        batch_stats = batch_df.agg(
            F.count(F.lit(1)).alias("batch_rows"),
            F.max("CustomerId").alias("last_customer_id"),
        ).collect()[0]
        rows_in_batch = batch_stats["batch_rows"]
        max_batch_customer_id = batch_stats["last_customer_id"]
        if rows_in_batch == 0:
            current_start = current_end
            continue

        current_batch_id = batch_id + 1
        batch_start_time = datetime.now(timezone.utc).isoformat()
        save_tracker(
            max_batch_customer_id,
            current_batch_id,
            batch_start_time,
            status="RUNNING",
            rows_inserted=rows_in_batch,
        )
        print(f"Writing batch {current_batch_id} with {rows_in_batch:,} rows to {table_name}")
        # (
        #     batch_df.repartition(4).write
        #     .format("jdbc")
        #     .option("url", JDBC_URL)
        #     .option("dbtable", table_name)
        #     .option("driver", JDBC_DRIVER)
        #     .option("batchsize", "1000")
        #     .option("numPartitions", "4")
        #     .mode("append")
        #     .save()
        # )

        if table_exists:
            merge_batch_into_sql(spark, batch_df.repartition(50), table_name, current_batch_id)
        else:
            batch_df.repartition(50).write.format("jdbc").option("url", JDBC_URL).option(
                "dbtable", table_name
            ).option("driver", JDBC_DRIVER).option("batchsize", "10000").option(
                "numPartitions", "50"
            ).mode("append").save()
            table_exists = True

        batch_end_time = datetime.now(timezone.utc).isoformat()
        batch_id = current_batch_id
        processed_rows += rows_in_batch
        save_tracker(
            max_batch_customer_id,
            batch_id,
            batch_start_time,
            batch_end_time,
            status="COMPLETED",
            rows_inserted=rows_in_batch,
        )
        print(
            f"Successfully inserted batch {batch_id}; "
            f"progress {processed_rows:,}/{remaining_rows:,} rows"
        )
        current_start = current_end

    print(f"Batch insert completed. Final tracker: {load_tracker()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=DEFAULT_SOURCE_PATH)
    parser.add_argument("--table", default=DEFAULT_TABLE)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000000,
        help="Number of rows to target per batch.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional row limit for this run. If omitted, all remaining rows are processed.",
    )
    parser.add_argument(
        "--from-start",
        action="store_true",
        help="Ignore the tracker and start inserting from the beginning of the parquet source.",
    )
    parser.add_argument(
        "--order-by",
        default="",
        help="Optional comma-separated parquet columns for ordering before insert.",
    )
    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero.")

    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be greater than zero.")

    order_columns = [
        column_name.strip()
        for column_name in args.order_by.split(",")
        if column_name.strip()
    ] if args.order_by else []

    spark = create_spark_session()
    try:
        insert_rows(
            spark,
            args.source,
            args.table,
            args.batch_size,
            args.limit,
            order_columns,
            args.from_start,
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
