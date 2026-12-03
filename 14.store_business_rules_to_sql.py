import argparse
import os
import re
import uuid

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, MapType, StructType

BASE_DIR = r"G:\MLPROJECT\FULLDATATRAINING"
DEFAULT_SOURCE_PATH = os.path.join(BASE_DIR, "CustomerDataWithBusinessRules")
DEFAULT_TABLE = "dbo.RecommendedProd"
TMP_DIR = os.path.join(BASE_DIR, "tmp")
JDBC_URL = (
    "jdbc:sqlserver://prodpowerbi;databaseName=RecommendedProduct;"
    "integratedSecurity=true;encrypt=true;trustServerCertificate=true"
)
JDBC_DRIVER = "com.microsoft.sqlserver.jdbc.SQLServerDriver"
MERGE_KEY = ("CustomerId", "RecommendedProductId")


def create_spark_session():
    os.environ["SPARK_LOCAL_DIRS"] = TMP_DIR
    os.environ["TMPDIR"] = TMP_DIR
    os.environ["TEMP"] = TMP_DIR
    os.makedirs(TMP_DIR, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("StoreBusinessRulesToSQLServer")
        .config("spark.driver.memory", "16g")
        .config("spark.executor.memory", "16g")
        .config("spark.driver.maxResultSize", "6g")
        .config("spark.sql.shuffle.partitions", "96")
        .config("spark.local.dir", TMP_DIR)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def make_jdbc_compatible(data):
    columns = []
    for field in data.schema.fields:
        if isinstance(field.dataType, (ArrayType, MapType, StructType)):
            columns.append(F.to_json(F.col(field.name)).alias(field.name))
        else:
            columns.append(F.col(field.name))
    return data.select(*columns)


def sql_identifier(name):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"Unsafe SQL identifier: {name}")
    return f"[{name}]"


def qualified_table_name(table_name):
    parts = table_name.split(".", 1)
    if len(parts) == 1:
        parts.insert(0, "dbo")
    return ".".join(sql_identifier(part) for part in parts)


def table_exists(spark, table_name):
    schema_name, object_name = table_name.split(".", 1) if "." in table_name else (
        "dbo",
        table_name,
    )
    query = (
        "(SELECT 1 AS table_exists FROM INFORMATION_SCHEMA.TABLES "
        f"WHERE TABLE_SCHEMA = '{schema_name}' AND TABLE_NAME = '{object_name}') "
        "AS table_check"
    )
    return (
        spark.read.format("jdbc")
        .option("url", JDBC_URL)
        .option("dbtable", query)
        .option("driver", JDBC_DRIVER)
        .load()
        .limit(1)
        .count()
        > 0
    )


def align_to_target_table(spark, data, table_name):
    target_schema = (
        spark.read.format("jdbc")
        .option("url", JDBC_URL)
        .option("dbtable", f"(SELECT TOP 0 * FROM {table_name}) AS target_schema")
        .option("driver", JDBC_DRIVER)
        .load()
    )
    source_columns = set(data.columns)
    aligned = []
    for field in target_schema.schema.fields:
        if field.name in source_columns:
            aligned.append(F.col(field.name).cast(field.dataType).alias(field.name))
        else:
            aligned.append(F.lit(None).cast(field.dataType).alias(field.name))
    return data.select(*aligned)


def merge_to_sql(spark, data, table_name):
    staging_table = f"dbo.__business_rules_load_{uuid.uuid4().hex}"
    staging_identifier = qualified_table_name(staging_table)
    target_identifier = qualified_table_name(table_name)

    key_columns = set(MERGE_KEY)
    update_columns = [column for column in data.columns if column not in key_columns]
    all_columns = ", ".join(sql_identifier(column) for column in data.columns)
    source_columns = ", ".join(
        f"source.{sql_identifier(column)}" for column in data.columns
    )
    join_condition = " AND ".join(
        f"target.{sql_identifier(column)} = source.{sql_identifier(column)}"
        for column in MERGE_KEY
    )
    update_clause = ""
    if update_columns:
        assignments = ", ".join(
            f"target.{sql_identifier(column)} = source.{sql_identifier(column)}"
            for column in update_columns
        )
        update_clause = f"WHEN MATCHED THEN UPDATE SET {assignments}"

    try:
        (
            data.repartition(4)
            .write.format("jdbc")
            .option("url", JDBC_URL)
            .option("dbtable", staging_table)
            .option("driver", JDBC_DRIVER)
            .option("batchsize", "5000")
            .option("numPartitions", "4")
            .mode("overwrite")
            .save()
        )

        connection = spark._jvm.java.sql.DriverManager.getConnection(JDBC_URL)
        try:
            statement = connection.createStatement()
            try:
                statement.execute(
                    f"MERGE {target_identifier} AS target "
                    f"USING {staging_identifier} AS source "
                    f"ON {join_condition} "
                    f"{update_clause} "
                    f"WHEN NOT MATCHED BY TARGET THEN "
                    f"INSERT ({all_columns}) VALUES ({source_columns});"
                )
            finally:
                statement.close()
        finally:
            connection.close()
    finally:
        connection = spark._jvm.java.sql.DriverManager.getConnection(JDBC_URL)
        try:
            statement = connection.createStatement()
            try:
                statement.execute(f"DROP TABLE IF EXISTS {staging_identifier}")
            finally:
                statement.close()
        finally:
            connection.close()


def store_data(spark, source_path, table_name, row_limit=100_000):
    data = spark.read.parquet(source_path)
    missing_keys = set(MERGE_KEY) - set(data.columns)
    if missing_keys:
        raise ValueError(
            f"Input parquet is missing merge key columns: {sorted(missing_keys)}"
        )

    data = data.dropDuplicates(list(MERGE_KEY))
    if row_limit < 0:
        raise ValueError("Row limit must be zero or a positive integer.")
    if row_limit:
        data = data.orderBy(*MERGE_KEY).limit(row_limit)
        print(f"Storing at most {row_limit:,} unique recommendation rows")
    data = make_jdbc_compatible(data)

    if table_exists(spark, table_name):
        data = align_to_target_table(spark, data, table_name)
        merge_to_sql(spark, data, table_name)
        operation = "Upserted"
    else:
        (
            data.repartition(4)
            .write.format("jdbc")
            .option("url", JDBC_URL)
            .option("dbtable", table_name)
            .option("driver", JDBC_DRIVER)
            .option("batchsize", "5000")
            .option("numPartitions", "4")
            .mode("append")
            .save()
        )
        operation = "Inserted"

    rows = data.count()
    print(f"{operation} {rows:,} rows into {table_name}")


def main():
    parser = argparse.ArgumentParser(
        description="Upsert business-rule Parquet data into SQL Server."
    )
    parser.add_argument("--source", default=DEFAULT_SOURCE_PATH)
    parser.add_argument("--table", default=DEFAULT_TABLE)
    parser.add_argument(
        "--limit",
        type=int,
        default=100_000,
        help="Maximum unique recommendation rows to store; use 0 for all rows.",
    )
    args = parser.parse_args()

    spark = create_spark_session()
    try:
        store_data(spark, args.source, args.table, args.limit)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()