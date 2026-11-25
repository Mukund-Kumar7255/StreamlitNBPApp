from pyspark.sql import SparkSession
import os

spark_tmp_dir = r"G:\MLPROJECT\FULLDATATRAINING\tmp"
os.environ["SPARK_LOCAL_DIRS"] = spark_tmp_dir
os.environ["TMPDIR"] = spark_tmp_dir
os.environ["TEMP"] = spark_tmp_dir
os.environ["TMP"] = spark_tmp_dir
os.makedirs(os.environ["SPARK_LOCAL_DIRS"], exist_ok=True)

spark = SparkSession.builder \
	.appName("CountAllCustomerData") \
	.config("spark.driver.memory", "12g") \
	.config("spark.executor.memory", "12g") \
	.config("spark.driver.maxResultSize", "4g") \
	.config("spark.executor.cores", "4") \
	.config("spark.sql.shuffle.partitions", "200") \
	.config("spark.default.parallelism", "200") \
	.config("spark.local.dir", spark_tmp_dir) \
	.getOrCreate()

jdbc_url = (
	"jdbc:sqlserver://prodpowerbi;databaseName=UCP;"
	"integratedSecurity=true;encrypt=true;trustServerCertificate=true"
)
driver = "com.microsoft.sqlserver.jdbc.SQLServerDriver"

count_query = "(SELECT COUNT_BIG(*) AS total_count FROM dbo.allcustomerdata) AS row_count"

total_count = (
	spark.read.format("jdbc")
	.option("url", jdbc_url)
	.option("dbtable", count_query)
	.option("driver", driver)
	.load()
	.first()["total_count"]
)

print(f"Total rows in allcustomerdata: {total_count}")
spark.stop()
