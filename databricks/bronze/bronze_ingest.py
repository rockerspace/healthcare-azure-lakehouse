from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip

builder = (
    SparkSession.builder.master("local[2]")
    .appName("bronze_ingest")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
)
spark = configure_spark_with_delta_pip(builder).getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

raw_path = "data/raw"
bronze_path = "data/lakehouse/bronze"

for table in ["patients", "providers", "encounters"]:
    df = (
        spark.read.option("header", True)
        .csv(f"{raw_path}/{table}.csv")
        .withColumn("_ingested_at", F.current_timestamp())
        .withColumn("_source_file", F.lit(f"{table}.csv"))
    )
    df.write.format("delta").mode("overwrite").save(f"{bronze_path}/{table}")
    print(table, df.count())

spark.stop()
