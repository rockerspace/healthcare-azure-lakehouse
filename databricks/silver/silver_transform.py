import os
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip

builder = (
    SparkSession.builder.master("local[2]")
    .appName("silver_transform")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
)
spark = configure_spark_with_delta_pip(builder).getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

bronze = "data/lakehouse/bronze"
silver = "data/lakehouse/silver"
salt = os.environ.get("PII_SALT", "dev-salt")

patients = spark.read.format("delta").load(f"{bronze}/patients")
digits = F.regexp_replace("phone", r"\D", "")
patients_s = (
    patients.dropDuplicates(["patient_id"])
    .withColumn("birth_date", F.to_date("birth_date"))
    .withColumn("chronic_conditions", F.col("chronic_conditions").cast("int"))
    .withColumn("gender", F.coalesce(F.col("gender"), F.lit("U")))
    .withColumn("ssn_hash", F.sha2(F.concat(F.col("ssn"), F.lit(salt)), 256))
    .withColumn("phone_masked", F.concat(F.lit("XXXXXX"), F.substring(digits, -4, 4)))
    .withColumn("birth_year", F.year("birth_date"))
    .withColumn("age", F.year(F.current_date()) - F.col("birth_year"))
    .drop("first_name", "last_name", "ssn", "phone", "address", "birth_date", "_source_file")
)

providers_s = (
    spark.read.format("delta").load(f"{bronze}/providers")
    .dropDuplicates(["provider_id"])
    .drop("_source_file")
)

enc = spark.read.format("delta").load(f"{bronze}/encounters")
dept_window = Window.partitionBy("department")
encounters_s = (
    enc.dropDuplicates(["encounter_id"])
    .withColumn("admit_date", F.to_date("admit_date"))
    .withColumn("discharge_date", F.to_date("discharge_date"))
    .withColumn("length_of_stay", F.col("length_of_stay").cast("int"))
    .withColumn("total_cost", F.col("total_cost").cast("double"))
    .withColumn("readmitted_30d", F.col("readmitted_30d").cast("int"))
    .withColumn("cost_imputed", F.col("total_cost").isNull())
    .withColumn("total_cost", F.coalesce(F.col("total_cost"), F.round(F.avg("total_cost").over(dept_window), 2)))
    .filter(F.col("discharge_date") >= F.col("admit_date"))
    .drop("_source_file")
)

assert patients_s.filter(F.col("patient_id").isNull()).count() == 0, "null patient_id"
assert encounters_s.count() == encounters_s.select("encounter_id").distinct().count(), "duplicate encounter_id"
assert encounters_s.filter(F.col("total_cost").isNull()).count() == 0, "null total_cost remains"
assert encounters_s.filter(F.col("length_of_stay") <= 0).count() == 0, "invalid length_of_stay"

patients_s.write.format("delta").mode("overwrite").save(f"{silver}/patients")
providers_s.write.format("delta").mode("overwrite").save(f"{silver}/providers")
encounters_s.write.format("delta").mode("overwrite").save(f"{silver}/encounters")

print("patients", patients_s.count())
print("providers", providers_s.count())
print("encounters", encounters_s.count())
print("cost imputed", encounters_s.filter("cost_imputed").count())
patients_s.select("patient_id", "ssn_hash", "phone_masked", "age", "gender").show(3, truncate=False)

spark.stop()
