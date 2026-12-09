from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip

builder = (
    SparkSession.builder.master("local[2]")
    .appName("gold_model")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
)
spark = configure_spark_with_delta_pip(builder).getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

silver = "data/lakehouse/silver"
gold = "data/lakehouse/gold"

patients = spark.read.format("delta").load(f"{silver}/patients")
providers = spark.read.format("delta").load(f"{silver}/providers")
encounters = spark.read.format("delta").load(f"{silver}/encounters")

dim_patient = (
    patients.select("patient_id", "gender", "age", "birth_year", "chronic_conditions")
    .withColumn("patient_key", F.row_number().over(Window.orderBy("patient_id")))
    .select("patient_key", "patient_id", "gender", "age", "birth_year", "chronic_conditions")
)

dim_provider = (
    providers.select("provider_id", "provider_name", "department")
    .withColumn("provider_key", F.row_number().over(Window.orderBy("provider_id")))
    .select("provider_key", "provider_id", "provider_name", "department")
)

diagnosis_rows = [
    ("I50.9", "Heart failure"),
    ("J44.1", "COPD with acute exacerbation"),
    ("E11.9", "Type 2 diabetes"),
    ("I10", "Essential hypertension"),
    ("N18.9", "Chronic kidney disease"),
    ("J18.9", "Pneumonia"),
    ("M16.9", "Osteoarthritis of hip"),
    ("K92.2", "Gastrointestinal hemorrhage"),
]
dim_diagnosis = (
    spark.createDataFrame(diagnosis_rows, ["icd_code", "diagnosis_name"])
    .withColumn("diagnosis_key", F.row_number().over(Window.orderBy("icd_code")))
    .select("diagnosis_key", "icd_code", "diagnosis_name")
)

bounds = encounters.agg(F.min("admit_date").alias("mn"), F.max("discharge_date").alias("mx")).first()
dim_date = (
    spark.sql(f"SELECT explode(sequence(to_date('{bounds['mn']}'), to_date('{bounds['mx']}'), interval 1 day)) AS date")
    .withColumn("date_key", F.date_format("date", "yyyyMMdd").cast("int"))
    .withColumn("year", F.year("date"))
    .withColumn("quarter", F.quarter("date"))
    .withColumn("month", F.month("date"))
    .withColumn("month_name", F.date_format("date", "MMMM"))
    .withColumn("day_of_week", F.date_format("date", "EEEE"))
    .select("date_key", "date", "year", "quarter", "month", "month_name", "day_of_week")
)

fact_encounters = (
    encounters
    .join(dim_patient.select("patient_id", "patient_key"), "patient_id")
    .join(dim_provider.select("provider_id", "provider_key"), "provider_id")
    .join(dim_diagnosis.select(F.col("icd_code").alias("primary_diagnosis"), "diagnosis_key"), "primary_diagnosis")
    .withColumn("admit_date_key", F.date_format("admit_date", "yyyyMMdd").cast("int"))
    .withColumn("discharge_date_key", F.date_format("discharge_date", "yyyyMMdd").cast("int"))
    .select(
        "encounter_id", "patient_key", "provider_key", "diagnosis_key",
        "admit_date_key", "discharge_date_key", "department",
        "length_of_stay", "total_cost", "cost_imputed", "readmitted_30d",
    )
)

assert fact_encounters.count() == encounters.count(), "rows lost in joins"
for key in ["patient_key", "provider_key", "diagnosis_key", "admit_date_key"]:
    assert fact_encounters.filter(F.col(key).isNull()).count() == 0, f"null {key}"

for name, df in [
    ("dim_patient", dim_patient),
    ("dim_provider", dim_provider),
    ("dim_diagnosis", dim_diagnosis),
    ("dim_date", dim_date),
    ("fact_encounters", fact_encounters),
]:
    df.write.format("delta").mode("overwrite").save(f"{gold}/{name}")
    print(name, df.count())

(
    fact_encounters.groupBy("department")
    .agg(
        F.count("*").alias("encounters"),
        F.round(F.avg("readmitted_30d") * 100, 1).alias("readmission_pct"),
        F.round(F.avg("total_cost"), 0).alias("avg_cost"),
    )
    .orderBy(F.desc("readmission_pct"))
    .show()
)

spark.stop()
