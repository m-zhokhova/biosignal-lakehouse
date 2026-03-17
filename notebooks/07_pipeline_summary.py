# Databricks notebook source
# Cell 1 - Widgets
dbutils.widgets.removeAll()
dbutils.widgets.text("bronze_path", "dbfs:/biosignal/bronze")
dbutils.widgets.text("silver_path", "dbfs:/biosignal/silver")
dbutils.widgets.text("gold_path", "dbfs:/biosignal/gold")
dbutils.widgets.text("ml_path", "dbfs:/biosignal/ml")
dbutils.widgets.text("model_name", "biosignal_pam50_classifier")

BRONZE_PATH = dbutils.widgets.get("bronze_path")
SILVER_PATH = dbutils.widgets.get("silver_path")
GOLD_PATH = dbutils.widgets.get("gold_path")
ML_PATH = dbutils.widgets.get("ml_path")
MODEL_NAME = dbutils.widgets.get("model_name")

print("Widgets set ✅")

# COMMAND ----------

# Cell 2 - Load all layers
bronze_clinical = spark.read.format("delta").load(f"{BRONZE_PATH}/clinical")
bronze_expression = spark.read.format("delta").load(f"{BRONZE_PATH}/expression")
silver_df = spark.read.format("delta").load(f"{SILVER_PATH}/expression_clinical")
gold_df = spark.read.format("delta").load(f"{GOLD_PATH}/gene_expression_by_subtype")
predictions_log = spark.read.format("delta").load(f"{ML_PATH}/predictions_log")

print("All layers loaded ✅")

# COMMAND ----------

# Cell 3 - Compute summary stats
from pyspark.sql.functions import count, col, round as spark_round
from pyspark.sql.functions import current_timestamp
import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_registry_uri("databricks")
client = MlflowClient()

# Row counts
bronze_clinical_count = bronze_clinical.count()
bronze_expression_count = bronze_expression.count()
silver_count = silver_df.count()
gold_count = gold_df.count()
prediction_count = predictions_log.count()

# Model info
latest_version = client.get_latest_versions(MODEL_NAME)[0]
model_accuracy = predictions_log.filter(
    col("PAM50Call_RNAseq") == col("predicted_subtype")
).count() / prediction_count

# Delta table versions
silver_version = spark.sql(f"""
    DESCRIBE HISTORY delta.`{SILVER_PATH}/expression_clinical`
""").first()["version"]

print("Stats computed ✅")

# COMMAND ----------

# Cell 4 - Print summary report
from pyspark.sql.functions import count as spark_count

print("=" * 60)
print("        BIOSIGNAL LAKEHOUSE — PIPELINE SUMMARY")
print("=" * 60)

print(f"""
📦 BRONZE LAYER
   Clinical patients:  {bronze_clinical_count:,}
   Gene expression:    {bronze_expression_count:,} genes

🔵 SILVER LAYER
   Joined patients:    {silver_count:,}
   Feature columns:    {len(silver_df.columns)}
   Table version:      v{silver_version}

🟡 GOLD LAYER
   PAM50 subtypes:     {gold_count}
   Aggregated genes:   {len(gold_df.columns) - 1}

🤖 ML MODEL
   Model name:         {MODEL_NAME}
   Model version:      v{latest_version.version}
   Accuracy:           {model_accuracy:.4f}
   Predictions logged: {prediction_count:,}

📊 VISUALIZATIONS
   Saved to:           {GOLD_PATH}/plots/
""")

# Subtype breakdown
print("PAM50 SUBTYPE BREAKDOWN:")
silver_df.groupBy("PAM50Call_RNAseq") \
    .agg(spark_count("*").alias("patients")) \
    .orderBy("patients", ascending=False) \
    .show()

print("=" * 60)
print("   Pipeline completed successfully 🟢")
print("=" * 60)

# COMMAND ----------

# Cell 5 - Write summary to Delta for history tracking
from pyspark.sql.functions import current_timestamp, lit
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType, TimestampType

summary_data = [(
    bronze_clinical_count,
    bronze_expression_count,
    silver_count,
    gold_count,
    MODEL_NAME,
    str(latest_version.version),
    float(model_accuracy),
    prediction_count,
)]

summary_schema = StructType([
    StructField("bronze_clinical_count", IntegerType()),
    StructField("bronze_expression_count", IntegerType()),
    StructField("silver_count", IntegerType()),
    StructField("gold_count", IntegerType()),
    StructField("model_name", StringType()),
    StructField("model_version", StringType()),
    StructField("model_accuracy", DoubleType()),
    StructField("prediction_count", IntegerType()),
])

summary_df = spark.createDataFrame(summary_data, summary_schema) \
    .withColumn("run_timestamp", current_timestamp())

summary_df.write \
    .format("delta") \
    .mode("append") \
    .save(f"{ML_PATH}/pipeline_runs")

print(f"Pipeline run logged to {ML_PATH}/pipeline_runs ✅")
print("Every run appends a new row — full history tracked in Delta 📚")

# COMMAND ----------

