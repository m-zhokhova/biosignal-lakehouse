# Databricks notebook source
# Cell 1 - Widgets
dbutils.widgets.removeAll()
dbutils.widgets.text("model_name", "biosignal_pam50_classifier")
dbutils.widgets.text("silver_path", "dbfs:/biosignal/silver")
dbutils.widgets.text("ml_path", "dbfs:/biosignal/ml")

MODEL_NAME = dbutils.widgets.get("model_name")
SILVER_PATH = dbutils.widgets.get("silver_path")
ML_PATH = dbutils.widgets.get("ml_path")

print(f"Model name: {MODEL_NAME}")
print("Widgets set ✅")

# COMMAND ----------

# Cell 2 - Load registered model and run batch predictions
import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_registry_uri("databricks")
client = MlflowClient()

# Get latest model version
latest_version = client.get_latest_versions(MODEL_NAME)[0].version
model_uri = f"models:/{MODEL_NAME}/{latest_version}"

print(f"Loading model: {MODEL_NAME} version {latest_version}")
loaded_model = mlflow.spark.load_model(model_uri)
print("Model loaded ✅")

# COMMAND ----------

# Cell 3 - Load Silver table and prepare features
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.sql.functions import col

silver_df = spark.read.format("delta").load(f"{SILVER_PATH}/expression_clinical")

clinical_cols = [
    "sampleID", "age_at_initial_pathologic_diagnosis", "PAM50Call_RNAseq",
    "pathologic_stage", "vital_status", "days_to_death", "days_to_last_followup",
    "ER_Status_nature2012", "PR_Status_nature2012", "HER2_Final_Status_nature2012"
]
gene_cols = [c for c in silver_df.columns if c not in clinical_cols]

silver_df = silver_df.fillna(0, subset=gene_cols)

assembler = VectorAssembler(
    inputCols=gene_cols,
    outputCol="features",
    handleInvalid="skip"
)
ml_df = assembler.transform(silver_df).select(
    "features", "sampleID", "PAM50Call_RNAseq"
)

print(f"Features prepared: {ml_df.count()} patients ✅")

# COMMAND ----------

# Cell 4 - Run batch predictions
predictions = loaded_model.transform(ml_df)

# Map prediction index back to subtype name
label_indexer = StringIndexer(
    inputCol="PAM50Call_RNAseq",
    outputCol="label",
    handleInvalid="keep"
)
label_model = label_indexer.fit(silver_df)
labels = label_model.labels

from pyspark.sql.functions import udf
from pyspark.sql.types import StringType

label_udf = udf(lambda x: labels[int(x)] if int(x) < len(labels) else "Unknown", StringType())

predictions = predictions.withColumn(
    "predicted_subtype", label_udf(col("prediction"))
)

display(predictions.select(
    "sampleID",
    "PAM50Call_RNAseq",
    "predicted_subtype"
).limit(20))

# COMMAND ----------

# Cell 5 - Prediction accuracy summary
from pyspark.sql.functions import count, when

total = predictions.count()
correct = predictions.filter(
    col("PAM50Call_RNAseq") == col("predicted_subtype")
).count()

print(f"Total predictions: {total}")
print(f"Correct: {correct}")
print(f"Accuracy: {correct/total:.4f}")

# Per subtype accuracy
display(predictions.groupBy("PAM50Call_RNAseq", "predicted_subtype") \
    .agg(count("*").alias("count")) \
    .orderBy("PAM50Call_RNAseq", "count", ascending=False))

# COMMAND ----------

# Cell 6 - Save predictions to Delta (prediction logging table)
from pyspark.sql.functions import current_timestamp, lit

predictions_log = predictions.select(
    "sampleID",
    "PAM50Call_RNAseq",
    "predicted_subtype",
    col("prediction").cast("int").alias("prediction_index")
).withColumn("predicted_at", current_timestamp()) \
 .withColumn("model_name", lit(MODEL_NAME)) \
 .withColumn("model_version", lit(str(latest_version)))

predictions_log.write \
    .format("delta") \
    .mode("overwrite") \
    .save(f"{ML_PATH}/predictions_log")

print(f"Predictions logged to {ML_PATH}/predictions_log ✅")
print(f"Total rows: {predictions_log.count()}")

# COMMAND ----------

# Cell 7 - Drift monitoring — check prediction distribution
from pyspark.sql.functions import round as spark_round

print("=== PREDICTION DISTRIBUTION (drift check) ===")

dist = predictions_log.groupBy("predicted_subtype") \
    .agg(count("*").alias("count")) \
    .withColumn("percentage", spark_round(col("count") / total * 100, 2)) \
    .orderBy("count", ascending=False)

display(dist)

# Alert if any subtype is over 60% of predictions — likely drift
dominant = dist.filter(col("percentage") > 60).count()
if dominant > 0:
    print("⚠️  WARNING: One subtype dominates predictions — possible model drift!")
else:
    print("✅ Prediction distribution looks healthy")

# COMMAND ----------

# Cell 8 - Summary
print("=" * 50)
print("     MODULE 06 — MODEL SERVING COMPLETE")
print("=" * 50)
print(f"\n🤖 Model: {MODEL_NAME} v{latest_version}")
print(f"📊 Predictions: {total} patients")
print(f"✅ Accuracy: {correct/total:.4f}")
print(f"💾 Logged to: {ML_PATH}/predictions_log")
print(f"\n{'=' * 50}")