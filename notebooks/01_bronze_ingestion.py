# Databricks notebook source
dbutils.widgets.removeAll()
dbutils.widgets.text("raw_path", "dbfs:/biosignal/raw")
dbutils.widgets.text("bronze_path", "dbfs:/biosignal/bronze")

RAW_PATH = dbutils.widgets.get("raw_path")
BRONZE_PATH = dbutils.widgets.get("bronze_path")

# COMMAND ----------

# Cell 1 - Read the clinical file
clinical_df = spark.read.csv(
    f"{RAW_PATH}/clinical.tsv",
    header=True,
    sep="\t",
    inferSchema=True
)

# How many rows and columns?
print(f"Rows: {clinical_df.count()}")
print(f"Columns: {len(clinical_df.columns)}")

# COMMAND ----------

# Cell 2 - peek at the data
display(clinical_df.select(
    "sampleID",
    "age_at_initial_pathologic_diagnosis",
    "PAM50Call_RNAseq",
    "pathologic_stage",
    "vital_status",
    "days_to_death"
).limit(10))

# COMMAND ----------

# Cell 3 - Read the expression file
expression_df = spark.read.csv(
    f"{RAW_PATH}/expression.tsv.gz",
    header=True,
    sep="\t",
    inferSchema=True
)

print(f"Rows: {expression_df.count()}")
print(f"Columns: {len(expression_df.columns)}")

# COMMAND ----------

# Cell 4 - peek at expression data
# Just first 5 columns and 10 rows so it's readable
display(expression_df.select(expression_df.columns[:5]).limit(10))

# COMMAND ----------

# Cell 5 - Write Bronze Delta tables
# Quality gate — runs BEFORE writing Bronze
from pyspark.sql.functions import col

print("=== BRONZE QUALITY GATE ===")

# Check clinical file
clinical_checks = {
    "clinical_not_empty": clinical_df.count() > 0,
    "clinical_has_sampleID": "sampleID" in clinical_df.columns,
    "clinical_has_pam50": "PAM50Call_RNAseq" in clinical_df.columns,
    "clinical_has_stage": "pathologic_stage" in clinical_df.columns,
    "clinical_valid_ids": clinical_df.filter(
        ~col("sampleID").startswith("TCGA-")
    ).count() == 0,
}

# Check expression file
expression_checks = {
    "expression_not_empty": expression_df.count() > 0,
    "expression_has_sample_col": "sample" in expression_df.columns,
    "expression_min_genes": expression_df.count() >= 10000,
    "expression_min_patients": len(expression_df.columns) >= 100,
}

all_checks = {**clinical_checks, **expression_checks}
failed = [k for k, v in all_checks.items() if not v]

if failed:
    raise Exception(f"❌ Bronze quality gate failed: {failed}. Nothing written.")
else:
    print("✅ All Bronze checks passed — writing Bronze...")
    
    clinical_df.write \
        .format("delta") \
        .mode("overwrite") \
        .save(f"{BRONZE_PATH}/clinical")

    expression_df.write \
        .format("delta") \
        .mode("overwrite") \
        .save(f"{BRONZE_PATH}/expression")

    print("Bronze layer written ✅")

# COMMAND ----------

dbutils.fs.ls("dbfs:/biosignal/bronze/")
