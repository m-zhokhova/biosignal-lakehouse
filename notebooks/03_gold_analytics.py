# Databricks notebook source
dbutils.widgets.removeAll()
dbutils.widgets.text("silver_path", "dbfs:/biosignal/silver")
dbutils.widgets.text("gold_path", "dbfs:/biosignal/gold")

SILVER_PATH = dbutils.widgets.get("silver_path")
GOLD_PATH = dbutils.widgets.get("gold_path")

# COMMAND ----------

# Cell 1 - Load Silver table
silver_df = spark.read.format("delta").load(f"{SILVER_PATH}/expression_clinical")

print(f"Silver table: {silver_df.count()} rows, {len(silver_df.columns)} cols")
display(silver_df.limit(5))

# COMMAND ----------

# Cell 2 - Check PAM50 subtype distribution
from pyspark.sql.functions import col, count, avg, stddev, desc

subtype_counts = silver_df.groupBy("PAM50Call_RNAseq") \
    .agg(count("*").alias("patient_count")) \
    .orderBy(desc("patient_count"))

display(subtype_counts)

# COMMAND ----------

# Cell 3 - Get gene columns (everything except clinical columns)
clinical_cols = [
    "sampleID", "age_at_initial_pathologic_diagnosis", "PAM50Call_RNAseq",
    "pathologic_stage", "vital_status", "days_to_death", "days_to_last_followup",
    "ER_Status_nature2012", "PR_Status_nature2012", "HER2_Final_Status_nature2012"
]
gene_cols = [c for c in silver_df.columns if c not in clinical_cols]
print(f"Gene columns: {len(gene_cols)}")
print(f"First 5: {gene_cols[:5]}")

# COMMAND ----------

# Cell 4 - Average expression per gene per PAM50 subtype
agg_exprs = [avg(col(g)).alias(g) for g in gene_cols]

gold_df = silver_df.groupBy("PAM50Call_RNAseq") \
    .agg(*agg_exprs)

display(gold_df)

# COMMAND ----------

# Cell 5 - Write Gold Delta table
# Quality gate — runs BEFORE writing Gold
from pyspark.sql.functions import col, sum as spark_sum

print("=== GOLD QUALITY GATE ===")

expected_subtypes = {"Basal", "Her2", "LumA", "LumB", "Normal"}
actual_subtypes = set(
    gold_df.select("PAM50Call_RNAseq")
    .rdd.flatMap(lambda x: x)
    .collect()
)

gene_cols_gold = [c for c in gold_df.columns if c != "PAM50Call_RNAseq"]

gold_checks = {
    "all_subtypes_present": expected_subtypes == actual_subtypes,
    "correct_gene_count": len(gene_cols_gold) == 100,
    "no_null_subtypes": gold_df.filter(
        col("PAM50Call_RNAseq").isNull()
    ).count() == 0,
    "no_null_expressions": gold_df.select([
        spark_sum(col(g).isNull().cast("int")).alias(g)
        for g in gene_cols_gold[:10]
    ]).collect()[0].asDict().values().__iter__().__next__() == 0,
}

failed = [k for k, v in gold_checks.items() if not v]

if failed:
    raise Exception(f"❌ Gold quality gate failed: {failed}. Nothing written.")
else:
    print("✅ All Gold checks passed — writing Gold...")
    gold_df.write \
        .format("delta") \
        .mode("overwrite") \
        .save(f"{GOLD_PATH}/gene_expression_by_subtype")
    print("Gold layer written ✅")

# COMMAND ----------

# Cell 6 - Visualization setup
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Convert Gold table to pandas for plotting
gold_pd = gold_df.toPandas()
gold_pd = gold_pd.set_index("PAM50Call_RNAseq")

print(f"Gold pandas shape: {gold_pd.shape}")
print(f"Subtypes: {list(gold_pd.index)}")