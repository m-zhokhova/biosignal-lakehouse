# Databricks notebook source
dbutils.widgets.removeAll()
dbutils.widgets.text("bronze_path", "dbfs:/biosignal/bronze")
dbutils.widgets.text("silver_path", "dbfs:/biosignal/silver")
dbutils.widgets.text("top_n_genes", "100")

BRONZE_PATH = dbutils.widgets.get("bronze_path")
SILVER_PATH = dbutils.widgets.get("silver_path")
TOP_N_GENES = int(dbutils.widgets.get("top_n_genes"))

print(f"Bronze path: {BRONZE_PATH}")
print(f"Silver path: {SILVER_PATH}")
print(f"Top N genes: {TOP_N_GENES}")

# COMMAND ----------

# Cell 1 - Load Bronze tables
clinical_df = spark.read.format("delta").load(f"{BRONZE_PATH}/clinical")
expression_df = spark.read.format("delta").load(f"{BRONZE_PATH}/expression")

print(f"Clinical: {clinical_df.count()} rows, {len(clinical_df.columns)} cols")
print(f"Expression: {expression_df.count()} rows, {len(expression_df.columns)} cols")


# COMMAND ----------

# Cell 2 - Select relevant clinical columns
clinical_clean = clinical_df.select(
    "sampleID",
    "age_at_initial_pathologic_diagnosis",
    "PAM50Call_RNAseq",
    "pathologic_stage",
    "vital_status",
    "days_to_death",
    "days_to_last_followup",
    "ER_Status_nature2012",
    "PR_Status_nature2012",
    "HER2_Final_Status_nature2012"
)

print(f"Columns reduced: 194 → {len(clinical_clean.columns)}")
display(clinical_clean.limit(5))

# COMMAND ----------

# Cell 3 - Check null counts in key columns
from pyspark.sql.functions import col, sum as spark_sum

null_counts = clinical_clean.select([
    spark_sum(col(c).isNull().cast("int")).alias(c) 
    for c in clinical_clean.columns
])

display(null_counts)

# COMMAND ----------

# Cell 4 - Drop rows where PAM50 subtype is null (we need this for Gold layer grouping)
clinical_clean = clinical_clean.filter(col("PAM50Call_RNAseq").isNotNull())

print(f"Rows after dropping null PAM50: {clinical_clean.count()}")

# COMMAND ----------

# Cell 5 - Transpose expression matrix
# Currently: rows=genes, columns=patients
# We need: rows=patients, columns=genes
# We do this via a melt → pivot approach

from pyspark.sql.functions import expr

# Step 1 - get list of patient columns (everything except "sample")
patient_cols = [c for c in expression_df.columns if c != "sample"]

print(f"Number of genes: {expression_df.count()}")
print(f"Number of patients: {len(patient_cols)}")

# COMMAND ----------

# Cell 6 - Melt expression matrix (wide → long format)
# This converts each patient column into a row
from pyspark.sql.functions import array, struct, lit, explode

# Build array of (patient, value) structs for each row
melted = expression_df.select(
    col("sample").alias("gene"),
    explode(
        array([
            struct(lit(c).alias("sampleID"), col(c).alias("expression"))
            for c in patient_cols
        ])
    ).alias("patient_data")
).select(
    col("gene"),
    col("patient_data.sampleID"),
    col("patient_data.expression")
)

print(f"Melted rows: {melted.count()}")
display(melted.limit(5))

# COMMAND ----------

# Cell 7 - Pivot back to wide format (rows=patients, columns=genes)
# We'll use top 100 most variable genes to keep it manageable
from pyspark.sql.functions import variance, desc

# Find top 100 most variable genes
top_genes = melted.groupBy("gene") \
    .agg(variance("expression").alias("var")) \
    .orderBy(desc("var")) \
    .limit(100) \
    .select("gene") \
    .rdd.flatMap(lambda x: x).collect()

print(f"Top 100 variable genes selected: {top_genes[:5]}...")

# Filter melted to only top genes
melted_filtered = melted.filter(col("gene").isin(top_genes))

# Pivot
expression_wide = melted_filtered.groupBy("sampleID").pivot("gene").agg({"expression": "first"})

print(f"Expression wide: {expression_wide.count()} patients × {len(expression_wide.columns)} columns")
display(expression_wide.limit(5))

# COMMAND ----------

# Cell 8 - Join expression with clinical data
silver_df = expression_wide.join(clinical_clean, on="sampleID", how="inner")

print(f"Silver table: {silver_df.count()} rows, {len(silver_df.columns)} cols")
display(silver_df.select(
    "sampleID", "PAM50Call_RNAseq", "pathologic_stage", "age_at_initial_pathologic_diagnosis", 
    top_genes[0], top_genes[1], top_genes[2]
).limit(5))

# COMMAND ----------

# Cell 9 - Write Silver Delta table
from pyspark.sql.functions import col

checks = {
    "no_null_sampleID": silver_df.filter(col("sampleID").isNull()).count() == 0,
    "no_null_pam50": silver_df.filter(col("PAM50Call_RNAseq").isNull()).count() == 0,
    "min_patient_count": silver_df.count() >= 500,
    "valid_tcga_ids": silver_df.filter(~col("sampleID").startswith("TCGA-")).count() == 0,
}

failed = [k for k, v in checks.items() if not v]

if failed:
    raise Exception(f"❌ Quality gate failed: {failed}. Silver not written.")
else:
    print("✅ Quality gate passed — writing Silver...")
    silver_df.write \
        .format("delta") \
        .mode("overwrite") \
        .save(f"{SILVER_PATH}/expression_clinical")
    print("Silver layer written ✅")
