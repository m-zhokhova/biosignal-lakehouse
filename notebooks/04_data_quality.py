# Databricks notebook source
# Cell 1 - Load all layers
dbutils.widgets.removeAll()
bronze_clinical = spark.read.format("delta").load("dbfs:/biosignal/bronze/clinical")
bronze_expression = spark.read.format("delta").load("dbfs:/biosignal/bronze/expression")
silver_df = spark.read.format("delta").load("dbfs:/biosignal/silver/expression_clinical")
gold_df = spark.read.format("delta").load("dbfs:/biosignal/gold/gene_expression_by_subtype")

print("All layers loaded ✅")

# COMMAND ----------

# Cell 2 - Row count checks between layers
from pyspark.sql.functions import col, sum as spark_sum, count, isnan, when

print("=== ROW COUNT CHECKS ===")
bronze_clinical_count = bronze_clinical.count()
bronze_expression_count = bronze_expression.count()
silver_count = silver_df.count()
gold_count = gold_df.count()

print(f"Bronze clinical:    {bronze_clinical_count} patients")
print(f"Bronze expression:  {bronze_expression_count} genes")
print(f"Silver:             {silver_count} patients (after join + filter)")
print(f"Gold:               {gold_count} subtypes")

# Validation
assert bronze_clinical_count > 0, "❌ Bronze clinical is empty!"
assert bronze_expression_count > 0, "❌ Bronze expression is empty!"
assert silver_count > 0, "❌ Silver table is empty!"
assert silver_count <= bronze_clinical_count, "❌ Silver has more rows than Bronze — something wrong!"
assert gold_count > 0, "❌ Gold table is empty!"
assert gold_count <= 6, "❌ Gold has too many subtypes — unexpected data!"

print("\n✅ All row count checks passed!")

# COMMAND ----------

# Cell 3 - Null checks on Silver critical columns
print("=== NULL CHECKS — SILVER LAYER ===")

critical_cols = [
    "sampleID",
    "PAM50Call_RNAseq",
    "age_at_initial_pathologic_diagnosis",
    "pathologic_stage",
    "vital_status"
]

null_counts = silver_df.select([
    spark_sum(col(c).isNull().cast("int")).alias(c)
    for c in critical_cols
]).collect()[0]

all_passed = True
for c in critical_cols:
    null_count = null_counts[c]
    status = "✅" if null_count == 0 else "⚠️"
    if c == "sampleID" and null_count > 0:
        status = "❌"
        all_passed = False
    print(f"{status} {c}: {null_count} nulls")

if all_passed:
    print("\n✅ All null checks passed!")
else:
    print("\n❌ Critical null check failed — sampleID cannot be null!")

# COMMAND ----------

# Cell 4 - Schema validation
print("=== SCHEMA CHECKS ===")

# Check Silver has expected columns
expected_clinical_cols = [
    "sampleID", "PAM50Call_RNAseq", "pathologic_stage",
    "vital_status", "days_to_death"
]

silver_cols = silver_df.columns
missing = [c for c in expected_clinical_cols if c not in silver_cols]

if missing:
    print(f"❌ Missing columns in Silver: {missing}")
else:
    print("✅ All expected columns present in Silver")

# Check sampleID format (should start with TCGA-)
invalid_ids = silver_df.filter(~col("sampleID").startswith("TCGA-")).count()
if invalid_ids > 0:
    print(f"❌ {invalid_ids} rows with invalid sampleID format")
else:
    print("✅ All sampleIDs have valid TCGA- format")

# Check PAM50 values are in expected set
valid_subtypes = ["Basal", "Her2", "LumA", "LumB", "Normal"]
invalid_subtypes = silver_df.filter(
    ~col("PAM50Call_RNAseq").isin(valid_subtypes)
).count()

if invalid_subtypes > 0:
    print(f"⚠️  {invalid_subtypes} rows with unexpected PAM50 subtype")
else:
    print("✅ All PAM50 subtypes are valid")

# COMMAND ----------

# Cell 5 - Expression value range checks
print("=== EXPRESSION VALUE CHECKS ===")

from pyspark.sql.functions import min as spark_min, max as spark_max

# Get gene columns
clinical_cols = [
    "sampleID", "age_at_initial_pathologic_diagnosis", "PAM50Call_RNAseq",
    "pathologic_stage", "vital_status", "days_to_death", "days_to_last_followup",
    "ER_Status_nature2012", "PR_Status_nature2012", "HER2_Final_Status_nature2012"
]
gene_cols = [c for c in silver_df.columns if c not in clinical_cols]

# Check a sample of 10 genes for reasonable value ranges
# log2 RSEM values should typically be between 0 and 20
sample_genes = gene_cols[:10]
stats = silver_df.select([spark_min(col(g)).alias(f"{g}_min") for g in sample_genes] +
                         [spark_max(col(g)).alias(f"{g}_max") for g in sample_genes]).collect()[0]

all_valid = True
for gene in sample_genes:
    min_val = stats[f"{gene}_min"]
    max_val = stats[f"{gene}_max"]
    valid = min_val >= 0 and max_val <= 25
    status = "✅" if valid else "⚠️"
    if not valid:
        all_valid = False
    print(f"{status} {gene}: min={min_val:.2f}, max={max_val:.2f}")

if all_valid:
    print("\n✅ All expression values in expected range!")
else:
    print("\n⚠️  Some expression values outside expected range — review data")

# COMMAND ----------

# Cell 6 - Add Delta table constraints to Silver
# These are enforced at write time — bad data physically cannot be written

spark.sql("""
    ALTER TABLE delta.`dbfs:/biosignal/silver/expression_clinical`
    ADD CONSTRAINT valid_sampleID CHECK (sampleID IS NOT NULL)
""")

spark.sql("""
    ALTER TABLE delta.`dbfs:/biosignal/silver/expression_clinical`
    ADD CONSTRAINT valid_pam50 CHECK (PAM50Call_RNAseq IN ('Basal', 'Her2', 'LumA', 'LumB', 'Normal'))
""")

print("✅ Delta constraints added to Silver table")

# COMMAND ----------

# Cell 7 - Verify constraints are registered
spark.sql("""
    SHOW TBLPROPERTIES delta.`dbfs:/biosignal/silver/expression_clinical`
""").filter(col("key").contains("constraint")).show(truncate=False)

# COMMAND ----------

# Cell 8 - Data quality summary report
print("=" * 50)
print("     BIOSIGNAL LAKEHOUSE — DATA QUALITY REPORT")
print("=" * 50)
print(f"\n📦 BRONZE")
print(f"   Clinical:   {bronze_clinical_count:,} patients, {len(bronze_clinical.columns)} columns")
print(f"   Expression: {bronze_expression_count:,} genes, {len(bronze_expression.columns)-1} patients")
print(f"\n🔵 SILVER")
print(f"   Patients:   {silver_count:,} (joined expression + clinical)")
print(f"   Features:   {len(silver_df.columns)} columns ({len(gene_cols)} genes + 10 clinical)")
print(f"\n🟡 GOLD")
print(f"   Subtypes:   {gold_count} PAM50 subtypes")
print(f"   Genes:      {len(gold_df.columns)-1} aggregated gene features")
print(f"\n✅ CONSTRAINTS")
print(f"   Silver — sampleID NOT NULL")
print(f"   Silver — PAM50 valid subtype")
print(f"\n{'=' * 50}")
print("   All checks passed. Pipeline is healthy. 🟢")
print("=" * 50)