# Databricks notebook source
# Cell 1 - Setup
%pip install pytest

dbutils.widgets.removeAll()
dbutils.widgets.text("bronze_path", "dbfs:/biosignal/bronze")
dbutils.widgets.text("silver_path", "dbfs:/biosignal/silver")
dbutils.widgets.text("gold_path", "dbfs:/biosignal/gold")
dbutils.widgets.text("ml_path", "dbfs:/biosignal/ml")

BRONZE_PATH = dbutils.widgets.get("bronze_path")
SILVER_PATH = dbutils.widgets.get("silver_path")
GOLD_PATH = dbutils.widgets.get("gold_path")
ML_PATH = dbutils.widgets.get("ml_path")

print("Setup done ✅")

# COMMAND ----------

# Cell 2 - Load all tables once
bronze_clinical = spark.read.format("delta").load(f"{BRONZE_PATH}/clinical")
bronze_expression = spark.read.format("delta").load(f"{BRONZE_PATH}/expression")
silver_df = spark.read.format("delta").load(f"{SILVER_PATH}/expression_clinical")
gold_df = spark.read.format("delta").load(f"{GOLD_PATH}/gene_expression_by_subtype")
predictions_log = spark.read.format("delta").load(f"{ML_PATH}/predictions_log")
pipeline_runs = spark.read.format("delta").load(f"{ML_PATH}/pipeline_runs")

print("All tables loaded ✅")

# COMMAND ----------

# Cell 3 - Test runner helper
passed = []
failed = []

def run_test(name, fn):
    try:
        fn()
        passed.append(name)
        print(f"✅ {name}")
    except AssertionError as e:
        failed.append((name, str(e)))
        print(f"❌ {name}: {e}")
    except Exception as e:
        failed.append((name, str(e)))
        print(f"💥 {name} — unexpected error: {e}")

print("Test runner ready ✅")

# COMMAND ----------

# Cell 4 - Bronze tests
from pyspark.sql.functions import col

print("=== BRONZE LAYER TESTS ===\n")

def test_bronze_clinical_not_empty():
    assert bronze_clinical.count() > 0, "Bronze clinical is empty"

def test_bronze_expression_not_empty():
    assert bronze_expression.count() > 0, "Bronze expression is empty"

def test_bronze_clinical_has_sampleID():
    assert "sampleID" in bronze_clinical.columns, "Missing sampleID column"

def test_bronze_clinical_has_pam50():
    assert "PAM50Call_RNAseq" in bronze_clinical.columns, "Missing PAM50Call_RNAseq column"

def test_bronze_expression_has_sample():
    assert "sample" in bronze_expression.columns, "Missing sample column"

def test_bronze_clinical_min_rows():
    count = bronze_clinical.count()
    assert count >= 1000, f"Too few clinical rows: {count}"

def test_bronze_expression_min_genes():
    count = bronze_expression.count()
    assert count >= 10000, f"Too few genes: {count}"

def test_bronze_valid_tcga_ids():
    invalid = bronze_clinical.filter(
        ~col("sampleID").startswith("TCGA-")
    ).count()
    assert invalid == 0, f"{invalid} rows with invalid TCGA ID format"

for test in [
    test_bronze_clinical_not_empty,
    test_bronze_expression_not_empty,
    test_bronze_clinical_has_sampleID,
    test_bronze_clinical_has_pam50,
    test_bronze_expression_has_sample,
    test_bronze_clinical_min_rows,
    test_bronze_expression_min_genes,
    test_bronze_valid_tcga_ids,
]:
    run_test(test.__name__, test)

# COMMAND ----------

# Cell 5 - Silver tests
from pyspark.sql.functions import sum as spark_sum

print("\n=== SILVER LAYER TESTS ===\n")

VALID_PAM50 = {"Basal", "Her2", "LumA", "LumB", "Normal"}

clinical_cols = [
    "sampleID", "age_at_initial_pathologic_diagnosis", "PAM50Call_RNAseq",
    "pathologic_stage", "vital_status", "days_to_death", "days_to_last_followup",
    "ER_Status_nature2012", "PR_Status_nature2012", "HER2_Final_Status_nature2012"
]
gene_cols = [c for c in silver_df.columns if c not in clinical_cols]

def test_silver_not_empty():
    assert silver_df.count() > 0, "Silver table is empty"

def test_silver_fewer_rows_than_bronze():
    assert silver_df.count() <= bronze_clinical.count(), \
        "Silver has more rows than Bronze — join went wrong"

def test_silver_min_rows():
    count = silver_df.count()
    assert count >= 500, f"Silver too small after join: {count} rows"

def test_silver_no_null_sampleID():
    nulls = silver_df.filter(col("sampleID").isNull()).count()
    assert nulls == 0, f"{nulls} null sampleIDs in Silver"

def test_silver_no_null_pam50():
    nulls = silver_df.filter(col("PAM50Call_RNAseq").isNull()).count()
    assert nulls == 0, f"{nulls} null PAM50 values in Silver"

def test_silver_valid_pam50_values():
    actual = set(
        silver_df.select("PAM50Call_RNAseq")
        .distinct()
        .rdd.flatMap(lambda x: x)
        .collect()
    )
    invalid = actual - VALID_PAM50
    assert len(invalid) == 0, f"Invalid PAM50 values found: {invalid}"

def test_silver_has_gene_columns():
    assert len(gene_cols) > 0, "No gene columns in Silver"
    assert len(gene_cols) <= 100, f"Too many gene columns: {len(gene_cols)}"

def test_silver_valid_tcga_ids():
    invalid = silver_df.filter(
        ~col("sampleID").startswith("TCGA-")
    ).count()
    assert invalid == 0, f"{invalid} invalid TCGA IDs in Silver"

def test_silver_expression_values_non_negative():
    sample_gene = gene_cols[0]
    negatives = silver_df.filter(col(sample_gene) < 0).count()
    assert negatives == 0, f"{negatives} negative expression values in {sample_gene}"

def test_silver_expression_values_in_range():
    sample_gene = gene_cols[0]
    from pyspark.sql.functions import max as spark_max
    max_val = silver_df.agg(spark_max(col(sample_gene))).collect()[0][0]
    assert max_val <= 25, f"Expression values out of range: max={max_val}"

for test in [
    test_silver_not_empty,
    test_silver_fewer_rows_than_bronze,
    test_silver_min_rows,
    test_silver_no_null_sampleID,
    test_silver_no_null_pam50,
    test_silver_valid_pam50_values,
    test_silver_has_gene_columns,
    test_silver_valid_tcga_ids,
    test_silver_expression_values_non_negative,
    test_silver_expression_values_in_range,
]:
    run_test(test.__name__, test)

# COMMAND ----------

# Cell 6 - Gold tests
print("\n=== GOLD LAYER TESTS ===\n")

gold_gene_cols = [c for c in gold_df.columns if c != "PAM50Call_RNAseq"]

def test_gold_not_empty():
    assert gold_df.count() > 0, "Gold table is empty"

def test_gold_correct_subtype_count():
    count = gold_df.count()
    assert count == 5, f"Expected 5 subtypes in Gold, got {count}"

def test_gold_all_subtypes_present():
    actual = set(
        gold_df.select("PAM50Call_RNAseq")
        .rdd.flatMap(lambda x: x)
        .collect()
    )
    missing = VALID_PAM50 - actual
    assert len(missing) == 0, f"Missing subtypes in Gold: {missing}"

def test_gold_no_null_expressions():
    nulls = gold_df.select([
        spark_sum(col(g).isNull().cast("int")).alias(g)
        for g in gold_gene_cols[:10]
    ]).collect()[0].asDict()
    total_nulls = sum(nulls.values())
    assert total_nulls == 0, f"Null expression values in Gold: {nulls}"

def test_gold_gene_count():
    assert len(gold_gene_cols) == 100, \
        f"Expected 100 genes in Gold, got {len(gold_gene_cols)}"

for test in [
    test_gold_not_empty,
    test_gold_correct_subtype_count,
    test_gold_all_subtypes_present,
    test_gold_no_null_expressions,
    test_gold_gene_count,
]:
    run_test(test.__name__, test)

# COMMAND ----------

# Cell 7 - ML / Predictions tests
print("\n=== ML & PREDICTIONS TESTS ===\n")

def test_predictions_not_empty():
    assert predictions_log.count() > 0, "Predictions log is empty"

def test_predictions_all_patients_scored():
    pred_count = predictions_log.count()
    silver_count = silver_df.count()
    assert pred_count == silver_count, \
        f"Prediction count {pred_count} != Silver count {silver_count}"

def test_predictions_valid_subtypes():
    actual = set(
        predictions_log.select("predicted_subtype")
        .distinct()
        .rdd.flatMap(lambda x: x)
        .collect()
    )
    invalid = actual - VALID_PAM50
    assert len(invalid) == 0, f"Invalid predicted subtypes: {invalid}"

def test_predictions_accuracy_above_threshold():
    total = predictions_log.count()
    correct = predictions_log.filter(
        col("PAM50Call_RNAseq") == col("predicted_subtype")
    ).count()
    accuracy = correct / total
    assert accuracy >= 0.75, f"Accuracy {accuracy:.4f} below threshold 0.75"

def test_no_subtype_dominates():
    from pyspark.sql.functions import count, round as spark_round
    total = predictions_log.count()
    dist = predictions_log.groupBy("predicted_subtype") \
        .agg((count("*") / total).alias("pct")) \
        .collect()
    for row in dist:
        assert row["pct"] <= 0.60, \
            f"Subtype {row['predicted_subtype']} dominates: {row['pct']:.0%}"

def test_pipeline_runs_logged():
    assert pipeline_runs.count() > 0, "No pipeline runs logged"

def test_model_name_logged():
    from pyspark.sql.functions import col
    assert "model_name" in predictions_log.columns, "model_name not logged"
    assert "model_version" in predictions_log.columns, "model_version not logged"
    assert "predicted_at" in predictions_log.columns, "predicted_at not logged"

for test in [
    test_predictions_not_empty,
    test_predictions_all_patients_scored,
    test_predictions_valid_subtypes,
    test_predictions_accuracy_above_threshold,
    test_no_subtype_dominates,
    test_pipeline_runs_logged,
    test_model_name_logged,
]:
    run_test(test.__name__, test)

# COMMAND ----------

# Cell 8 - Delta time travel tests
print("\n=== DELTA TIME TRAVEL TESTS ===\n")

def test_silver_has_history():
    history = spark.sql(f"""
        DESCRIBE HISTORY delta.`{SILVER_PATH}/expression_clinical`
    """)
    assert history.count() >= 1, "Silver table has no history"

def test_silver_readable_at_version_0():
    df = spark.read.format("delta") \
        .option("versionAsOf", 0) \
        .load(f"{SILVER_PATH}/expression_clinical")
    assert df.count() > 0, "Silver v0 is empty"

def test_gold_has_history():
    history = spark.sql(f"""
        DESCRIBE HISTORY delta.`{GOLD_PATH}/gene_expression_by_subtype`
    """)
    assert history.count() >= 1, "Gold table has no history"

def test_predictions_log_has_timestamp():
    assert "predicted_at" in predictions_log.columns, \
        "Predictions log missing timestamp"
    nulls = predictions_log.filter(
        col("predicted_at").isNull()
    ).count()
    assert nulls == 0, f"{nulls} predictions missing timestamp"

for test in [
    test_silver_has_history,
    test_silver_readable_at_version_0,
    test_gold_has_history,
    test_predictions_log_has_timestamp,
]:
    run_test(test.__name__, test)

# COMMAND ----------

# Cell 9 - Final report
print("\n" + "=" * 55)
print("         BIOSIGNAL LAKEHOUSE — TEST REPORT")
print("=" * 55)
print(f"\n✅ Passed: {len(passed)}")
print(f"❌ Failed: {len(failed)}")
print(f"📊 Total:  {len(passed) + len(failed)}")

if failed:
    print("\nFailed tests:")
    for name, error in failed:
        print(f"  ❌ {name}")
        print(f"     {error}")
else:
    print("\n🟢 All tests passed!")

print("=" * 55)

if failed:
    raise Exception(f"❌ {len(failed)} test(s) failed — see above")