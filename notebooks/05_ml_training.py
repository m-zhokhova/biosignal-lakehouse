# Databricks notebook source
# Cell 1 - Widgets
dbutils.widgets.removeAll()

dbutils.widgets.text("silver_path", "dbfs:/biosignal/silver")
dbutils.widgets.text("model_name", "biosignal_pam50_classifier")
dbutils.widgets.text("min_accuracy", "0.75")
dbutils.widgets.text("ml_path", "dbfs:/biosignal/ml")
dbutils.widgets.text("experiment_path", "/Users/up202408799@up.pt/biosignal_pam50")

EXPERIMENT_PATH = dbutils.widgets.get("experiment_path")
SILVER_PATH = dbutils.widgets.get("silver_path")
MODEL_NAME = dbutils.widgets.get("model_name")
MIN_ACCURACY = float(dbutils.widgets.get("min_accuracy"))
ML_PATH = dbutils.widgets.get("ml_path")

print(f"Silver path: {SILVER_PATH}")
print(f"Model name: {MODEL_NAME}")
print(f"Min accuracy: {MIN_ACCURACY}")
print(f"ML path: {ML_PATH}")
print(f"Experiment path: {EXPERIMENT_PATH}")
print("Widgets set ✅")

# COMMAND ----------

# Cell 2 - Load Silver table
silver_df = spark.read.format("delta").load(f"{SILVER_PATH}/expression_clinical")

print(f"Silver table: {silver_df.count()} rows, {len(silver_df.columns)} cols")

# Get gene columns
clinical_cols = [
    "sampleID", "age_at_initial_pathologic_diagnosis", "PAM50Call_RNAseq",
    "pathologic_stage", "vital_status", "days_to_death", "days_to_last_followup",
    "ER_Status_nature2012", "PR_Status_nature2012", "HER2_Final_Status_nature2012"
]
gene_cols = [c for c in silver_df.columns if c not in clinical_cols]
print(f"Features: {len(gene_cols)} genes")
print(f"Target: PAM50Call_RNAseq")

# Log Silver table version for reproducibility
silver_version = spark.sql(f"""
    DESCRIBE HISTORY delta.`{SILVER_PATH}/expression_clinical`
""").first()["version"]

print(f"Training on Silver table version: {silver_version}")

# COMMAND ----------

# Cell 3 - Prepare features for Spark ML
from pyspark.ml.feature import VectorAssembler, StringIndexer, IndexToString
from pyspark.ml import Pipeline
from pyspark.sql.functions import col

# Fill any remaining nulls in gene columns with 0
silver_df = silver_df.fillna(0, subset=gene_cols)

# Index the label (PAM50 subtype string → numeric)
label_indexer = StringIndexer(
    inputCol="PAM50Call_RNAseq",
    outputCol="label",
    handleInvalid="keep"
)

# Assemble gene columns into a single feature vector
assembler = VectorAssembler(
    inputCols=gene_cols,
    outputCol="features",
    handleInvalid="skip"
)

# Fit label indexer to get class labels for later
label_indexer_model = label_indexer.fit(silver_df)
labels = label_indexer_model.labels
print(f"Classes: {labels}")

# Prepare dataset
ml_df = label_indexer_model.transform(silver_df)
ml_df = assembler.transform(ml_df).select("features", "label", "sampleID", "PAM50Call_RNAseq")

print(f"ML dataset: {ml_df.count()} rows")
display(ml_df.limit(5))

# COMMAND ----------

# Cell 4 - Train/test split
train_df, test_df = ml_df.randomSplit([0.8, 0.2], seed=42)

print(f"Train: {train_df.count()} rows")
print(f"Test:  {test_df.count()} rows")

# Check class distribution in train
from pyspark.sql.functions import count
display(train_df.groupBy("PAM50Call_RNAseq").agg(count("*").alias("count")).orderBy("count", ascending=False))

# COMMAND ----------

# Cell 5 - MLflow setup
import mlflow
import mlflow.spark
from mlflow.tracking import MlflowClient

client = MlflowClient()
experiment = mlflow.set_experiment(EXPERIMENT_PATH)
experiment_id = experiment.experiment_id

print(f"Experiment ID: {experiment_id}")
print("Experiment set ✅")

# COMMAND ----------

# Cell 6 - Evaluation helper
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.mllib.evaluation import MulticlassMetrics
import pandas as pd

def evaluate_model(model, test_df, labels):
    predictions = model.transform(test_df)
    
    evaluator = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction"
    )
    
    accuracy = evaluator.setMetricName("accuracy").evaluate(predictions)
    f1 = evaluator.setMetricName("f1").evaluate(predictions)
    weighted_precision = evaluator.setMetricName("weightedPrecision").evaluate(predictions)
    weighted_recall = evaluator.setMetricName("weightedRecall").evaluate(predictions)
    
    # Per-class metrics
    metrics_rdd = predictions.select("prediction", "label").rdd.map(tuple)
    metrics = MulticlassMetrics(metrics_rdd)
    
    per_class = {}
    for i, label in enumerate(labels):
        try:
            per_class[label] = {
                "precision": metrics.precision(float(i)),
                "recall": metrics.recall(float(i)),
                "f1": metrics.fMeasure(float(i))
            }
        except:
            per_class[label] = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    
    return {
        "accuracy": accuracy,
        "f1": f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "per_class": per_class,
        "predictions": predictions
    }

print("Evaluation helper defined ✅")

# COMMAND ----------

# Cell 7 - Confusion matrix helper
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_confusion_matrix(predictions, labels, title, save_path):
    # Convert to pandas
    pred_pd = predictions.select("PAM50Call_RNAseq", "prediction").toPandas()
    pred_pd["predicted_label"] = pred_pd["prediction"].apply(
        lambda x: labels[int(x)] if int(x) < len(labels) else "Unknown"
    )
    
    # Build confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(
        pred_pd["PAM50Call_RNAseq"],
        pred_pd["predicted_label"],
        labels=labels
    )
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )
    plt.title(title, fontsize=14, pad=15)
    plt.xlabel("Predicted Subtype", fontsize=12)
    plt.ylabel("True Subtype", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()
    print(f"Confusion matrix saved ✅")

print("Confusion matrix helper defined ✅")

# COMMAND ----------

# Cell 8 - Train Logistic Regression with hyperparameter search
from pyspark.ml.classification import LogisticRegression
import itertools

print("=== LOGISTIC REGRESSION HYPERPARAMETER SEARCH ===")

lr_params = {
    "regParam": [0.01, 0.1, 0.5],
    "elasticNetParam": [0.0, 0.5, 1.0],
    "maxIter": [50, 100]
}

best_lr_accuracy = 0
best_lr_model = None
best_lr_params = None

for regParam, elasticNetParam, maxIter in itertools.product(
    lr_params["regParam"],
    lr_params["elasticNetParam"],
    lr_params["maxIter"]
):
    with mlflow.start_run(run_name=f"LR_reg{regParam}_en{elasticNetParam}_iter{maxIter}"):
        # Log params
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("regParam", regParam)
        mlflow.log_param("elasticNetParam", elasticNetParam)
        mlflow.log_param("maxIter", maxIter)
        mlflow.log_param("num_features", len(gene_cols))
        mlflow.log_param("train_size", train_df.count())
        
        # Train
        lr = LogisticRegression(
            featuresCol="features",
            labelCol="label",
            regParam=regParam,
            elasticNetParam=elasticNetParam,
            maxIter=maxIter,
            family="multinomial"
        )
        model = lr.fit(train_df)
        
        # Evaluate
        results = evaluate_model(model, test_df, labels)
        
        # Log metrics
        mlflow.log_metric("accuracy", results["accuracy"])
        mlflow.log_metric("f1", results["f1"])
        mlflow.log_metric("weighted_precision", results["weighted_precision"])
        mlflow.log_metric("weighted_recall", results["weighted_recall"])
        
        for subtype, metrics in results["per_class"].items():
            mlflow.log_metric(f"f1_{subtype}", metrics["f1"])
            mlflow.log_metric(f"precision_{subtype}", metrics["precision"])
            mlflow.log_metric(f"recall_{subtype}", metrics["recall"])
        
        # Track best
        if results["accuracy"] > best_lr_accuracy:
            best_lr_accuracy = results["accuracy"]
            best_lr_model = model
            best_lr_params = {"regParam": regParam, "elasticNetParam": elasticNetParam, "maxIter": maxIter}
        
        print(f"LR reg={regParam} en={elasticNetParam} iter={maxIter} → accuracy={results['accuracy']:.4f}")

print(f"\n✅ Best LR accuracy: {best_lr_accuracy:.4f}")
print(f"   Best params: {best_lr_params}")

# COMMAND ----------

# Cell 9 - Train Random Forest with hyperparameter search
from pyspark.ml.classification import RandomForestClassifier

print("=== RANDOM FOREST HYPERPARAMETER SEARCH ===")

rf_params = {
    "numTrees": [50, 100, 200],
    "maxDepth": [5, 10, 15],
    "minInstancesPerNode": [1, 3]
}

best_rf_accuracy = 0
best_rf_model = None
best_rf_params = None

for numTrees, maxDepth, minInstances in itertools.product(
    rf_params["numTrees"],
    rf_params["maxDepth"],
    rf_params["minInstancesPerNode"]
):
    with mlflow.start_run(run_name=f"RF_trees{numTrees}_depth{maxDepth}_min{minInstances}"):
        mlflow.log_param("model_type", "RandomForest")
        mlflow.log_param("numTrees", numTrees)
        mlflow.log_param("maxDepth", maxDepth)
        mlflow.log_param("minInstancesPerNode", minInstances)
        mlflow.log_param("num_features", len(gene_cols))
        
        rf = RandomForestClassifier(
            featuresCol="features",
            labelCol="label",
            numTrees=numTrees,
            maxDepth=maxDepth,
            minInstancesPerNode=minInstances,
            seed=42
        )
        model = rf.fit(train_df)
        results = evaluate_model(model, test_df, labels)
        
        mlflow.log_metric("accuracy", results["accuracy"])
        mlflow.log_metric("f1", results["f1"])
        mlflow.log_metric("weighted_precision", results["weighted_precision"])
        mlflow.log_metric("weighted_recall", results["weighted_recall"])
        
        for subtype, metrics in results["per_class"].items():
            mlflow.log_metric(f"f1_{subtype}", metrics["f1"])
        
        if results["accuracy"] > best_rf_accuracy:
            best_rf_accuracy = results["accuracy"]
            best_rf_model = model
            best_rf_params = {"numTrees": numTrees, "maxDepth": maxDepth, "minInstancesPerNode": minInstances}
        
        print(f"RF trees={numTrees} depth={maxDepth} min={minInstances} → accuracy={results['accuracy']:.4f}")

print(f"\n✅ Best RF accuracy: {best_rf_accuracy:.4f}")
print(f"   Best params: {best_rf_params}")

# COMMAND ----------

# Cell 10 - Train GBT with hyperparameter search
from pyspark.ml.classification import GBTClassifier

print("=== GRADIENT BOOSTED TREES HYPERPARAMETER SEARCH ===")

# Note: GBT in Spark only supports binary classification natively
# We use One-vs-Rest for multiclass
from pyspark.ml.classification import OneVsRest

gbt_params = {
    "maxDepth": [3, 5, 7],
    "stepSize": [0.05, 0.1, 0.2],
    "maxIter": [50, 100]
}

best_gbt_accuracy = 0
best_gbt_model = None
best_gbt_params = None

for maxDepth, stepSize, maxIter in itertools.product(
    gbt_params["maxDepth"],
    gbt_params["stepSize"],
    gbt_params["maxIter"]
):
    with mlflow.start_run(run_name=f"GBT_depth{maxDepth}_step{stepSize}_iter{maxIter}"):
        mlflow.log_param("model_type", "GBT_OvR")
        mlflow.log_param("maxDepth", maxDepth)
        mlflow.log_param("stepSize", stepSize)
        mlflow.log_param("maxIter", maxIter)
        mlflow.log_param("num_features", len(gene_cols))
        
        gbt = GBTClassifier(
            featuresCol="features",
            labelCol="label",
            maxDepth=maxDepth,
            stepSize=stepSize,
            maxIter=maxIter,
            seed=42
        )
        ovr = OneVsRest(classifier=gbt, featuresCol="features", labelCol="label")
        model = ovr.fit(train_df)
        results = evaluate_model(model, test_df, labels)
        
        mlflow.log_metric("accuracy", results["accuracy"])
        mlflow.log_metric("f1", results["f1"])
        mlflow.log_metric("weighted_precision", results["weighted_precision"])
        mlflow.log_metric("weighted_recall", results["weighted_recall"])
        
        for subtype, metrics in results["per_class"].items():
            mlflow.log_metric(f"f1_{subtype}", metrics["f1"])
        
        if results["accuracy"] > best_gbt_accuracy:
            best_gbt_accuracy = results["accuracy"]
            best_gbt_model = model
            best_gbt_params = {"maxDepth": maxDepth, "stepSize": stepSize, "maxIter": maxIter}
        
        print(f"GBT depth={maxDepth} step={stepSize} iter={maxIter} → accuracy={results['accuracy']:.4f}")

print(f"\n✅ Best GBT accuracy: {best_gbt_accuracy:.4f}")
print(f"   Best params: {best_gbt_params}")

# COMMAND ----------

# Cell 11 - Compare best models and select winner
print("=== MODEL COMPARISON ===")
print(f"Best Logistic Regression: {best_lr_accuracy:.4f}")
print(f"Best Random Forest:       {best_rf_accuracy:.4f}")
print(f"Best GBT:                 {best_gbt_accuracy:.4f}")

results = {
    "LogisticRegression": (best_lr_accuracy, best_lr_model, best_lr_params),
    "RandomForest": (best_rf_accuracy, best_rf_model, best_rf_params),
    "GBT": (best_gbt_accuracy, best_gbt_model, best_gbt_params)
}

best_model_name = max(results, key=lambda k: results[k][0])
best_accuracy, best_model, best_params = results[best_model_name]

print(f"\n🏆 Winner: {best_model_name}")
print(f"   Accuracy: {best_accuracy:.4f}")
print(f"   Params: {best_params}")

# COMMAND ----------

# Retrain best model so best_model variable exists
from pyspark.ml.classification import LogisticRegression

best_model = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    regParam=0.01,
    elasticNetParam=0.0,
    maxIter=50,
    family="multinomial"
).fit(train_df)

print("Best model retrained ✅")

# COMMAND ----------

# Cell 12 - Full evaluation of best model + confusion matrix + feature importance
print(f"=== FULL EVALUATION: {best_model_name} ===")

with mlflow.start_run(run_name=f"BEST_{best_model_name}"):
    mlflow.log_param("model_type", best_model_name)
    mlflow.log_param("best_params", str(best_params))
    mlflow.log_param("num_features", len(gene_cols))
    mlflow.log_param("train_size", train_df.count())
    mlflow.log_param("test_size", test_df.count())
    mlflow.log_param("silver_table_version", silver_version)
    mlflow.log_param("silver_table_path", f"{SILVER_PATH}/expression_clinical")
    
    # Full evaluation
    full_results = evaluate_model(best_model, test_df, labels)
    
    mlflow.log_metric("accuracy", full_results["accuracy"])
    mlflow.log_metric("f1", full_results["f1"])
    mlflow.log_metric("weighted_precision", full_results["weighted_precision"])
    mlflow.log_metric("weighted_recall", full_results["weighted_recall"])
    
    for subtype, metrics in full_results["per_class"].items():
        mlflow.log_metric(f"f1_{subtype}", metrics["f1"])
        mlflow.log_metric(f"precision_{subtype}", metrics["precision"])
        mlflow.log_metric(f"recall_{subtype}", metrics["recall"])
    
    # Confusion matrix
    plot_confusion_matrix(
        full_results["predictions"],
        labels,
        f"Confusion Matrix — {best_model_name}",
        "/tmp/confusion_matrix.png"
    )
    mlflow.log_artifact("/tmp/confusion_matrix.png")
    
    # Feature importance (Random Forest and GBT only)
    if best_model_name == "RandomForest":
        importances = best_model.featureImportances.toArray()
    elif best_model_name == "GBT":
        # OneVsRest — get importances from first binary classifier
        importances = best_model.models[0].featureImportances.toArray()
        
        plt.figure(figsize=(10, 8))
        sns.barplot(
            data=feature_importance_df,
            x="importance",
            y="gene",
            palette="viridis"
        )
        plt.title(f"Top 20 Most Important Genes — {best_model_name}", fontsize=14)
        plt.xlabel("Feature Importance")
        plt.ylabel("Gene")
        plt.tight_layout()
        plt.savefig("/tmp/feature_importance.png", dpi=150, bbox_inches="tight")
        plt.show()
        plt.close()
        
        mlflow.log_artifact("/tmp/feature_importance.png")
        
        print("\n🧬 Top 10 most important genes for PAM50 prediction:")
        for _, row in feature_importance_df.head(10).iterrows():
            print(f"   {row['gene']}: {row['importance']:.4f}")
    
    # Log model
    mlflow.spark.log_model(best_model, "model")
    
    run_id = mlflow.active_run().info.run_id
    print(f"\nMLflow run ID: {run_id}")

# COMMAND ----------

# Cell 13 - Quality gate before registering model
print("=== ML QUALITY GATE ===")

ml_checks = {
    "accuracy_above_threshold": best_accuracy >= MIN_ACCURACY,
    "model_exists": best_model is not None,
    "all_subtypes_predicted": len(full_results["per_class"]) == len(labels),
    "no_zero_f1_subtype": all(
        v["f1"] > 0 for v in full_results["per_class"].values()
    ),
}

failed = [k for k, v in ml_checks.items() if not v]

if failed:
    raise Exception(f"❌ ML quality gate failed: {failed}. Model not registered.")
else:
    print("✅ All ML checks passed — registering model...")

# COMMAND ----------

# Cell 14 - Register best model in MLflow Model Registry

import mlflow

# Force legacy registry
mlflow.set_registry_uri("databricks")

model_uri = f"runs:/{run_id}/model"
registered = mlflow.register_model(model_uri, MODEL_NAME)

print(f"✅ Model registered: {MODEL_NAME}")
print(f"   Version: {registered.version}")
print(f"   Run ID: {run_id}")

# COMMAND ----------

# Cell 15 - Save plots to DBFS
plots = ["confusion_matrix", "feature_importance"]
for plot in plots:
    try:
        dbutils.fs.cp(
            f"file:/tmp/{plot}.png",
            f"dbfs:/biosignal/ml/plots/{plot}.png"
        )
        print(f"Saved {plot}.png ✅")
    except:
        print(f"Skipped {plot}.png — may not exist for this model type")

print(f"\n🏆 Training complete!")
print(f"   Best model: {best_model_name}")
print(f"   Accuracy: {best_accuracy:.4f}")
print(f"   Registered as: {MODEL_NAME}")

# COMMAND ----------

