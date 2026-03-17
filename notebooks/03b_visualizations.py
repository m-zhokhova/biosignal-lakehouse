# Databricks notebook source
# Cell 1 - Widgets
dbutils.widgets.text("gold_path", "dbfs:/biosignal/gold")
dbutils.widgets.text("silver_path", "dbfs:/biosignal/silver")

GOLD_PATH = dbutils.widgets.get("gold_path")
SILVER_PATH = dbutils.widgets.get("silver_path")

print(f"Gold path: {GOLD_PATH}")
print(f"Silver path: {SILVER_PATH}")
print("Widgets set ✅")

# COMMAND ----------

# Cell 2 - Load Gold table
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pyspark.sql.functions import col

gold_df = spark.read.format("delta").load(f"{GOLD_PATH}/gene_expression_by_subtype")
silver_df = spark.read.format("delta").load(f"{SILVER_PATH}/expression_clinical")

gold_pd = gold_df.toPandas().set_index("PAM50Call_RNAseq")

print(f"Gold table: {gold_pd.shape}")
print(f"Subtypes: {list(gold_pd.index)}")

# COMMAND ----------

# Cell 3 - Heatmap
gene_variance = gold_pd.var(axis=0).sort_values(ascending=False)
top_50_genes = gene_variance.head(50).index.tolist()

plt.figure(figsize=(20, 6))
sns.heatmap(
    gold_pd[top_50_genes],
    cmap="RdBu_r",
    center=0,
    linewidths=0.5,
    yticklabels=True,
    xticklabels=True,
    cbar_kws={"label": "Avg log2 Expression"}
)
plt.title("Top 50 Most Variable Genes by PAM50 Subtype", fontsize=16, pad=20)
plt.xlabel("Gene", fontsize=12)
plt.ylabel("PAM50 Subtype", fontsize=12)
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.tight_layout()
plt.savefig("/tmp/heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
print("Heatmap saved ✅")

# COMMAND ----------

# Cell 4 - Bar chart: Basal vs LumA
if "Basal" in gold_pd.index and "LumA" in gold_pd.index:
    diff = (gold_pd.loc["Basal"] - gold_pd.loc["LumA"]).abs().sort_values(ascending=False)
    top_10_diff = diff.head(10)

    plt.figure(figsize=(12, 6))
    colors = ["#e74c3c" if (gold_pd.loc["Basal", g] > gold_pd.loc["LumA", g])
              else "#3498db" for g in top_10_diff.index]

    plt.bar(top_10_diff.index, top_10_diff.values, color=colors, edgecolor="white", linewidth=0.5)
    plt.title("Top 10 Differentially Expressed Genes: Basal vs LumA", fontsize=14, pad=15)
    plt.xlabel("Gene", fontsize=12)
    plt.ylabel("Absolute Expression Difference", fontsize=12)
    plt.xticks(rotation=45, ha="right")

    from matplotlib.patches import Patch
    legend = [Patch(color="#e74c3c", label="Higher in Basal"),
              Patch(color="#3498db", label="Higher in LumA")]
    plt.legend(handles=legend)
    plt.tight_layout()
    plt.savefig("/tmp/basal_vs_luma.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Bar chart saved ✅")

# COMMAND ----------

# Cell 5 - Violin plots
top_3_genes = top_10_diff.head(3).index.tolist()
violin_df = silver_df.select(["PAM50Call_RNAseq"] + top_3_genes).toPandas()

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
colors = {"Basal": "#e74c3c", "LumA": "#3498db", "LumB": "#2ecc71",
          "Her2": "#9b59b6", "Normal": "#f39c12"}

for i, gene in enumerate(top_3_genes):
    sns.violinplot(
        data=violin_df,
        x="PAM50Call_RNAseq",
        y=gene,
        palette=colors,
        ax=axes[i],
        inner="box"
    )
    axes[i].set_title(f"{gene} Expression by Subtype", fontsize=12)
    axes[i].set_xlabel("PAM50 Subtype")
    axes[i].set_ylabel("log2 Expression")
    axes[i].tick_params(axis='x', rotation=30)

plt.suptitle("Gene Expression Distribution by PAM50 Subtype", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("/tmp/violin_plots.png", dpi=150, bbox_inches="tight")
plt.show()
print("Violin plots saved ✅")

# COMMAND ----------

# Cell 6 - Subtype distribution pie chart
from pyspark.sql.functions import count

subtype_counts = silver_df.groupBy("PAM50Call_RNAseq") \
    .agg(count("*").alias("count")) \
    .toPandas()

plt.figure(figsize=(8, 8))
colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6", "#f39c12"]
plt.pie(
    subtype_counts["count"],
    labels=subtype_counts["PAM50Call_RNAseq"],
    colors=colors,
    autopct="%1.1f%%",
    startangle=90,
    pctdistance=0.85
)
plt.title("Patient Distribution by PAM50 Subtype", fontsize=14, pad=20)
plt.tight_layout()
plt.savefig("/tmp/subtype_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
print("Pie chart saved ✅")

# COMMAND ----------

# Cell 7 - Save all plots to DBFS
plots = ["heatmap", "basal_vs_luma", "violin_plots", "subtype_distribution"]
for plot in plots:
    dbutils.fs.cp(f"file:/tmp/{plot}.png", f"{GOLD_PATH}/plots/{plot}.png")
    print(f"Saved {plot}.png ✅")

print(f"\nAll visualizations saved to {GOLD_PATH}/plots/ ✅")