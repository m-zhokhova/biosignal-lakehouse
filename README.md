# BioSignal Lakehouse 🧬

A production-grade data engineering and ML pipeline for breast cancer genomics, built on Azure Databricks.

Ingests raw TCGA-BRCA gene expression and clinical data, processes it through a Medallion architecture (Bronze → Silver → Gold), trains a PAM50 subtype classifier with hyperparameter search tracked in MLflow, and serves predictions via a registered model endpoint — all orchestrated as a Databricks Workflow.

---

## Architecture

```
Raw TCGA Files (ADLS / DBFS)
          │
          ▼
    ┌─────────────┐
    │   BRONZE    │  Raw ingestion — clinical TSV + expression matrix
    │             │  Quality gate: schema, row counts, valid IDs
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │   SILVER    │  Cleaned, joined, transposed, normalized
    │             │  Top 100 most variable genes × 956 patients
    │             │  Quality gate: nulls, PAM50 validity, ID format
    └──────┬──────┘
           │
     ┌─────┴─────┐
     │           │
     ▼           ▼
┌─────────┐ ┌──────────┐
│  GOLD   │ │    ML    │  Parallel execution
│         │ │ Training │
│ Avg exp │ │ 48 runs  │
│ by PAM50│ │ 3 models │
└────┬────┘ └────┬─────┘
     │           │
     ▼           ▼
┌─────────┐ ┌──────────┐
│  Viz    │ │ Serving  │
│ Heatmap │ │ REST +   │
│ Violin  │ │ logging  │
│ Bar     │ │          │
└────┬────┘ └────┬─────┘
     │           │
     └─────┬─────┘
           ▼
    ┌─────────────┐
    │  PIPELINE   │
    │   SUMMARY   │  Run history logged to Delta
    └─────────────┘
```

> The pipeline is designed sequentially (Gold → Viz → ML → Serving) for explainability in a research context. Gold and ML layers are independent and can be parallelized for production use cases with stable, well-understood data.

---

## Pipeline Run

<img width="996" height="267" alt="Screenshot 2026-03-17 114639" src="https://github.com/user-attachments/assets/b6e35b8e-a1bd-409e-a895-95b0a29cb6cd" />

---

## MLflow Experiment

<img width="1401" height="560" alt="Screenshot 2026-03-17 114806" src="https://github.com/user-attachments/assets/3ddc31d7-45e8-473a-9802-41082613ccb1" />

---

## Tech Stack

| Layer | Technology |
|---|---|
| Cloud | Azure (Student account) |
| Platform | Azure Databricks (Spark 4.0) |
| Processing | Apache Spark / PySpark |
| Table format | Delta Lake |
| Orchestration | Databricks Workflows |
| ML tracking | MLflow |
| Model registry | MLflow Workspace Registry |
| Language | Python + Spark SQL |
| Data source | TCGA-BRCA via UCSC Xena |

---

## Dataset

**TCGA Breast Cancer (BRCA)** from the Cancer Genome Atlas, accessed via UCSC Xena:

| File | Description |
|---|---|
| `TCGA_BRCA_sampleMap_HiSeqV2.gz` | Gene expression matrix — 20,530 genes × 1,218 patients (log2 RSEM normalized) |
| `TCGA_BRCA_clinicalMatrix` | Clinical metadata — 1,247 patients × 194 columns (age, stage, PAM50 subtype, survival) |

---

## Pipeline Notebooks

| Notebook | Layer | What it does |
|---|---|---|
| `01_bronze_ingestion` | Bronze | Reads raw TSV/GZ files, validates, writes Delta tables |
| `02_silver_transformation` | Silver | Transposes expression matrix, joins clinical data, selects top 100 variable genes |
| `03_gold_analytics` | Gold | Aggregates average expression per PAM50 subtype |
| `03b_visualizations` | Gold | Heatmap, bar chart, violin plots, subtype distribution |
| `05_ml_training` | ML | Hyperparameter search across LR, RF, GBT — tracked in MLflow |
| `06_model_serving` | Serving | Batch predictions, prediction logging, drift monitoring |
| `07_pipeline_summary` | Summary | Full run report, logged to Delta for history tracking |

---

## Quality Gates

Every layer validates data **before writing** — the pipeline fails loudly rather than silently propagating bad data:

**Bronze**
- Files not empty
- Expected columns present
- Valid TCGA sample ID format (`TCGA-XX-XXXX-XX`)
- Minimum gene and patient counts

**Silver**
- No null `sampleID` or `PAM50Call_RNAseq`
- Minimum 500 patients after join
- All sample IDs start with `TCGA-`
- PAM50 values in expected set

**Gold**
- All 5 PAM50 subtypes present
- No null expression values
- Gene count matches expectation

**ML**
- Accuracy above threshold (default: 0.75)
- All subtypes predicted
- No subtype with F1 = 0

---

## ML Results

**Task:** Predict PAM50 breast cancer subtype from gene expression profile (5-class classification)

**Models trained:** Logistic Regression, Random Forest, Gradient Boosted Trees

**Hyperparameter search:** 48 total runs tracked in MLflow

| Model | Best Accuracy | Best Params |
|---|---|---|
| Logistic Regression | **0.8052** 🏆 | regParam=0.01, elasticNetParam=0.0, maxIter=50 |
| Random Forest | 0.7987 | numTrees=100, maxDepth=10, minInstances=1 |
| GBT | 0.7792 | maxDepth=5, stepSize=0.1, maxIter=100 |

**Winner: Logistic Regression with 80.5% accuracy**

---

## Biological Findings

**Why Logistic Regression wins:**
PAM50 subtypes were originally defined by linear combinations of gene expression — the classification boundary is inherently linear. Logistic Regression finds this signal directly; tree-based models add unnecessary complexity.

**Key observations from Gold layer:**
- **Basal subtype** shows highest expression of proliferation-associated genes — consistent with its aggressive clinical behaviour and poor prognosis
- **LumA subtype** shows highest expression of hormone receptor-associated genes (ER/PR positive) — consistent with its luminal epithelial origin
- **HER2-enriched subtype** is clearly separated from others by ERBB2 pathway genes — the subtype is literally named after this gene
- **Normal-like subtype** clusters closest to LumA — expected, as it represents tumours with high normal tissue contamination

**Why 80% accuracy is meaningful:**
PAM50 subtype assignment in clinical practice has ~15-20% inter-assay variability. An 80% accurate classifier trained on 100 genes (vs the clinical 50-gene PAM50 panel) is biologically reasonable and clinically relevant.

---

## Setup

### Prerequisites
- Azure account (Student or free trial)
- Azure Databricks workspace (Standard tier)
- ~$3-5 Azure credits for full pipeline run

### Data
1. Go to [UCSC Xena TCGA-BRCA](https://xenabrowser.net/datapages/?cohort=TCGA%20Breast%20Cancer%20(BRCA))
2. Download `gene expression RNAseq — IlluminaHiSeq (n=1,218)`
3. Download `Phenotypes (n=1,247)`
4. Upload both to `dbfs:/biosignal/raw/` in Databricks

### Run
1. Import all notebooks to your Databricks workspace
2. Create a cluster (Standard_D4ds_v5, single node, auto-terminate 30min)
3. Create a Workflow with the DAG structure above
4. Set parameters per notebook (see each notebook's Cell 1 for widget definitions)
5. Hit **Run now**

Full pipeline runtime: ~45-60 minutes (dominated by ML hyperparameter search)

---

## Project Structure

```
biosignal-lakehouse/
├── notebooks/
│   ├── 01_bronze_ingestion.py
│   ├── 02_silver_transformation.py
│   ── 03_gold_analytics.py
│   ├── 03b_visualizations.py
│   ├── 04_data_quality.py          # standalone health check
│   ├── 05_ml_training.py
│   ├── 06_model_serving.py
│   └── 07_pipeline_summary.py
├── tests/
│   └── test_quality_gates.py
└── README.md
```

---

## Delta Time Travel

Every Delta table keeps full version history. To reproduce any model result:

```python
# See Silver table history
spark.sql("DESCRIBE HISTORY delta.`dbfs:/biosignal/silver/expression_clinical`").show()

# Read Silver as it was at version 0
spark.read.format("delta") \
    .option("versionAsOf", 0) \
    .load("dbfs:/biosignal/silver/expression_clinical")
```

Every MLflow run logs the Silver table version it trained on — full data → model lineage.

---

## Notes

- Pipeline uses **manually triggered** Databricks Workflow (not scheduled) — TCGA data is static. Scheduling would make sense with a live genomics data feed.
- Gold and ML layers are **logically independent** and structured sequentially here for research explainability. For a production pipeline with stable data, both can run in parallel after Silver, cutting total runtime by ~40%.
- Databricks **Standard tier** is used throughout. Unity Catalog features (lineage UI, fine-grained access control) would require Premium tier.

---

*Built with Azure Databricks, PySpark, Delta Lake, and MLflow.*
*Data: TCGA-BRCA via UCSC Xena. Not for clinical use.*
