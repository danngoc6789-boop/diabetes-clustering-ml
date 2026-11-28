# Diabetes Patient Clustering with K-Means

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-K--Means%20%7C%20DBSCAN-orange)
![License](https://img.shields.io/badge/License-MIT-green)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danngoc6789-boop/diabetes-clustering-ml/blob/main/DoAn_PhanCum_Pima_KMeans.ipynb)

An unsupervised learning project that uses **K-Means** to discover patient subgroups in the **Pima Indians Diabetes** dataset **without using the `Outcome` label during training**. It covers clinical data preprocessing, a **from-scratch K-Means implementation in NumPy**, comparison with scikit-learn and DBSCAN, stability analysis, and interpretation of each cluster's profile.

## Key Findings

- Final model: K-Means (k-means++, `n_init=10`, `random_state=42`), **K = 3**, using all 8 features.
- The custom implementation **matches scikit-learn exactly** (ARI = 1.0, inertia = 4294.54).
- The data splits into 3 clinically distinct groups; the share of diabetic patients ranges from **12.8%** to **53.3%** across clusters.
- Cluster structure is **weak** (Silhouette ≈ 0.19). The clusters are an exploratory tool for grouping patients, **not a diagnostic classifier**.

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Dataset](#2-dataset)
3. [Methodology](#3-methodology)
4. [Results](#4-results)
5. [Detailed Experiments](#5-detailed-experiments)
6. [Limitations](#6-limitations)
7. [Repository Structure](#7-repository-structure)
8. [Getting Started](#8-getting-started)
9. [Technologies](#9-technologies)
10. [Data Source](#10-data-source)

---

## 1. Problem Statement

A binary "diabetic / non-diabetic" label does not capture the full diversity among patients. This project asks: **using only clinical measurements, can we find groups of patients with distinct characteristics, and how do those groups relate to `Outcome`?**

Objectives:

- Explore the data (EDA), handle missing values and outliers.
- Compare different input feature sets.
- Implement K-Means from scratch in NumPy and validate it against scikit-learn.
- Select the number of clusters K using multiple criteria.
- Study the effect of initialization, random seed, and `n_init`.
- Profile the clusters and compare them with `Outcome`.
- Benchmark against DBSCAN.

## 2. Dataset

**Pima Indians Diabetes**: 768 patients, 8 numerical features, and a binary `Outcome` label.

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose 2 hours after an oral glucose tolerance test |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skinfold thickness (mm) |
| Insulin | 2-hour serum insulin (mu U/ml) |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age in years |

`Outcome` is distributed 500 (65.1%) negative / 268 (34.9%) positive. It is **used only for evaluation after clustering**, never as model input.

**Physiologically impossible zeros** (effectively missing data):

| Column | Zero count | Share |
|---|---:|---:|
| Glucose | 5 | 0.65% |
| BloodPressure | 35 | 4.56% |
| SkinThickness | 227 | 29.56% |
| Insulin | 374 | 48.70% |
| BMI | 11 | 1.43% |

## 3. Methodology

`EDA → Preprocessing → Feature Selection → Standardization → Clustering → Evaluation → Interpretation`

| Step | Action | Rationale |
|:---:|---|---|
| 1 | Convert impossible zeros to `NaN` | Avoid creating artificial clusters from missing data |
| 2 | Clip outliers with the IQR rule (winsorizing), computed before imputation | Keeps all 768 samples; thresholds are not distorted by imputed values |
| 3 | Impute with the median | Robust to outliers |
| 4 | `StandardScaler` | Euclidean distance requires comparable scales |
| 5 | 2-D PCA | **Visualization only**, not used for clustering (PC1 + PC2 explain 47.5% of variance) |

**Models:**

- **`KMeansCustom`** (NumPy): `random` or `k-means++` initialization, `n_init` restarts keeping the lowest inertia, empty-cluster handling, and a scikit-learn-style `fit` / `predict` / `fit_predict` interface.
- **scikit-learn K-Means**: reference implementation.
- **DBSCAN**: density-based comparison method.

**Evaluation metrics:**

| Type | Metrics |
|---|---|
| Internal | Inertia, Silhouette, Davies–Bouldin, Calinski–Harabasz, Gap statistic |
| External (vs `Outcome`, for reference only) | ARI, NMI, Homogeneity, Completeness, Rand, Jaccard, Fowlkes–Mallows |

## 4. Results

### 4.1 Feature Set Selection

Two options: **A** = all 8 features; **B** = drop `SkinThickness` and `Insulin` (the two columns with the most missing values).

| Set | K | Silhouette | Davies–Bouldin |
|---|:-:|---:|---:|
| A (8 features) | 2 | 0.1920 | 1.9370 |
| A | 3 | 0.1932 | 1.8391 |
| A | 4 | 0.1784 | 1.6680 |
| B (drop 2 columns) | 2 | 0.2253 | 1.7461 |
| B | 3 | 0.2021 | 1.7039 |
| B | 4 | 0.1822 | 1.6172 |

**Set A** is used for the rest of the project because it keeps the two metabolic features (Insulin, SkinThickness) needed to describe cluster profiles. Set B scores higher on Silhouette at K = 2 and 3, so this is a deliberate trade-off.

### 4.2 Choosing K

![Choosing K](figures/choose_k.png)

| K | Inertia | Silhouette | Davies–Bouldin | Calinski–Harabasz |
|:-:|---:|---:|---:|---:|
| 2 | 4944.89 | 0.1920 | 1.9370 | 185.75 |
| **3** | **4294.54** | **0.1932** | **1.8391** | **164.73** |
| 4 | 3890.36 | 0.1784 | 1.6680 | 147.53 |
| 5 | 3660.31 | 0.1741 | 1.6556 | 129.43 |
| 6 | 3470.47 | 0.1624 | 1.7620 | 117.40 |

The criteria **do not fully agree**: Silhouette favors K = 3, Davies–Bouldin favors K = 5, and Calinski–Harabasz favors K = 2. Because K = 2 and K = 3 are nearly tied on Silhouette, **K = 3 was chosen from the Elbow curve, Silhouette, and the clinical interpretability of each cluster** (K = 3 separates an older, high-parity group from the rest).

![K=2 vs K=3](figures/k2_vs_k3.png)

### 4.3 Cluster Profiles (K = 3)

| Cluster | Patients | Age | Pregnancies | Glucose | BMI | Insulin | Outcome = 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **0**: Younger, relatively stable metabolism | 336 (43.8%) | 25.9 | 2.25 | 106.1 | 28.6 | 111.1 | **12.8%** |
| **1**: Older, many pregnancies | 248 (32.3%) | 45.8 | 7.33 | 130.1 | 32.7 | 135.1 | **51.2%** |
| **2**: Younger, obese, high insulin | 184 (24.0%) | 29.5 | 2.03 | 138.7 | 38.9 | 182.8 | **53.3%** |

![Centroid heatmap](figures/centroid_heatmap.png)
![PCA](figures/pca_scatter.png)

Cluster 0 has the lowest diabetes rate. Clusters 1 and 2 have roughly 4× that rate but through **two different profiles**: cluster 1 is driven by age and number of pregnancies, cluster 2 by obesity and high insulin in younger patients.

> Cluster names combine clinical characteristics with each cluster's `Outcome` rate as supporting evidence. The mean Glucose of all three clusters is below the 140 mg/dL threshold, so **the "higher-risk" labels should not be read as a diagnosis**.

### 4.4 Comparison with Outcome

| Cluster | Outcome = 0 | Outcome = 1 |
|:-:|---:|---:|
| 0 | 293 | 43 |
| 1 | 121 | 127 |
| 2 | 86 | 98 |

| Metric | Value |
|---|---:|
| Silhouette | 0.193 |
| Davies–Bouldin | 1.839 |
| Calinski–Harabasz | 164.7 |
| ARI | 0.143 |
| NMI | 0.105 |
| Homogeneity | 0.139 |
| Completeness | 0.084 |

Low ARI and NMI are **expected**: `Outcome` is not the "ground truth" of a clustering task, and the clusters describe structure in the data rather than reproduce the label.

### 4.5 Algorithm Comparison

| Algorithm | Clusters | Silhouette | Davies–Bouldin | Calinski–Harabasz | ARI |
|---|:-:|---:|---:|---:|---:|
| K-Means (custom, k-means++) | 3 | 0.1932 | 1.8391 | 164.73 | 0.1430 |
| K-Means (scikit-learn) | 3 | 0.1932 | 1.8391 | 164.73 | 0.1430 |
| DBSCAN (eps = 2.65) | 1 | — | — | — | — |

Across the `eps` grid tried, DBSCAN produced only **1 cluster** (the rest labeled noise), so the metrics are undefined. This is a genuine result: the data has no clearly separated dense regions, consistent with the low Silhouette of K-Means.

## 5. Detailed Experiments

**Seed stability** (`n_init = 10`): different seeds give inertia ≈ 4294.5 and ARI ≥ 0.976 against seed 42 across the seeds tested, so the clustering is essentially independent of the seed.

**`random` vs `k-means++` initialization** (100 seeds, `n_init = 1`):

| Init | Mean inertia | Std | Mean iterations | Near-optimal rate | Mean ARI vs main result |
|---|---:|---:|---:|---:|---:|
| random | 4295.62 | 1.03 | 15.8 | 46% | 0.947 |
| k-means++ | 4295.57 | 0.99 | 16.0 | 45% | 0.950 |

At K = 3 on this dataset the two initializations are **practically equivalent**. The difference matters more at larger K (the near-optimal rate drops sharply at K = 5 and 8; see `results/18_k_effect.csv`).

**Effect of `n_init`:**

| `n_init` | Mean inertia | Std | Mean ARI vs main result |
|:-:|---:|---:|---:|
| 1 | 4295.61 | 0.989 | 0.951 |
| 3 | 4295.01 | 0.762 | 0.966 |
| 10 | 4294.52 | 0.027 | 0.984 |

Going from `n_init = 1` to 10 reduces the inertia standard deviation about 36×, so the main model uses `n_init = 10`.

## 6. Limitations

- **Weak cluster structure.** Silhouette ≈ 0.19, and K = 2 vs K = 3 is nearly a tie. K = 3 was chosen for clinical interpretability, not because the metrics clearly favor it.
- **Clusters are not a classifier.** ARI = 0.14 and NMI = 0.11 show low agreement with `Outcome`.
- **Heavy missingness.** Insulin is missing 48.7% and SkinThickness 29.6%, both median-imputed, so cluster profiles on these two features are less reliable.
- **Cluster names involve interpretation.** They partly rely on each cluster's `Outcome` rate.
- **K-Means assumes compact, roughly spherical clusters** and is sensitive to scaling, outliers, and initialization.
- **Small, narrow sample:** 768 women from one specific population, which limits generalization.
- **Not a medical diagnosis** and does not establish causal relationships.

## 7. Repository Structure

```text
diabetes-clustering-ml/
├── DoAn_PhanCum_Pima_KMeans.ipynb   # Full pipeline: EDA → preprocessing → K-Means → DBSCAN
├── pima.csv                         # Dataset
├── figures/                         # Figures used in the report (EDA, choosing K, PCA, heatmap...)
├── results/                         # Result tables (CSV) and summary.json
├── requirements.txt
├── LICENSE
└── README.md
```

Tables in `results/` are numbered in notebook execution order (e.g. `04_choose_k.csv`, `08_cluster_profile.csv`, `11_algorithm_comparison.csv`); `summary.json` summarizes the final model's configuration and metrics.

## 8. Getting Started

**Google Colab:** click the **Open in Colab** badge above. The notebook detects Colab and mounts Google Drive. When running this way, change `BASE_DIR` in cell 0.2 to the folder that contains `pima.csv`.

**Local:**

```bash
git clone https://github.com/danngoc6789-boop/diabetes-clustering-ml.git
cd diabetes-clustering-ml
pip install -r requirements.txt
jupyter notebook DoAn_PhanCum_Pima_KMeans.ipynb
```

Locally, the notebook uses `BASE_DIR = "."`, reads `pima.csv` from the current folder, and writes to `figures/` and `results/`. Run the cells in order to reproduce all results (`SEED = 42`).

## 9. Technologies

| Category | Tools |
|---|---|
| Language | Python |
| Data | Pandas, NumPy, SciPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn (K-Means, DBSCAN, PCA, evaluation metrics) |
| Environment | Google Colab, Jupyter Notebook |

## 10. Data Source

Pima Indians Diabetes Database, released by the National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK) and distributed through the UCI Machine Learning Repository and Kaggle.

---

*This project is for educational and analytical purposes only. It is not intended for medical diagnosis or clinical decision-making.*
