# Diabetes Patient Clustering | K-Means

An unsupervised learning study exploring patient subgroups in the Pima Indians Diabetes dataset through K-Means clustering. This project focuses on clinical data preprocessing, feature selection, cluster validation, model stability, and the interpretation of patient profiles.

---

## 1. Problem Statement

Patients with similar clinical measurements may exhibit different underlying characteristics and metabolic profiles. However, traditional binary labels do not necessarily capture the diversity among individuals.

This project investigates whether unsupervised clustering can identify meaningful patient subgroups based on clinical attributes, without using the diabetes outcome label during model training.

The objective is to explore patterns within the dataset, evaluate clustering quality, and examine how the resulting groups relate to the original diabetes outcome.

## 2. Objectives

- Explore clinical data through exploratory data analysis (EDA).
- Identify and handle missing values and outliers.
- Evaluate the impact of feature selection on clustering performance.
- Implement K-Means from scratch using NumPy.
- Compare the custom implementation with Scikit-learn.
- Determine the number of clusters using multiple evaluation criteria.
- Investigate the impact of initialization methods and random seeds.
- Analyze cluster characteristics and compare them with the original outcome labels.
- Benchmark K-Means against DBSCAN.

## 3. Dataset

**Pima Indians Diabetes Dataset**

| Attribute | Description |
|---|---|
| Samples | 768 patients |
| Features | 8 numerical clinical attributes |
| Target | Outcome (0 / 1) |
| Task | Unsupervised clustering |

### Features

- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

The `Outcome` variable is excluded from the clustering input and used only for external evaluation and post-clustering analysis.

## 4. Methodology

The project follows a structured machine learning workflow:

**Data Exploration → Preprocessing → Feature Selection → Standardization → Clustering → Evaluation → Interpretation**

### 4.1 Exploratory Data Analysis

- Distribution analysis of numerical features.
- Outlier inspection using boxplots.
- Correlation analysis.
- Examination of the target label distribution.

### 4.2 Data Preprocessing

- Handling invalid zero values representing missing measurements.
- Missing value imputation.
- Outlier detection and treatment using the Interquartile Range (IQR) method.
- Feature selection.
- Z-score standardization.

### 4.3 Clustering Models

**K-Means (Custom Implementation)**

Implemented using NumPy to examine the underlying clustering process, including centroid initialization, distance calculation, cluster assignment, centroid updates, and convergence.

**K-Means (Scikit-learn)**

Used as a reference implementation to validate the custom model and conduct experiments with different configurations.

**DBSCAN**

Used as a comparative clustering method to investigate density-based grouping and noise detection.

## 5. Model Evaluation

### Internal Evaluation

| Metric | Purpose | Preferred Direction |
|---|---|---|
| Inertia (WCSS) | Measure within-cluster variation | Lower |
| Silhouette Score | Evaluate cluster separation and cohesion | Higher |
| Davies–Bouldin Index | Measure similarity between clusters | Lower |
| Calinski–Harabasz Index | Evaluate between-cluster dispersion | Higher |

### External Evaluation

External metrics are calculated by comparing cluster assignments with the original `Outcome` labels.

- Adjusted Rand Index (ARI)
- Normalized Mutual Information (NMI)
- Homogeneity
- Completeness

The original outcome labels are not used to train the clustering models.

## 6. Experiments & Analysis

The experiments investigate the following aspects:

- **Feature Selection:** Comparing different feature sets and their impact on clustering quality.
- **Optimal K Selection:** Evaluating candidate cluster counts using the Elbow method and multiple internal metrics.
- **Implementation Comparison:** Comparing custom K-Means with Scikit-learn under equivalent configurations.
- **Initialization & Stability:** Investigating random initialization, K-Means++, random seeds, and repeated runs.
- **Cluster Profiling:** Analyzing clinical characteristics and identifying distinctive patterns across patient groups.
- **Outcome Comparison:** Examining the distribution of diabetes outcome labels within each cluster.
- **Algorithm Comparison:** Evaluating K-Means against DBSCAN.

## 7. Results

The final clustering configuration is selected based on a combination of clustering metrics, cluster interpretability, and experimental observations.

The resulting clusters are further analyzed through feature distributions, cluster centroids, and PCA-based visualizations.

> Detailed quantitative results, visualizations, and cluster interpretations are presented in the project notebook.

## 8. Technologies

| Category | Tools |
|---|---|
| Language | Python |
| Data Manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Dimensionality Reduction | PCA |
| Environment | Google Colab, Jupyter Notebook |

## 9. Repository Structure

```text
diabetes-patient-clustering-kmeans/
│
├── DoAn_PhanCum_Pima_KMeans.ipynb
├── README.md
└── requirements.txt
```

## 10. Getting Started

### Clone the Repository

```bash
git clone https://github.com/your-username/diabetes-patient-clustering-kmeans.git
cd diabetes-patient-clustering-kmeans
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Notebook

Open the notebook using Jupyter Notebook or Google Colab.

Run the cells sequentially to reproduce the data preprocessing, model training, evaluation, and visualization workflow.

The dataset must be provided according to the dataset-loading instructions in the notebook.

## 11. Limitations

- K-Means requires the number of clusters to be specified in advance.
- Clustering results are sensitive to feature selection, scaling, and initialization.
- K-Means assumes clusters are relatively compact and approximately spherical.
- The dataset may not represent broader or more diverse populations.
- Cluster assignments do not establish clinical diagnoses or causal relationships.

## 12. Conclusion

This project demonstrates an end-to-end unsupervised learning workflow for analyzing clinical data, from data preprocessing and feature selection to clustering evaluation and interpretation.

By implementing K-Means from scratch and comparing it with established libraries and alternative algorithms, the project provides a practical study of clustering behavior, evaluation methodology, and the challenges of applying machine learning to healthcare data.

---

*This project is intended for educational and analytical purposes only. It is not designed for medical diagnosis or clinical decision-making.*
