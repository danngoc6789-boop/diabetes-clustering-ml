# Diabetes Patient Clustering Using K-Means

An unsupervised machine learning project that explores and groups patients based on clinical characteristics using the K-Means clustering algorithm and the Pima Indians Diabetes dataset.

## Project Overview

This project aims to identify groups of patients with similar clinical characteristics through unsupervised clustering. Instead of directly predicting whether a patient has diabetes, the model discovers patterns and similarities within the dataset to support patient group analysis.

## Objectives

- Explore and analyze the Pima Indians Diabetes dataset.
- Preprocess data by handling missing values and outliers.
- Apply feature selection and standardization.
- Implement K-Means from scratch using NumPy.
- Apply K-Means using Scikit-learn.
- Determine the optimal number of clusters using multiple evaluation metrics.
- Analyze cluster characteristics and compare them with the actual diabetes outcome labels.

## Algorithms & Techniques

- K-Means Clustering
- K-Means++
- Principal Component Analysis (PCA)
- DBSCAN (comparison)

## Evaluation Metrics

- Inertia (WCSS)
- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Index
- Adjusted Rand Index (ARI)
- Normalized Mutual Information (NMI)

## Dataset

The project uses the Pima Indians Diabetes dataset, containing 768 patient samples, 8 numerical clinical features, and 1 binary outcome label.

## Disclaimer

This project is developed for educational and analytical purposes. The clustering results are not intended for medical diagnosis or to replace professional medical evaluation.
