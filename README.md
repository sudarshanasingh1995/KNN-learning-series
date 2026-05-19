# KNN-learning-series
Build and explore the K-Nearest Neighbors (KNN) algorithm through 30 hands-on Python programs covering classification, normalization, distance metrics, accuracy comparison, dataset experimentation, and KNN vs Logistic Regression using Scikit-learn.
# 30 Days of K-Nearest Neighbors (KNN)

Welcome to the **30 Days of K-Nearest Neighbors (KNN)** repository! This project contains a curated collection of 30 Python scripts designed to take you from the core mathematical foundations of KNN to advanced, real-world machine learning implementations.

The collection covers distance metrics, synthetic classification/regression, hyperparameter tuning ($K$-value optimization), feature scaling, and handling high-dimensional data.

---

## 📂 Repository Structure & Program Directory

The repository is organized progressively to help you master instance-based learning:

### 1. Fundamentals & Core Distance Metrics (`01` - `06`)
* **`01_knn_basic_1d.py`** & **`02_knn_basic_2d.py`**: Basic classification using 1D and 2D feature spaces.
* **`03_distance_euclidean.py`**: Implementation and visualization of Euclidean distance.
* **`04_distance_manhattan.py`**: Working with Manhattan (Taxicab) distance tracking.
* **`05_distance_minkowski.py`**: Generalizing distances using the Minkowski formula.
* **`06_knn_from_scratch.py`**: A pure NumPy implementation of the KNN algorithm without Scikit-Learn.

### 2. Real-World Datasets (`07` - `12`)
* **`07_iris_classification.py`**: The classic Iris dataset multi-class workflow.
* **`08_wine_recognition.py`**: Chemical analysis classification using KNN.
* **`09_breast_cancer_diagnosis.py`**: Utilizing KNN for medical anomaly detection.
* **`10_diabetes_prediction.py`**: Predicting diagnostic outcomes based on patient metrics.
* **`11_housing_prices_regression.py`**: Transitioning KNN from classification to a continuous regression task.
* **`12_synthetic_blobs.py`**: Benchmark testing on generated isotropic Gaussian blobs.

### 3. Hyperparameter Tuning & Optimization (`13` - `18`)
* **`13_tuning_k_value.py`**: Iterating through different $K$ values to find the sweet spot.
* **`14_elbow_method.py`**: Plotting error rates to visually pinpoint the optimal $K$.
* **`15_cross_validation.py`**: Using K-Fold cross-validation for robust parameter selection.
* **`16_weight_uniform_vs_distance.py`**: Comparing uniform weights against distance-inverse weights (`weights='distance'`).
* **`17_algorithm_brute_vs_kd_tree.py`**: Benchmarking computational speeds: Brute Force vs. KD-Tree.
* **`18_algorithm_ball_tree.py`**: Utilizing Ball-Trees for faster querying in higher dimensions.

### 4. Data Preprocessing & Curse of Dimensionality (`19` - `24`)
* **`19_scaling_effect.py`**: Visual proof of why KNN fails miserably without Standardization/Normalization.
* **`20_minmax_vs_standard.py`**: Comparing MinMaxScaler vs. StandardScaler impacts on nearest neighbors.
* **`21_curse_of_dimensionality.py`**: Demonstrating how distance metrics break down as feature columns scale upward.
* **`22_pca_reduction.py`**: Pairing Principal Component Analysis (PCA) with KNN to compress feature spaces.
* **`23_imputation_knn.py`**: Using `KNNImputer` to accurately fill in missing values within data arrays.
* **`24_outlier_detection.py`**: Identifying data anomalies using local neighborhood density.

### 5. Advanced Challenges & Decision Boundaries (`25` - `30`)
* **`25_imbalanced_classes.py`**: Strategies for when one class drastically outnumbers another.
* **`26_multilabel_knn.py`**: Assigning multiple target labels to a single data instance.
* **`27_visualize_boundaries_2d.py`**: Plotting the characteristic "wavy" decision boundaries of KNN.
* **`28_visualize_k_impact.py`**: Step-by-step visual plots showing how low $K$ causes overfitting and high $K$ causes underfitting.
* **`29_large_scale_approximate.py`**: An introduction to Approximate Nearest Neighbors (ANN) concepts.
* **`30_final_pipeline.py`**: A complete end-to-end production pipeline handling pipeline scaling, grid search, and final reporting.

---

## 🛠️ Getting Started

### Prerequisites
Make sure you have Python 3.x installed along with the core data science stack:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
