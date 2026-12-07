# Unsupervised Anomaly & Fraud Detection on Financial Transactions

## Project Overview

This project focuses on detecting fraudulent financial transactions using **Unsupervised Machine Learning (Anomaly Detection)** techniques.

Financial fraud detection is a challenging problem because fraudulent transactions represent a very small proportion of the overall transaction dataset. Traditional classification approaches may struggle with this extreme class imbalance.

To address this problem, this project implements and evaluates three unsupervised anomaly detection algorithms:

1. Isolation Forest
2. Local Outlier Factor (LOF)
3. One-Class Support Vector Machine (One-Class SVM)

The objective is to identify unusual transaction patterns that may indicate fraudulent activity and compare the performance of different anomaly detection algorithms.

## Problem Statement

Financial transaction datasets are highly imbalanced, with legitimate transactions significantly outnumbering fraudulent ones.

The challenge is to identify fraudulent transactions while minimizing false alarms.

This project investigates how effectively unsupervised machine learning algorithms can detect anomalous transactions without relying on traditional supervised classification during model learning.

## Dataset Information

**Dataset:** Transaction Dataset

**Total Transactions:** 284,807

**Total Features:** 30

**Target Column:** `Class`

| Class     | Description             | Transactions |
| --------- | ----------------------- | -----------: |
| 0         | Legitimate Transactions |      284,315 |
| 1         | Fraudulent Transactions |          492 |
| **Total** |                         |  **284,807** |

**Fraud Percentage:** Approximately 0.173%

The dataset contains the following features:

- `Time`: Time elapsed between the first transaction and the transaction being recorded.
- `Amount`: Transaction amount.
- `V1` to `V28`: Anonymized numerical transaction features.
- `Class`: Target variable (0 = Legitimate, 1 = Fraudulent).

## Technologies & Libraries Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Project Workflow

The project follows these major steps:

1. Data Loading and Exploration
2. Data Cleaning and Preprocessing
3. Train-Test Splitting
4. Feature Transformation and Scaling
5. Unsupervised Model Training
6. Model Evaluation
7. Performance Comparison
8. Model Selection and Recommendation

## Data Preprocessing

### 1. Train-Test Splitting

The dataset was divided into training and testing sets using `StratifiedShuffleSplit`.

The `Class` column was used as the stratification reference to preserve the original class distribution across both datasets.

This is particularly important because the dataset contains a very small percentage of fraudulent transactions.

### 2. Feature Scaling and Transformation

Two preprocessing techniques were applied:

- `StandardScaler`: Standardizes the `Amount` feature.
- `PowerTransformer`: Applies the Yeo-Johnson transformation to the `Time` feature to make its distribution more suitable for model training.

## Unsupervised Machine Learning Algorithms

### 1. Isolation Forest

Isolation Forest is an anomaly detection algorithm that identifies anomalies by isolating observations using randomly selected features and split values.

Anomalies generally require fewer splits to become isolated compared with normal observations.

**Objective:** Identify unusual financial transactions that deviate from normal transaction patterns.

### 2. Local Outlier Factor (LOF)

Local Outlier Factor identifies anomalies by comparing the local density of a transaction with the density of its neighboring transactions.

Transactions with significantly lower local density are considered potential anomalies.

**Objective:** Detect transactions that exhibit unusual local behavioral patterns.

### 3. One-Class Support Vector Machine

One-Class SVM is an unsupervised anomaly detection algorithm that learns a boundary around the majority of the data.

Observations falling outside the learned boundary are classified as potential anomalies.

**Objective:** Identify transactions that significantly deviate from the learned data distribution.

## Model Evaluation Metrics

Because this dataset is extremely imbalanced, accuracy alone is not a reliable performance indicator.

The following evaluation metrics were used:

| Metric    | Purpose                                                                             |
| --------- | ----------------------------------------------------------------------------------- |
| Precision | Measures how many predicted frauds are actually fraudulent.                         |
| Recall    | Measures how many actual fraudulent transactions are detected.                      |
| PR-AUC    | Measures the precision-recall trade-off across different classification thresholds. |

**Why PR-AUC?**

Precision-Recall AUC is particularly useful for highly imbalanced classification problems because it evaluates the relationship between precision and recall across different decision thresholds.

The fraud base rate in the complete dataset is approximately 0.0017. Therefore, a PR-AUC close to this value indicates performance close to the random-ranking baseline.

## Results Interpretation

### 1. Local Outlier Factor (LOF)

LOF demonstrated the weakest performance among the three algorithms.

- Detected only 11 out of 95 fraudulent transactions.
- Missed 84 fraudulent transactions.
- Achieved a PR-AUC of 0.002, which is close to the random-ranking baseline of approximately 0.0017.

**Conclusion:** LOF performed poorly for this particular dataset and experimental configuration.

### 2. One-Class SVM

One-Class SVM achieved the strongest overall detection performance.

- Detected 79 out of 95 fraudulent transactions.
- Achieved approximately 83.16% recall.
- Missed only 16 fraudulent transactions.
- Achieved the highest PR-AUC of 0.119.

**Conclusion:** One-Class SVM demonstrated the best ranking performance and highest fraud detection recall among the evaluated models.

### 3. Isolation Forest

Isolation Forest delivered competitive fraud detection performance.

- Detected 75 out of 95 fraudulent transactions.
- Achieved approximately 78.95% recall.
- Produced 2,211 false-positive alerts.
- Achieved slightly higher precision (0.033) than One-Class SVM (0.028).

**Conclusion:** Isolation Forest provides a practical alternative with fewer false-positive alerts and potentially lower computational overhead.

## Final Model Recommendation

Based on the experimental results, the choice between One-Class SVM and Isolation Forest depends on the operational requirements of the fraud detection system.

**One-Class SVM – Best Detection Performance**

Recommended when missing fraudulent transactions is more costly than investigating additional alerts.

Reasons:

- Highest recall (83.16%).
- Highest PR-AUC (0.119).
- Lowest number of missed fraudulent transactions.

**Isolation Forest – Practical Operational Alternative**

Recommended when computational efficiency and investigation capacity are important.

Reasons:

- Competitive recall (78.95%).
- Higher precision than One-Class SVM.
- Approximately 511 fewer false-positive alerts.
- Generally more scalable for large datasets.

**Overall Winner: One-Class SVM**

One-Class SVM is the preferred model based on the current experimental results because it achieves the highest recall and PR-AUC.

However, Isolation Forest may be preferable in a production environment where computational resources and manual investigation capacity are limited.

## Key Learnings

- Understanding the challenges of highly imbalanced datasets.
- Implementing unsupervised machine learning algorithms for anomaly detection.
- Applying feature scaling and transformation techniques.
- Performing stratified train-test splitting.
- Evaluating anomaly detection models using Precision, Recall, and PR-AUC.
- Comparing models based on detection performance and operational requirements.
- Understanding the trade-off between fraud detection and false-positive alerts.

## Future Improvements

- Hyperparameter tuning for all three algorithms.
- Experimenting with different contamination and threshold settings.
- Evaluating additional anomaly detection algorithms.
- Optimizing false-positive rates without significantly reducing recall.
- Improving model scalability for large transaction datasets.
- Developing a real-time fraud detection application.
- Exploring explainable AI techniques to understand why transactions are flagged as anomalous.

## Disclaimer

This project is developed for educational and experimental purposes. The models identify statistical anomalies and do not independently establish whether a transaction is fraudulent. Further validation, threshold optimization, and real-world testing are necessary before production deployment.

---

**Project Category:** Unsupervised Machine Learning | Anomaly Detection | Financial Fraud Detection

**Primary Algorithms:** Isolation Forest, Local Outlier Factor, One-Class SVM

**Primary Evaluation Metrics:** Precision, Recall, PR-AUC

---

## 👨‍💻 Author

**Ayub**

Engineering Student | Aspiring Data Scientist / Machine Learning Intern

---
