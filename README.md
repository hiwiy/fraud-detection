# Fraud Detection for E-Commerce and Bank Transactions

## Project Overview

This project was completed as part of the 10 Academy Artificial Intelligence Mastery Program (Week 5 & 6 Challenge).

The objective is to build and evaluate machine learning models capable of detecting fraudulent transactions across two different financial transaction datasets:

1. E-commerce transaction data containing user, device, behavioral, and geolocation information.
2. Bank credit card transaction data containing anonymized PCA-transformed features.

The project focuses on:

* Data preprocessing and cleaning
* Exploratory Data Analysis (EDA)
* Geolocation enrichment using IP-to-country mapping
* Feature engineering
* Handling severe class imbalance
* Fraud classification modeling
* Model evaluation using metrics appropriate for imbalanced datasets

---

## Business Problem

Fraudulent transactions cause significant financial losses and damage customer trust.

A successful fraud detection system must balance:

* False Positives: Legitimate transactions incorrectly flagged as fraud.
* False Negatives: Fraudulent transactions that go undetected.

Since fraud cases are rare, traditional accuracy metrics are misleading. This project prioritizes metrics designed for imbalanced classification problems such as:

* F1 Score
* Precision
* Recall
* Precision-Recall AUC (AUC-PR)

---

## Project Structure

```text
fraud-detection/
├── .github/
├── .vscode/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── eda-fraud-data.ipynb
│   ├── eda-creditcard.ipynb
│   ├── feature-engineering.ipynb
│   ├── modeling.ipynb
│   └── shap-explainability.ipynb
├── src/
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── geolocation.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   └── model_evaluation.py
├── models/
├── tests/
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Datasets

### Fraud_Data.csv

E-commerce transaction dataset containing:

* User information
* Device information
* Browser and traffic source
* Transaction value
* Signup and purchase timestamps
* Fraud labels

Target Variable:

```text
class
1 = Fraud
0 = Legitimate
```

### IpAddress_to_Country.csv

Maps IP address ranges to countries and is used for geolocation enrichment.

### creditcard.csv

Credit card transaction dataset with PCA-transformed features.

Target Variable:

```text
Class
1 = Fraud
0 = Legitimate
```

---

# Task 1: Data Analysis and Preprocessing

## Data Cleaning

The following preprocessing steps were performed:

* Removed duplicate records
* Converted datetime columns
* Verified data types
* Checked and handled missing values
* Standardized categorical variables

---

## Exploratory Data Analysis

### Fraud Dataset

Shape:

```text
151,112 rows × 11 columns
```

Class Distribution:

| Class      | Percentage |
| ---------- | ---------- |
| Legitimate | 90.64%     |
| Fraud      | 9.36%      |

### Credit Card Dataset

Shape:

```text
283,726 rows × 31 columns
```

Class Distribution:

| Class      | Percentage |
| ---------- | ---------- |
| Legitimate | 99.83%     |
| Fraud      | 0.17%      |

The credit card dataset exhibits severe class imbalance.

---

## Geolocation Integration

IP addresses were converted into numerical values and mapped to countries using range-based matching.

Key findings:

* United States generated the highest number of transactions.
* Country-level patterns contributed useful fraud detection signals.
* Geolocation information improved the feature set available to machine learning models.

---

## Feature Engineering

The following features were engineered:

### Temporal Features

* time_since_signup
* hour_of_day
* day_of_week

### Behavioral Features

* device_transaction_count

### Geolocation Features

* country

---

## Key EDA Findings

### Device Reuse

Fraudulent transactions frequently originated from devices associated with multiple transactions.

Median Device Transaction Count:

| Class      | Median |
| ---------- | ------ |
| Legitimate | 1      |
| Fraud      | 8      |

### Time Since Signup

Fraudulent purchases often occurred immediately after account creation.

This became one of the strongest predictors of fraud.

---

## Class Imbalance Handling

SMOTE (Synthetic Minority Oversampling Technique) was applied only to the training data.

Benefits:

* Prevented information leakage
* Improved minority-class representation
* Improved model learning for fraud cases

---

# Task 2: Model Building and Evaluation

## Data Preparation

* Stratified Train-Test Split
* One-Hot Encoding for categorical variables
* Standard Scaling for numerical features
* SMOTE applied to training data only


## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* Imbalanced-Learn
* XGBoost
* SHAP
* Joblib
* Jupyter Notebook

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd fraud-detection
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate:

Windows:

```bash
.venv\Scripts\activate
```

Linux/Mac:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
