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
* Explanning and making the model's decision tranparent using SHAP, which determines the features and how they contribute to the models prediction.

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

---

## Models Evaluated

### Logistic Regression

Used as an interpretable baseline model.

### Random Forest

Used to capture nonlinear relationships and feature interactions.

### XGBoost

Used as the final boosting-based ensemble model.

---

## Model Performance

### Test Set Results

| Model               | F1 Score | AUC-PR |
| ------------------- | -------- | ------ |
| Logistic Regression | 0.615    | 0.659  |
| Random Forest       | 0.599    | 0.703  |
| XGBoost             | 0.685    | 0.705  |

### Cross Validation Results

| Model               | Mean F1 | Mean AUC-PR |
| ------------------- | ------- | ----------- |
| Logistic Regression | 0.760   | 0.906       |
| Random Forest       | 0.862   | 0.969       |

---

## Model Selection

XGBoost was selected as the final model because it achieved:

* Highest F1 Score
* Highest Precision-Recall AUC
* Strong fraud detection capability
* Ability to capture nonlinear fraud behavior

---
# Task 3: Model Explainability

## Explainability Objective

Fraud detection systems operate in high-stakes financial environments where model decisions must be transparent and interpretable.

To understand the factors influencing fraud predictions, SHAP (SHapley Additive exPlanations) was applied to the selected XGBoost model.

The analysis provides both:

* Global explanations (feature importance across the entire dataset)
* Local explanations (individual transaction-level explanations)

---

## SHAP Summary Analysis

SHAP summary plots were generated to evaluate the overall impact of each feature on fraud predictions.

### Top 10 Most Important Features

| Rank | Feature                  | Importance |
| ---- | ------------------------ | ---------- |
| 1    | device_transaction_count | 1.423      |
| 2    | time_since_signup        | 0.589      |
| 3    | day_of_week              | 0.434      |
| 4    | hour_of_day              | 0.320      |
| 5    | country_United States    | 0.140      |
| 6    | age                      | 0.137      |
| 7    | sex_M                    | 0.104      |
| 8    | purchase_value           | 0.080      |
| 9    | sex_F                    | 0.074      |
| 10   | country_Unknown          | 0.051      |

---

## SHAP Interpretation

### Device Transaction Count

The most influential predictor was device_transaction_count.

Transactions originating from devices associated with many purchases significantly increased fraud probability.

This finding aligns with the exploratory analysis where fraudulent transactions were commonly linked to devices reused across multiple transactions.

---

### Time Since Signup

The second most important feature was time_since_signup.

Fraudulent purchases frequently occurred immediately after account creation, while legitimate users generally exhibited much longer account histories before making purchases.

This behavior is consistent with common fraud patterns where attackers create accounts solely to execute rapid fraudulent transactions.

---

### Temporal Features

Features such as hour_of_day and day_of_week contributed meaningfully to fraud prediction.

The model identified differences in transaction timing between fraudulent and legitimate activity.

---

### Geographic Features

Country-level information obtained through IP geolocation contributed to fraud detection performance.

This indicates that geographic context provides additional information useful for identifying suspicious transactions.

---

### Demographic Features

Demographic variables such as age and gender contributed less to prediction performance compared to behavioral and device-related features.

This suggests that transaction behavior is a stronger indicator of fraud than customer demographics.

---

## Local Explanations

Individual SHAP waterfall plots were generated for:

* True Positive transaction
* False Positive transaction
* False Negative transaction

These plots demonstrated how specific feature values influenced individual fraud predictions and provided transparency into model decisions.

---

# Business Recommendations

Based on the findings from feature importance analysis and SHAP explanations, the following recommendations are proposed.

## 1. Apply Enhanced Verification to Newly Created Accounts

Transactions occurring shortly after account registration should trigger additional verification procedures such as:

* Multi-factor authentication
* Device verification
* Manual review for high-value purchases

This recommendation is supported by the strong predictive power of time_since_signup.

---

## 2. Implement Device-Based Risk Scoring

Devices associated with unusually high transaction counts should be assigned elevated fraud risk scores.

Potential actions include:

* Device fingerprinting
* Transaction velocity monitoring
* Device reputation scoring

Device reuse was identified as the strongest fraud indicator in the model.

---

## 3. Strengthen Geographic Risk Monitoring

Transactions originating from high-risk regions or unknown locations should receive additional scrutiny.

Possible controls include:

* Geo-risk scoring
* Adaptive authentication
* Region-specific fraud thresholds

---

## 4. Incorporate Behavioral Fraud Rules

Behavioral patterns such as transaction timing and purchasing behavior should be integrated into real-time fraud monitoring systems.

Behavioral indicators consistently outperformed demographic attributes.

---

## 5. Prioritize Explainable Fraud Detection

Financial institutions should complement predictive models with explainability tools such as SHAP to ensure transparency, facilitate investigations, and support regulatory compliance.

---

# Conclusion

This project developed an end-to-end fraud detection pipeline for both e-commerce and credit card transaction data.

The workflow included:

* Data cleaning and preprocessing
* Exploratory data analysis
* Geolocation enrichment
* Feature engineering
* Class imbalance handling using SMOTE
* Model training and evaluation
* Explainable AI using SHAP

Among the evaluated models, XGBoost achieved the strongest overall performance with:

* F1 Score: 0.685
* Precision-Recall AUC: 0.705

SHAP analysis revealed that device reuse and rapid post-signup purchasing behavior are the most influential drivers of fraudulent activity.

The resulting system demonstrates how machine learning and explainable AI can be combined to support accurate, transparent, and actionable fraud detection in financial services.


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
```

---
