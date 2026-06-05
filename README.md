# 📊 Customer Churn Prediction

## 🚀 Live Application

### Streamlit Deployment

🔗 https://customer-churn-prediction-cguuqpfdvyehctxsxbvxlz.streamlit.app/

### GitHub Repository

🔗 https://github.com/BharatTupe/Customer-Churn-Prediction

---

# 📌 Project Overview

Customer churn is one of the most significant challenges faced by subscription-based businesses. Retaining existing customers is considerably more cost-effective than acquiring new ones.

This project develops an end-to-end Machine Learning solution to predict customer churn probability using customer demographics, account information, subscribed services, and billing data. The goal is to identify customers at risk of leaving and help businesses implement proactive retention strategies.

The project covers the complete Machine Learning lifecycle, including:

* Exploratory Data Analysis (EDA)
* Data Cleaning & Preprocessing
* Feature Engineering
* Machine Learning Model Development
* Hyperparameter Tuning using GridSearchCV
* Model Evaluation & Comparison
* Explainability using SHAP
* Streamlit Deployment

Users can enter customer details and receive real-time churn predictions along with churn probability scores.

---

# 🎯 Business Problem

Customer churn directly impacts revenue and long-term business growth.

By predicting churn before it occurs, businesses can:

* Improve customer retention
* Reduce revenue loss
* Design targeted marketing campaigns
* Increase customer lifetime value
* Make data-driven business decisions

---

# 📊 Dataset Information

This project uses the Telco Customer Churn Dataset.

### Dataset Source

Kaggle Telco Customer Churn Dataset

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

### Dataset Summary

* Total Records: 7043
* Features: 21
* Target Variable: Churn

### Feature Categories

#### Customer Demographics

* Gender
* Senior Citizen
* Partner
* Dependents

#### Account Information

* Tenure
* Contract Type
* Paperless Billing
* Payment Method

#### Services Subscribed

* Phone Service
* Multiple Lines
* Internet Service
* Online Security
* Online Backup
* Device Protection
* Tech Support
* Streaming TV
* Streaming Movies

#### Billing Information

* Monthly Charges
* Total Charges

### Target Variable

* Churn = Yes
* Churn = No

---

# 🔍 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand customer behavior, identify churn patterns, and uncover important business insights before model development.

## EDA Steps Performed

### Dataset Inspection

* Checked dataset shape and dimensions
* Examined data types using `info()`
* Generated summary statistics using `describe()`

### Target Variable Analysis

* Analyzed customer churn distribution using `value_counts()`
* Evaluated the proportion of churned and retained customers

### Numerical Feature Analysis

#### Customer Tenure

* Visualized tenure distribution using histograms
* Compared tenure distribution across churn categories using boxplots

#### Monthly Charges

* Examined monthly charges distribution
* Identified spending patterns among customers
* Compared monthly charges for churned and non-churned customers

#### Total Charges

* Analyzed total customer spending
* Identified potential outliers using boxplots

### Customer Behavior Analysis

#### Contract Type vs Churn

Analyzed the relationship between:

* Contract Type
* Internet Service
* Customer Churn

using count-based visualizations.

### Key Finding

Customers with:

* Month-to-Month contracts
* Fiber Optic Internet Service

were significantly more likely to churn compared to customers with longer-term contracts.

---

# 📊 Key Business Insights

### 📌 Customer Tenure

Customers with shorter tenure exhibited a higher likelihood of churning, indicating that customer retention efforts should focus on newly acquired customers.

### 📌 Contract Type

Month-to-month contract customers showed the highest churn rates, while customers on one-year and two-year contracts were more likely to stay.

### 📌 Internet Service

Customers subscribed to Fiber Optic Internet Service demonstrated a higher churn tendency than those using DSL or having no internet service.

### 📌 Monthly Charges

Customers with higher monthly charges were more likely to churn, suggesting price sensitivity among certain customer segments.

### 📌 Total Charges

Long-term customers accumulated higher total charges and generally showed lower churn rates due to longer service relationships.


# ⚙️ Data Preprocessing Pipeline

A fully automated preprocessing pipeline was built using Scikit-Learn.

## Numerical Features

* Tenure
* MonthlyCharges
* TotalCharges

### Processing Steps

* Missing Value Imputation
* Standard Scaling

## Categorical Features

### Processing Steps

* Missing Value Imputation
* One-Hot Encoding

### Tools Used

* ColumnTransformer
* SimpleImputer
* StandardScaler
* OneHotEncoder
* Pipeline

This ensures reproducibility and prevents data leakage during model training.

---

# 🤖 Machine Learning Models

Multiple classification models were trained and compared.

## Models Evaluated

### Logistic Regression

* Baseline interpretable model
* High recall performance
* Easy to explain to business stakeholders

### Random Forest

* Ensemble-based algorithm
* Captures complex non-linear relationships
* Best overall model performance

### AdaBoost

* Sequential boosting algorithm
* Improves difficult-to-classify samples

### Gradient Boosting

* Strong predictive performance
* High accuracy and precision

### LightGBM

* Efficient gradient boosting framework
* Fast training and scalable

### XGBoost

* Advanced gradient boosting algorithm
* Excellent handling of structured tabular data

---

# 📈 Model Performance Comparison

| Model               | ROC-AUC   | F1 Score  | Precision | Recall    | Accuracy  |
| ------------------- | --------- | --------- | --------- | --------- | --------- |
| Logistic Regression | 0.771     | 0.634     | 0.518     | **0.816** | 0.749     |
| Random Forest       | **0.851** | **0.638** | 0.528     | 0.806     | 0.757     |
| AdaBoost            | 0.849     | 0.605     | 0.662     | 0.558     | 0.807     |
| Gradient Boosting   | 0.850     | 0.597     | **0.680** | 0.533     | **0.809** |
| LightGBM            | 0.844     | 0.621     | 0.511     | 0.791     | 0.743     |
| XGBoost             | 0.848     | 0.633     | 0.521     | 0.806     | 0.751     |

---

# 🏆 Final Model Selection

## Random Forest Classifier

Random Forest was selected as the final model because it achieved:

* Highest ROC-AUC Score (0.851)
* Highest F1 Score (0.638)
* Strong Recall (0.806)
* Balanced Precision and Recall

### Why ROC-AUC Matters

ROC-AUC measures the model's ability to distinguish between churning and non-churning customers across all classification thresholds.

A higher ROC-AUC indicates better overall classification performance.

---

# ⚖️ Threshold Optimization

Instead of relying solely on the default probability threshold of 0.5, different thresholds were evaluated to optimize business objectives.

This allows organizations to balance:

* Precision (reducing false alarms)
* Recall (capturing more churn customers)

Threshold optimization enables businesses to customize retention strategies according to their risk tolerance.

---

# 🔍 Model Explainability Using SHAP

To improve transparency and trust in predictions, SHAP (SHapley Additive Explanations) was implemented.

### SHAP Provides

* Global Feature Importance
* Local Prediction Explanations
* Individual Customer-Level Insights

### Key SHAP Insights

📉 Low Tenure → Higher Churn Risk

📉 Month-to-Month Contracts → Major Churn Driver

📈 Higher Monthly Charges → Increased Churn Probability

📉 Lack of Security & Support Services → Higher Churn Risk

These insights help businesses understand not only who is likely to churn, but also why.

---

# 💡 Business Recommendations

Based on model findings:

### Customer Retention Strategies

✅ Encourage long-term contracts through discounts

✅ Promote bundled service packages

✅ Target high-risk customers with personalized offers

✅ Focus on retaining newly acquired customers

✅ Upsell Online Security and Technical Support services

These actions can significantly reduce customer attrition and improve revenue retention.

---

# 🌐 Streamlit Deployment

The project is deployed using Streamlit and provides:

* Real-Time Churn Prediction
* Churn Probability Scores
* Interactive User Interface
* Model Performance Overview
* Business Insights

Run locally:

```bash
streamlit run app.py
```

---

# 🛠️ Technology Stack

### Programming Language

* Python

### Data Analysis

* Pandas
* NumPy

### Visualization

* Matplotlib
* Seaborn

### Machine Learning

* Scikit-Learn
* XGBoost
* LightGBM

### Explainability

* SHAP

### Deployment

* Streamlit

### Model Serialization

* Joblib

---

# 📂 Project Structure

```text
Customer-Churn-Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   └── Telco_Customer_Churn.csv
│
├── models/
│   └── Random_forest.pkl
│
├── notebooks/
│   └── Customer_Churn_Prediction.ipynb
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

# 📌 Conclusion

This project demonstrates the development of a production-ready Machine Learning solution for customer churn prediction.

The solution combines:

* Predictive Analytics
* Explainable AI
* Business Understanding
* Interactive Deployment

By identifying customers at risk of churn, organizations can implement proactive retention strategies, reduce customer attrition, and improve long-term business performance.

---

## 👨‍💻 Author

**Bharat Tupe**

Machine Learning | Data Science | Python | Analytics

GitHub: https://github.com/BharatTupe
