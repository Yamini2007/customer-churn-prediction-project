# 📊 Customer Churn Prediction System

An end-to-end machine learning project that predicts whether a telecom
customer is likely to **churn** (cancel their subscription), based on
account, service, and billing information.

Built with: **Python, Pandas, Scikit-learn, XGBoost, Matplotlib/Seaborn,
SciPy, and Streamlit.**

<!-- After deploying, uncomment this line and add your link:
**Live app:** https://customer-churn-prediction-project-mzzbwdmsebjhbx7ddcyz9g.streamlit.app/
-->

---

## 🖼️ App Screenshots

| High-risk customer | Low-risk customer |
|---|---|
| ![High risk](screenshots/high_risk.png) | ![Low risk](screenshots/low_risk.png) |

---

## 🎯 Project Overview

Customer churn is an important business problem in subscription-based
industries. Keeping an existing customer is usually cheaper than finding a
new one, so it helps to know who is likely to leave. This project covers:

1. **Data cleaning and preprocessing** – fixing missing values, encoding
   categorical features, feature scaling.
2. **Exploratory data analysis (EDA)** – distribution plots and
   correlation analysis.
3. **Statistical hypothesis testing** – t-test and chi-square tests to
   check which features are linked to churn.
4. **Model training and comparison** – Logistic Regression, Decision Tree,
   Random Forest, and XGBoost.
5. **Model evaluation** – Accuracy, Precision, Recall, F1-score, ROC-AUC,
   and confusion matrices.
6. **Feature importance analysis** – finding the strongest churn drivers.
7. **A Streamlit web app** for churn prediction on a single customer.

---

## 📁 Project Structure

```
churn_project/
├── data/
│   ├── Telco-Customer-Churn.csv      # raw dataset
│   ├── cleaned_churn.csv             # cleaned dataset (generated)
│   ├── model_comparison.csv          # model metrics (generated)
│   └── figures/                      # plots (generated)
├── notebooks/
│   ├── 01_eda_and_stats.py           # EDA + hypothesis testing
│   └── 02_model_training.py          # model training + evaluation
├── models/                           # trained models (generated)
├── app/
│   └── app.py                        # Streamlit prediction app
├── screenshots/                      # app screenshots
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

**IBM Telco Customer Churn dataset** – 7,043 customers and 21 columns,
including demographics, account details (tenure, contract type), services
(internet, phone, streaming), and billing (monthly and total charges).

Target variable: `Churn` (Yes/No).

Data preparation:
- `TotalCharges` had 11 blank values (customers with tenure 0), so those
  rows were dropped. 7,032 rows remain.
- `customerID` was dropped because it carries no predictive information.
- Categorical columns were label-encoded.
- The data was split 80/20 into train and test sets (stratified, so the
  churn ratio is the same in both). The test set has 1,407 customers.

---

## 🔬 Key Findings

- **Churn rate:** about 26.6% of customers churned.
- **T-test (tenure):** customers who churned had a much lower average
  tenure (about 18 months) than customers who stayed (about 38 months),
  p < 0.001.
- **Chi-square (contract type):** contract type is strongly linked to churn
  (p < 0.001). Churn rate by contract:

  | Contract | Churn rate |
  |---|---|
  | Month-to-month | 42.7% |
  | One year | 11.3% |
  | Two year | 2.8% |

- **Chi-square (internet service):** internet service type is also linked
  to churn (p < 0.001). Fiber optic customers churn at about 41.9%,
  compared with 19.0% for DSL and 7.4% for customers with no internet.
- **Top churn drivers (feature importance):** Random Forest ranks tenure,
  total charges, monthly charges and contract type highest. XGBoost ranks
  contract type far above everything else, followed by online security
  and tech support.

---

## 🤖 Model Performance

Results on the held-out test set (1,407 customers):

| Model               | Accuracy | Precision | Recall | F1    | ROC-AUC |
|---------------------|----------|-----------|--------|-------|---------|
| Logistic Regression | 0.794    | 0.624     | 0.564  | 0.593 | 0.835   |
| XGBoost             | 0.790    | 0.623     | 0.529  | 0.572 | 0.832   |
| Random Forest       | 0.786    | 0.624     | 0.492  | 0.550 | 0.829   |
| Decision Tree       | 0.778    | 0.596     | 0.513  | 0.552 | 0.809   |

**Logistic Regression is used in the app because it scored best on every
metric except precision, where it is tied with Random Forest.**

Exact numbers for XGBoost and Random Forest can change slightly with
different library versions.

### How to read these metrics

- **Precision:** of the customers the model flags as "will churn", how many
  really churn.
- **Recall:** of the customers who really churn, how many the model finds.
  For churn, recall matters a lot, because a missed churner is a lost
  customer.
- **ROC-AUC:** how well the model separates churners from non-churners
  across all thresholds. 0.5 is random guessing and 1.0 is perfect.

---

## ⚠️ Limitations

- **Recall is only about 56%.** On the test set, the best model found about
  211 of the 374 customers who really churned. It misses about 44% of
  them.
- **Accuracy looks better than it is.** About 73% of customers do not
  churn, so a model that always predicts "no churn" already gets about 73%
  accuracy. The best model is only about 6 points better.
- **Class imbalance was not handled.** No class weights or SMOTE were used,
  and the decision threshold was left at the default 0.5.
- **No hyperparameter tuning.** The models use fixed settings.
- **Label encoding** was used for all categorical columns. One-hot encoding
  would be a better choice for Logistic Regression.
- The model is trained on one public dataset. It is a learning project and
  has not been tested on real business data.

---

## 🚀 How to Run

Use **Python 3.10 to 3.12** (64-bit). Python 3.13 does not work with the
pinned library versions.

### 1. Clone the repository
```bash
git clone https://github.com/Yamini2007/customer-churn-prediction-project.git
cd customer-churn-prediction-project
```

### 2. Create a virtual environment and install dependencies
```bash
python -m venv venv
venv\Scripts\activate           # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the EDA and statistical tests
```bash
cd notebooks
python 01_eda_and_stats.py
```
This creates `cleaned_churn.csv` and the plots in `data/figures/`.

### 4. Train the models
```bash
python 02_model_training.py
```
This trains all 4 models, saves them in `models/`, and creates the
evaluation plots and `model_comparison.csv`.

### 5. Run the Streamlit app
```bash
cd ../app
streamlit run app.py
```
Open the address shown in the terminal (usually `http://localhost:8501`).

---

## 🧠 Concepts Demonstrated

- Data preprocessing and feature scaling
- Probability and statistics (t-test, chi-square test)
- Supervised classification (Logistic Regression, tree-based models,
  gradient boosting)
- Model evaluation beyond accuracy (precision, recall, ROC-AUC)
- Feature importance
- Building a simple web app with Streamlit

---

## 📌 Future Improvements

- Handle class imbalance (class weights or SMOTE) and tune the decision
  threshold to improve recall
- Hyperparameter tuning with GridSearchCV
- One-hot encoding instead of label encoding
- SHAP explanations for individual predictions
- Add engineered features, such as tenure groups

---

## 👩‍💻 Author

**Pathuri Naga Lakshmi**
B.Tech Computer Science and Engineering, Amrita Vishwa Vidyapeetham
