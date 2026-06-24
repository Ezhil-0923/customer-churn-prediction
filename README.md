# 📉 Customer Churn Prediction

> **Internship Project** | Data Science | Codec Technologies

Predict which customers are likely to stop using a telecom service using machine learning classification models.

---

## 📌 Project Overview

Customer churn is one of the most critical business challenges — acquiring a new customer costs 5–25× more than retaining an existing one. This project builds a full end-to-end churn prediction pipeline using a synthetic Telco-style dataset.

**Goal:** Identify at-risk customers before they leave, enabling proactive retention strategies.

---

## 📊 Dataset

| Property | Value |
|---|---|
| Source | Synthetic (mimics IBM Telco Churn Dataset) |
| Rows | 5,000 customers |
| Features | 17 (tenure, contract type, charges, services, etc.) |
| Target | `Churn` (Yes / No) |
| Churn Rate | ~30% |

**Key Features:**
- `tenure` — months with the company
- `Contract` — Month-to-month / One year / Two year
- `MonthlyCharges`, `TotalCharges`
- `InternetService`, `TechSupport`, `OnlineSecurity`
- `PaymentMethod`, `SeniorCitizen`

---

## 🔍 Exploratory Data Analysis

Key churn patterns discovered:

| Factor | Churn Impact |
|---|---|
| Month-to-month contract | Highest churn rate (~45%) |
| Fiber optic internet | Higher churn vs DSL |
| Electronic check payment | Higher churn risk |
| Tenure < 12 months | High churn likelihood |
| Senior citizens | Slightly higher churn |
| No tech support | Increased churn |

---

## 🤖 Models Used

| Model | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 72.6% | 32.9% | 0.762 |
| Random Forest | 71.2% | 19.1% | 0.761 |
| **XGBoost** ✅ | **72.2%** | **37.8%** | **0.761** |

**Best Model:** XGBoost — highest recall, critical for catching churners.

> **Why Recall matters here:** Missing a churner (false negative) is more costly than a false alarm. Recall = how many actual churners we catch.

---

## 📁 Project Structure

```
customer-churn-prediction/
│
├── data/
│   └── telco_churn.csv          # Dataset (synthetic)
│
├── src/
│   └── churn_prediction.py      # Main pipeline script
│
├── outputs/
│   ├── eda_analysis.png         # EDA visualizations
│   └── model_evaluation.png     # Model comparison charts
│
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python src/churn_prediction.py
```

---

## 📈 Output Visualizations

### EDA Analysis
- Churn distribution (pie chart)
- Churn rate by contract type, internet service, payment method
- Tenure and monthly charges distributions
- Correlation heatmap

### Model Evaluation
- Accuracy, Recall, ROC-AUC bar comparisons
- ROC curves for all three models
- Confusion matrix (XGBoost)
- Top 10 feature importances (Random Forest)

---

## 🛠️ Technologies Used

| Category | Tools |
|---|---|
| Language | Python 3.10+ |
| Data | Pandas, NumPy |
| ML | Scikit-learn, XGBoost |
| Visualization | Matplotlib, Seaborn |
| Preprocessing | LabelEncoder, StandardScaler |

---

## 💡 Business Insights

1. **Target month-to-month contract customers** with loyalty offers
2. **Fiber optic + no tech support** is the highest-risk segment
3. **Early tenure customers (< 12 months)** need onboarding attention
4. **Electronic check users** respond well to payment method switching incentives
5. Predicted churn probability can trigger automated retention campaigns

---

## 📧 Contact

**Submitted to:** vaishali@codectechnologies.in  
**Internship:** Codec Technologies Data Science Internship
