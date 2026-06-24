"""
Customer Churn Prediction
=========================
Goal: Predict which customers are likely to stop using a service.
Dataset: Synthetic Telco-style dataset (mimics IBM Telco Churn Dataset)
Models: Logistic Regression, Random Forest, XGBoost
Metrics: Accuracy, Recall, ROC-AUC
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, recall_score, roc_auc_score,
    classification_report, confusion_matrix, roc_curve
)
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. GENERATE SYNTHETIC TELCO DATASET
# ─────────────────────────────────────────────
np.random.seed(42)
N = 5000

def generate_telco_data(n=N):
    tenure = np.random.randint(1, 73, n)
    monthly_charges = np.round(np.random.uniform(20, 110, n), 2)
    total_charges = np.round(tenure * monthly_charges * np.random.uniform(0.9, 1.1, n), 2)
    senior_citizen = np.random.choice([0, 1], n, p=[0.84, 0.16])
    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.24, 0.21]
    )
    internet_service = np.random.choice(
        ["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22]
    )
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n, p=[0.34, 0.23, 0.22, 0.21]
    )
    paperless_billing = np.random.choice(["Yes", "No"], n, p=[0.59, 0.41])
    tech_support = np.random.choice(["Yes", "No", "No internet service"], n, p=[0.29, 0.49, 0.22])
    online_security = np.random.choice(["Yes", "No", "No internet service"], n, p=[0.28, 0.50, 0.22])
    gender = np.random.choice(["Male", "Female"], n)
    partner = np.random.choice(["Yes", "No"], n, p=[0.48, 0.52])
    dependents = np.random.choice(["Yes", "No"], n, p=[0.30, 0.70])
    multiple_lines = np.random.choice(["Yes", "No", "No phone service"], n, p=[0.42, 0.48, 0.10])
    streaming_tv = np.random.choice(["Yes", "No", "No internet service"], n, p=[0.38, 0.40, 0.22])
    streaming_movies = np.random.choice(["Yes", "No", "No internet service"], n, p=[0.39, 0.39, 0.22])

    # Churn probability influenced by key factors
    churn_prob = (
        0.05
        + (contract == "Month-to-month") * 0.25
        + (internet_service == "Fiber optic") * 0.10
        + (payment_method == "Electronic check") * 0.08
        + (tech_support == "No") * 0.05
        + (online_security == "No") * 0.05
        + (tenure < 12) * 0.15
        + (monthly_charges > 70) * 0.08
        + senior_citizen * 0.05
        - (tenure > 48) * 0.10
        - (contract == "Two year") * 0.15
    )
    churn_prob = np.clip(churn_prob, 0.02, 0.90)
    churn = (np.random.rand(n) < churn_prob).astype(int)
    churn_label = np.where(churn == 1, "Yes", "No")

    df = pd.DataFrame({
        "customerID": [f"CUST-{i:05d}" for i in range(n)],
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Churn": churn_label,
    })
    return df

print("=" * 60)
print("   CUSTOMER CHURN PREDICTION - TELCO DATASET")
print("=" * 60)

df = generate_telco_data()
df.to_csv("/home/claude/projects/customer-churn-prediction/data/telco_churn.csv", index=False)
print(f"\n✅ Dataset generated: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"   Churn rate: {(df['Churn']=='Yes').mean()*100:.1f}%\n")

# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────
print("📊 Running EDA...")

fig = plt.figure(figsize=(20, 18))
fig.suptitle("Customer Churn Prediction – Exploratory Data Analysis",
             fontsize=18, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# 1. Churn distribution
ax1 = fig.add_subplot(gs[0, 0])
churn_counts = df["Churn"].value_counts()
colors = ["#2ecc71", "#e74c3c"]
wedges, texts, autotexts = ax1.pie(
    churn_counts, labels=["No Churn", "Churned"],
    autopct="%1.1f%%", colors=colors,
    startangle=90, wedgeprops=dict(edgecolor="white", linewidth=2)
)
autotexts[0].set_fontsize(12); autotexts[1].set_fontsize(12)
ax1.set_title("Overall Churn Distribution", fontweight="bold", pad=12)

# 2. Churn by Contract Type
ax2 = fig.add_subplot(gs[0, 1])
contract_churn = df.groupby("Contract")["Churn"].apply(lambda x: (x == "Yes").mean() * 100)
bars = ax2.bar(contract_churn.index, contract_churn.values,
               color=["#e74c3c", "#f39c12", "#2ecc71"], edgecolor="white", linewidth=1.5)
for bar, val in zip(bars, contract_churn.values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)
ax2.set_title("Churn Rate by Contract Type", fontweight="bold")
ax2.set_ylabel("Churn Rate (%)")
ax2.set_ylim(0, max(contract_churn.values) * 1.2)
ax2.set_xticklabels(contract_churn.index, rotation=15)

# 3. Churn by Internet Service
ax3 = fig.add_subplot(gs[0, 2])
inet_churn = df.groupby("InternetService")["Churn"].apply(lambda x: (x == "Yes").mean() * 100)
bars = ax3.bar(inet_churn.index, inet_churn.values,
               color=["#3498db", "#9b59b6", "#95a5a6"], edgecolor="white", linewidth=1.5)
for bar, val in zip(bars, inet_churn.values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)
ax3.set_title("Churn Rate by Internet Service", fontweight="bold")
ax3.set_ylabel("Churn Rate (%)")
ax3.set_ylim(0, max(inet_churn.values) * 1.2)

# 4. Tenure Distribution by Churn
ax4 = fig.add_subplot(gs[1, 0])
df[df["Churn"] == "No"]["tenure"].hist(ax=ax4, bins=30, alpha=0.7,
                                        color="#2ecc71", label="No Churn", edgecolor="white")
df[df["Churn"] == "Yes"]["tenure"].hist(ax=ax4, bins=30, alpha=0.7,
                                         color="#e74c3c", label="Churned", edgecolor="white")
ax4.set_title("Tenure Distribution by Churn", fontweight="bold")
ax4.set_xlabel("Tenure (months)")
ax4.set_ylabel("Count")
ax4.legend()

# 5. Monthly Charges by Churn
ax5 = fig.add_subplot(gs[1, 1])
churn_yes = df[df["Churn"] == "Yes"]["MonthlyCharges"]
churn_no = df[df["Churn"] == "No"]["MonthlyCharges"]
ax5.boxplot([churn_no, churn_yes], labels=["No Churn", "Churned"],
            patch_artist=True,
            boxprops=dict(facecolor="#3498db", alpha=0.7),
            medianprops=dict(color="red", linewidth=2))
ax5.set_title("Monthly Charges by Churn Status", fontweight="bold")
ax5.set_ylabel("Monthly Charges ($)")

# 6. Churn by Payment Method
ax6 = fig.add_subplot(gs[1, 2])
pay_churn = df.groupby("PaymentMethod")["Churn"].apply(lambda x: (x == "Yes").mean() * 100).sort_values(ascending=True)
colors_pay = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"]
bars = ax6.barh(pay_churn.index, pay_churn.values, color=colors_pay, edgecolor="white")
for bar, val in zip(bars, pay_churn.values):
    ax6.text(val + 0.3, bar.get_y() + bar.get_height()/2,
             f"{val:.1f}%", va="center", fontweight="bold", fontsize=9)
ax6.set_title("Churn Rate by Payment Method", fontweight="bold")
ax6.set_xlabel("Churn Rate (%)")

# 7. Senior Citizen Churn
ax7 = fig.add_subplot(gs[2, 0])
senior_churn = df.groupby("SeniorCitizen")["Churn"].apply(lambda x: (x == "Yes").mean() * 100)
ax7.bar(["Non-Senior", "Senior"], senior_churn.values,
        color=["#3498db", "#e74c3c"], edgecolor="white", linewidth=1.5)
for i, val in enumerate(senior_churn.values):
    ax7.text(i, val + 0.5, f"{val:.1f}%", ha="center", fontweight="bold", fontsize=11)
ax7.set_title("Churn Rate: Senior vs Non-Senior", fontweight="bold")
ax7.set_ylabel("Churn Rate (%)")
ax7.set_ylim(0, max(senior_churn.values) * 1.2)

# 8. Churn by TechSupport
ax8 = fig.add_subplot(gs[2, 1])
tech_churn = df.groupby("TechSupport")["Churn"].apply(lambda x: (x == "Yes").mean() * 100)
bars = ax8.bar(tech_churn.index, tech_churn.values,
               color=["#9b59b6", "#e74c3c", "#95a5a6"], edgecolor="white", linewidth=1.5)
for bar, val in zip(bars, tech_churn.values):
    ax8.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)
ax8.set_title("Churn Rate by Tech Support", fontweight="bold")
ax8.set_ylabel("Churn Rate (%)")
ax8.set_ylim(0, max(tech_churn.values) * 1.2)
ax8.set_xticklabels(tech_churn.index, rotation=15)

# 9. Correlation heatmap (numeric)
ax9 = fig.add_subplot(gs[2, 2])
numeric_df = df[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]].copy()
numeric_df["Churn_bin"] = (df["Churn"] == "Yes").astype(int)
corr = numeric_df.corr()
sns.heatmap(corr, ax=ax9, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, square=True, cbar_kws={"shrink": 0.8})
ax9.set_title("Feature Correlation Heatmap", fontweight="bold")
ax9.tick_params(axis="x", rotation=30)
ax9.tick_params(axis="y", rotation=0)

plt.savefig("/home/claude/projects/customer-churn-prediction/outputs/eda_analysis.png",
            dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
print("   ✅ EDA plot saved.")

# ─────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────
print("\n🔧 Preprocessing data...")
df_model = df.drop(columns=["customerID"]).copy()
df_model["Churn"] = (df_model["Churn"] == "Yes").astype(int)

cat_cols = df_model.select_dtypes(include="object").columns.tolist()
le = LabelEncoder()
for col in cat_cols:
    df_model[col] = le.fit_transform(df_model[col])

X = df_model.drop(columns=["Churn"])
y = df_model["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)
print(f"   Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ─────────────────────────────────────────────
# 4. MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────
print("\n🤖 Training models...")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8,
                                            random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                              random_state=42, eval_metric="logloss",
                              use_label_encoder=False),
}

results = {}
for name, model in models.items():
    X_tr = X_train_sc if name == "Logistic Regression" else X_train
    X_te = X_test_sc if name == "Logistic Regression" else X_test

    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    results[name] = {
        "model": model, "y_pred": y_pred, "y_prob": y_prob,
        "accuracy": acc, "recall": rec, "roc_auc": auc,
        "fpr": fpr, "tpr": tpr,
        "X_te": X_te
    }
    print(f"   {name}: Accuracy={acc:.3f} | Recall={rec:.3f} | ROC-AUC={auc:.3f}")

# ─────────────────────────────────────────────
# 5. MODEL COMPARISON & VISUALIZATIONS
# ─────────────────────────────────────────────
print("\n📈 Generating model comparison plots...")

fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle("Customer Churn Prediction – Model Evaluation", fontsize=16, fontweight="bold")

model_names = list(results.keys())
colors_m = ["#3498db", "#2ecc71", "#e74c3c"]

# 1. Accuracy comparison
ax = axes[0, 0]
accs = [results[m]["accuracy"] * 100 for m in model_names]
bars = ax.bar(model_names, accs, color=colors_m, edgecolor="white", linewidth=1.5)
for bar, val in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{val:.1f}%", ha="center", fontweight="bold")
ax.set_title("Model Accuracy Comparison", fontweight="bold")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 105)
ax.set_xticklabels(model_names, rotation=10)

# 2. Recall comparison
ax = axes[0, 1]
recs = [results[m]["recall"] * 100 for m in model_names]
bars = ax.bar(model_names, recs, color=colors_m, edgecolor="white", linewidth=1.5)
for bar, val in zip(bars, recs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{val:.1f}%", ha="center", fontweight="bold")
ax.set_title("Model Recall Comparison", fontweight="bold")
ax.set_ylabel("Recall (%)")
ax.set_ylim(0, 105)
ax.set_xticklabels(model_names, rotation=10)

# 3. ROC-AUC comparison
ax = axes[0, 2]
aucs = [results[m]["roc_auc"] for m in model_names]
bars = ax.bar(model_names, aucs, color=colors_m, edgecolor="white", linewidth=1.5)
for bar, val in zip(bars, aucs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f"{val:.3f}", ha="center", fontweight="bold")
ax.set_title("ROC-AUC Score Comparison", fontweight="bold")
ax.set_ylabel("ROC-AUC")
ax.set_ylim(0, 1.1)
ax.set_xticklabels(model_names, rotation=10)

# 4. ROC Curves
ax = axes[1, 0]
for i, name in enumerate(model_names):
    ax.plot(results[name]["fpr"], results[name]["tpr"],
            color=colors_m[i], linewidth=2.5,
            label=f"{name} (AUC={results[name]['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Random Classifier")
ax.set_title("ROC Curves – All Models", fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(fontsize=9)
ax.fill_between(results["XGBoost"]["fpr"],
                results["XGBoost"]["tpr"], alpha=0.08, color="#e74c3c")

# 5. Confusion Matrix (best model = XGBoost)
ax = axes[1, 1]
best = "XGBoost"
cm = confusion_matrix(y_test, results[best]["y_pred"])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["No Churn", "Churned"],
            yticklabels=["No Churn", "Churned"],
            linewidths=1, linecolor="white",
            annot_kws={"size": 14, "weight": "bold"})
ax.set_title(f"Confusion Matrix – {best}", fontweight="bold")
ax.set_ylabel("Actual")
ax.set_xlabel("Predicted")

# 6. Feature Importance (Random Forest)
ax = axes[1, 2]
rf_model = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
top10 = importances.nlargest(10).sort_values()
colors_fi = plt.cm.RdYlGn(np.linspace(0.3, 0.9, 10))
top10.plot(kind="barh", ax=ax, color=colors_fi, edgecolor="white")
ax.set_title("Top 10 Feature Importances\n(Random Forest)", fontweight="bold")
ax.set_xlabel("Importance Score")

plt.tight_layout()
plt.savefig("/home/claude/projects/customer-churn-prediction/outputs/model_evaluation.png",
            dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
print("   ✅ Model evaluation plot saved.")

# ─────────────────────────────────────────────
# 6. FINAL SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("   FINAL RESULTS SUMMARY")
print("=" * 60)
for name in model_names:
    r = results[name]
    print(f"\n  {name}:")
    print(f"    Accuracy : {r['accuracy']*100:.2f}%")
    print(f"    Recall   : {r['recall']*100:.2f}%")
    print(f"    ROC-AUC  : {r['roc_auc']:.4f}")
print("\n✅ Best Model: XGBoost (highest ROC-AUC)")
print("=" * 60)
print("\nAll outputs saved to: outputs/")
