import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report)
import matplotlib
matplotlib.use("Agg")       
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("Fraudulent_E-Commerce_Transaction_Data.csv")
print("Dataset shape:", df.shape)
print(df.head())


drop_cols = ["Transaction ID", "Customer ID", "IP Address",
             "Shipping Address", "Billing Address"]
df.drop(columns=drop_cols, inplace=True)

df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])
df["Transaction Day"]   = df["Transaction Date"].dt.day
df["Transaction Month"] = df["Transaction Date"].dt.month
df["Transaction DayOfWeek"] = df["Transaction Date"].dt.dayofweek
df.drop(columns=["Transaction Date"], inplace=True)

for col in df.select_dtypes(include="number").columns:
    df[col] = df[col].fillna(df[col].median())
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].fillna(df[col].mode()[0])

categorical_cols = ["Payment Method", "Product Category",
                    "Customer Location", "Device Used"]
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

print("\nPreprocessed columns:", df.columns.tolist())
print(df.head())

X = df.drop(columns=["Is Fraudulent"])
y = df["Is Fraudulent"]

print("\nFeatures:", X.columns.tolist())
print("Target distribution:\n", y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
y_proba = rf.predict_proba(X_test)[:, 1]   

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)

print("\n══════════ Model Evaluation ══════════")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)


def decision_label(prob):
    if prob <= 0.3:
        return "Approve"
    elif prob <= 0.7:
        return "Review"
    else:
        return "Reject (Fraud)"

results = pd.DataFrame({
    "Actual":     y_test.values,
    "Predicted":  y_pred,
    "Fraud_Prob": np.round(y_proba, 4),
    "Decision":   [decision_label(p) for p in y_proba]
})

print("\n══════════ Sample Predictions with Decision ══════════")
print(results.head(20).to_string(index=False))

decision_counts = results["Decision"].value_counts()
print("\nDecision distribution:\n", decision_counts)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Not Fraud", "Fraud"],
            yticklabels=["Not Fraud", "Fraud"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

importances = rf.feature_importances_
feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=True)

plt.figure(figsize=(8, 6))
feat_imp.plot(kind="barh", color="teal")
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()

plt.figure(figsize=(6, 6))
decision_counts.plot(kind="pie", autopct="%1.1f%%",
                     colors=["#2ecc71", "#f39c12", "#e74c3c"],
                     startangle=140)
plt.title("Transaction Decision Distribution\n(Approve / Review / Reject)")
plt.ylabel("")
plt.tight_layout()
plt.savefig("decision_distribution.png", dpi=150)
plt.show()

print("\nDone. Plots saved as confusion_matrix.png, feature_importance.png, decision_distribution.png")
