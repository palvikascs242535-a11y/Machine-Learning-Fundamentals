import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)
print("Name    : Vikas Pal")
print("Roll No : T098")

# 1. Load & Clean Breast Cancer Wisconsin CSV dataset (B = Benign [0], M = Malignant [1])
df = pd.read_csv("Breast Cancer.csv")
df = df.drop(columns=["id"]).dropna(axis=1, how="all")

feature_names = [c for c in df.columns if c != "diagnosis"]
X = df[feature_names].values
y = df["diagnosis"].map({"B": 0, "M": 1}).values
target_names = ["Benign (0)", "Malignant (1)"]

print(f"\nDataset Shape  : {df.shape[0]} samples, {len(feature_names)} features")
print(f"Class Counts   : Benign = {(y == 0).sum()}, Malignant = {(y == 1).sum()}")

# 2. Stratified Train-Test Split + Feature Scaling (fit on train only)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Graph 1: Before Model (Raw Radius Mean vs Texture Mean)
plt.figure(figsize=(8, 5))
colors = ["#2CA02C", "#D62728"]
r_idx = feature_names.index("radius_mean")
t_idx = feature_names.index("texture_mean")

for i, label in enumerate(target_names):
    plt.scatter(
        X_train[y_train == i, r_idx],
        X_train[y_train == i, t_idx],
        label=label,
        color=colors[i],
        alpha=0.75,
        s=50,
        edgecolor="k",
    )

plt.title("Before KNN: Raw Breast Cancer Data (Radius vs Texture Mean)\n[Vikas Pal | T098]")
plt.xlabel("Radius Mean")
plt.ylabel("Texture Mean")
plt.legend(title="Diagnosis")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# 4. Train KNN Classifier (K=5) & Compute Classification Metrics
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

y_pred = knn.predict(X_test_scaled)
y_prob = knn.predict_proba(X_test_scaled)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)  # Sensitivity for Malignant class
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("\n--- Test Set Classification Metrics (KNN, K=5) ---")
print(f"Accuracy             : {acc * 100:.2f}%")
print(f"Precision            : {prec * 100:.2f}%")
print(f"Recall (Sensitivity) : {rec * 100:.2f}%")
print(f"F1-Score             : {f1 * 100:.2f}%")
print(f"ROC-AUC Score        : {roc_auc:.4f}")

# Graph 2: Bar Chart of Classification Metrics
metric_names = ["Accuracy", "Precision", "Recall\n(Sensitivity)", "F1-Score", "ROC-AUC"]
metric_vals = [acc, prec, rec, f1, roc_auc]

plt.figure(figsize=(8, 4.5))
bars = plt.bar(
    metric_names,
    metric_vals,
    color=["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"],
    width=0.5,
)
for bar, val in zip(bars, metric_vals):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        val + 0.015,
        f"{val:.3f}",
        ha="center",
        fontweight="bold",
    )
plt.ylim(0, 1.12)
plt.title("KNN (K=5) Medical Reliability Metrics (Breast Cancer)\n[Vikas Pal | T098]")
plt.ylabel("Score")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# 5. Graph 3: ROC-AUC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, color="#C44E52", linewidth=2.5, label=f"KNN (K=5) | AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.5, label="Random Classifier (AUC = 0.50)")
plt.title("ROC-AUC Curve: Breast Cancer Detection (KNN, K=5)\n[Vikas Pal | T098]")
plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Sensitivity)")
plt.legend(loc="lower right")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# 6. 5-Fold Stratified Cross-Validation (with Pipeline to prevent scaling leakage)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5)),
])

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}
cv_results = cross_validate(knn_pipeline, X, y, cv=cv, scoring=scoring)

print("\n--- 5-Fold Stratified Cross-Validation Results (KNN, K=5) ---")
for fold in range(5):
    print(
        f"Fold {fold + 1}: "
        f"Acc={cv_results['test_accuracy'][fold]:.4f} | "
        f"Prec={cv_results['test_precision'][fold]:.4f} | "
        f"Rec={cv_results['test_recall'][fold]:.4f} | "
        f"F1={cv_results['test_f1'][fold]:.4f} | "
        f"AUC={cv_results['test_roc_auc'][fold]:.4f}"
    )

print("\nMean ± Std across 5 Folds:")
for key, label in [
    ("test_accuracy", "Accuracy"),
    ("test_precision", "Precision"),
    ("test_recall", "Recall (Sensitivity)"),
    ("test_f1", "F1-Score"),
    ("test_roc_auc", "ROC-AUC"),
]:
    print(f"  {label:<20}: {cv_results[key].mean():.4f} ± {cv_results[key].std():.4f}")

# Graph 4: 5-Fold Cross-Validation Scores Across Folds
folds = np.arange(1, 6)
plt.figure(figsize=(8.5, 4.5))
plt.plot(folds, cv_results["test_accuracy"], marker="o", linewidth=2, label="Accuracy")
plt.plot(folds, cv_results["test_recall"], marker="s", linewidth=2, label="Recall (Sensitivity)")
plt.plot(folds, cv_results["test_f1"], marker="^", linewidth=2, label="F1-Score")
plt.plot(folds, cv_results["test_roc_auc"], marker="d", linewidth=2, label="ROC-AUC")
plt.title("5-Fold Cross-Validation Performance Across Folds (KNN, K=5)\n[Vikas Pal | T098]")
plt.xlabel("Fold Number")
plt.ylabel("Score")
plt.xticks(folds)
plt.ylim(0.85, 1.02)
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# 7. Final Evaluation: Classification Report & Confusion Matrix
print("\n--- Classification Report (Breast Cancer KNN, K=5) ---")
print(classification_report(y_test, y_pred, target_names=target_names))

# Graph 5: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names)
plt.title("Confusion Matrix: Breast Cancer (KNN, K=5)\n[Vikas Pal | T098]")
plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")
plt.tight_layout()
plt.show()
