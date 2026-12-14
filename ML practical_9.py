import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Name    : Vikas Pal")
print("Roll No : T098")

# 1. Load Iris CSV dataset
df = pd.read_csv("iris.csv")
feature_names = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
X = df[feature_names].values
df["Species"] = df["Species"].astype("category")
y = df["Species"].cat.codes.values
target_names = list(df["Species"].cat.categories)

# 2. Stratified Train-Test Split + Feature Scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Graph 1: Before KNN (Raw Petal Length vs Petal Width)
plt.figure(figsize=(8, 5))
for i, species in enumerate(target_names):
    plt.scatter(
        X_train[y_train == i, 2],
        X_train[y_train == i, 3],
        label=species,
        s=60,
        edgecolor="k",
    )

plt.title("Before KNN: Raw Iris Training Data (Petal Dimensions)\n[Vikas Pal | T098]")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.legend(title="Species")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# 4. Sweep K = 1 to 35 to Study Bias-Variance Tradeoff
k_values = list(range(1, 36))
train_errors = []
test_errors = []
cv_errors = []
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    train_err = 1.0 - accuracy_score(y_train, knn.predict(X_train_scaled))
    test_err = 1.0 - accuracy_score(y_test, knn.predict(X_test_scaled))

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k)),
    ])
    cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy").mean()
    cv_err = 1.0 - cv_acc

    train_errors.append(train_err)
    test_errors.append(test_err)
    cv_errors.append(cv_err)
optimal_k = k_values[int(np.argmin(cv_errors))]

# Compare K=1 (High Variance), Optimal K, and K=30 (High Bias)
print("\n--- Bias-Variance Tradeoff Comparison (KNN on Iris) ---")
key_ks = [
    ("High Variance (K=1)", 1),
    (f"Balanced / Optimal (K={optimal_k})", optimal_k),
    ("High Bias (K=30)", 30),
]

summary_labels = []
summary_train_acc = []
summary_test_acc = []

for desc, k in key_ks:
    idx = k_values.index(k)
    tr_acc = (1.0 - train_errors[idx]) * 100
    te_acc = (1.0 - test_errors[idx]) * 100
    cv_acc = (1.0 - cv_errors[idx]) * 100
    summary_labels.append(desc.replace(" (", "\n("))
    summary_train_acc.append(tr_acc)
    summary_test_acc.append(te_acc)
    print(
        f"{desc:<30} -> Train Acc: {tr_acc:6.2f}% | Test Acc: {te_acc:6.2f}% | "
        f"CV Acc: {cv_acc:6.2f}% | Train Err: {train_errors[idx]:.3f} | Test Err: {test_errors[idx]:.3f}"
    )

# Graph 2: Bias-Variance Tradeoff Curve (Error vs K)
plt.figure(figsize=(9, 5))
plt.plot(k_values, train_errors, marker="o", markersize=4, linewidth=2, label="Train Error (Low K = 0 -> Memorization)", color="#4C72B0")
plt.plot(k_values, test_errors, marker="s", markersize=4, linewidth=2, label="Test Error", color="#C44E52")
plt.plot(k_values, cv_errors, linestyle="--", linewidth=2, label="5-Fold CV Error", color="#55A868")

plt.axvline(1, color="purple", linestyle=":", linewidth=1.8, label="K=1 (High Variance)")
plt.axvline(optimal_k, color="green", linestyle="-.", linewidth=1.8, label=f"Optimal K={optimal_k}")
plt.axvline(30, color="orange", linestyle=":", linewidth=1.8, label="K=30 (High Bias)")

plt.title("Bias-Variance Tradeoff: KNN Error Rate vs K (Iris Dataset)\n[Vikas Pal | T098]")
plt.xlabel("Number of Neighbors (K)  [Lower K = Higher Complexity]")
plt.ylabel("Classification Error Rate (1 - Accuracy)")
plt.xticks([1, 5, 10, 15, 20, 25, 30, 35])
plt.legend(loc="upper left", fontsize=8.5)
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# Graph 3: Train vs Test Accuracy Bar Chart for K=1, Optimal K, K=30
x_pos = np.arange(len(summary_labels))
width = 0.35

plt.figure(figsize=(8, 4.8))
b1 = plt.bar(x_pos - width / 2, summary_train_acc, width, label="Train Accuracy", color="#4C72B0")
b2 = plt.bar(x_pos + width / 2, summary_test_acc, width, label="Test Accuracy", color="#C44E52")

for bar in list(b1) + list(b2):
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", fontweight="bold", fontsize=9)

plt.xticks(x_pos, summary_labels)
plt.ylim(65, 106)
plt.title("KNN Bias-Variance Comparison: K=1 vs Optimal K vs K=30\n[Vikas Pal | T098]")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# 5. Graph 4: 2D Decision Boundaries Comparison (K=1 vs Optimal K vs K=30)
X_train_2d = X_train_scaled[:, [2, 3]]
X_test_2d = X_test_scaled[:, [2, 3]]

h = 0.03
x_min, x_max = X_train_2d[:, 0].min() - 0.6, X_train_2d[:, 0].max() + 0.6
y_min, y_max = X_train_2d[:, 1].min() - 0.6, X_train_2d[:, 1].max() + 0.6
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
boundary_configs = [
    (1, "K = 1 (High Variance / Jagged)"),
    (optimal_k, f"K = {optimal_k} (Balanced Fit)"),
    (30, "K = 30 (High Bias / Over-Smoothed)"),
]

for ax, (k, title) in zip(axes, boundary_configs):
    knn_2d = KNeighborsClassifier(n_neighbors=k)
    knn_2d.fit(X_train_2d, y_train)
    Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    for i, species in enumerate(target_names):
        ax.scatter(
            X_test_2d[y_test == i, 0],
            X_test_2d[y_test == i, 1],
            label=species,
            s=45,
            edgecolor="k",
        )
    ax.set_title(title, fontsize=10.5)
    ax.set_xlabel("Scaled Petal Length")
    ax.grid(True, linestyle="--", alpha=0.4)

axes[0].set_ylabel("Scaled Petal Width")
axes[2].legend(title="Test Species", loc="lower right", fontsize=8)
fig.suptitle("Bias-Variance Decision Boundaries on Iris Petal Features [Vikas Pal | T098]", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.show()

# 6. Final Evaluation of Optimal KNN Model
best_knn = KNeighborsClassifier(n_neighbors=optimal_k)
best_knn.fit(X_train_scaled, y_train)
y_pred_best = best_knn.predict(X_test_scaled)

print(f"\n--- Classification Report (Optimal KNN, K={optimal_k}) ---")
print(classification_report(y_test, y_pred_best, target_names=target_names))

# Graph 5: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", xticklabels=target_names, yticklabels=target_names)
plt.title(f"Confusion Matrix: Optimal Iris KNN (K={optimal_k})\n[Vikas Pal | T098]")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()
plt.show()
