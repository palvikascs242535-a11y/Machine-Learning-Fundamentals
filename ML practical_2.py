import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Name    : VIKAS PAL")
print("Roll No : T098")

# 1. Load dataset (0 = Malignant, 1 = Benign)
cancer = load_breast_cancer()
X = cancer.data
y = cancer.target
feature_names = cancer.feature_names
target_names = cancer.target_names

# 2. Train-test split & feature scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Graph 1: Before Implementing KNN (Raw Mean Radius vs Mean Texture)
plt.figure(figsize=(8, 5))
colors = ['#D62728', '#2CA02C']  # Red = Malignant, Green = Benign

for i, label in enumerate(target_names):
    plt.scatter(
        X_train[y_train == i, 0],
        X_train[y_train == i, 1],
        label=label.capitalize(),
        color=colors[i],
        alpha=0.75,
        s=55,
        edgecolor='k'
    )

plt.title("Before KNN: Raw Tumour Data (Mean Radius vs Mean Texture)\n[Vikas Pal | T098]")
plt.xlabel("Mean Radius")
plt.ylabel("Mean Texture")
plt.legend(title="Diagnosis")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 4. Compare KNN Accuracy Across Different Distance Metrics (K=5)
metrics_config = {
    "Euclidean": {"metric": "euclidean"},
    "Manhattan": {"metric": "manhattan"},
    "Minkowski (p=3)": {"metric": "minkowski", "p": 3},
    "Chebyshev": {"metric": "chebyshev"},
    "Cosine": {"metric": "cosine"}
}

metric_names = []
metric_accuracies = []

print("\n--- KNN Accuracy Comparison by Distance Metric (K=5) ---\n")
for name, params in metrics_config.items():
    knn = KNeighborsClassifier(n_neighbors=5, **params)
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred) * 100

    metric_names.append(name)
    metric_accuracies.append(acc)
    print(f"{name:<18} : {acc:.2f}%")

# Graph 2: Bar Chart Comparing Distance Metrics
plt.figure(figsize=(9, 5))
bars = plt.bar(
    metric_names,
    metric_accuracies,
    color=['#4C72B0', '#55A868', '#8172B2', '#CCB974', '#64B5CD'],
    width=0.55
)
plt.ylim(80, 102)
plt.title("KNN Test Accuracy Across Different Distance Metrics (K=5)\n[Vikas Pal | T098]")
plt.xlabel("Distance Metric")
plt.ylabel("Test Accuracy (%)")

for bar, acc in zip(bars, metric_accuracies):
    plt.text(bar.get_x() + bar.get_width() / 2, acc + 0.5, f"{acc:.2f}%", ha='center', fontweight='bold')

plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 5. Line Plot of Accuracy vs K for Top Distance Metrics
k_range = range(1, 16, 2)
top_metrics = ['euclidean', 'manhattan', 'cosine']
results = {m: [] for m in top_metrics}

for m in top_metrics:
    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k, metric=m)
        knn.fit(X_train_scaled, y_train)
        acc = accuracy_score(y_test, knn.predict(X_test_scaled)) * 100
        results[m].append(acc)

# Graph 3: Line Plot of Accuracy vs K Value by Distance Metric
plt.figure(figsize=(9, 5))
for m in top_metrics:
    plt.plot(list(k_range), results[m], marker='o', linewidth=2, label=m.capitalize())

plt.title("KNN Accuracy vs K Value by Distance Metric\n[Vikas Pal | T098]")
plt.xlabel("Number of Neighbours (K)")
plt.ylabel("Test Accuracy (%)")
plt.xticks(list(k_range))
plt.ylim(88, 100)
plt.legend(title="Distance Metric")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 6. Train KNN on 2D scaled features for boundary visualisation (After KNN)
X_train_2d = X_train_scaled[:, [0, 1]]
X_test_2d = X_test_scaled[:, [0, 1]]

knn_2d = KNeighborsClassifier(n_neighbors=5, metric='manhattan')
knn_2d.fit(X_train_2d, y_train)

h = 0.03
x_min, x_max = X_train_2d[:, 0].min() - 0.6, X_train_2d[:, 0].max() + 0.6
y_min, y_max = X_train_2d[:, 1].min() - 0.6, X_train_2d[:, 1].max() + 0.6
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

# Graph 4: After Implementing KNN (Decision Boundaries + Test Tumours)
plt.figure(figsize=(8, 5))
plt.contourf(xx, yy, Z, alpha=0.25, cmap=plt.cm.RdYlGn)

for i, label in enumerate(target_names):
    plt.scatter(
        X_test_2d[y_test == i, 0],
        X_test_2d[y_test == i, 1],
        label=f"{label.capitalize()} (Test)",
        color=colors[i],
        s=65,
        edgecolor='k'
    )

plt.title("After KNN (K=5, Manhattan): Tumour Decision Boundaries\n[Vikas Pal | T098]")
plt.xlabel("Scaled Mean Radius")
plt.ylabel("Scaled Mean Texture")
plt.legend(title="Actual Diagnosis")
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()

# 7. Pick Best Metric and Display Classification Report & Confusion Matrix
best_idx = int(np.argmax(metric_accuracies))
best_name = metric_names[best_idx]
best_params = metrics_config[best_name]

best_knn = KNeighborsClassifier(n_neighbors=5, **best_params)
best_knn.fit(X_train_scaled, y_train)
y_pred_final = best_knn.predict(X_test_scaled)

print(f"\nBest Metric Selected: {best_name}\n")
print(classification_report(y_test, y_pred_final, target_names=target_names))

# Graph 5: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred_final)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Reds',
    xticklabels=[t.capitalize() for t in target_names],
    yticklabels=[t.capitalize() for t in target_names]
)
plt.title(f"Confusion Matrix (KNN, K=5, {best_name} Distance)\n[Vikas Pal | T098]")
plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")
plt.tight_layout()
plt.show()
