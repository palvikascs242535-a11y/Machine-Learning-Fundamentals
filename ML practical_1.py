import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Name    : VIKAS PAL")
print("Roll No : T098")

# 1. Load dataset
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

# 2. Train-test split & feature scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Graph 1: Before Implementing KNN (Raw Petal Length vs Petal Width)
plt.figure(figsize=(8, 5))
for i, species in enumerate(target_names):
    plt.scatter(
        X_train[y_train == i, 2],
        X_train[y_train == i, 3],
        label=species,
        s=60,
        edgecolor='k'
    )

plt.title("Before KNN: Raw Iris Training Data (Petal Dimensions)\n[Vikas Pal | T098]")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.legend(title="Species")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 4. Manual Euclidean Distance Calculation (First 5 Test Samples)
def euclidean_distance(p1, p2):
    return np.sqrt(np.sum((p1 - p2) ** 2))

K_manual = 3
nearest_dists = []

print(f"\n--- Manual Euclidean Distance (First 5 Test Samples, K={K_manual}) ---\n")

for idx in range(5):
    test_sample = X_test_scaled[idx]

    distances = [
        (euclidean_distance(test_sample, train_pt), y_train[i])
        for i, train_pt in enumerate(X_train_scaled)
    ]

    distances.sort(key=lambda x: x[0])
    k_nearest = distances[:K_manual]

    neighbour_labels = [label for _, label in k_nearest]
    predicted_label = max(set(neighbour_labels), key=neighbour_labels.count)

    nearest_dists.append([round(float(d), 3) for d, _ in k_nearest])

    print(f"Test Sample #{idx + 1}:")
    print(f"  Top {K_manual} Distances : {[round(float(d), 4) for d, _ in k_nearest]}")
    print(f"  Predicted Species: {target_names[predicted_label]} | Actual: {target_names[y_test[idx]]}\n")

# Graph 2: Grouped Bar Chart of Top 3 Euclidean Distances for First 5 Test Samples
nearest_dists = np.array(nearest_dists)
x_pos = np.arange(5)
width = 0.25

plt.figure(figsize=(8, 5))
plt.bar(x_pos - width, nearest_dists[:, 0], width, label='1st Nearest')
plt.bar(x_pos, nearest_dists[:, 1], width, label='2nd Nearest')
plt.bar(x_pos + width, nearest_dists[:, 2], width, label='3rd Nearest')

plt.title("Manual Euclidean Distances to Top-3 Neighbours (First 5 Test Samples)\n[Vikas Pal | T098]")
plt.xlabel("Test Sample Index")
plt.ylabel("Scaled Euclidean Distance")
plt.xticks(x_pos, [f"Sample {i + 1}" for i in range(5)])
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 5. Experiment with K = 3, 5, 7 using Scikit-Learn KNN
k_values = [3, 5, 7]
accuracies = []

print("--- KNN Accuracy Comparison (Euclidean Distance) ---")
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred) * 100
    accuracies.append(acc)
    print(f"K = {k} -> Test Accuracy: {acc:.2f}%")

# Graph 3: Accuracy Comparison for K = 3, 5, 7
plt.figure(figsize=(7, 4))
bars = plt.bar([str(k) for k in k_values], accuracies, color=['#4C72B0', '#55A868', '#C44E52'], width=0.5)
plt.ylim(80, 105)
plt.title("KNN Accuracy Comparison (Euclidean Distance)\n[Vikas Pal | T098]")
plt.xlabel("Number of Neighbours (K)")
plt.ylabel("Test Accuracy (%)")

for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width() / 2, acc + 0.8, f"{acc:.2f}%", ha='center', fontweight='bold')

plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 6. Train KNN (K=5) on 2D Petal features for boundary visualisation (After KNN)
X_train_2d = X_train_scaled[:, [2, 3]]
X_test_2d = X_test_scaled[:, [2, 3]]

knn_2d = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
knn_2d.fit(X_train_2d, y_train)

h = 0.02
x_min, x_max = X_train_2d[:, 0].min() - 0.5, X_train_2d[:, 0].max() + 0.5
y_min, y_max = X_train_2d[:, 1].min() - 0.5, X_train_2d[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

# Graph 4: After Implementing KNN (Decision Boundaries + Test Points)
plt.figure(figsize=(8, 5))
plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)

for i, species in enumerate(target_names):
    plt.scatter(
        X_test_2d[y_test == i, 0],
        X_test_2d[y_test == i, 1],
        label=f"{species} (Test)",
        s=70,
        edgecolor='k'
    )

plt.title("After KNN (K=5): Decision Boundaries & Test Sample Classification\n[Vikas Pal | T098]")
plt.xlabel("Scaled Petal Length")
plt.ylabel("Scaled Petal Width")
plt.legend(title="Actual Species")
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()

# 7. Final Evaluation: Classification Report & Confusion Matrix
best_knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
best_knn.fit(X_train_scaled, y_train)
y_pred_final = best_knn.predict(X_test_scaled)

print("\n--- Classification Report (KNN, K=5, Euclidean Distance) ---")
print(classification_report(y_test, y_pred_final, target_names=target_names))

# Graph 5: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred_final)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=target_names,
    yticklabels=target_names
)
plt.title("Confusion Matrix (KNN, K=5, Euclidean Distance)\n[Vikas Pal | T098]")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()
plt.show()
