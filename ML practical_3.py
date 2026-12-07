import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

print("Name    : VIKAS PAL")
print("Roll No : T098")

# 1. Load dataset (1797 images, 8x8 pixels = 64 features)
digits = load_digits()
X = digits.data / 16.0  # Normalise pixel values to [0, 1]
y = digits.target

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Graph 1: Before Implementing KNN (Raw Samples of Digits 0-9)
fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
fig.suptitle(
    "Before KNN: Raw Handwritten Digit Samples (Training Set)\n[Vikas Pal | T098]",
    fontsize=13,
    fontweight='bold'
)

for digit_class, ax in enumerate(axes.flat):
    idx = np.where(y_train == digit_class)[0][0]
    ax.imshow(X_train[idx].reshape(8, 8), cmap='gray_r')
    ax.set_title(f"Label: {digit_class}")
    ax.axis('off')

plt.tight_layout()
plt.show()

# 4. Evaluate KNN Across Different K Values
k_values = [1, 3, 5, 7, 9, 11]
accuracies = []

print("\n KNN Accuracy vs K Value (Digits Dataset)")
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    knn.fit(X_train, y_train)
    acc = accuracy_score(y_test, knn.predict(X_test)) * 100
    accuracies.append(acc)
    print(f"K = {k:2d} -> Test Accuracy: {acc:.2f}%")

# Graph 2: Accuracy vs K Value
plt.figure(figsize=(8, 4.5))
plt.plot(k_values, accuracies, marker='o', linewidth=2, color='#1F77B4')
plt.title("KNN Handwritten Digit Recognition: Accuracy vs K\n[Vikas Pal | T098]")
plt.xlabel("Number of Neighbours (K)")
plt.ylabel("Test Accuracy (%)")
plt.xticks(k_values)
plt.ylim(95, 100)

for k, acc in zip(k_values, accuracies):
    plt.text(k, acc + 0.15, f"{acc:.2f}%", ha='center', fontsize=9, fontweight='bold')

plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 5. After KNN: Visualize Nearest Neighbours for 3 Test Images (K=5)
K_vis = 5
knn_model = KNeighborsClassifier(n_neighbors=K_vis, metric='euclidean')
knn_model.fit(X_train, y_train)

# Select first 3 test images
num_samples = 3
sample_X = X_test[:num_samples]
sample_y = y_test[:num_samples]

distances, indices = knn_model.kneighbors(sample_X)
preds = knn_model.predict(sample_X)

print(f"\n--- Nearest Neighbours Summary for First {num_samples} Test Images (K={K_vis}) ---")
for row in range(num_samples):
    nbr_labels = [int(y_train[i]) for i in indices[row]]
    nbr_dists = [round(float(d), 2) for d in distances[row]]
    print(
        f"Test #{row + 1} -> Actual: {sample_y[row]} | Predicted: {preds[row]} | "
        f"Neighbour Labels: {nbr_labels} | Distances: {nbr_dists}"
    )

# Graph 3: 3 Test Images and Their 5 Nearest Neighbours
fig, axes = plt.subplots(num_samples, K_vis + 1, figsize=(12, 6.5))
fig.suptitle(
    "After KNN: Nearest Neighbours Visualisation for 3 Test Images (K=5)\n[Vikas Pal | T098]",
    fontsize=13,
    fontweight='bold'
)

for row in range(num_samples):
    # Column 0: The Test Image
    axes[row, 0].imshow(sample_X[row].reshape(8, 8), cmap='Blues')
    axes[row, 0].set_title(
        f"Test #{row + 1}\nActual: {sample_y[row]} | Pred: {preds[row]}",
        fontsize=9,
        fontweight='bold',
        color='green' if sample_y[row] == preds[row] else 'red'
    )
    axes[row, 0].axis('off')

    # Columns 1 to K: The Nearest Neighbours from Training Set
    for col in range(K_vis):
        nbr_idx = indices[row, col]
        nbr_dist = distances[row, col]
        axes[row, col + 1].imshow(X_train[nbr_idx].reshape(8, 8), cmap='gray_r')
        axes[row, col + 1].set_title(
            f"Nbr {col + 1}: {y_train[nbr_idx]}\nd = {nbr_dist:.2f}",
            fontsize=8.5
        )
        axes[row, col + 1].axis('off')

plt.tight_layout()
plt.show()
