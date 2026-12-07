import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Name    : Vikas Pal")
print("Roll No : T098")

# 1. Load UCI Heart Disease CSV dataset (0 = No Disease, 1 = Heart Disease)
df = pd.read_csv("heart.csv")
feature_names = [c for c in df.columns if c != "target"]
X = df[feature_names].values
y = df["target"].values
target_names = ["No Disease", "Heart Disease"]

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Graph 1: Before Decision Tree (Raw Age vs Max Heart Rate)
plt.figure(figsize=(8, 5))
colors = ['#2CA02C', '#D62728']
age_idx = feature_names.index("age")
hr_idx = feature_names.index("thalach")

for i, label in enumerate(target_names):
    plt.scatter(
        X_train[y_train == i, age_idx],
        X_train[y_train == i, hr_idx],
        label=label,
        color=colors[i],
        alpha=0.75,
        s=55,
        edgecolor='k'
    )

plt.title("Before Decision Tree: Raw Heart Data (Age vs Max Heart Rate)\n[Vikas Pal | T098]")
plt.xlabel("Age (Years)")
plt.ylabel("Max Heart Rate (thalach)")
plt.legend(title="Diagnosis")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 4. Compare Gini vs Entropy (Unconstrained / Default Depth)
criteria = ["gini", "entropy"]
criteria_accs = []

print("\n--- Decision Tree: Gini vs Entropy Comparison ---")
for crit in criteria:
    dt = DecisionTreeClassifier(criterion=crit, random_state=42)
    dt.fit(X_train, y_train)
    acc = accuracy_score(y_test, dt.predict(X_test)) * 100
    criteria_accs.append(acc)
    print(f"Criterion = {crit.capitalize():<8} -> Test Accuracy: {acc:.2f}%")

# Graph 2: Bar Chart Comparing Gini vs Entropy
plt.figure(figsize=(6.5, 4.5))
bars = plt.bar(["Gini", "Entropy"], criteria_accs, color=['#4C72B0', '#C44E52'], width=0.45)
for bar, acc in zip(bars, criteria_accs):
    plt.text(bar.get_x() + bar.get_width() / 2, acc + 0.5, f"{acc:.2f}%", ha='center', fontweight='bold')
plt.ylim(80, 104)
plt.title("Heart Disease Diagnosis: Gini vs Entropy Accuracy\n[Vikas Pal | T098]")
plt.xlabel("Split Criterion")
plt.ylabel("Test Accuracy (%)")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 5. Line Plot: Accuracy vs Max Depth for Gini vs Entropy
depths = [2, 3, 4, 5, 6, 8, 10]
depth_results = {c: [] for c in criteria}

for c in criteria:
    for d in depths:
        dt = DecisionTreeClassifier(criterion=c, max_depth=d, random_state=42)
        dt.fit(X_train, y_train)
        depth_results[c].append(accuracy_score(y_test, dt.predict(X_test)) * 100)

# Graph 3: Line Plot of Accuracy vs Max Depth (Gini vs Entropy)
plt.figure(figsize=(8.5, 4.5))
for c in criteria:
    plt.plot(depths, depth_results[c], marker='o', linewidth=2, label=c.capitalize())
plt.title("Gini vs Entropy Accuracy Across Tree Depths\n[Vikas Pal | T098]")
plt.xlabel("Max Tree Depth")
plt.ylabel("Test Accuracy (%)")
plt.xticks(depths)
plt.ylim(70, 103)
plt.legend(title="Criterion")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 6. Train 2D Decision Tree (Age vs Max Heart Rate) for Boundary Visualisation
best_crit = criteria[int(np.argmax(criteria_accs))]
X_train_2d = X_train[:, [age_idx, hr_idx]]
X_test_2d = X_test[:, [age_idx, hr_idx]]

dt_2d = DecisionTreeClassifier(criterion=best_crit, max_depth=4, random_state=42)
dt_2d.fit(X_train_2d, y_train)

h = 0.5
x_min, x_max = X_train_2d[:, 0].min() - 2, X_train_2d[:, 0].max() + 2
y_min, y_max = X_train_2d[:, 1].min() - 5, X_train_2d[:, 1].max() + 5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
Z = dt_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

# Graph 4: After Decision Tree (2D Decision Boundaries + Test Points)
plt.figure(figsize=(8, 5))
plt.contourf(xx, yy, Z, alpha=0.25, cmap=plt.cm.RdYlGn_r)
for i, label in enumerate(target_names):
    plt.scatter(
        X_test_2d[y_test == i, 0],
        X_test_2d[y_test == i, 1],
        label=f"{label} (Test)",
        color=colors[i],
        s=65,
        edgecolor='k'
    )
plt.title(f"After Decision Tree ({best_crit.capitalize()}, depth=4): Decision Boundaries\n[Vikas Pal | T098]")
plt.xlabel("Age (Years)")
plt.ylabel("Max Heart Rate (thalach)")
plt.legend(title="Actual Diagnosis")
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()

# 7. Final Evaluation: Classification Report & Confusion Matrix
best_dt = DecisionTreeClassifier(criterion=best_crit, random_state=42)
best_dt.fit(X_train, y_train)
y_pred_final = best_dt.predict(X_test)

print(f"\nBest Criterion Selected: {best_crit.capitalize()}\n")
print(classification_report(y_test, y_pred_final, target_names=target_names))

# Graph 5: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred_final)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', xticklabels=target_names, yticklabels=target_names)
plt.title(f"Confusion Matrix (Heart Disease, {best_crit.capitalize()})\n[Vikas Pal | T098]")
plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")
plt.tight_layout()
plt.show()
