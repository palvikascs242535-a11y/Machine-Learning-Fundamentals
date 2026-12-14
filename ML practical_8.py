import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Name    : Vikas Pal")
print("Roll No : T098")

# 1. Load Titanic CSV dataset
df_raw = pd.read_csv("Titanic.csv")
print("\n--- Missing Values Before Cleaning ---")
print(df_raw.isnull().sum()[df_raw.isnull().sum() > 0])

# 2. Graph 1: Before Modeling (Raw Survival Count by Passenger Class)
plt.figure(figsize=(7.5, 4.5))
sns.countplot(data=df_raw, x="Pclass", hue="Survived", palette=["#D62728", "#2CA02C"])
plt.title("Before Decision Tree: Titanic Survival by Passenger Class\n[Vikas Pal | T098]")
plt.xlabel("Passenger Class (Pclass)")
plt.ylabel("Passenger Count")
plt.legend(title="Survived", labels=["Not Survived (0)", "Survived (1)"])
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

# 3. Clean & Encode Features (Train-Test Split before Imputation to prevent leakage)
df = df_raw.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])
df_encoded = pd.get_dummies(df, columns=["Sex", "Embarked"], drop_first=False, dtype=int)

# Drop redundant dummy columns cleanly after encoding while keeping missing Age intact
drop_dummies = [c for c in ["Sex_female", "Embarked_C"] if c in df_encoded.columns]
df_encoded = df_encoded.drop(columns=drop_dummies)

feature_names = [c for c in df_encoded.columns if c != "Survived"]
X_df = df_encoded[feature_names]
y = df_encoded["Survived"].values
target_names = ["Not Survived", "Survived"]

X_train_df, X_test_df, y_train, y_test = train_test_split(
    X_df, y, test_size=0.2, random_state=42, stratify=y
)

# Impute Age using training median
age_median = X_train_df["Age"].median()
X_train_df = X_train_df.copy()
X_test_df = X_test_df.copy()
X_train_df["Age"] = X_train_df["Age"].fillna(age_median)
X_test_df["Age"] = X_test_df["Age"].fillna(age_median)

X_train = X_train_df.values
X_test = X_test_df.values

# 4. Evaluate Train, Test, and 5-Fold CV Accuracy Across Tree Depths
depths = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]
train_accs = []
test_accs = []
cv_accs = []
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n--- Decision Tree Generalization Across Depths (Titanic) ---")
for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42)
    dt.fit(X_train, y_train)
    tr_acc = accuracy_score(y_train, dt.predict(X_train)) * 100
    te_acc = accuracy_score(y_test, dt.predict(X_test)) * 100
    cv_acc = cross_val_score(dt, X_train, y_train, cv=cv, scoring="accuracy").mean() * 100
    train_accs.append(tr_acc)
    test_accs.append(te_acc)
    cv_accs.append(cv_acc)
    print(
        f"max_depth = {d:2d} -> Train: {tr_acc:6.2f}% | Test: {te_acc:6.2f}% | "
        f"5-Fold CV: {cv_acc:6.2f}% | Gap: {tr_acc - te_acc:+6.2f}%"
    )

optimal_depth = depths[int(np.argmax(cv_accs))]

# 5. Explicitly Highlight Underfit (depth=1), Optimal (CV), and Overfit (depth=10)
regimes = [
    ("Underfit", 1),
    ("Optimal (CV)", optimal_depth),
    ("Overfit", 10),
]
regime_labels = []
regime_train = []
regime_test = []

print("\n--- Underfitting vs Optimal vs Overfitting Summary ---")
for name, d in regimes:
    idx = depths.index(d)
    tr_a = train_accs[idx]
    te_a = test_accs[idx]
    cv_a = cv_accs[idx]
    regime_labels.append(f"{name}\n(depth={d})")
    regime_train.append(tr_a)
    regime_test.append(te_a)
    print(f"{name:<14} (max_depth={d:2d}) -> Train: {tr_a:.2f}% | Test: {te_a:.2f}% | CV: {cv_a:.2f}%")

# Graph 2: Train, Test & CV Accuracy Curve Across Depths
plt.figure(figsize=(9, 5))
plt.plot(depths, train_accs, marker="o", linewidth=2, label="Train Accuracy", color="#4C72B0")
plt.plot(depths, test_accs, marker="s", linewidth=2, label="Test Accuracy", color="#C44E52")
plt.plot(depths, cv_accs, marker="^", linewidth=2, linestyle="--", label="5-Fold CV Accuracy", color="#55A868")

plt.axvline(1, color="orange", linestyle=":", linewidth=1.8, label="Underfit (depth=1)")
plt.axvline(optimal_depth, color="green", linestyle="-.", linewidth=1.8, label=f"Optimal CV (depth={optimal_depth})")
plt.axvline(10, color="purple", linestyle=":", linewidth=1.8, label="Overfit (depth=10)")

plt.title("Overfitting & Underfitting: Decision Tree Accuracy vs Max Depth (Titanic)\n[Vikas Pal | T098]")
plt.xlabel("Max Tree Depth")
plt.ylabel("Accuracy (%)")
plt.xticks(depths)
plt.ylim(70, 98)
plt.legend(loc="upper left", fontsize=8.5)
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# Graph 3: Grouped Bar Chart Comparing Underfit, Optimal, Overfit
x_pos = np.arange(len(regime_labels))
width = 0.35

plt.figure(figsize=(8, 4.8))
bars1 = plt.bar(x_pos - width / 2, regime_train, width, label="Train Accuracy", color="#4C72B0")
bars2 = plt.bar(x_pos + width / 2, regime_test, width, label="Test Accuracy", color="#C44E52")

for bar in list(bars1) + list(bars2):
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", fontweight="bold", fontsize=9)

plt.xticks(x_pos, regime_labels)
plt.ylim(65, 102)
plt.title("Train vs Test Accuracy: Underfit vs Optimal (CV) vs Overfit\n[Vikas Pal | T098]")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# 6. Train Optimal Decision Tree Model & Visualize Tree
best_dt = DecisionTreeClassifier(max_depth=optimal_depth, random_state=42)
best_dt.fit(X_train, y_train)
y_pred = best_dt.predict(X_test)

# Graph 4: Optimal Decision Tree Structure
plt.figure(figsize=(14, 7))
plot_tree(
    best_dt,
    feature_names=feature_names,
    class_names=target_names,
    filled=True,
    rounded=True,
    fontsize=8,
)
plt.title(f"Optimal Decision Tree via 5-Fold CV (max_depth={optimal_depth})\n[Vikas Pal | T098]")
plt.tight_layout()
plt.show()

# 7. Final Evaluation: Classification Report & Confusion Matrix
print(f"\n--- Classification Report (Optimal Decision Tree, max_depth={optimal_depth}) ---")
print(classification_report(y_test, y_pred, target_names=target_names))

# Graph 5: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=target_names, yticklabels=target_names)
plt.title(f"Confusion Matrix: Optimal Titanic Tree (max_depth={optimal_depth})\n[Vikas Pal | T098]")
plt.xlabel("Predicted Survival")
plt.ylabel("Actual Survival")
plt.tight_layout()
plt.show()
