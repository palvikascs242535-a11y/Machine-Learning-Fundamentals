import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Name    : Vikas Pal")
print("Roll No : T098")

# 1. Load Titanic CSV dataset
df_raw = pd.read_csv("titanic.csv")
print("\n--- Missing Values Before Cleaning ---")
print(df_raw.isnull().sum()[df_raw.isnull().sum() > 0])

# 2. Graph 1: Before Decision Tree (Raw Survival Count by Sex)
plt.figure(figsize=(7, 4.5))
sns.countplot(data=df_raw, x='Sex', hue='Survived', palette=['#D62728', '#2CA02C'])
plt.title("Before Decision Tree: Raw Titanic Survival by Sex\n[Vikas Pal | T098]")
plt.xlabel("Sex")
plt.ylabel("Passenger Count")
plt.legend(title="Survived", labels=["No (0)", "Yes (1)"])
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()

# 3. Data Cleaning & Categorical Encoding
df = df_raw.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
print(f"\nTotal Missing Values After Cleaning: {df.isnull().sum().sum()}")

df_encoded = pd.get_dummies(df, columns=["Sex", "Embarked"], drop_first=True, dtype=int)
feature_names = [c for c in df_encoded.columns if c != "Survived"]
X = df_encoded[feature_names].values
y = df_encoded["Survived"].values
target_names = ["Not Survived", "Survived"]

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Depth Tuning (max_depth = 2 to 10)
depths = [2, 3, 4, 5, 6, 8, 10]
train_accs = []
test_accs = []

print("\n--- Decision Tree Accuracy vs Max Depth ---")
for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42)
    dt.fit(X_train, y_train)
    tr_acc = accuracy_score(y_train, dt.predict(X_train)) * 100
    te_acc = accuracy_score(y_test, dt.predict(X_test)) * 100
    train_accs.append(tr_acc)
    test_accs.append(te_acc)
    print(f"max_depth = {d:2d} -> Train: {tr_acc:.2f}% | Test: {te_acc:.2f}%")

# Graph 2: Train vs Test Accuracy by Max Depth
plt.figure(figsize=(8, 4.5))
plt.plot(depths, train_accs, marker='o', linewidth=2, label='Train Accuracy')
plt.plot(depths, test_accs, marker='s', linewidth=2, label='Test Accuracy')
plt.title("Decision Tree Depth Tuning (Train vs Test Accuracy)\n[Vikas Pal | T098]")
plt.xlabel("Max Tree Depth")
plt.ylabel("Accuracy (%)")
plt.xticks(depths)
plt.ylim(70, 98)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 6. Train Best Decision Tree Model
best_depth = depths[int(np.argmax(test_accs))]
best_dt = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
best_dt.fit(X_train, y_train)
y_pred = best_dt.predict(X_test)
print(f"\nBest Max Depth Selected: {best_depth} (Test Accuracy: {max(test_accs):.2f}%)")

# Graph 3: Visualise the Trained Decision Tree
plt.figure(figsize=(14, 7))
plot_tree(
    best_dt,
    feature_names=feature_names,
    class_names=target_names,
    filled=True,
    rounded=True,
    fontsize=8
)
plt.title(f"Decision Tree for Titanic Survival (max_depth={best_depth})\n[Vikas Pal | T098]")
plt.tight_layout()
plt.show()

# 7. Graph 4: After Decision Tree (Feature Importance)
importances = best_dt.feature_importances_
order = np.argsort(importances)

plt.figure(figsize=(8, 4.5))
plt.barh([feature_names[i] for i in order], importances[order], color='#4C72B0')
plt.title("After Decision Tree: Feature Importance for Titanic Survival\n[Vikas Pal | T098]")
plt.xlabel("Importance Score")
plt.grid(axis='x', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 8. Final Evaluation: Classification Report & Confusion Matrix
print("\n--- Classification Report (Titanic Decision Tree) ---")
print(classification_report(y_test, y_pred, target_names=target_names))

# Graph 5: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=target_names, yticklabels=target_names)
plt.title(f"Confusion Matrix (Titanic Decision Tree, max_depth={best_depth})\n[Vikas Pal | T098]")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()
