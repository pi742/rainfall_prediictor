import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("district wise rainfall normal.csv")

# Features
X = df[['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC']]

# Labels
def classify(annual):
    if annual >= 3000:
        return "VERY_HIGH"
    elif annual >= 1500:
        return "HIGH"
    elif annual >= 750:
        return "MODERATE"
    else:
        return "LOW"

y = df['ANNUAL'].apply(classify)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Different Random Forest configs
models = [
    RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42),
    RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42),
    RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42)
]

accuracies = []
model_names = []

best_model = None
best_acc = 0

# Train multiple models
for i, model in enumerate(models):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Model {i+1} Accuracy:", acc)

    accuracies.append(acc)
    model_names.append(f"RF_{i+1}")

    # Save best model
    if acc > best_acc:
        best_acc = acc
        best_model = model

# Save best model
joblib.dump(best_model, "rainfall_model.pkl")
print("Best model saved with accuracy:", best_acc)

# 📊 GRAPH (Accuracy vs Models)
plt.figure()
plt.plot(model_names, accuracies, marker='o')
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.title("Random Forest Model Comparison")
plt.show()