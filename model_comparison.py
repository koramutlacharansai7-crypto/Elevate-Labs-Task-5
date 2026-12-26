import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import joblib

# Load testing data
test = pd.read_csv("data/test_data.csv")
X_test = test.drop(columns=["target"])
y_test = test["target"]

# Load trained models
dt = joblib.load("decision_tree_model.pkl")
rf = joblib.load("random_forest_model.pkl")

# Calculate accuracy
dt_accuracy = accuracy_score(y_test, dt.predict(X_test)) * 100
rf_accuracy = accuracy_score(y_test, rf.predict(X_test)) * 100

# Create comparison table
results = pd.DataFrame({
    "Model": ["Decision Tree", "Random Forest"],
    "Accuracy (%)": [round(dt_accuracy, 2), round(rf_accuracy, 2)]
})

print(results.to_string(index=False))
results.to_csv("model_comparison.csv", index=False)

# Visualize comparison
plt.figure(figsize=(8, 5))
plt.bar(results["Model"], results["Accuracy (%)"])
plt.ylim(0, 100)
plt.ylabel("Accuracy (%)")
plt.title("Decision Tree vs Random Forest")
plt.tight_layout()
plt.savefig("screenshots/model_comparison.png", dpi=300)
plt.show()

print("Model comparison completed!")
