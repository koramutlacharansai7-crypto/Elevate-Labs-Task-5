import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Load training data only
train = pd.read_csv("data/train_data.csv")
X = train.drop(columns=["target"])
y = train["target"]

# Preserve class proportions across folds
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}

results = []

for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    results.append({
        "Model": name,
        "Mean Accuracy (%)": round(scores.mean() * 100, 2),
        "Standard Deviation": round(scores.std() * 100, 2)
    })
    print(f"{name} fold accuracy (%):", (scores * 100).round(2))

results_df = pd.DataFrame(results)
print("\nCross-validation results:")
print(results_df.to_string(index=False))

results_df.to_csv("cross_validation_results.csv", index=False)
print("\nCross-validation completed!")