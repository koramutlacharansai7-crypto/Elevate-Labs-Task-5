import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
data = load_diabetes(as_frame=True)
X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create regression models
models = {
    "Decision Tree": DecisionTreeRegressor(
        max_depth=4, random_state=42
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42
    )
}

results = []

# Train and evaluate models
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    results.append({
        "Model": name,
        "MAE": round(mean_absolute_error(
            y_test, predictions), 2),
        "R2 Score": round(r2_score(
            y_test, predictions), 4)
    })

# Save results
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
results_df.to_csv("regression_results.csv", index=False)

print("\nRegression analysis completed!")