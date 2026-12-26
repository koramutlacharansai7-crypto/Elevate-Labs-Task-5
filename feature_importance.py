import pandas as pd
import matplotlib.pyplot as plt
import joblib

# Load trained Random Forest
model = joblib.load("random_forest_model.pkl")

# Load training data
train = pd.read_csv("data/train_data.csv")

# Get feature names
feature_names = train.drop(columns=["target"]).columns

# Calculate feature importance
importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
})

# Sort by importance
importance = importance.sort_values(
    by="Importance",
    ascending=False
)

# Save results
importance.to_csv("feature_importance.csv", index=False)

print("Top 10 Important Features:")
print(importance.head(10).to_string(index=False))

# Visualize top 10 features
top10 = importance.head(10).sort_values("Importance")

plt.figure(figsize=(10, 6))
plt.barh(top10["Feature"], top10["Importance"])
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.title("Top 10 Random Forest Feature Importances")
plt.tight_layout()

plt.savefig("screenshots/feature_importance.png", dpi=300)
plt.show()

print("\nFeature importance analysis completed!")
