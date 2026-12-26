from sklearn.datasets import load_breast_cancer
import pandas as pd

# Load dataset
dataset = load_breast_cancer()

# Convert into DataFrame
df = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

# Add target column
df["target"] = dataset.target

# Save dataset
df.to_csv("data/breast_cancer.csv", index=False)

print("Dataset saved successfully!")
print("\nDataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nTarget Distribution:")
print(df["target"].value_counts())