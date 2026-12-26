import pandas as pd

# Load dataset
df = pd.read_csv("data/breast_cancer.csv")

# Check missing values
print("Missing Values:", df.isnull().sum().sum())

# Check duplicate records
print("Duplicate Records:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Save cleaned dataset
df.to_csv("data/cleaned_breast_cancer.csv", index=False)

print("\nCleaned Dataset Shape:", df.shape)

print("\nTarget Distribution:")
print(df["target"].value_counts())

print("\nData preprocessing completed successfully!")