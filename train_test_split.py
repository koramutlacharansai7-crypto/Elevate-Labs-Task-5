import pandas as pd
from sklearn.model_selection import train_test_split

# Load cleaned dataset
df = pd.read_csv("data/cleaned_breast_cancer.csv")

# Separate features and target
X = df.drop(columns=["target"])
y = df["target"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Save training and testing datasets
train = pd.concat([X_train, y_train], axis=1)
test = pd.concat([X_test, y_test], axis=1)

train.to_csv("data/train_data.csv", index=False)
test.to_csv("data/test_data.csv", index=False)

print("Training Data Shape:", train.shape)
print("Testing Data Shape:", test.shape)

print("\nTrain-test split completed successfully!")