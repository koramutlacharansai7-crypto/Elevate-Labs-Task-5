import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
import pandas as pd
import joblib

# Load trained model
model = joblib.load("decision_tree_model.pkl")

# Load dataset for feature names
df = pd.read_csv("data/train_data.csv")

feature_names = df.drop(columns=["target"]).columns

# Visualize the first 3 levels of the tree
plt.figure(figsize=(20, 10))

plot_tree(
    model,
    feature_names=feature_names,
    class_names=["Malignant", "Benign"],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=10
)

plt.title("Decision Tree Visualization")

plt.savefig(
    "screenshots/decision_tree.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Decision Tree visualization saved successfully!")