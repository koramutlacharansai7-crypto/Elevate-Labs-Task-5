import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

train = pd.read_csv("data/train_data.csv")
test = pd.read_csv("data/test_data.csv")

X_train = train.drop(columns=["target"])
y_train = train["target"]
X_test = test.drop(columns=["target"])
y_test = test["target"]

depths = [1, 2, 3, 4, 5, 10, None]
results = []

for depth in depths:
    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )
    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))

    results.append({
        "Depth": str(depth) if depth else "Unlimited",
        "Training Accuracy": round(train_acc * 100, 2),
        "Testing Accuracy": round(test_acc * 100, 2)
    })

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
results_df.to_csv("tree_depth_results.csv", index=False)

plt.figure(figsize=(10, 6))
plt.plot(results_df["Depth"], results_df["Training Accuracy"],
         marker="o", label="Training Accuracy")
plt.plot(results_df["Depth"], results_df["Testing Accuracy"],
         marker="o", label="Testing Accuracy")

plt.xlabel("Maximum Tree Depth")
plt.ylabel("Accuracy (%)")
plt.title("Decision Tree Depth vs Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("screenshots/tree_depth_analysis.png", dpi=300)
plt.show()

print("Depth analysis completed!")