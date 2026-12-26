# Task 5 – Decision Trees and Random Forests

## 1. How does a Decision Tree work?

A Decision Tree splits data into smaller groups based
on feature values. Each internal node represents a
decision, each branch represents an outcome, and each
leaf provides a prediction.

## 2. What is Entropy and Information Gain?

Entropy measures the impurity or uncertainty in a dataset.

Information Gain measures the reduction in entropy
after splitting the dataset.

Information Gain = Parent Entropy - Weighted Child Entropy

## 3. How is Random Forest better than a single tree?

Random Forest combines predictions from multiple trees.
It generally reduces variance and overfitting and
can improve prediction accuracy.

## 4. What is Overfitting and how do you prevent it?

Overfitting occurs when a model learns the training
data too closely, including noise.

Prevention methods:
- Limit maximum tree depth
- Increase minimum samples per leaf
- Apply pruning
- Use cross-validation
- Use ensemble models

## 5. What is Bagging?

Bagging stands for Bootstrap Aggregating.

It trains multiple models on randomly sampled datasets
with replacement and combines their predictions through
majority voting or averaging.

## 6. How do you visualize a Decision Tree?

We can visualize a Decision Tree using:
- sklearn.tree.plot_tree()
- Graphviz
- sklearn.tree.export_graphviz()

## 7. How do you interpret Feature Importance?

Feature importance indicates how much a feature
contributes to the model's predictions.

In Random Forest, feature_importances_ provides
importance scores based on impurity reduction.

Higher scores indicate greater relative importance,
but do not establish causation.

## 8. What are the pros and cons of Random Forest?

### Advantages
- Often provides high accuracy
- Reduces overfitting compared with a single deep tree
- Supports classification and regression
- Provides feature importance scores

### Disadvantages
- Requires more computation
- Uses more memory
- Less interpretable than a single Decision Tree
- Can be slower to train and predict