# Elevate Labs – Task 5
## Decision Trees and Random Forests

### Project Overview
This project implements Decision Tree and Random Forest
algorithms for classification and regression using Python
and Scikit-learn.

### Objectives
- Understand Decision Tree algorithms.
- Implement Random Forest classification.
- Analyze tree depth.
- Compare model performance.
- Analyze feature importance.
- Perform cross-validation.
- Implement Random Forest regression.

### Technologies Used
- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Graphviz

### Datasets

#### Classification
Breast Cancer Wisconsin Dataset

- Total records: 569
- Features: 30
- Training records: 455
- Testing records: 114

#### Regression
Diabetes Dataset

### Classification Results

| Model | Accuracy |
|-------|----------|
| Decision Tree | 91.23% |
| Random Forest | 95.61% |

### Cross-Validation Results

| Model | Mean Accuracy |
|-------|---------------|
| Decision Tree | 91.65% |
| Random Forest | 96.26% |

### Regression Results

| Model | MAE | R2 Score |
|-------|-----|----------|
| Decision Tree | 47.05 | 0.3264 |
| Random Forest | 44.05 | 0.4428 |

### Project Structure

```text
Elevate_Labs_Task_5/
├── dataset_collection.py
├── data_preprocessing.py
├── train_test_split.py
├── decision_tree_model.py
├── visualize_tree.py
├── tree_depth_analysis.py
├── random_forest_model.py
├── model_comparison.py
├── feature_importance.py
├── cross_validation.py
├── random_forest_regression.py
├── interview_questions.md
├── requirements.txt
├── README.md
├── screenshots/
└── .gitignore
```

### Screenshots

- Decision Tree Visualization
- Tree Depth Analysis
- Model Comparison
- Feature Importance

### Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Running the Project

```bash
python decision_tree_model.py
python random_forest_model.py
python model_comparison.py
python feature_importance.py
python cross_validation.py
python random_forest_regression.py
```

### Conclusion

Random Forest achieved better performance than the
Decision Tree in both classification and regression
experiments conducted in this project.

### Author
K. Charan Sai

B.Tech – Computer Science and Engineering (AI)

### Internship
Elevate Labs – Machine Learning Internship

Task 5: Decision Trees and Random Forests