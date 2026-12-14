# Prodigy InfoTech Internship – Task 3

## Decision Tree Classifier

### Objective
Build a Decision Tree Classifier to predict whether a customer will subscribe to a term deposit based on demographic and behavioral data.

### Dataset
- Dataset: Bank Marketing Dataset
- File: `bank-full.csv`
- Total Records: 45,211
- Total Columns: 17
- Target Variable: `y` (Yes/No)

### Technologies Used
- Python
- Pandas
- Scikit-learn
- Matplotlib

### Tasks Performed
1. Loaded and explored the dataset.
2. Checked missing values and data quality.
3. Converted categorical columns into numerical values using Label Encoding.
4. Split the dataset into 80% training and 20% testing data.
5. Built a Decision Tree Classifier.
6. Evaluated the model using accuracy, classification report, and confusion matrix.
7. Visualized the decision tree and confusion matrix.

### Model Details
- Algorithm: Decision Tree Classifier
- Maximum Depth: 5
- Random State: 42
- Class Weight: Balanced

### Model Performance
- Accuracy: 80.02%
- Training Records: 36,168
- Testing Records: 9,043

### Visualizations
- `decision_tree.png` – Decision Tree visualization.
- `confusion_matrix.png` – Confusion Matrix visualization.

### Project Files
- `Task3.py` – Python source code.
- `bank-full.csv` – Dataset.
- `decision_tree.png` – Decision Tree visualization.
- `confusion_matrix.png` – Confusion Matrix visualization.

### Conclusion
Successfully developed a Decision Tree Classifier to predict customer subscription outcomes. The model achieved approximately 80.02% accuracy on the test dataset.

The model's performance on the minority class (Yes) can be improved further.
