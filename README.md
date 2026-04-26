# Module 5 Week A — Stretch: Learning Curves Diagnostic

## Overview
This project implements a learning curve analysis using `sklearn.model_selection.learning_curve` to diagnose the performance of a Logistic Regression model on the Telecom Churn dataset.

## Learning Curve Plot
![Learning Curve](learning_curve_telecom_churn.png)

## Analysis

The learning curve shows that both the training and validation F1 scores are very low and converge to approximately the same low value (~0.02) as the training set size increases. 

This pattern indicates that the model is primarily suffering from **high bias (underfitting)** rather than high variance. The model is too simple to capture the underlying patterns in the data, even when trained on the full dataset.

### Answers to the diagnostic questions:

1. **High bias or high variance?**  
   The model suffers primarily from **high bias (underfitting)**. Evidence: Both curves converge at a very low score with a small gap between them.

2. **Would collecting more data likely improve validation performance?**  
   No, collecting more data is unlikely to help significantly. The validation curve has already flattened out, showing that additional samples will not solve the fundamental limitation of the model's capacity.

3. **Would increasing model complexity help?**  
   Yes, increasing model complexity is likely to help. Options include:
   - Adding polynomial features
   - Using a more flexible model (e.g., Random Forest, Gradient Boosting)
   - Engineering better features

4. **Recommended next step:**  
   Try more complex models or add interaction/polynomial features to increase the model's capacity and reduce bias. After that, we can re-evaluate the learning curve.

## Technologies Used
- Python
- scikit-learn
- pandas, numpy, matplotlib
- Logistic Regression with Standard Scaling
- Stratified K-Fold Cross Validation
- F1 Score (chosen due to class imbalance)

## How to Run
```bash
pip install -r requirements.txt
python learning_curve.py