import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import make_scorer, f1_score

# Load the dataset
df = pd.read_csv('telecom_churn.csv')

# Data preprocessing
df['churned'] = df['churned'].astype(int)
df = df.drop('customer_id', axis=1, errors='ignore')
df = pd.get_dummies(df, drop_first=True)

X = df.drop('churned', axis=1)
y = df['churned']

# Create the model pipeline
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

# Use F1-score because of class imbalance
scorer = make_scorer(f1_score, pos_label=1)

# Generate learning curve
train_sizes, train_scores, val_scores = learning_curve(
    estimator=model,
    X=X,
    y=y,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    train_sizes=np.linspace(0.1, 1.0, 10),
    scoring=scorer,
    n_jobs=-1,
    random_state=42
)

# Calculate mean and standard deviation
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
val_mean = np.mean(val_scores, axis=1)
val_std = np.std(val_scores, axis=1)

# Plot the learning curve
plt.figure(figsize=(10, 6))

plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
plt.fill_between(train_sizes, 
                 train_mean - train_std, 
                 train_mean + train_std, 
                 alpha=0.15, color='blue')

plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
plt.fill_between(train_sizes, 
                 val_mean - val_std, 
                 val_mean + val_std, 
                 alpha=0.15, color='red')

plt.title('Learning Curve - Logistic Regression on Telecom Churn')
plt.xlabel('Training Set Size (Number of Samples)')
plt.ylabel('F1 Score')
plt.legend(loc='best')
plt.grid(True)
plt.tight_layout()

plt.savefig('learning_curve_telecom_churn.png', dpi=300)
plt.show()

print("Learning curve plot saved as: learning_curve_telecom_churn.png")