"""
Dataset: Credit Card Fraud Detection Dataset (ULB / Worldline)
Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Collected and analyzed by the Machine Learning Group (MLG),
Université Libre de Bruxelles, in collaboration with Worldline.
"""


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib
import numpy as np

DATA_PATH = "data/creditcard.csv"

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=None))
])

pipeline.fit(X_train, y_train)

proba = pipeline.predict_proba(X_test)[:, 1]
ap = average_precision_score(y_test, proba)
print(f"PR-AUC (Average Precision): {ap:.4f}")

# Choose a threshold (tune quickly based on your goal)
threshold = 0.5
pred = (proba >= threshold).astype(int)

print("Confusion Matrix:")
print(confusion_matrix(y_test, pred))
print("\nReport:")
print(classification_report(y_test, pred, digits=4))

joblib.dump(pipeline, "fraud_model.joblib")
print("Saved model to fraud_model.joblib")
