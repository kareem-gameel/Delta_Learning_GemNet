# Filename: classify_high_error_logit.py

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)

def load_data():
    base_path = os.path.abspath(os.path.join(os.getcwd(), os.pardir))

    error_path = os.path.join(base_path, 'totE_pairwise_error.csv')
    cos_path = os.path.join(base_path, 'test_cosine_distances_com.csv')
    euc_path = os.path.join(base_path, 'test_euclidean_knn_variance_com.csv')

    df_error = pd.read_csv(error_path)
    df_cos = pd.read_csv(cos_path).rename(columns={"LatentSpace_OOD_Distance": "cosine_distance"})
    df_euc = pd.read_csv(euc_path).rename(columns={"LatentSpace_OOD_Distance": "euclidean_distance"})

    df = df_error.merge(df_cos, on="mol_id").merge(df_euc, on="mol_id")

    # Add log-scaled Euclidean distance
    df["log_euclidean_distance"] = np.log10(df["euclidean_distance"] + 1e-6)
    #df["log_euclidean_distance"] = df["euclidean_distance"]

    return df

def preprocess(df):
    median_err = df['abs_error'].median()
    df['is_high_error'] = (df['abs_error'] > median_err).astype(int)

    X = df[['cosine_distance', 'log_euclidean_distance']]
    y = df['is_high_error']
    return X, y

def train_classifier(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("=== Logistic Regression with log-scaled Euclidean ===")
    print(f"Accuracy     : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision    : {precision_score(y_test, y_pred):.4f}")
    print(f"Recall       : {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score     : {f1_score(y_test, y_pred):.4f}")
    print(f"AUC-ROC      : {roc_auc_score(y_test, y_prob):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nFeature Coefficients:")
    for name, coef in zip(['cosine_distance', 'log_euclidean_distance'], model.coef_[0]):
        print(f"{name:25s}: {coef:.4e}")

    return model

def main():
    df = load_data()
    X, y = preprocess(df)
    train_classifier(X, y)

if __name__ == "__main__":
    main()