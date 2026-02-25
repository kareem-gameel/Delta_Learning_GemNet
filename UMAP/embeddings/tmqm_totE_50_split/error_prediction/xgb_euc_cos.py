# Filename: classify_high_error_xgb.py

import os
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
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

    # Replace euclidean_distance with its log-scaled version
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

    model = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.1,
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=42
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    print("=== XGBoost Classifier (cos + log-euc) ===")
    print(f"Accuracy     : {acc:.4f}")
    print(f"Precision    : {prec:.4f}")
    print(f"Recall       : {rec:.4f}")
    print(f"F1 Score     : {f1:.4f}")
    print(f"AUC-ROC      : {auc:.4f}")
    print("Confusion Matrix:")
    print(cm)

    return model


def main():
    df = load_data()
    X, y = preprocess(df)
    train_classifier(X, y)


if __name__ == "__main__":
    main()