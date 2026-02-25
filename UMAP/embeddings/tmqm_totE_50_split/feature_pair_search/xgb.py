# Base template: This will be adapted to each ML model

import itertools
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

# === Load data ===
df = pd.read_csv("../data_files/test_all_features.csv")
df_err = pd.read_csv("../data_files/test_pairwise_error.csv")
df = df.merge(df_err, on="mol_id")

# Define binary classification label (top 50% high error)
threshold = df["abs_error"].quantile(0.5)
df["is_high_error"] = (df["abs_error"] > threshold).astype(int)

# === Select features ===
feature_cols = [
    "euclidean_knn_mean", "euclidean_knn_variance",
    "cosine_knn_mean", "cosine_knn_variance",
    "distance_to_centroid", "kde_log_density",
    "euclidean_distance", "cosine_distance"
]

feature_pairs = list(itertools.combinations(feature_cols, 2))

from xgboost import XGBClassifier

def train_model(X_train, y_train, X_test):
    model = XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        use_label_encoder=False, eval_metric='logloss', random_state=42
    )
    model.fit(X_train, y_train)
    return model

def predict(model, X_test):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    return y_prob, y_pred

best_auc = 0
best_pair = None

for pair in feature_pairs:
    X = df[list(pair)].values
    y = df["is_high_error"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = train_model(X_train, y_train, X_test)
    y_prob, y_pred = predict(model, X_test)

    auc = roc_auc_score(y_test, y_prob)

    if auc > best_auc:
        best_auc = auc
        best_pair = pair
        best_metrics = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred),
            "AUC-ROC": auc,
        }

print("=== Best Feature Pair ===")
print(f"Features: {best_pair}")
for k, v in best_metrics.items():
    print(f"{k:12}: {v:.4f}")
