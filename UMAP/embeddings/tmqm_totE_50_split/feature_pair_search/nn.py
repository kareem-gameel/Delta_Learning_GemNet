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

import torch
import torch.nn as nn
import torch.optim as optim

class ShallowNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

def train_model(X_train, y_train, X_test):
    model = ShallowNN(input_dim=X_train.shape[1])
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)

    model.train()
    for _ in range(100):
        optimizer.zero_grad()
        output = model(X_train_t).squeeze()
        loss = criterion(output, y_train_t)
        loss.backward()
        optimizer.step()

    return model

def predict(model, X_test):
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        y_prob = model(X_test_t).squeeze().numpy()
    y_pred = (y_prob >= 0.5).astype(int)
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
