import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

# === Load data ===
df = pd.read_csv("../data_files/test_all_features_log_scaled.csv")
df_err = pd.read_csv("../data_files/test_pairwise_error.csv")
df = df.merge(df_err, on="mol_id")

# === Choose threshold ===
threshold = df["abs_error"].quantile(0.95)  # change to 0.75 or 0.95 as needed
df["is_high_error"] = (df["abs_error"] > threshold).astype(int)

# === Features ===
feature_cols = [
    "euclidean_knn_mean", "euclidean_knn_variance",
    "cosine_knn_mean", "cosine_knn_variance",
    "distance_to_centroid", "kde_log_density",
    "euclidean_distance", "cosine_distance"
]

X = df[feature_cols].values
y = df["is_high_error"].values

# === Train/test split ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# === Standardize ===
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# === Model ===
class ShallowNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )
    def forward(self, x):
        return self.net(x)

# === Convert to tensors ===
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)

X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32)

# === Compute class weight ===
pos_weight = torch.tensor([(len(y_train) - sum(y_train)) / sum(y_train)], dtype=torch.float32)

# === Training ===
model = ShallowNN(input_dim=X_train.shape[1])
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=0.01)

model.train()
for _ in range(100):
    optimizer.zero_grad()
    output = model(X_train_t).squeeze()
    loss = criterion(output, y_train_t)
    loss.backward()
    optimizer.step()

# === Predict ===
model.eval()
with torch.no_grad():
    y_logits = model(X_test_t).squeeze().numpy()
    y_prob = 1 / (1 + np.exp(-y_logits))  # sigmoid
    y_pred = (y_prob >= 0.5).astype(int)

# === Metrics ===
print("=== NN with All Features and Weighted Loss ===")
print(f"Threshold    : {threshold:.4f}")
print(f"Accuracy     : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision    : {precision_score(y_test, y_pred, zero_division=0):.4f}")
print(f"Recall       : {recall_score(y_test, y_pred):.4f}")
print(f"F1           : {f1_score(y_test, y_pred):.4f}")
print(f"AUC-ROC      : {roc_auc_score(y_test, y_prob):.4f}")
