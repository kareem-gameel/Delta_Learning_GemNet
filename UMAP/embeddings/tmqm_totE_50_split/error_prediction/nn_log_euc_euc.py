# Filename: shallow_nn_log_euc.py

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim

# ==== Data Loader ====
def load_data():
    base_path = os.path.abspath(os.path.join(os.getcwd(), os.pardir))

    df_err = pd.read_csv(os.path.join(base_path, 'totE_pairwise_error.csv'))
    df_cos = pd.read_csv(os.path.join(base_path, 'test_cosine_distances_com.csv'))
    df_euc = pd.read_csv(os.path.join(base_path, 'test_euclidean_knn_variance_com.csv'))

    df_cos.rename(columns={"LatentSpace_OOD_Distance": "cosine_distance"}, inplace=True)
    df_euc.rename(columns={"LatentSpace_OOD_Distance": "euclidean_distance"}, inplace=True)

    df = df_err.merge(df_cos, on="mol_id").merge(df_euc, on="mol_id")
    df["log_euclidean_distance"] = np.log10(df["euclidean_distance"] + 1e-6)
    #df["log_euclidean_distance"] = df["euclidean_distance"]
    df["is_high_error"] = (df["abs_error"] > df["abs_error"].median()).astype(int)
    return df

# ==== Simple Feedforward Neural Net ====
class ShallowNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

# ==== Trainer ====
def train_nn(X_train, y_train, X_test, y_test, epochs=200, lr=0.01):
    model = ShallowNN(input_dim=X_train.shape[1])
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        output = model(X_train).squeeze()
        loss = criterion(output, y_train)
        loss.backward()
        optimizer.step()

    model.eval()
    y_pred_prob = model(X_test).detach().numpy().squeeze()
    y_pred = (y_pred_prob >= 0.5).astype(int)

    return y_pred, y_pred_prob

# ==== Main ====
def main():
    df = load_data()
    X = df[["cosine_distance", "log_euclidean_distance"]].values
    y = df["is_high_error"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                        random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

    y_pred, y_prob = train_nn(X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor)

    print("=== Shallow Neural Net ===")
    print(f"Accuracy     : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision    : {precision_score(y_test, y_pred):.4f}")
    print(f"Recall       : {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score     : {f1_score(y_test, y_pred):.4f}")
    print(f"AUC-ROC      : {roc_auc_score(y_test, y_prob):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

if __name__ == "__main__":
    main()