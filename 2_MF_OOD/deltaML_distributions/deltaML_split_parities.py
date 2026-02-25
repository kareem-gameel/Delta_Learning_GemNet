import numpy as np
import lmdb
import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

# Dataset configs
datasets = {
    "Continent Train": {
        "npz_path": "../predictions/detaML_continent_train_predictions.npz",
        "lmdb_path": "../lmdb_files/deltaML/tmqm_continent_train_deltaML.lmdb"
    },
    "Continent Val": {
        "npz_path": "../predictions/detaML_continent_val_predictions.npz",
        "lmdb_path": "../lmdb_files/deltaML/tmqm_continent_val_deltaML.lmdb"
    },
    "Island Test": {
        "npz_path": "../predictions/detaML_ood_test_predictions.npz",
        "lmdb_path": "../lmdb_files/deltaML/tmqm_ood_test_deltaML.lmdb"
    }
}

# Parity plot function
def plot_parity(ax, y_true, y_pred, title):
    residuals = y_true - y_pred
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    rsq = pearsonr(y_true, y_pred)[0] ** 2
    resid_std = np.std(residuals)

    ax.scatter(y_true, y_pred, alpha=0.5, edgecolor='k', s=20)
    ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    ax.set_title(title)
    ax.set_xlabel("True deltaML (Ha)")
    ax.set_ylabel("Predicted deltaML (Ha)")

    text = f"MAE = {mae:.4f}\nRMSE = {rmse:.4f}\nR² = {r2:.4f}\nRSQ = {rsq:.4f}\nSTD(Δ) = {resid_std:.4f}"
    ax.text(0.05, 0.95, text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

# Setup plotting grid
fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=150)

# Loop over datasets
for idx, (label, paths) in enumerate(datasets.items()):
    # Load predicted energies and sids
    npz = np.load(paths["npz_path"])
    y_pred = npz['energy'].flatten()
    sids = npz['ids'].astype(int)

    # Load LMDB to get true energies
    true_energies = {}
    env = lmdb.open(paths["lmdb_path"], subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            if key != b'length':
                obj = pickle.loads(value)
                true_energies[obj.sid] = obj.y_relaxed

    # Match predictions with true values
    y_true = np.array([true_energies[sid] for sid in sids])

    # Plot
    plot_parity(axes[idx], y_true, y_pred, label)

plt.tight_layout()
plt.savefig("deltaML_parity_plots.png", dpi=300, bbox_inches='tight')
plt.show()