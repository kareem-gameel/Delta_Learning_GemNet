# ---- Libraries ----

import numpy as np
# NumPy: efficient numerical computations and array handling (vectors, matrices, etc.).

import lmdb
# LMDB: a high-performance key-value database, often used for storing large datasets
# in ML (here, you’re storing true energy values keyed by structure IDs).

import pickle
# Pickle: Python object serialization. Used here to deserialize (load) objects
# that were saved into the LMDB file.

import matplotlib.pyplot as plt
# Matplotlib: the main plotting library. Used for figures, axes, and saving plots.

import seaborn as sns
# Seaborn: statistical plotting built on Matplotlib with nicer aesthetics.

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# scikit-learn: provides metrics to evaluate regression performance:
#   - MAE: average absolute deviation
#   - RMSE: root mean square error
#   - R²: coefficient of determination (explained variance)

from scipy.stats import pearsonr
# SciPy: provides statistical tools. pearsonr gives Pearson correlation coefficient
# (linear correlation) and a p-value. Squaring the correlation gives Pearson r².

# ---- Plot style settings ----

plt.rcParams.update({
    "text.usetex": False,    # Do not use LaTeX for text rendering
    "font.family": "serif",  # Use serif fonts
    "axes.titlesize": 12,    # Axis title size
    "axes.labelsize": 11,    # Axis label size
    "xtick.labelsize": 14,   # Tick label size on x-axis
    "ytick.labelsize": 14,   # Tick label size on y-axis
    "legend.fontsize": 11,   # Legend text size
    "figure.figsize": (8, 6),# Default figure size in inches
    "savefig.dpi": 300       # Resolution for saved figures
})

# ---- Load true values from LMDB ----

def load_true_values(lmdb_path):
    """
    Opens an LMDB database, iterates through all entries, and builds a dictionary
    mapping structure IDs (sid) to their corresponding true relaxed energies.
    """
    true_values = {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    # subdir=False: the LMDB is stored as a single file, not a folder
    # readonly=True: we only read data
    # lock=False: no locking needed since we’re not writing

    with env.begin() as txn:   # start transaction
        cursor = txn.cursor()  # iterate over database entries
        for key, value in cursor:
            if key != b'length':   # skip metadata key "length"
                data = pickle.loads(value)    # deserialize object
                true_values[data.sid] = data.y_relaxed  # sid → energy
    return true_values

# ---- File paths ----

predictions_npz_path = "../../predictions/qm9_gBoE_residuals_prediced_by_tmqm-trained_GNN.npz"
# This NPZ file contains predictions from your trained GNN model.

test_lmdb_path = "../../lmdb_files/qm9_gBOE_residuals.lmdb"
# This LMDB file contains true reference (ground truth) energy values.

# ---- Load predicted values ----

predictions_data = np.load(predictions_npz_path)
# Loads the compressed NumPy file. Contains arrays.

predicted_energies = predictions_data['energy'].flatten()
# Extracts predicted energies and flattens to 1D array.

predicted_ids = predictions_data['ids']
# Extracts structure IDs corresponding to each prediction.

# ---- Load true values ----

true_values_dict = load_true_values(test_lmdb_path)
# Dictionary: sid → true energy

true_energies = np.array([true_values_dict[int(sid)] for sid in predicted_ids])
# Build array of true energies, aligned with predicted IDs.

# ---- Metrics (raw, unnormalized) ----

mae = mean_absolute_error(true_energies, predicted_energies)
# Mean Absolute Error: average |true - pred|

rmse = np.sqrt(mean_squared_error(true_energies, predicted_energies))
# Root Mean Squared Error: penalizes larger errors more than MAE

r2 = r2_score(true_energies, predicted_energies)
# Regression R²: proportion of variance explained by the model

# Pearson correlation
pearson_r, _ = pearsonr(true_energies, predicted_energies)
pearson_r2 = pearson_r ** 2
# Pearson r²: square of linear correlation coefficient (different meaning from regression R²)

residual_stdev = np.std(true_energies - predicted_energies)
# Standard deviation of residuals (spread of errors)

# ---- Normalized metrics ----

q1, q3 = np.percentile(true_energies, [25, 75])
iqr = q3 - q1
# Interquartile range of target distribution (Q3 - Q1)

nmae = mae / iqr
nrmse = rmse / iqr
normalized_resid_stdev = residual_stdev / iqr
# Metrics normalized by IQR, so they are scale-independent.

# ---- Plotting ----

fig, ax = plt.subplots(figsize=(8, 8))
# Create figure and axes, square format for parity plot

sns.scatterplot(x=true_energies, y=predicted_energies, alpha=0.5, edgecolor=None)
# Scatter plot of true vs predicted energies
# alpha=0.5 → semi-transparent points

min_val = min(true_energies.min(), predicted_energies.min())
max_val = max(true_energies.max(), predicted_energies.max())
ax.plot([min_val, max_val], [min_val, max_val], "--", color="black", lw=2)
# Parity line (y=x). If predictions were perfect, all points lie on this line.

# ---- Annotate raw metrics ----

metrics_text = (
    f"R² (regression): {r2:.3f}\n"
    f"Pearson r²: {pearson_r2:.3f}\n"
    f"MAE: {mae:.3f} Ha\n"
    f"RMSE: {rmse:.3f} Ha\n"
    f"Residuals Stdev: {residual_stdev:.3f} Ha"
)
ax.text(0.05, 0.85, metrics_text,
        transform=ax.transAxes, fontsize=13,
        bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.8))
# Place metrics box inside plot (top-left corner), with white background and border.

# ---- Annotate normalized metrics ----

norm_text = (
    f"Target IQR: {iqr:.3f} Ha\n"
    f"n-MAE: {nmae:.3f}\n"
    f"n-RMSE: {nrmse:.3f}\n"
    f"n-Residuals Stdev: {normalized_resid_stdev:.3f}"
)
ax.text(0.60, 0.05, norm_text,
        transform=ax.transAxes, fontsize=12,
        bbox=dict(facecolor="#f0f0f0", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9),
        color="red")
# Place normalized metrics box (bottom-right corner), with gray background.

# ---- Axis labels ----

ax.set_xlabel("True ΔEnergy (Ha)")
ax.set_ylabel("Predicted ΔEnergy (Ha)")

# ---- Save and show ----

plt.savefig("parity_tmqm_BoE_residuals.png", dpi=300, bbox_inches="tight")
# Save figure at 300 dpi, tight bounding box

plt.show()
# Display the figure