import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# File paths
train_csv = "deltaML_data/tmqm_continent_train_deltaML.csv"
val_csv   = "deltaML_data/tmqm_continent_val_deltaML.csv"
test_csv  = "deltaML_data/tmqm_ood_test_deltaML.csv"

# Load CSVs
train_df = pd.read_csv(train_csv)
val_df   = pd.read_csv(val_csv)
test_df  = pd.read_csv(test_csv)

# High-quality plot settings
plt.rcParams.update({
    "font.family": "serif",
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.figsize": (8, 6),
    "savefig.dpi": 300
})

# ---------- 1. Individual Distribution Plots ----------
for name, df in zip(['Train', 'Validation', 'Test'], [train_df, val_df, test_df]):
    plt.figure()
    sns.histplot(df['deltaE'], kde=True, bins=60, color="skyblue", edgecolor=None)
    plt.title(f"{name} Set ΔML Distribution")
    plt.xlabel("ΔML = True - Predicted Total Energy (Ha)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"deltaML_{name.lower()}_distribution.png")
    plt.close()

# ---------- 2. Combined Overlay Plot ----------
plt.figure()

sns.kdeplot(train_df['deltaE'], label="Train", color="blue", alpha=0.6, linewidth=2)
sns.kdeplot(val_df['deltaE'],   label="Validation", color="green", alpha=0.6, linewidth=2)
sns.kdeplot(test_df['deltaE'],  label="Test", color="red", alpha=0.6, linewidth=2)

plt.title("ΔML Distribution Across Sets")
plt.xlabel("ΔML = True - Predicted Total Energy (Ha)")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.savefig("deltaML_combined_distribution.png")
plt.show()