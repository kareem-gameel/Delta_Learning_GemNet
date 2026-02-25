import pandas as pd

# Load the CSVs
delta_df = pd.read_csv("parities/deltaE_metrics.csv")
tot_df = pd.read_csv("parities/totE_metrics.csv")

# Ensure correct order
delta_df['subset'] = delta_df['subset'].astype(int)
tot_df['subset'] = tot_df['subset'].astype(int)
delta_df = delta_df.sort_values("subset").reset_index(drop=True)
tot_df = tot_df.sort_values("subset").reset_index(drop=True)

# Calculate % improvement
def compute_percent_improvement(subsets, nmae_values, label):
    print(f"\n{label} n-MAE Improvement:")
    for i in range(1, len(nmae_values)):
        prev = nmae_values[i - 1]
        curr = nmae_values[i]
        improvement = (prev - curr) / prev * 100
        print(f"From {subsets[i - 1]}% to {subsets[i]}%: {improvement:.2f}% drop in nMAE")

# Run for both models
compute_percent_improvement(delta_df['subset'], delta_df['nMAE'], "ΔML (ΔE)")
compute_percent_improvement(tot_df['subset'], tot_df['nMAE'], "Direct ML (Eᵗ)")