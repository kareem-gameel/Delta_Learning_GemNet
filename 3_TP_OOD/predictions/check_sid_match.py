import numpy as np

# Load both prediction files
deltaE_npz = np.load("deltaE_test_predictions.npz")
totE_npz = np.load("totE_test_predictions.npz")

# Extract sids
deltaE_ids = deltaE_npz['ids']
totE_ids = totE_npz['ids']

# Compare
deltaE_ids_set = set(deltaE_ids)
totE_ids_set = set(totE_ids)

only_in_deltaE = deltaE_ids_set - totE_ids_set
only_in_totE = totE_ids_set - deltaE_ids_set

if not only_in_deltaE and not only_in_totE:
    print("✅ sid arrays match perfectly between deltaE and totE predictions.")
else:
    print("❌ sid mismatch detected:")
    print(f"  • {len(only_in_deltaE)} in deltaE but not in totE")
    print(f"  • {len(only_in_totE)} in totE but not in deltaE")