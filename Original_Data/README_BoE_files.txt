==============================
BoE + Regression Residual Setup
==============================

1. totE_coefficients.csv
   - Contains the per-element Bag-of-Elements (BoE) coefficients (β_j) and the single global intercept (b).
   - These come from the SAME ridge fit used to create E_resid_comp.

2. tmqm_totE_regression_baseline.csv
   - For each tmQM molecule, the regression baseline:
       baseline = b + Σ_j β_j * N_j
   - In the notebook this is stored in the column `E_lin_comp`.
   - This file contains those fitted baseline energies.

3. tmqm_totE_regression_residuals.csv
   - The regression residuals GemNet is trained on.
   - Calculated as:
       residual = totE − (b + Σ_j β_j * N_j)
   - In the notebook this is stored in the column `E_resid_comp`.
   - These are the training labels for GemNet on tmQM.

4. qm9_totE_regression_baseline.csv
   - For each QM9 molecule, compute the same regression baseline:
       baseline = b + Σ_j β_j * N_j
   - Uses the SAME (β, b) from tmQM fit (do not refit on QM9).

5. qm9_totE_regression_residuals.csv
   - For each QM9 molecule:
       residual = qm9_totE − qm9_regression_baseline
   - These are the "ground truth" residuals for QM9, used only for evaluation.

6. Inference workflow with GemNet:
   - GemNet predicts qm9_regression_residuals_pred (trained on tmQM regression residuals).
   - Compare qm9_regression_residuals_pred directly to qm9_regression_residuals.csv.
   - Reconstruct total energies as:
       qm9_totE_pred = qm9_regression_baseline + qm9_regression_residuals_pred

Notes:
- Always keep (β, b) fixed once fit on tmQM training split.
- Ensure element sets are consistent between tmQM and QM9.
- If QM9 has new elements not in tmQM, the baseline is undefined for those molecules.