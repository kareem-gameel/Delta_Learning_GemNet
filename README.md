# Delta_Learning_GemNet

GemNet-based delta-learning workflows for molecular energy prediction, with experiments on random split, OOD generalization, cross-domain transfer, and learning efficiency across QM9/tmQM-style settings.

## Repository Scope
- Training/evaluation scripts for multiple experiment settings
- Analysis notebooks for parity plots, embeddings, and transfer behavior
- Figure-generation and supporting utilities used in the research workflow

## Main Project Areas
- `1_Random_Split/`: in-distribution random-split experiments
- `2_MF_OOD/`: molecular-fingerprint OOD split and evaluation
- `3_TP_OOD/`: target-property OOD experiments
- `4_Cross_Domain/`: cross-domain and transfer-style analyses
- `5_learning_efficiency/`: tmQM learning-efficiency studies
- `6_qm9_learning_efficiency/`: QM9 learning-efficiency studies
- `8_tmqm_1percentqm9/`: low-data transfer setting
- `Original_Data/`: data preparation scripts and baseline utilities
- `Distributions/`, `UMAP/`: distribution and latent-space analysis code

## Large-File Policy
This repository is source-first. Large artifacts are intentionally excluded from Git (via `.gitignore`), including:
- Raw structures (`.sdf`, `.extxyz`, `.mol2`)
- Heavy artifacts (`.lmdb`, `.parquet`, `.npz`, `.npy`, archives)
- Generated tables/plots (`.csv`, `.tsv`, `.png`, `.pdf`)
- Model binaries/checkpoints (`.pt`, `.pth`, `.ckpt`, `.joblib`, `.pkl`)

Store those files in shared storage (lab server/cloud/drive) and reference them by path when running scripts.

## Quick Start
```bash
git clone https://github.com/kareem-gameel/Delta_Learning_GemNet.git
cd Delta_Learning_GemNet

# Inspect tracked files and current status
git status
```

## Collaboration Workflow
1. Create a feature branch for each task.
2. Keep commits focused and descriptive (one logical change per commit).
3. Open a pull request with context: purpose, data dependencies, and expected outputs.
4. Avoid committing generated heavy outputs; regenerate them from scripts when needed.

## Reproducibility Notes
- Prefer script-based pipelines over manual notebook-only steps.
- Document any external dataset/model path assumptions in commit messages or PR descriptions.
- If versioning large files becomes necessary, use Git LFS selectively.
