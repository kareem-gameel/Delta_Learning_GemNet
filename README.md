# deltaML_Paper

Research code and analysis for the deltaML project.

## What is in this repository
- Python scripts for data prep, model evaluation, and plotting
- Jupyter notebooks for analysis and figure generation
- Lightweight text metadata and experiment notes

## What is intentionally NOT in this repository
Large raw/derived artifacts are excluded from Git to keep the repo fast and collaboration-friendly:
- Raw structure files (`.sdf`, `.extxyz`, `.mol2`)
- Large tabular artifacts (`.parquet`, `.lmdb`, `.npz`, `.npy`)
- Trained model checkpoints (`.pt`, `.pth`, `.ckpt`)

These files should be stored in shared storage (external drive, lab server, cloud bucket, or release assets) and referenced by path.

## Recommended project workflow
1. Keep source code, notebooks, and docs in Git.
2. Keep large datasets and outputs outside Git.
3. Record data locations in a separate local config file (not tracked).
4. Use clear commit messages tied to experiments.

## Quick start
```bash
# 1) Create repository locally (if not already done)
git init

# 2) Review what will be committed
git status

# 3) Stage and commit
git add .
git commit -m "Initial commit: code and analysis structure"

# 4) Connect to GitHub repo and push
git branch -M main
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```

## Collaboration tips
- Open issues for tasks/bugs instead of tracking them in chat.
- Use pull requests, even for your own feature branches.
- Keep notebooks readable: clear outputs before commit when outputs are huge.
- Add small reproducible examples in scripts where possible.

## Future improvement (optional)
If you need versioned large files in GitHub, consider Git LFS for selected files only.
