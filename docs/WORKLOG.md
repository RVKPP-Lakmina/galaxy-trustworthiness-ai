# ASTRO-TRUST work log

Dates are the real commit dates from git history. New entries are added on the day the work is done.

## Earlier work (from git history)

### 2026-08-07
- start and project initialization
- start and project initialization part 02
- feat: implementing README.md file
- fix: implementing README.md file patch
- fix: implementing README.md file patch

### 2026-09-02
- feat: base line model implementation phase 01

### 2026-09-05
- fix: baseline_cnn model issue
- feat: implementing vgg_model for multi modal implementation
- feat: implementing efficient_model for multi modal implementation

### 2026-09-10
- feat: implementing efficient_model for multi modal implementation
- feat: implementing training loop

### 2026-09-11
- feat: implementing IsoMax modal Validator and Modal update and Verification script

### 2026-09-15
- Add optional LR scheduler support to Trainer
- Add training script with CUDA support, num_workers=0, and ReduceLROnPlateau scheduler
- Update .gitignore
- Update dataset_loader.py
- Update checkpoint.py
- Update isomax.py

### 2026-10-03
- Clean up project and set up uv CUDA environment
- Fix IsoMax init and checkpoint bugs, add dataset audit and debug scripts

## 2026-11-27
- Read proposal (RO2-RO6) and wrote the implementation plan; Colab used for GPU training stages.
- Removed Galaxy10_DECals.h5 (2.7 GB) from unpushed git history so the repo can be pushed.
- Scaffolded `src/astrotrust/` package, configs and shared data contract.
- Data pipeline: manifest and 70/15/15 split, quality audit, graded SDSS-like shift (severity 0-4), SDSS cross-match (full run in progress).
- Failure scores (MSP, energy, MC-Dropout), selective-prediction triage (AURC, Workload@eps), Grad-CAM, Streamlit app, tests.
- Model factory, resumable training and inference stages. Thin slice (ResNet-34, 3 epochs) ran train -> infer -> triage -> app; fixed an AMP NaN on the T2000 by recomputing non-finite batches in fp32.
- Colab runner notebook (train/infer/xai, resumable via Drive); dataset URL verified (Zenodo 10845026).

- XAI faithfulness suite (Grad-CAM, SmoothGrad, GradientSHAP; deletion/insertion, ROAD, OGSF, sanity checks, random and centre-Gaussian baselines) and statistics/report stages (ANOVA, bootstrap CIs, H1-H3 verdicts, figures). All stages run on the thin slice; 16 tests pass.

## Next
- Day 2: Colab training (2 backbones x 6 seeds), full inference and XAI runs, real-SDSS set.
- Day 3: results and figures, app polish, README, code review.
