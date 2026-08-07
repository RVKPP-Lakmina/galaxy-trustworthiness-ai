# Enhancing the Trustworthiness of Galaxy Morphology Classification through Explainable AI, Uncertainty Quantification, and Out-of-Distribution Detection

**Short Name:** Galaxy Trustworthiness AI
**Status:** 🚧 Early-stage research and implementation (Final Year Project)

---

## 1. Project Overview

This repository contains the implementation and research documentation for a Final Year Project investigating the **trustworthiness of AI models used for galaxy morphology classification**. Rather than proposing a new classifier or focusing purely on maximizing classification accuracy, this project studies a more fundamental question: **can we trust individual predictions made by a galaxy morphology classifier, and if not, how do we know?**

To answer this, the project combines three complementary trustworthiness indicators — predictive uncertainty, out-of-distribution (OOD) detection, and explainable AI (XAI) — and studies how they relate to one another when applied to the same model and the same predictions.

---

## 2. Research Motivation

Modern deep learning models achieve strong performance on galaxy morphology classification tasks, but high accuracy alone does not guarantee that a model can be trusted in practice. A model may:

- Be confidently wrong on ambiguous or rare galaxy morphologies.
- Encounter galaxy images that differ meaningfully from its training distribution.
- Base its prediction on image regions that are not scientifically meaningful (e.g., artifacts, noise, or background).

For AI-assisted astronomical analysis to be reliable, it is important to identify **when** a prediction should be trusted and **when** it should be flagged for expert review. This project is motivated by the need for decision-support tools that go beyond raw accuracy metrics.

---

## 3. Scientific Contribution

Existing literature typically studies uncertainty estimation, OOD detection, and explainability as **separate research problems**. This project's contribution is to empirically investigate how these three indicators **relate to and complement each other** in the specific context of galaxy morphology classification, and whether their combination provides more reliable decision support for flagging predictions that require expert astronomer review.

> **Note:** This project does not claim final results. All findings are to be evaluated empirically as the implementation progresses.

---

## 4. Research Questions

**Main Research Question:**
> Can the combination of predictive uncertainty, out-of-distribution detection, and explainable AI provide a more reliable basis for identifying galaxy morphology predictions that require expert review?

Supporting questions under investigation:
- How well-calibrated are predictive uncertainty estimates for galaxy morphology classification?
- How effectively can OOD detection methods identify galaxy images that differ from the training distribution?
- Do explainability outputs (e.g., Grad-CAM) align with regions that are scientifically meaningful for morphology classification?
- Does agreement (or disagreement) between uncertainty, OOD scores, and explanations correlate with prediction reliability?

---

## 5. Project Objectives

- [ ] Implement a baseline galaxy morphology classification model.
- [ ] Quantify predictive uncertainty using calibration and uncertainty estimation techniques.
- [ ] Implement and evaluate OOD detection methods for galaxy images.
- [ ] Apply explainable AI methods (Grad-CAM) to visualize model decision regions.
- [ ] Analyze relationships between uncertainty, OOD scores, and explanations.
- [ ] Propose an integrated framework to flag predictions for expert review.

---

## 6. Dataset Information

This project currently investigates publicly available **Galaxy Zoo** datasets, along with a small set of established companion datasets used specifically for uncertainty quantification and out-of-distribution (OOD) experiments. The final dataset usage may be refined during experimentation.

### 6.1 Baseline Classification Datasets (under consideration)

| Dataset | Size / Classes | Source |
|---|---|---|
| **Galaxy Zoo 2 (GZ2)** | 304,122 galaxies (SDSS DR7), 37-answer hierarchical vote tree | Willett et al. (2013); mirrored on Hugging Face: [`juliensimon/galaxy-zoo-2-morphology`](https://huggingface.co/datasets/juliensimon/galaxy-zoo-2-morphology), [`sreshwarprasad/hierarchical-gz2`](https://huggingface.co/datasets/sreshwarprasad/hierarchical-gz2) |
| **Galaxy10 DECaLS** | 17,736 images, 256×256, 10 classes | Leung & Bovy (2019); [astroNN documentation](https://astronn.readthedocs.io/en/latest/galaxy10.html) |
| **GalaxyMNIST** | 10,000 images, 64×64 (or 224×224 high-res), 4 classes | Walmsley et al. (2022); [GitHub: mwalmsley/galaxy_mnist](https://github.com/mwalmsley/galaxy_mnist) |

Galaxy10 DECaLS is currently the leading candidate for the initial baseline classifier due to its manageable size for GPU training within an FYP timeline. GZ2 is a candidate for later-stage or extended experiments given its larger scale. Note that Galaxy10 DECaLS is known to exhibit class imbalance across its 10 categories, which will need to be accounted for during training and evaluation.

### 6.2 Uncertainty Quantification Datasets (under consideration)

- **GZ2 / Galaxy10 DECaLS with vote-fraction soft labels** — used as in Walmsley et al. (2020), *"Galaxy Zoo: Probabilistic Morphology through Bayesian CNNs and Active Learning,"* which applies Bayesian CNNs directly to Galaxy Zoo DECaLS data using volunteer vote fractions as soft labels to estimate predictive uncertainty. This is the closest methodological precedent to this project's own dataset plan.
- **MiraBest** (1,256 radio galaxy images; FRI / FRII / Hybrid classes) — the standard uncertainty-quantification benchmark in galaxy classification literature, notable for including separate "Confident," "Uncertain," and "Hybrid" subsets specifically designed to test whether a model's uncertainty estimates track genuinely ambiguous ground truth. Included here as a reference dataset/methodology rather than a primary training set, since it is radio (not optical) imagery.

### 6.3 Out-of-Distribution Detection Datasets (under consideration)

- **Cross-survey shift: GZ2 (SDSS) → Galaxy10 DECaLS** — following DeepAstroUDA (Ćiprijanović et al., 2023), which uses SDSS/GZ2 as the source domain and an ~18k DECaLS subset as the target domain, with an additional unknown/anomaly class (gravitationally lensed galaxies) present only in the target domain. Pre-built train/validation/test splits (0.6:0.2:0.2) and code are publicly available via [GitHub: deepskies/DeepAstroUDA](https://github.com/deepskies/DeepAstroUDA) and [Zenodo (DOI: 10.5281/zenodo.7473597)](https://doi.org/10.5281/zenodo.7473597). This is the primary candidate OOD scenario, since it reuses datasets already in this project's plan without requiring new data collection.
- **Near/far-OOD design (optional secondary scenario)** — inspired by Bayesian radio-galaxy uncertainty work, which treats a differently-instrumented but similar-class dataset as "near-OOD" and a structurally different dataset as "far-OOD." Adapted to an optical-only setting, this could involve holding out or excluding specific GZ2/Galaxy10 morphology classes as a near-OOD test set, and using GalaxyMNIST (or a different optical survey) as a far-OOD test set.

### 6.4 Initial Dataset Plan

- Use a Galaxy Zoo 2 or Galaxy10 DECaLS–based dataset for training and testing the baseline classifier.
- Use separate splits or distribution-shifted samples (e.g., cross-survey DeepAstroUDA-style splits) for validation and testing.
- Investigate suitable OOD samples from different label groups, excluded morphology classes, or related galaxy image datasets (e.g., GalaxyMNIST, cross-survey DECaLS data).

This plan is subject to change as dataset exploration and experimentation progress.

---

## 7. Methodology Overview

The project follows a staged methodology:

1. **Baseline Modeling** — Train a CNN-based classifier (e.g., ResNet18) on galaxy morphology labels.
2. **Uncertainty Quantification** — Apply calibration techniques (e.g., temperature scaling) and estimation methods (e.g., MC Dropout) to quantify predictive uncertainty.
3. **OOD Detection** — Apply confidence-based and/or energy-based scoring methods to detect distribution-shifted inputs.
4. **Explainability** — Apply Grad-CAM to visualize which image regions influence predictions.
5. **Integrated Analysis** — Compare and correlate uncertainty, OOD scores, and explanations to study their combined value for flagging predictions for review.

---

## 8. System / Experiment Pipeline

```
Raw Galaxy Images
        │
        ▼
Preprocessing & Dataset Splits
        │
        ▼
Baseline CNN Classifier (e.g., ResNet18)
        │
        ├──► Predictive Uncertainty (Calibration, MC Dropout)
        ├──► OOD Detection (Confidence / Energy-based scores)
        └──► Explainability (Grad-CAM)
        │
        ▼
Integrated Trustworthiness Analysis
        │
        ▼
Flagged Predictions for Expert Review
```

---

## 9. Technology Stack

| Category | Tools |
|---|---|
| Language | Python |
| Deep Learning | PyTorch, TorchVision |
| Data | Hugging Face Datasets, NumPy, Pandas |
| Visualization | Matplotlib |
| Machine Learning Utilities | Scikit-learn |
| Image Processing | OpenCV / PIL |
| Explainability | Grad-CAM (library or custom implementation) |
| Development | Jupyter Notebook, VS Code / PyCharm |
| Training | Google Colab (GPU experiments) |
| Version Control | Git, GitHub |

**Development Environment Recommendation:**
The main project is developed **locally** using VS Code or PyCharm for better code organization and version control. Google Colab is used **only** for GPU-based training experiments. Recommended workflow:

1. Write and maintain code locally.
2. Push changes to GitHub.
3. Pull the repository in Google Colab when GPU training is needed.
4. Save results, logs, and model checkpoints back to the repository or linked storage.
5. Document experiment outcomes in the repository.

---

## 10. Folder Structure

```
galaxy-trustworthiness-ai/
│
├── README.md                     # Project documentation
├── requirements.txt               # Python dependencies
├── .gitignore                     # Files/folders excluded from version control
│
├── configs/                       # Experiment configuration files
│   └── baseline_resnet18.yaml
│
├── notebooks/                     # Exploration & Colab training notebooks
│   ├── 01_dataset_exploration.ipynb
│   └── 02_baseline_training_colab.ipynb
│
├── src/                           # Source code
│   ├── data/                      # Dataset loading & preprocessing
│   │   ├── dataset_loader.py
│   │   └── preprocessing.py
│   │
│   ├── models/                    # Model architectures
│   │   └── baseline_cnn.py
│   │
│   ├── training/                  # Training scripts
│   │   └── train.py
│   │
│   ├── evaluation/                # Evaluation & metrics
│   │   ├── classification_metrics.py
│   │   ├── calibration_metrics.py
│   │   └── ood_metrics.py
│   │
│   ├── uncertainty/                # Uncertainty estimation methods
│   │   └── mc_dropout.py
│   │
│   ├── xai/                        # Explainability methods
│   │   └── gradcam.py
│   │
│   └── utils/                      # Shared utilities
│       └── seed.py
│
├── experiments/                   # Experiment outputs by category
│   ├── baseline/
│   ├── uncertainty/
│   ├── ood/
│   └── xai/
│
├── results/                       # Generated results
│   ├── figures/
│   ├── tables/
│   └── logs/
│
└── thesis/                        # Thesis writing & documentation
    ├── chapter_01_introduction.md
    ├── chapter_02_literature_review.md
    ├── chapter_03_methodology.md
    └── reading_notes.md
```

---

## 11. Installation Instructions

### How to Clone the Repository

```bash
git clone https://github.com/<your-username>/galaxy-trustworthiness-ai.git
cd galaxy-trustworthiness-ai
```

### How to Set Up the Environment

**Create a virtual environment:**

For Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

For macOS/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

**Install dependencies:**
```bash
pip install -r requirements.txt
```

### How to Run Dataset Exploration

```bash
jupyter notebook notebooks/01_dataset_exploration.ipynb
```

### How to Train the Baseline Model

```bash
python src/training/train.py --config configs/baseline_resnet18.yaml
```

### How to Run Evaluation

```bash
python src/evaluation/classification_metrics.py
```

---

## 12. Planned Experiments

| # | Experiment | Description |
|---|---|---|
| 1 | **Baseline Classification** | Baseline galaxy morphology classification using a CNN or transfer learning model such as ResNet18. |
| 2 | **Calibration & Uncertainty** | Model calibration and predictive uncertainty estimation using methods such as temperature scaling and MC Dropout. |
| 3 | **OOD Detection** | Out-of-distribution detection using confidence-based or energy-based scores. |
| 4 | **Explainability Analysis** | Explainability analysis using Grad-CAM to inspect model focus regions. |
| 5 | **Integrated Trustworthiness Analysis** | Comparing uncertainty, OOD scores, and explanations to identify predictions that may require expert review. |

All experiments are **planned** and results will be documented as they become available. No final results currently exist.

---

## 13. Current Project Status

This project is in an **early-stage research and implementation** phase. Current work includes:

- Learning deep learning fundamentals relevant to this project.
- Investigating Galaxy Zoo datasets for suitability.
- Setting up the repository structure.
- Preparing dataset exploration notebooks.
- Designing the baseline model and experimental pipeline.

This README will be updated as the project progresses through implementation and experimentation.

---

## 14. Thesis and Documentation

Supporting thesis documentation is maintained under the [`thesis/`](./thesis) directory, including:

- Introduction
- Literature review
- Methodology
- Reading notes and reference tracking

These documents are drafted iteratively alongside implementation work.

---

## 15. References / Important Papers

*(This list will continue to grow as the literature review progresses.)*

**Datasets:**
- Willett, K. W. et al. (2013). *Galaxy Zoo 2: detailed morphological classifications for 304,122 galaxies from the Sloan Digital Sky Survey.* MNRAS, 435(4), 2835–2860.
- Leung, H. & Bovy, J. (2019). *Galaxy10 DECaLS* [Dataset]. https://astronn.readthedocs.io/en/latest/galaxy10.html
- Walmsley, M. et al. (2022). *GalaxyMNIST* [Dataset]. https://github.com/mwalmsley/galaxy_mnist
- Porter, F. & Scaife, A. M. M. (2023). *MiraBest* [Dataset] — radio galaxy classification benchmark with Confident/Uncertain/Hybrid subsets.

**Uncertainty Quantification:**
- Walmsley, M. et al. (2020). *Galaxy Zoo: Probabilistic Morphology through Bayesian CNNs and Active Learning.* arXiv:1905.07424.
- Mohan, D., Scaife, A. M. M., Porter, F., Walmsley, M., & Bowles, M. (2022). *Quantifying Uncertainty in Deep Learning Approaches to Radio Galaxy Classification.* MNRAS, 511(3), 3722. arXiv:2201.01203.
- Mohan, D. & Scaife, A. M. M. (2024). *Evaluating Bayesian deep learning for radio galaxy classification.* arXiv:2405.18351.

**Out-of-Distribution Detection:**
- Ćiprijanović, A. et al. (2023). *DeepAstroUDA: Semi-Supervised Universal Domain Adaptation for Cross-Survey Galaxy Morphology Classification and Anomaly Detection.* Machine Learning: Science and Technology, 4(2), 025013. arXiv:2302.02005. Code: https://github.com/deepskies/DeepAstroUDA
- Lochner, M. & Bassett, B. A. (2021). *Astronomaly: Personalised active anomaly detection in astronomical data.* Astronomy and Computing.

**Explainable AI:**
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.
- Benchmark analysis of saliency-based explainable deep learning methods for the morphological classification of radio galaxies. (2025). arXiv:2502.17207 — demonstrates that Grad-CAM, Grad-CAM++, and Score-CAM produce astrophysically meaningful attribution maps for FRI/FRII radio galaxy classification.

**Trustworthy AI / Combined Frameworks (motivating this project's research gap):**
- Seuss, D. (2021). *Bridging the Gap Between Explainable AI and Uncertainty Quantification to Enhance Trustability.* arXiv:2105.11828 — position paper noting these two research areas had not yet been jointly explored.

---

## 16. Author Information

**Author:** *Pramesh Lakmina*\
**Program:** *Computer science and Engineering  *\
**Institution:** *IIT*\
**Supervisor:** *Navod Neranjan*\
**Contact:** *rvkpplakmina2000@gmail.com*\

---

## 17. Disclaimer

This repository documents an ongoing Final Year Project. The content, code, and structure reflect a **research plan and implementation in progress**. No final results, conclusions, or performance claims should be inferred from the current state of this repository. Findings are preliminary and subject to change as the research develops.