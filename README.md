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

This project currently investigates publicly available **Galaxy Zoo** datasets. The final dataset usage may be refined during experimentation.

**Datasets under consideration:**
- **Galaxy Zoo 2 Morphology Dataset** (Hugging Face)
  https://huggingface.co/datasets/juliensimon/galaxy-zoo-2-morphology
- **Hierarchical GZ2 Dataset** (Hugging Face)
  https://huggingface.co/datasets/sreshwarprasad/hierarchical-gz2

**Initial dataset plan:**
- Use a Galaxy Zoo 2–based dataset for training and testing the baseline classifier.
- Use separate splits or distribution-shifted samples for validation and testing.
- Investigate suitable OOD samples from different label groups, excluded morphology classes, or related galaxy image datasets.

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

*(To be populated as the literature review progresses. Key areas of reference include predictive uncertainty estimation, out-of-distribution detection, explainable AI methods such as Grad-CAM, and prior work on galaxy morphology classification using the Galaxy Zoo datasets.)*

---

## 16. Author Information

**Author:** *Pramesh Lakmina* \
**Program:** *Computer Science and Engineering*\
**Institution:** *IIT* \
**Supervisor:** *Navodh Neranjan* \
**Contact:** rvkpplakmina2000@gmail.com

---

## 17. Disclaimer

This repository documents an ongoing Final Year Project. The content, code, and structure reflect a **research plan and implementation in progress**. No final results, conclusions, or performance claims should be inferred from the current state of this repository. Findings are preliminary and subject to change as the research develops.