# Red Wine Quality — Machine Learning Pipeline

A complete ML pipeline that predicts whether a red wine sample is high quality
(quality ≥ 6) or low quality using physicochemical measurements.
The project covers exploratory analysis, supervised classification, unsupervised clustering,
and ensemble methods.

---

## Dataset

| Field   | Value |
|---------|-------|
| Name    | Red Wine Quality |
| Source  | https://archive.ics.uci.edu/ml/datasets/wine+quality |
| License | CC BY 4.0 |
| Rows    | 1 600 |
| Features | 11 physicochemical + 2 engineered |
| Target  | `quality` (3–9 integer scale); binarised as `good` (≥ 6) |

---

## Repository Structure

```
ml-project/
├── data/
│   ├── raw/
│   │   └── winequality-red.csv      # Original, unmodified download
│   ├── cleaned.csv                   # Output of T1 — used by T2 & T3
│   └── clustered.csv                 # Output of T3 — used by T4
├── notebooks/
│   ├── T1_EDA.ipynb
│   ├── T2_Supervised.ipynb
│   ├── T3_Unsupervised.ipynb
│   └── T4_Ensemble.ipynb
├── models/
│   └── supervised_best.pkl           # Best model from T2
├── reports/                          # Exported figures and tables
├── requirements.txt
└── README.md
```

---

## Installation & Running

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd ml-project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run notebooks in order
jupyter notebook
# Open and run: T1_EDA → T2_Supervised → T3_Unsupervised → T4_Ensemble
```

> Each notebook must be run in order. T2 requires `data/cleaned.csv` (T1 output),
> T3 also uses `data/cleaned.csv`, and T4 requires `data/clustered.csv` (T3 output).

---

## Model Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (T2 baseline) | 0.727 | 0.676 | 0.600 | 0.636 |
| Random Forest (T4) | 0.724 | 0.679 | 0.576 | 0.623 |
| Gradient Boosting (T4) | 0.686 | 0.607 | 0.592 | 0.599 |

**Best model:** Logistic Regression achieves the highest F1 on this dataset.
Ensemble models show competitive precision but slightly lower recall.

---

## Key Visualisation

![Correlation with Quality](reports/fig2_correlations.png)

*Alcohol content is the strongest positive predictor of wine quality;
volatile acidity is the strongest negative predictor.*

---

## Academic Integrity

Code structure and boilerplate assisted with AI tools (syntax and debugging only).
All analysis, conclusions, and interpretations are the author's own work.

References:
- P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis (2009). *Modeling wine preferences
  by data mining from physicochemical properties*. Decision Support Systems, 47(4), 547–553.
