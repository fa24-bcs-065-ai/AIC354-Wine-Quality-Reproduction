[README.md](https://github.com/user-attachments/files/36295063/README.md)
# AIC354 Semester Project — Wine Quality Research Paper Reproduction

**Student:** Bilal (`FA24-BCS-065`)  
**Course:** AIC354 — Machine Learning Fundamentals  
**Reference Paper:** Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). *Modeling wine preferences by data mining from physicochemical properties*. Decision Support Systems, 47(4), 547–553. https://doi.org/10.1016/j.dss.2009.05.016

---

## Repository Contents
* `wine_paper.py` — Complete Python reproduction script implementing 20×5-fold cross-validation, in-fold Z-score standardization, 2/3–1/3 internal holdout backward feature selection (`L=5` sensitivity analysis), hyperparameter grid search, 95% Student's t-confidence intervals, Table 2 metrics, Table 3 confusion matrices, and Figures 1, 3, and 4.
* `winequality-red.csv` — UCI Vinho Verde Red Wine dataset (1,599 samples, 11 physicochemical features).
* `winequality-white.csv` — UCI Vinho Verde White Wine dataset (4,898 samples, 11 physicochemical features).
* `requirements.txt` — Python package dependencies.
* `wine_paper_results.ipynb` *(if uploaded)* — Pre-executed Google Colab notebook displaying full 20-run console tables and generated plots without re-running.

---

## Quick Start (Google Colab or Local Python)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run a fast 1-minute verification (`RUNS=2`) or the full paper protocol (`RUNS=20`, ~15–20 mins on 2 vCPUs):
   ```bash
   # Fast 1-minute check:
   RUNS=2 python wine_paper.py

   # Full 20x5-fold reproduction:
   python wine_paper.py
   ```

---

## Summary of Reproduced Results (Table 2, 20×5-Fold CV)

### Red Wine (1,599 Samples)
| Metric | Multiple Regression (MR) | Neural Network (NN) | Support Vector Machine (SVM) | Paper SVM Benchmark |
| :--- | :---: | :---: | :---: | :---: |
| **MAD** (Lower is better) | 0.51 ± 0.00 | 0.50 ± 0.00 | **0.45 ± 0.00** | 0.46 ± 0.00 |
| **Accuracy T = 0.25 (%)** | 31.3 ± 0.5 | 32.3 ± 0.6 | **44.2 ± 0.6** | 43.2 ± 0.6 |
| **Accuracy T = 0.50 (%)** | 59.0 ± 0.5 | 59.5 ± 0.5 | **63.0 ± 0.5** | 62.4 ± 0.4 |
| **Accuracy T = 1.00 (%)** | 88.6 ± 0.3 | **88.9 ± 0.3** | 88.6 ± 0.4 | 89.0 ± 0.2 |
| **Kappa T = 0.50 (%)** | 32.0 ± 0.7 | 33.3 ± 0.8 | **39.8 ± 0.9** | 38.7 ± 0.7 |

### White Wine (4,898 Samples)
| Metric | Multiple Regression (MR) | Neural Network (NN) | Support Vector Machine (SVM) | Paper SVM Benchmark |
| :--- | :---: | :---: | :---: | :---: |
| **MAD** (Lower is better) | 0.59 ± 0.00 | 0.58 ± 0.00 | **0.44 ± 0.00** | 0.45 ± 0.00 |
| **Accuracy T = 0.25 (%)** | 25.8 ± 0.3 | 26.4 ± 0.3 | **50.6 ± 0.8** | 50.3 ± 1.1 |
| **Accuracy T = 0.50 (%)** | 51.7 ± 0.3 | 52.4 ± 0.3 | **64.9 ± 0.3** | 64.6 ± 0.4 |
| **Accuracy T = 1.00 (%)** | 84.4 ± 0.2 | 84.8 ± 0.2 | **87.0 ± 0.2** | 86.8 ± 0.2 |
| **Kappa T = 0.50 (%)** | 21.0 ± 0.4 | 23.0 ± 0.6 | **44.5 ± 0.5** | 43.9 ± 0.4 |
