# Wine Quality Prediction — Research Paper Reproduction

**Course:** Machine Learning (AIC354)  
**Student:** M Bilal (`fa24-bcs-065`)  
**Repository:** https://github.com/fa24-bcs-065-ai/AIC354-Wine-Quality-Reproduction

## 1. Study Being Reproduced
Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009).  
*Modeling wine preferences by data mining from physicochemical properties.*  
*Decision Support Systems*, 47(4), 547–553.  
DOI: https://doi.org/10.1016/j.dss.2009.05.016

This project reproduces the paper's regression pipeline comparing **Multiple Regression (MR)**, **Neural Networks (NN)**, and **Support Vector Regression (SVR, Gaussian RBF kernel)** on both red and white Vinho Verde wine datasets using 20×5-fold cross-validation, sensitivity-guided backward feature selection, hyperparameter tuning, MAD, Tolerance Accuracy (T = 0.25, 0.50, 1.00), and Cohen's Kappa (T = 0.50).

## 2. Dataset Access & Preprocessing
Both datasets are publicly available under a **CC BY 4.0** license from the UCI Machine Learning Repository:
- **Portal:** https://archive.ics.uci.edu/dataset/186/wine+quality
- **DOI:** https://doi.org/10.24432/C56S3T
- **Files:** `winequality-red.csv` (1,599 rows) and `winequality-white.csv` (4,898 rows), each containing 11 physicochemical features and 1 ordinal target column (`quality`).

**Preprocessing note:** Preprocessing (loading CSVs, separating inputs/target, and Z-score scaling via `StandardScaler`) is implemented directly inside the project notebook. Scaling is fitted strictly inside each training fold to prevent data leakage.

## 3. Repository Structure
```text
AIC354-Wine-Quality-Reproduction/
├── README.md
├── requirements.txt
├── config.json
├── winequality-red.csv
├── winequality-white.csv
├── <your_notebook>.ipynb
└── results/              # Saved logs, plots, and metric tables
```

## 4. How to Run

### Option A — Google Colab (Recommended)
1. Upload the `.ipynb` notebook along with `winequality-red.csv` and `winequality-white.csv` into your Colab session (or mount Google Drive where they are stored).
2. Confirm the file paths in the data-loading cell match your uploaded filenames.
3. Run all cells top to bottom (`Runtime` → `Run all`).

### Option B — Local Python (Windows / Git Bash)
```bash
git clone [https://github.com/fa24-bcs-065-ai/AIC354-Wine-Quality-Reproduction.git](https://github.com/fa24-bcs-065-ai/AIC354-Wine-Quality-Reproduction.git)
cd AIC354-Wine-Quality-Reproduction
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt
jupyter notebook
```
Open the `.ipynb` notebook and run all cells top to bottom.

## 5. Reproducibility Notes
- Core experiment parameters and the random seed are recorded in `config.json`.
- Original paper code used R (`rminer`), whereas this reproduction uses Python (`scikit-learn`). Minor numerical differences arise from solver tolerances, random shuffling differences, and Neural Network weight initialization.

## 6. Citations & Disclosures
- **Paper:** Cortez et al. (2009), *Decision Support Systems*, 47(4), 547–553.
- **Dataset:** Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). *Wine Quality* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T.
- **Libraries & Assistance:** Implemented in Python (`scikit-learn`, `pandas`, `numpy`, `scipy`, `matplotlib`). AI assistant used for conceptual explanation and documentation drafting; all experimental metrics were executed and verified in Google Colab.