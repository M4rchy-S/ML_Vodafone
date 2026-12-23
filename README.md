# Vodafone Music Subscription Prediction

This project explores whether a Vodafone customer will subscribe to the **Music** service. It uses customer, device, activity, spending, and previous campaign features to train and compare binary classifiers.

## Project structure

```text
ML_Vodafone/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   ├── vodafone_music_subset.csv
│   │   └── Feature_dictionary.xlsx
│   └── processed/
│       └── vodafone_music_processed.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_LogisticRegressionModel.ipynb
│   ├── 04_DecisionTreeModel.ipynb
│   ├── 05_XGBoost.ipynb
│   └── src/
│       └── model_details_utils.py
└── reports/
    └── figures/  # Confusion matrices and ROC curves saved by the model notebooks
```

`Feature_dictionary.xlsx` describes the input fields. The target column is `target` (`1` = subscribed, `0` = not subscribed).

## Data preparation and exploration

The raw subset contains **17,500 rows and 460 columns**, including the target. It is imbalanced: **1,340 positive cases (7.66%)** and **16,160 negative cases**.

`01_eda.ipynb` applies the following preparation:

- Fills selected activity, app-interest, campaign, and service-flag fields with zero; fills missing `sim_count` values with one.
- Uses median imputation for other selected numeric fields and the remaining numeric columns.
- Drops columns with more than one-sixth of their values missing.
- Saves the result to `data/processed/vodafone_music_processed.csv`.

`02_eda.ipynb` explores the target distribution, device and app-usage patterns, and feature correlations with the target.

## Models and evaluation

Each model notebook uses a **75/25 train/test split** with `random_state=42`. Logistic regression and the decision tree use class weights to account for imbalance; XGBoost uses a positive-class weight. Tuned models use five-fold stratified cross-validation on the training split: logistic regression and the decision tree are selected by F1, while XGBoost searches 100 parameter combinations using ROC-AUC.

The table contains the metrics recorded in the notebooks. Each figure link opens the corresponding confusion matrix and ROC plot.

| Model | Accuracy | ROC-AUC* | F1 | Precision | Recall | Test figure |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Logistic regression (baseline) | 0.7376 | 0.6944 | 0.2878 | 0.1855 | 0.6427 | [Figure](reports/figures/RegularLogisticRegressionModel.png) |
| Logistic regression (tuned) | 0.7390 | 0.6989 | 0.2916 | 0.1878 | 0.6510 | [Figure](reports/figures/OptimizedLogisticRegressionModel.png) |
| Decision tree (baseline) | 0.8658 | 0.5525 | 0.1790 | 0.1808 | 0.1773 | [Figure](reports/figures/RegularDecisionTreeClassifier.png) |
| Decision tree (tuned) | 0.7013 | 0.6746 | 0.2620 | 0.1645 | 0.6427 | [Figure](reports/figures/OptimizedDecisionTreeClassifier.png) |
| XGBoost (baseline) | 0.8302 | **0.7171** | 0.3611 | 0.2618 | 0.5817 | [Figure](reports/figures/RegularXGBClassifier.png) |
| XGBoost (tuned) | **0.8647** | 0.7044 | **0.3846** | **0.3078** | 0.5125 | [Figure](reports/figures/OptimizedXGBClassifier.png) |

The tuned XGBoost model has the highest F1 and precision among the recorded runs; the baseline XGBoost model has the highest recorded ROC-AUC. Accuracy alone is not a useful selection criterion here because the target is imbalanced.

### Evaluation caveats

- The saved evaluation helper calculates ROC-AUC and plots the ROC curve from **hard class predictions**, not predicted probabilities. These ROC-AUC values are therefore coarse and should not be interpreted as probability-ranking performance. PR-AUC is not reported in the notebooks.
- The split is not stratified, despite the class imbalance.
- Preprocessing and missing-value handling are performed on the full dataset before the split, so information from the test rows can influence the prepared data.
- The baseline XGBoost notebook passes the test split as its early-stopping evaluation set. Its test results are therefore not from a fully untouched holdout.
- The saved logistic-regression tuning run reports non-finite cross-validation scores for some parameter candidates.

Treat these figures as results from the current notebook runs, not as an unbiased estimate of production performance. A stronger evaluation would fit preprocessing only on training folds, preserve a stratified final holdout, and compute ranking metrics from predicted probabilities.

## Setup and usage

### 1. Clone the repository

```bash
git clone <repository-url>
cd ML_Vodafone
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies and register a Jupyter kernel

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name=ml-vodafone --display-name="Python (ML Vodafone)"
```

### 4. Run the notebooks

Start JupyterLab from the repository root, select the **Python (ML Vodafone)** kernel, then run the notebooks in order:

1. `notebooks/01_eda.ipynb` - prepare the raw data.
2. `notebooks/02_eda.ipynb` - explore the processed data.
3. `notebooks/03_LogisticRegressionModel.ipynb`
4. `notebooks/04_DecisionTreeModel.ipynb`
5. `notebooks/05_XGBoost.ipynb`

Run each notebook from top to bottom. The model notebooks save their confusion-matrix and ROC plots under `reports/figures/`.
