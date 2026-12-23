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
│   ├── 06_Results_Comparison.ipynb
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

The table and linked figures show the latest saved notebook results. ROC-AUC, PR-AUC, and Average Precision (AP) use predicted probabilities for class 1; F1, precision, and recall use predicted class labels.

| Model | Accuracy | ROC-AUC | PR-AUC | AP | F1 | Precision | Recall | Test figure |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Logistic regression (baseline) | 0.7376 | 0.7440 | 0.2140 | 0.2155 | 0.2878 | 0.1855 | 0.6427 | [Figure](reports/figures/RegularLogisticRegressionModel.png) |
| Logistic regression (tuned) | 0.7392 | 0.7449 | 0.2146 | 0.2162 | 0.2917 | 0.1880 | 0.6510 | [Figure](reports/figures/OptimizedLogisticRegressionModel.png) |
| Decision tree (baseline) | 0.8725 | 0.5612 | 0.2298 | 0.1054 | 0.1960 | 0.2042 | 0.1884 | [Figure](reports/figures/RegularDecisionTreeClassifier.png) |
| Decision tree (tuned) | 0.7013 | 0.7206 | 0.2703 | 0.1929 | 0.2620 | 0.1645 | 0.6427 | [Figure](reports/figures/OptimizedDecisionTreeClassifier.png) |
| XGBoost (baseline) | **0.9102** | 0.7937 | 0.2961 | 0.2983 | 0.3044 | **0.4216** | 0.2382 | [Figure](reports/figures/RegularXGBClassifier.png) |
| XGBoost (tuned) | 0.8647 | **0.8190** | **0.3148** | **0.3171** | **0.3846** | 0.3078 | **0.5125** | [Figure](reports/figures/OptimizedXGBClassifier.png) |

The tuned XGBoost model has the best ROC-AUC, PR-AUC, AP, F1, and recall in these runs. The baseline XGBoost model has the best accuracy and precision. Accuracy alone is not a useful selection criterion here because the target is imbalanced.

### Evaluation caveats

- F1, precision, and recall use each estimator's default class predictions; no decision threshold was tuned.
- The split is not stratified, despite the class imbalance.
- Preprocessing and missing-value handling are performed on the full dataset before the split, so information from the test rows can influence the prepared data.
- The saved logistic-regression tuning run reports non-finite cross-validation scores for some parameter candidates.

Treat these metrics as results from the current notebook runs, not as an unbiased estimate of production performance. A stronger evaluation would fit preprocessing only on training folds and preserve a stratified final holdout.

## Setup and usage

### 1. Clone the repository

```bash
git clone https://github.com/M4rchy-S/ML_Vodafone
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

## Visual test results

Each figure shows the confusion matrix, ROC curve, and precision-recall curve for the corresponding test-set run.

### Logistic regression

**Baseline** — ROC-AUC: 0.7440; PR-AUC: 0.2140; AP: 0.2155; F1: 0.2878.

![Logistic regression baseline test results](reports/figures/RegularLogisticRegressionModel.png)

**Tuned** — ROC-AUC: 0.7449; PR-AUC: 0.2146; AP: 0.2162; F1: 0.2917.

![Tuned logistic regression test results](reports/figures/OptimizedLogisticRegressionModel.png)

### Decision tree

**Baseline** — ROC-AUC: 0.5612; PR-AUC: 0.2298; AP: 0.1054; F1: 0.1960.

![Decision tree baseline test results](reports/figures/RegularDecisionTreeClassifier.png)

**Tuned** — ROC-AUC: 0.7206; PR-AUC: 0.2703; AP: 0.1929; F1: 0.2620.

![Tuned decision tree test results](reports/figures/OptimizedDecisionTreeClassifier.png)

### XGBoost

**Baseline** — ROC-AUC: 0.7937; PR-AUC: 0.2961; AP: 0.2983; F1: 0.3044.

![Baseline XGBoost test results](reports/figures/RegularXGBClassifier.png)

**Tuned** — ROC-AUC: 0.8190; PR-AUC: 0.3148; AP: 0.3171; F1: 0.3846.

![Tuned XGBoost test results](reports/figures/OptimizedXGBClassifier.png)

