# Customer Churn Classification: Random Forest & XGBoost

A reproducible machine-learning project that predicts whether a telecom customer is likely to leave (churn). It compares a class-weighted Random Forest with XGBoost using a stratified holdout set.

## What this project does
- Downloads the public IBM Telco Customer Churn sample dataset on first run.
- Cleans `TotalCharges` and removes the customer identifier.
- Separates numerical and categorical columns.
- Imputes missing values, scales numeric features, and one-hot encodes categories.
- Trains and compares Random Forest and XGBoost classifiers.
- Reports accuracy, precision, recall, F1, ROC-AUC, and a confusion matrix.
- Saves the best fitted pipeline and evaluation outputs locally.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The dataset is downloaded automatically into `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` if it is not already present. An internet connection is required for the first run.

## Project structure

```text
customer-churn-classification/
├── data/                 # downloaded dataset (not committed)
├── notebooks/            # optional analysis notebook
├── outputs/              # generated metrics and plots
├── models/               # saved fitted pipeline
├── src/
│   ├── data.py
│   ├── features.py
│   └── train.py
├── tests/
│   └── test_features.py
├── main.py
├── requirements.txt
└── README.md
```

## Dataset
IBM Telco Customer Churn sample dataset, commonly distributed for educational analytics. The script uses a public CSV mirror. This is a sample dataset for learning, not a production customer database.

## Important interpretation note
Churn prediction is a classification exercise, not proof that a customer will leave. Thresholds, class imbalance, data quality, and business costs affect the usefulness of predictions. Do not use the output as the sole basis for customer decisions.

## Reproducibility
- Fixed random seed: `42`
- Stratified train/test split: 80/20
- Preprocessing is fitted only on the training split through an sklearn Pipeline.
- Evaluation is performed on held-out test data.

## Outputs
After a successful run:
- `outputs/model_comparison.csv`
- `outputs/best_model_confusion_matrix.png`
- `models/best_churn_pipeline.joblib`

## Tests

```bash
pytest -q
```

Tests cover target cleaning and feature preparation. Model training downloads the dataset and is not part of the unit tests.
