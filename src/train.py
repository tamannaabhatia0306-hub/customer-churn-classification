from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data import load_dataset
from src.features import split_features_target

RANDOM_STATE = 42

def build_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])

def run_training():
    df = load_dataset()
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    preprocessor = build_preprocessor(X_train)
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=350, min_samples_leaf=2, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=350, max_depth=4, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85,
            objective="binary:logistic", eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
    }
    rows, fitted = [], {}
    for name, model in models.items():
        pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", model)])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        proba = pipeline.predict_proba(X_test)[:, 1]
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, proba),
        })
        fitted[name] = pipeline

    comparison = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    Path("outputs").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    comparison.to_csv("outputs/model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["model"]
    best_model = fitted[best_name]
    joblib.dump(best_model, "models/best_churn_pipeline.joblib")

    best_pred = best_model.predict(X_test)
    ConfusionMatrixDisplay.from_predictions(y_test, best_pred)
    plt.title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig("outputs/best_model_confusion_matrix.png", dpi=160)
    plt.close()

    summary = {"best_model": best_name, "test_rows": int(len(y_test)),
               "positive_churn_rate": float(y_test.mean())}
    with open("outputs/run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(comparison.to_string(index=False))
    print(f"\\nBest model: {best_name}")
    print("Saved outputs/ and models/.")
    return comparison
