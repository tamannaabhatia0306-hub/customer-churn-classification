import pandas as pd

TARGET = "Churn"
DROP_COLUMNS = ["customerID"]

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean common formatting issues in the Telco churn sample."""
    cleaned = df.copy()
    if "TotalCharges" in cleaned.columns:
        cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned = cleaned.drop(columns=[c for c in DROP_COLUMNS if c in cleaned.columns])
    if TARGET in cleaned.columns:
        cleaned[TARGET] = cleaned[TARGET].map({"Yes": 1, "No": 0}).astype("Int64")
    return cleaned

def split_features_target(df: pd.DataFrame):
    cleaned = clean_dataset(df)
    if TARGET not in cleaned.columns:
        raise ValueError(f"Dataset must contain target column: {TARGET}")
    cleaned = cleaned.dropna(subset=[TARGET])
    X = cleaned.drop(columns=[TARGET])
    y = cleaned[TARGET].astype(int)
    return X, y
