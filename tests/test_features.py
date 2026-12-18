import pandas as pd
from src.features import clean_dataset, split_features_target

def test_total_charges_is_numeric_and_customer_id_removed():
    df = pd.DataFrame({
        "customerID": ["A", "B"],
        "TotalCharges": [" ", "50.5"],
        "Churn": ["No", "Yes"],
        "tenure": [1, 2],
    })
    cleaned = clean_dataset(df)
    assert "customerID" not in cleaned.columns
    assert pd.isna(cleaned.loc[0, "TotalCharges"])
    assert cleaned.loc[1, "TotalCharges"] == 50.5

def test_target_is_binary():
    df = pd.DataFrame({"Churn": ["No", "Yes"], "tenure": [2, 8]})
    X, y = split_features_target(df)
    assert y.tolist() == [0, 1]
    assert "Churn" not in X.columns
