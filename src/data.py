from pathlib import Path
import pandas as pd

# IBM's archived public sample-data repository.
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)

def load_dataset(data_path="data/WA_Fn-UseC_-Telco-Customer-Churn.csv"):
    """Load the local dataset, downloading IBM's public CSV if needed."""
    path = Path(data_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        df = pd.read_csv(DATA_URL)
        df.to_csv(path, index=False)
    else:
        df = pd.read_csv(path)
    return df
