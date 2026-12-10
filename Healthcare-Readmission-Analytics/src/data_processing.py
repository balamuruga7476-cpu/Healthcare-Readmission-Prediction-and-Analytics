from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TARGET = "readmitted"

def load_raw_data() -> pd.DataFrame:
    """Load the original UCI hospital encounter dataset."""
    path = RAW_DIR / "diabetic_data.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Place diabetic_data.csv inside data/raw/."
        )
    return pd.read_csv(path, low_memory=False)

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize missing values and create a binary readmission target."""
    data = df.copy()
    data = data.replace("?", pd.NA)

    if TARGET not in data.columns:
        raise ValueError(f"Required target column '{TARGET}' is missing.")

    data[TARGET] = data[TARGET].astype("string").str.strip()
    data = data[data[TARGET].isin(["NO", "<30", ">30"])].copy()
    data["readmitted_within_dataset"] = (data[TARGET] != "NO").astype("int8")
    data = data.drop(columns=[TARGET])

    # Remove fields that are identifiers or are overwhelmingly incomplete.
    identifier_columns = ["encounter_id", "patient_nbr"]
    data = data.drop(columns=[c for c in identifier_columns if c in data.columns])

    missing_ratio = data.isna().mean()
    high_missing_columns = missing_ratio[missing_ratio > 0.85].index.tolist()
    data = data.drop(columns=high_missing_columns)

    constant_columns = [
        c for c in data.columns
        if c != "readmitted_within_dataset" and data[c].nunique(dropna=False) <= 1
    ]
    data = data.drop(columns=constant_columns)

    # Keep category fields as strings so mixed diagnosis codes are handled safely.
    for column in data.select_dtypes(include=["object", "string"]).columns:
        data[column] = data[column].astype(object).where(data[column].notna(), np.nan)

    return data

def save_processed_data(data: pd.DataFrame) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output = PROCESSED_DIR / "diabetes_encounters_clean.csv"
    data.to_csv(output, index=False)
    return output

def prepare_model_data(raw: pd.DataFrame, cleaned: pd.DataFrame):
    """Return features, target and patient groups for leakage-aware splitting."""
    y = cleaned["readmitted_within_dataset"].astype("int8")
    X = cleaned.drop(columns=["readmitted_within_dataset"])

    # Patient identifiers are retained only for grouped splitting, never as features.
    groups = raw.loc[cleaned.index, "patient_nbr"].reset_index(drop=True)
    return X, y, groups
