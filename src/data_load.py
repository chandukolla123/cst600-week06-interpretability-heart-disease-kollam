import pandas as pd
from pathlib import Path

def load_data(path: str = "data/raw/heart_cleveland_upload.csv"):
    """
    Load Heart Cleveland dataset. Accepts common variations of target column.
    Returns X (DataFrame) and y (Series).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(p)

    # Normalize target column: many variants exist; prefer 'condition'
    if "condition" not in df.columns:
        for alt in ["target", "disease", "Outcome", "hd"]:
            if alt in df.columns:
                df = df.rename(columns={alt: "condition"})
                break

    if "condition" not in df.columns:
        raise ValueError("Target column 'condition' not found in dataset. Check CSV headers.")

    # Drop rows with all missing values
    df = df.dropna(axis=0, how="all").reset_index(drop=True)

    y = df["condition"].astype(int)
    X = df.drop(columns=["condition"])

    return X, y
