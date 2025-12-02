import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

DATA_PATH = "data/raw/heart_cleveland_upload.csv"

def load_data(target_col="condition"):
    """Load dataset from CSV."""
    df = pd.read_csv(DATA_PATH)

    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found in dataset. Columns found: {df.columns.tolist()}"
        )
    return df

def create_preprocessor(df):
    """Create preprocessing pipeline for numeric and categorical features."""
    # Identify features and target
    target_col = "condition"
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Identify numeric vs categorical
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    # Build transformers
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return X, y, preprocessor, X.columns.tolist()
