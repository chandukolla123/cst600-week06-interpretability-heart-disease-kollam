from preprocess import load_data, create_preprocessor
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline

def train_model(df):
    # Get preprocessor, features, target
    X, y, preprocessor, raw_feature_names = create_preprocessor(df)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Create pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", GradientBoostingClassifier(random_state=42))
    ])

    # Fit
    pipeline.fit(X_train, y_train)

    return pipeline, X_train, X_test, y_train, y_test, raw_feature_names
