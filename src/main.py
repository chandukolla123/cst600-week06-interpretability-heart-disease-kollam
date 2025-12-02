from preprocess import load_data
from model_train import train_model
from evaluate import evaluate_model
from interpret import model_importance, perm_importance, pdp_ice

def main():
    # Load dataset
    df = load_data()

    # Train model
    pipeline, X_train, X_test, y_train, y_test, raw_feature_names = train_model(df)

    # Evaluate
    metrics = evaluate_model(pipeline, X_test, y_test)
    print("Metrics:", metrics)

    # Interpretability
    model_importance(pipeline, raw_feature_names)
    perm_importance(pipeline, X_test, y_test, raw_feature_names)
    pdp_ice(pipeline, X_test, features=["age", "thalach", "oldpeak"])

if __name__ == "__main__":
    main()
