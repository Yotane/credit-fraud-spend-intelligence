import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split

SPEND_FEATURES = [
    "age", "distance_km", "hour", "day_of_week", "month", "is_weekend",
    "city_pop", "gender", "category", "job", "age_group", "city_size",
    "rolling_mean", "rolling_std"
]

FRAUD_FEATURES = [
    "age", "distance_km", "hour", "day_of_week", "month", "is_weekend",
    "city_pop", "gender", "category", "job", "age_group", "city_size",
    "rolling_zscore"
]

SAMPLE_SIZE = 5000
SEED = 42


def load_model_data(path: str):
    data = joblib.load(path)
    return data["model"], data["encoders"]


def check_features(model, features):
    # catches a saved model that was trained on a different feature list
    trained = getattr(model, "feature_name_", None)
    if trained is None:
        trained = getattr(model, "feature_names_in_", None)
    if trained is not None and list(map(str, trained)) != features:
        raise ValueError(f"Model was trained on {list(trained)}, expected {features}. Retrain it first.")


def encode(df, encoders):
    df = df.copy()
    for col, le in encoders.items():
        mapping = {c: i for i, c in enumerate(le.classes_)}
        df[col] = df[col].astype(str).map(mapping).fillna(0).astype(int)
    return df


def held_out_index(df, stratify=None):
    # same split as the training scripts, so SHAP only explains rows the model never trained on
    _, val_idx = train_test_split(df.index, test_size=0.2, random_state=1, stratify=stratify)
    return val_idx


def explain(model, X):
    shap_values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(shap_values, list):  # older shap returns one array per class for classifiers
        shap_values = shap_values[1]
    return shap_values


def save_plots(shap_values, X, prefix: str, title: str):
    Path("analysis/plots").mkdir(exist_ok=True)
    for plot_type, suffix, size in [("dot", "summary", (12, 8)), ("bar", "bar", (10, 6))]:
        plt.figure(figsize=size)
        shap.summary_plot(shap_values, X, show=False, plot_type=plot_type)
        plt.title(f"{title} - {'SHAP Feature Importance' if plot_type == 'dot' else 'Top Features'}", fontsize=14)
        plt.tight_layout()
        path = f"analysis/plots/{prefix}_{suffix}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {path}")


def print_importance(shap_values, X):
    importance = pd.Series(np.abs(shap_values).mean(axis=0), index=X.columns).sort_values(ascending=False)
    print("Mean |SHAP| per feature:")
    print(importance.round(3).to_string())


def analyze_spend_model(df, model_name: str = "lgbm"):
    print(f"\nAnalyzing {model_name.upper()} Spend Model")
    model, encoders = load_model_data(f"models/{model_name}_spend.pkl")
    check_features(model, SPEND_FEATURES)

    val_idx = held_out_index(df)
    sample_idx = pd.Index(val_idx).to_series().sample(SAMPLE_SIZE, random_state=SEED).index
    X = encode(df.loc[sample_idx, SPEND_FEATURES], encoders)

    shap_values = explain(model, X)
    print_importance(shap_values, X)

    display_name = "XGBoost" if model_name == "xgb" else "LightGBM"
    save_plots(shap_values, X, f"shap_{model_name}_spend", f"{display_name} Spend")


def analyze_fraud_model(df):
    print("\nAnalyzing LightGBM Fraud Model")
    model, encoders = load_model_data("models/lgbm_fraud.pkl")
    check_features(model, FRAUD_FEATURES)

    val_idx = held_out_index(df, stratify=df["is_fraud"])
    val = df.loc[val_idx]

    # fraud is 0.58% of rows, so a plain random sample would hold ~30 fraud cases.
    # Use every held-out fraud case and fill the rest with random legitimate ones.
    fraud_idx = val.index[val["is_fraud"] == 1]
    legit_idx = val[val["is_fraud"] == 0].sample(SAMPLE_SIZE - len(fraud_idx), random_state=SEED).index
    sample_idx = fraud_idx.append(legit_idx)
    print(f"SHAP sample: {len(fraud_idx):,} fraud + {len(legit_idx):,} legitimate held-out transactions")

    X = encode(df.loc[sample_idx, FRAUD_FEATURES], encoders)

    shap_values = explain(model, X)
    print_importance(shap_values, X)
    save_plots(shap_values, X, "shap_fraud", "LightGBM Fraud")


if __name__ == "__main__":
    from data.loader import load_transactions
    from features.engineering import add_features

    df = add_features(load_transactions())
    analyze_spend_model(df, "lgbm")
    analyze_spend_model(df, "xgb")
    analyze_fraud_model(df)
    print("All SHAP analyses complete.")
