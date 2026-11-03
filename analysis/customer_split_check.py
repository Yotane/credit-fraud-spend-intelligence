"""Does the fraud model generalise to customers it has never seen?

The main fraud model uses a random row split, so the same card appears in both
train and validation. `job` is almost unique per card (494 jobs for 983 cards),
so it can act as a customer ID. This script compares a random split against a
customer-grouped split (no card in both sets), with and without `job`.
"""
import lightgbm as lgb
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import f1_score, precision_score, recall_score

from models.lightgbm_fraud import FEATURES, TARGET, PARAMS

CAT_COLS = ["gender", "category", "job", "age_group", "city_size"]


def encode(X_train, X_val):
    X_train, X_val = X_train.copy(), X_val.copy()
    for col in [c for c in CAT_COLS if c in X_train.columns]:
        classes = {c: i for i, c in enumerate(sorted(X_train[col].astype(str).unique()))}
        X_train[col] = X_train[col].astype(str).map(classes)
        X_val[col] = X_val[col].astype(str).map(classes).fillna(-1).astype(int)  # unseen job -> -1
    return X_train, X_val


def fit_and_score(df, features, split: str) -> dict:
    if split == "random":
        train_idx, val_idx = train_test_split(
            df.index, test_size=0.2, random_state=1, stratify=df[TARGET]
        )
    else:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=1)
        train_pos, val_pos = next(gss.split(df, groups=df["cc_num"]))
        train_idx, val_idx = df.index[train_pos], df.index[val_pos]

    X_train, X_val = encode(df.loc[train_idx, features], df.loc[val_idx, features])
    y_train, y_val = df.loc[train_idx, TARGET], df.loc[val_idx, TARGET]

    scale = ((y_train == 0).sum() / (y_train == 1).sum()) * 0.758  # same multiplier as lightgbm_fraud.py
    model = lgb.LGBMClassifier(**PARAMS, scale_pos_weight=scale)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(False)],
    )
    preds = model.predict(X_val)
    importance = pd.Series(model.booster_.feature_importance("gain"), index=features)
    return {
        "split": split,
        "job": "job" in features,
        "f1": f1_score(y_val, preds),
        "precision": precision_score(y_val, preds),
        "recall": recall_score(y_val, preds),
        "job_gain_rank": int(importance.rank(ascending=False)["job"]) if "job" in features else None,
    }


if __name__ == "__main__":
    from data.loader import load_transactions
    from features.engineering import add_features

    df = add_features(load_transactions())
    no_job = [f for f in FEATURES if f != "job"]

    results = []
    for split, features in [("random", FEATURES), ("random", no_job), ("customer", FEATURES), ("customer", no_job)]:
        r = fit_and_score(df, features, split)
        print(r, flush=True)
        results.append(r)

    print("\n" + pd.DataFrame(results).round(3).to_string(index=False))
