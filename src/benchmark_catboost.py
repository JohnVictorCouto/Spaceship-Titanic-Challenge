"""Compara o CatBoost em um holdout separado e em validação cruzada com cinco partes."""
import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from data import ROOT, TARGET, load_data, prepare_features, model_frame


def cat_features(frame):
    return [frame.columns.get_loc(column) for column in frame.select_dtypes(
        include=["object", "string", "category"]
    ).columns]


def fill_categoricals(frame):
    prepared = frame.copy()
    for column in prepared.select_dtypes(include=["object", "string", "category"]).columns:
        prepared[column] = prepared[column].fillna("Unknown").astype(str)
    return prepared


def make_model(depth=8, l2_leaf_reg=10, random_seed=42):
    return CatBoostClassifier(
        iterations=999,
        depth=depth,
        l2_leaf_reg=l2_leaf_reg,
        one_hot_max_size=10,
        learning_rate=0.05,
        loss_function="Logloss",
        random_seed=random_seed,
        eval_metric="Logloss",
        early_stopping_rounds=100,
        verbose=False,
        allow_writing_files=False,
    )


CONFIGS = [
    {"depth": 6, "l2_leaf_reg": 5, "random_seed": 42},
    {"depth": 8, "l2_leaf_reg": 10, "random_seed": 43},
    {"depth": 8, "l2_leaf_reg": 15, "random_seed": 44},
]


def main():
    raw_train, raw_test = load_data()
    population = pd.concat([raw_train, raw_test], ignore_index=True)
    prepared = prepare_features(raw_train, training=True, population=population)
    x = model_frame(prepared)
    y = prepared[TARGET]

    holdout_tr, holdout_va = train_test_split(
        np.arange(len(y)), test_size=0.20, random_state=42, stratify=y
    )
    categorical = cat_features(x)
    holdout_probabilities = np.zeros(len(holdout_va), dtype=float)
    holdout_train_x = fill_categoricals(x.iloc[holdout_tr])
    holdout_valid_x = fill_categoricals(x.iloc[holdout_va])
    for config in CONFIGS:
        holdout_model = make_model(**config)
        holdout_model.fit(
            holdout_train_x,
            y.iloc[holdout_tr],
            cat_features=categorical,
            eval_set=(holdout_valid_x, y.iloc[holdout_va]),
        )
        holdout_probabilities += holdout_model.predict_proba(
            holdout_valid_x
        )[:, 1] / len(CONFIGS)

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=float)
    fold_scores = []
    for fold, (tr, va) in enumerate(splitter.split(x, y), start=1):
        fold_oof = np.zeros(len(va), dtype=float)
        train_x = fill_categoricals(x.iloc[tr])
        valid_x = fill_categoricals(x.iloc[va])
        for config in CONFIGS:
            model = make_model(**config)
            model.fit(
                train_x,
                y.iloc[tr],
                cat_features=categorical,
                eval_set=(valid_x, y.iloc[va]),
            )
            fold_oof += model.predict_proba(valid_x)[:, 1] / len(CONFIGS)
        oof[va] = fold_oof
        score = float(accuracy_score(y.iloc[va], fold_oof >= 0.5))
        fold_scores.append(score)
        print(f"CatBoost ensemble fold {fold}: {score:.5f}", flush=True)

    cv_candidates = [
        (threshold, float(accuracy_score(y, oof >= threshold)))
        for threshold in np.arange(0.35, 0.601, 0.005)
    ]
    cv_threshold, cv_accuracy = max(cv_candidates, key=lambda item: item[1])
    holdout_accuracy = float(accuracy_score(
        y.iloc[holdout_va],
        holdout_probabilities >= cv_threshold,
    ))
    report = {
        "model": "CatBoost ensemble",
        "iterations": 999,
        "holdout_accuracy": holdout_accuracy,
        "holdout_threshold": float(cv_threshold),
        "cross_validation_accuracy_0_5": float(np.mean(fold_scores)),
        "cross_validation_best_threshold": float(cv_threshold),
        "cross_validation_best_accuracy": cv_accuracy,
        "fold_scores": fold_scores,
    }
    output = ROOT / "reports" / "catboost_benchmark.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
