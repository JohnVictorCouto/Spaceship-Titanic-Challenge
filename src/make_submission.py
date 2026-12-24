"""Treina o modelo ajustado com todos os rótulos e cria o arquivo de submissão do Kaggle."""
import json

import numpy as np
import pandas as pd
import ydf
from catboost import CatBoostClassifier

from data import ROOT, TARGET, load_data, prepare_features, model_frame


def main():
    raw_train, raw_test = load_data()
    population = pd.concat([raw_train, raw_test], ignore_index=True)
    prepared_train = prepare_features(raw_train, training=True, population=population)
    prepared_test = prepare_features(raw_test, training=False, population=population)
    x_train = model_frame(prepared_train)
    train = x_train.copy()
    train[TARGET] = prepared_train[TARGET]
    x_test = model_frame(prepared_test)

    model = ydf.GradientBoostedTreesLearner(
        label=TARGET,
        task=ydf.Task.CLASSIFICATION,
        num_trees=999,
        max_depth=6,
        shrinkage=0.04,
        min_examples=5,
        early_stopping="NONE",
        random_seed=42,
    ).train(train, valid=train, verbose=0)
    ydf_probability = model.predict(x_test)
    rf_model = ydf.RandomForestLearner(
        label=TARGET,
        task=ydf.Task.CLASSIFICATION,
        num_trees=999,
        max_depth=20,
        min_examples=3,
        random_seed=42,
    ).train(train, verbose=0)
    rf_probability = rf_model.predict(x_test)

    catboost_train = x_train.copy()
    catboost_test = x_test.copy()
    categorical_features = [
        catboost_train.columns.get_loc(column)
        for column in catboost_train.select_dtypes(
            include=["object", "string", "category"]
        ).columns
    ]
    for column in catboost_train.select_dtypes(
        include=["object", "string", "category"]
    ).columns:
        catboost_train[column] = catboost_train[column].fillna("Unknown").astype(str)
        catboost_test[column] = catboost_test[column].fillna("Unknown").astype(str)

    catboost_probability = np.zeros(len(catboost_test), dtype=float)
    for depth, l2_leaf_reg, seed in [(6, 5, 42), (8, 10, 43), (8, 15, 44)]:
        catboost_model = CatBoostClassifier(
            iterations=999,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            one_hot_max_size=10,
            learning_rate=0.05,
            loss_function="Logloss",
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
        )
        catboost_model.fit(
            catboost_train,
            prepared_train[TARGET],
            cat_features=categorical_features,
        )
        catboost_probability += catboost_model.predict_proba(catboost_test)[:, 1] / 3

    ydf_probability = (ydf_probability + rf_probability) / 2
    probability = 0.6 * catboost_probability + 0.4 * ydf_probability
    cv_path = ROOT / "reports" / "cross_validation.json"
    cv_report = json.loads(cv_path.read_text(encoding="utf-8")) if cv_path.exists() else None
    catboost_path = ROOT / "reports" / "catboost_benchmark.json"
    catboost_report = json.loads(
        catboost_path.read_text(encoding="utf-8")
    ) if catboost_path.exists() else None
    threshold = (
        float(catboost_report["cross_validation_best_threshold"])
        if catboost_report
        else float(cv_report["best_threshold"]) if cv_report else 0.5
    )
    output = pd.DataFrame({
        "PassengerId": raw_test["PassengerId"],
        "Transported": probability >= threshold,
    })
    path = ROOT / "submissions" / "submission.csv"
    path.parent.mkdir(exist_ok=True)
    output.to_csv(path, index=False)
    model.save(str(ROOT / "models" / "spaceship_titanic_gbt_full"))
    pd.DataFrame({"PassengerId": raw_test.PassengerId, "Probability": probability}).to_csv(
        ROOT / "reports" / "test_probabilities.csv", index=False
    )
    print(f"Submissão pronta: {path} ({len(output)} passageiros)")


if __name__ == "__main__":
    main()
