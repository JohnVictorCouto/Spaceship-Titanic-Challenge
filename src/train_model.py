"""Treina e avalia um modelo YDF Gradient Boosted Trees ajustado."""
import json

import pandas as pd
import ydf
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

from data import ROOT, TARGET, load_data, prepare_features, model_frame


def main():
    raw_train, raw_test = load_data()
    population = pd.concat([raw_train, raw_test], ignore_index=True)
    prepared = prepare_features(raw_train, training=True, population=population)
    x = model_frame(prepared)
    y = prepared[TARGET]
    x_train, x_valid, y_train, y_valid = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y
    )
    training = x_train.copy()
    training[TARGET] = y_train
    validation = x_valid.copy()
    validation[TARGET] = y_valid

    model = ydf.GradientBoostedTreesLearner(
        label=TARGET,
        task=ydf.Task.CLASSIFICATION,
        num_trees=999,
        max_depth=6,
        shrinkage=0.04,
        min_examples=5,
        early_stopping="NONE",
        random_seed=42,
    ).train(training, valid=validation, verbose=0)

    probabilities = model.predict(x_valid)
    cv_path = ROOT / "reports" / "cross_validation.json"
    cv_report = json.loads(cv_path.read_text(encoding="utf-8")) if cv_path.exists() else None
    threshold = float(cv_report["best_threshold"]) if cv_report else 0.5
    predicted = (probabilities >= threshold).astype("int8")
    accuracy = float(accuracy_score(y_valid, predicted))
    report = {
        "model": "YDF Gradient Boosted Trees",
        "validation_fraction": 0.20,
        "random_seed": 42,
        "trees": model.num_trees(),
        "max_depth": 6,
        "shrinkage": 0.04,
        "classification_threshold": threshold,
        "accuracy": accuracy,
        "cross_validation_oof_accuracy": (
            cv_report["oof_accuracy_best_threshold"] if cv_report else None
        ),
        "cross_validation_threshold": cv_report["best_threshold"] if cv_report else None,
        "confusion_matrix_labels_0_1": confusion_matrix(y_valid, predicted).tolist(),
        "classification_report": classification_report(y_valid, predicted, output_dict=True),
    }

    reports = ROOT / "reports"
    models = ROOT / "models"
    reports.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame({"Actual": y_valid, "Probability": probabilities, "Predicted": predicted},
                 index=y_valid.index).sort_index().to_csv(reports / "validation_predictions.csv")
    importance = model.variable_importances().get("SUM_SCORE", [])
    pd.DataFrame(importance, columns=["Importance", "Feature"]).to_csv(
        reports / "feature_importance.csv", index=False
    )
    model.save(str(models / "spaceship_titanic_gbt"))
    (reports / "model_summary.txt").write_text(model.describe(), encoding="utf-8")
    print(f"Acurácia de validação: {accuracy:.5f}")
    print(f"Modelo e relatório salvos em {models} e {reports}")


if __name__ == "__main__":
    main()
