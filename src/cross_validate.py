"""Avalia o modelo YDF Gradient Boosted Trees ajustado com validação estratificada."""
import json

import numpy as np
import pandas as pd
import ydf
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from data import ROOT, TARGET, load_data, prepare_features, model_frame


def main():
    raw_train, raw_test = load_data()
    population = pd.concat([raw_train, raw_test], ignore_index=True)
    prepared = prepare_features(raw_train, training=True, population=population)
    x, y = model_frame(prepared), prepared[TARGET]
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=float)
    oof_rf = np.zeros(len(y), dtype=float)
    folds = []

    for fold, (tr, va) in enumerate(splitter.split(x, y), start=1):
        train = x.iloc[tr].copy()
        train[TARGET] = y.iloc[tr]
        valid = x.iloc[va].copy()
        valid[TARGET] = y.iloc[va]
        model = ydf.GradientBoostedTreesLearner(
            label=TARGET,
            task=ydf.Task.CLASSIFICATION,
            num_trees=999,
            max_depth=6,
            shrinkage=0.04,
            min_examples=5,
            random_seed=42 + fold,
        ).train(train, valid=valid, verbose=0)
        gbt_probabilities = np.asarray(model.predict(x.iloc[va])).reshape(-1)
        rf_model = ydf.RandomForestLearner(
            label=TARGET,
            task=ydf.Task.CLASSIFICATION,
            num_trees=999,
            max_depth=20,
            min_examples=3,
            random_seed=42 + fold,
        ).train(train, verbose=0)
        rf_probabilities = np.asarray(rf_model.predict(x.iloc[va])).reshape(-1)
        oof[va] = gbt_probabilities
        oof_rf[va] = rf_probabilities
        ensemble = 0.5 * gbt_probabilities + 0.5 * rf_probabilities
        folds.append({"fold": fold, "accuracy_0_5": float(accuracy_score(y.iloc[va], ensemble >= 0.5)),
                      "trees": model.num_trees()})
        print(f"Fold {fold}/5: ensemble acc@0.5={folds[-1]['accuracy_0_5']:.5f}", flush=True)

    ensemble_oof = 0.5 * oof + 0.5 * oof_rf
    candidates = [(float(t), float(accuracy_score(y, ensemble_oof >= t))) for t in np.arange(.35, .601, .005)]
    threshold, accuracy = max(candidates, key=lambda item: item[1])
    report = {
        "model": "YDF GBT + Random Forest ensemble",
        "folds": folds,
        "oof_accuracy_threshold_0_5": float(accuracy_score(y, ensemble_oof >= 0.5)),
        "best_threshold": threshold,
        "oof_accuracy_best_threshold": accuracy,
        "threshold_scan": [{"threshold": t, "accuracy": a} for t, a in candidates],
    }
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "cross_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame({"PassengerId": raw_train.PassengerId, "Actual": y,
                  "Probability": ensemble_oof, "Predicted": ensemble_oof >= threshold}).to_csv(
                      out / "oof_gbt_predictions.csv", index=False)
    print(f"OOF accuracy @0.5: {report['oof_accuracy_threshold_0_5']:.5f}")
    print(f"OOF accuracy @{threshold:.3f}: {accuracy:.5f}")


if __name__ == "__main__":
    main()
