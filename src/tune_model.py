"""Compara configurações de árvores de decisão e ajustes por grupo em um conjunto de validação."""
import json

import numpy as np
import pandas as pd
import ydf
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from data import ROOT, TARGET, load_data, prepare_features, model_frame


def main():
    raw_train, raw_test = load_data()
    population = pd.concat([raw_train, raw_test], ignore_index=True)
    prepared = prepare_features(raw_train, training=True, population=population)
    x = model_frame(prepared)
    y = prepared[TARGET]
    tr, va = train_test_split(np.arange(len(y)), test_size=0.20, random_state=42, stratify=y)
    train_x, valid_x = x.iloc[tr], x.iloc[va]
    train_y, valid_y = y.iloc[tr], y.iloc[va]
    train = train_x.copy()
    train[TARGET] = train_y
    valid = valid_x.copy()
    valid[TARGET] = valid_y

    configs = [
        ("RF_300", "rf", {"num_trees": 300, "max_depth": 16, "min_examples": 5}),
        ("RF_600", "rf", {"num_trees": 600, "max_depth": 20, "min_examples": 3}),
        ("RF_800_depth12", "rf", {"num_trees": 800, "max_depth": 12, "min_examples": 5}),
        ("GBT_depth4", "gbt", {"num_trees": 500, "max_depth": 4, "shrinkage": 0.05, "min_examples": 5}),
        ("GBT_depth6", "gbt", {"num_trees": 700, "max_depth": 6, "shrinkage": 0.04, "min_examples": 5}),
        ("GBT_depth8", "gbt", {"num_trees": 700, "max_depth": 8, "shrinkage": 0.03, "min_examples": 8}),
    ]
    results = []
    all_probs = {}
    for name, kind, params in configs:
        if kind == "rf":
            learner = ydf.RandomForestLearner(label=TARGET, task=ydf.Task.CLASSIFICATION,
                                               random_seed=42, **params)
            model = learner.train(train, verbose=0)
        else:
            learner = ydf.GradientBoostedTreesLearner(label=TARGET, task=ydf.Task.CLASSIFICATION,
                                                       random_seed=42, **params)
            model = learner.train(train, valid=valid, verbose=0)
        probs = np.asarray(model.predict(valid_x)).reshape(-1)
        score = float(accuracy_score(valid_y, probs >= 0.5))
        all_probs[name] = probs
        results.append({"name": name, "accuracy_05": score, "params": params})
        print(f"{name}: {score:.5f}", flush=True)

    # Busca o melhor limiar de classificação para cada modelo nesta divisão.
    for result in results:
        probs = all_probs[result["name"]]
        threshold, score = max(
            ((float(t), float(accuracy_score(valid_y, probs >= t))) for t in np.arange(.40, .601, .005)),
            key=lambda item: item[1],
        )
        result["threshold"] = threshold
        result["accuracy_tuned_threshold"] = score

    best = max(results, key=lambda item: item["accuracy_tuned_threshold"])
    probs = all_probs[best["name"]].copy()
    # Aplica a regra de grupo somente quando pelo menos dois colegas possuem rótulos iguais.
    valid_groups = x.iloc[va]["PassengerGroup"].to_numpy()
    train_groups = x.iloc[tr]["PassengerGroup"].to_numpy()
    valid_surnames = x.iloc[va]["Surname"].to_numpy()
    train_surnames = x.iloc[tr]["Surname"].to_numpy()

    def peer_rule(key_train, key_valid, minimum=2):
        frame = pd.DataFrame({"key": key_train, "label": train_y.to_numpy()})
        grouped = frame.groupby("key").label.agg(["count", "mean"])
        eligible = grouped[grouped["count"] >= minimum]
        mapping = eligible["mean"].to_dict()
        counts = eligible["count"].to_dict()
        adjusted = probs.copy()
        for i, key in enumerate(key_valid):
            if key in mapping:
                # Corrige a previsão apenas quando todos os rótulos observados concordam.
                value = mapping[key]
                if value == 0 or value == 1:
                    adjusted[i] = 0.95 if value == 1 else 0.05
        return adjusted

    for label, train_keys, valid_keys in [
        ("passenger_group_rule", train_groups, valid_groups),
        ("surname_rule", train_surnames, valid_surnames),
    ]:
        adjusted = peer_rule(train_keys, valid_keys)
        results.append({"name": f"{best['name']}+{label}",
                        "accuracy_tuned_threshold": float(accuracy_score(valid_y, adjusted >= best["threshold"])),
                        "threshold": best["threshold"]})

    report = {
        "split": "stratified 80/20, random_state=42",
        "baseline_accuracy": float(accuracy_score(valid_y, ydf.RandomForestLearner(
            label=TARGET, task=ydf.Task.CLASSIFICATION, num_trees=300,
            random_seed=42).train(train, verbose=0).predict(valid_x) >= .5)),
        "results": sorted(results, key=lambda item: item.get("accuracy_tuned_threshold", 0), reverse=True),
    }
    output = ROOT / "reports" / "tuning_results.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Melhor: {report['results'][0]}")
    print(f"Resultados: {output}")


if __name__ == "__main__":
    main()
