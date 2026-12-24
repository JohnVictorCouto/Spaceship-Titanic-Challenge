"""Cria os resumos básicos dos dados e os gráficos."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data import ROOT, TARGET, load_data


def main():
    train, _ = load_data()
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    train.describe(include="all").transpose().to_csv(out / "dataset_summary.csv")
    train.isna().sum().sort_values(ascending=False).rename("missing").to_csv(out / "missing_values.csv")
    train[TARGET].value_counts(dropna=False).rename_axis(TARGET).to_csv(out / "target_counts.csv")

    fig, axes = plt.subplots(6, 1, figsize=(10, 14))
    train[TARGET].value_counts().plot(kind="bar", ax=axes[0], title="Transported")
    for ax, col in zip(axes[1:], ["Age", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]):
        train[col].dropna().plot(kind="hist", bins=50, ax=ax, title=col)
        ax.set_ylabel("Passengers")
    fig.tight_layout()
    fig.savefig(out / "exploration.png", dpi=160)
    plt.close(fig)
    print(f"Relatórios exploratórios salvos em {out}")


if __name__ == "__main__":
    main()
