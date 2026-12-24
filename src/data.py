"""Carrega e prepara os arquivos do Spaceship Titanic."""
from pathlib import Path
import math

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
TARGET = "Transported"


def load_data():
    train = pd.read_csv(RAW_DIR / "train.csv")
    test = pd.read_csv(RAW_DIR / "test.csv")
    return train, test


def prepare_features(frame: pd.DataFrame, training: bool, population: pd.DataFrame | None = None) -> pd.DataFrame:
    """Aplica as transformações usadas no notebook de referência."""
    result = frame.copy()
    population = frame if population is None else population
    if training:
        result[TARGET] = result[TARGET].astype("int8")

    # Preserva a indicação de valores ausentes em colunas próprias.
    missing_columns = [
        "HomePlanet", "CryoSleep", "Cabin", "Destination", "Age", "VIP",
        "RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck",
    ]
    for col in missing_columns:
        if col in result.columns:
            result[f"{col}_Missing"] = result[col].isna().astype("int8")

    # O exemplo do TF-DF substitui esses valores ausentes por zero.
    bool_columns = ["VIP", "CryoSleep"]
    spend_columns = ["FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
    for col in bool_columns + spend_columns:
        result[col] = result[col].fillna(0).astype("int8" if col in bool_columns else "float32")

    result["PassengerGroup"] = result["PassengerId"].astype(str).str.split("_").str[0]

    cabin_parts = result["Cabin"].fillna("").str.split("/", expand=True)
    for i, col in enumerate(["Deck", "Cabin_num", "Side"]):
        result[col] = cabin_parts[i] if i in cabin_parts.columns else pd.NA
    result["Cabin_num"] = pd.to_numeric(result["Cabin_num"], errors="coerce")

    population_cabin = population["Cabin"].fillna("").str.split("/", expand=True)
    population_passengers = population["PassengerId"].astype(str).str.split("_").str[0]
    population_decks = pd.Series(
        population_cabin[0] if 0 in population_cabin.columns else pd.Series("", index=population.index),
        index=population.index,
    ).replace("", pd.NA)
    population_sides = pd.Series(
        population_cabin[2] if 2 in population_cabin.columns else pd.Series("", index=population.index),
        index=population.index,
    ).replace("", pd.NA)
    deck_by_group = pd.DataFrame({"group": population_passengers, "deck": population_decks}).dropna()
    side_by_group = pd.DataFrame({"group": population_passengers, "side": population_sides}).dropna()
    result["Deck"] = result["Deck"].replace("", pd.NA)
    result["Side"] = result["Side"].replace("", pd.NA)
    deck_map = deck_by_group.groupby("group")["deck"].agg(
        lambda values: values.mode().iloc[0] if not values.mode().empty else pd.NA
    )
    side_map = side_by_group.groupby("group")["side"].agg(
        lambda values: values.mode().iloc[0] if not values.mode().empty else pd.NA
    )
    result["Deck"] = result["PassengerGroup"].map(deck_map).fillna(result["Deck"])
    result["Side"] = result["PassengerGroup"].map(side_map).fillna(result["Side"])

    # Grupos de passageiros e sobrenomes ajudam a identificar famílias ou amigos.
    # Os tamanhos são calculados apenas pelos identificadores e nomes.
    population_group = population["PassengerId"].astype(str).str.split("_").str[0]
    group_sizes = population_group.value_counts()
    result["GroupSize"] = result["PassengerGroup"].map(group_sizes).fillna(1).astype("int16")
    result["IsAlone"] = (result["GroupSize"] == 1).astype("int8")

    result["Surname"] = result["Name"].fillna("").astype(str).str.rsplit(" ", n=1).str[-1]
    result.loc[result["Surname"].eq(""), "Surname"] = "Unknown"
    population_surnames = population["Name"].fillna("").astype(str).str.rsplit(" ", n=1).str[-1]
    surname_sizes = population_surnames.value_counts()
    result["SurnameSize"] = result["Surname"].map(surname_sizes).fillna(1).astype("int16")

    # Preenche campos relacionados usando o grupo do passageiro e a moda geral.
    population_planets = pd.DataFrame({
        "group": population_group,
        "planet": population["HomePlanet"],
    }).dropna()
    planet_map = population_planets.groupby("group")["planet"].agg(
        lambda values: values.mode().iloc[0] if not values.mode().empty else "Unknown"
    )
    result["HomePlanet"] = result["HomePlanet"].fillna(
        result["PassengerGroup"].map(planet_map)
    ).fillna(population["HomePlanet"].mode().iloc[0])

    population_destinations = pd.DataFrame({
        "planet": population["HomePlanet"],
        "destination": population["Destination"],
    }).dropna()
    destination_map = population_destinations.groupby("planet")["destination"].agg(
        lambda values: values.mode().iloc[0] if not values.mode().empty else "Unknown"
    )
    result["Destination"] = result["Destination"].fillna(
        result["HomePlanet"].map(destination_map)
    ).fillna(population["Destination"].mode().iloc[0])

    age_medians = population.groupby("HomePlanet", dropna=True)["Age"].median()
    for i, row in result[result["Age"].isna()].iterrows():
        planet = row["HomePlanet"]
        result.at[i, "Age"] = age_medians.get(planet, population["Age"].median())
    result["Age"] = result["Age"].fillna(population["Age"].median()).astype("float32")

    cabin_population = pd.DataFrame({
        "deck": population_decks,
        "cabin_num": pd.to_numeric(population["Cabin"].fillna("").str.split("/").str[1], errors="coerce"),
    }).dropna()
    cabin_num_map = cabin_population.groupby("deck")["cabin_num"].median()
    result["Cabin_num"] = result["Cabin_num"].fillna(
        result["Deck"].map(cabin_num_map)
    ).fillna(population["Cabin"].fillna("").str.split("/").str[1].pipe(
        pd.to_numeric, errors="coerce"
    ).median())

    result["DeckPlanet"] = result["Deck"].astype(str) + "_" + result["HomePlanet"].astype(str)
    spend_columns = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
    spend = result[spend_columns].fillna(0)
    result["TotalSpend"] = spend.sum(axis=1)
    result["LogTotalSpend"] = (result["TotalSpend"] + 1).map(math.log)
    result["ServicesUsed"] = (spend > 0).sum(axis=1).astype("int8")
    result["NoSpend"] = (result["TotalSpend"] == 0).astype("int8")
    result["CryoSpend"] = result["CryoSleep"].astype(str) + "_" + result["NoSpend"].astype(str)
    result["DeckSide"] = result["Deck"].astype(str) + "_" + result["Side"].astype(str)
    result["PlanetDestination"] = (
        result["HomePlanet"].astype(str) + "_" + result["Destination"].astype(str)
    )
    result["AgeGroup"] = pd.cut(result["Age"], [-1, 12, 18, 25, 35, 50, 100],
                                labels=["child", "teen", "young_adult", "adult", "mid", "senior"])
    result["AgeGroup"] = result["AgeGroup"].astype("object").fillna("Unknown")
    result = result.drop(columns=["Cabin", "Name"], errors="ignore")
    # O YDF exige valores categóricos como texto.
    # Usa "Unknown" para representar dados ausentes de forma explícita.
    for col in result.select_dtypes(include=["object", "string"]).columns:
        if col != TARGET:
            result[col] = result[col].fillna("Unknown").astype(str)
    return result


def model_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove o identificador e retorna as features em uma ordem consistente."""
    return frame.drop(columns=["PassengerId", TARGET], errors="ignore")
