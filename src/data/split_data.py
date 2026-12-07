"""Étape 1 : split du dataset brut en ensembles d'entraînement et de test."""
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

RAW_PATH = Path("data/raw_data/raw.csv")
OUT_DIR = Path("data/processed_data")
TARGET = "silica_concentrate"


def main():
    params = yaml.safe_load(open("params.yaml"))["split"]
    df = pd.read_csv(RAW_PATH)
    # La colonne date n'est pas une variable explicative exploitable
    df = df.drop(columns=["date"], errors="ignore")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=params["test_size"], random_state=params["random_state"]
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(OUT_DIR / "X_train.csv", index=False)
    X_test.to_csv(OUT_DIR / "X_test.csv", index=False)
    y_train.to_csv(OUT_DIR / "y_train.csv", index=False)
    y_test.to_csv(OUT_DIR / "y_test.csv", index=False)
    print(f"Split terminé : {len(X_train)} train / {len(X_test)} test")


if __name__ == "__main__":
    main()
