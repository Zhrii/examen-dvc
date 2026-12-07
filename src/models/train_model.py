"""Étape 4 : entraînement du modèle avec les meilleurs paramètres du GridSearch."""
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingRegressor

DATA_DIR = Path("data/processed_data")
PARAMS_PATH = Path("models/data/best_params.pkl")
MODEL_PATH = Path("models/models/gbr_model.pkl")


def main():
    random_state = yaml.safe_load(open("params.yaml"))["train"]["random_state"]
    best_params = joblib.load(PARAMS_PATH)

    X_train = pd.read_csv(DATA_DIR / "X_train_scaled.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").values.ravel()

    model = GradientBoostingRegressor(**best_params, random_state=random_state)
    model.fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Modèle sauvegardé dans {MODEL_PATH}")


if __name__ == "__main__":
    main()
