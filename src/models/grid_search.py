"""Étape 3 : GridSearch des meilleurs hyperparamètres d'un GradientBoostingRegressor."""
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV

DATA_DIR = Path("data/processed_data")
OUT_PATH = Path("models/data/best_params.pkl")


def main():
    params = yaml.safe_load(open("params.yaml"))
    gs_params = params["gridsearch"]

    X_train = pd.read_csv(DATA_DIR / "X_train_scaled.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").values.ravel()

    grid = GridSearchCV(
        GradientBoostingRegressor(random_state=params["train"]["random_state"]),
        param_grid=gs_params["param_grid"],
        cv=gs_params["cv"],
        scoring=gs_params["scoring"],
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(grid.best_params_, OUT_PATH)
    print(f"Meilleurs paramètres : {grid.best_params_}")


if __name__ == "__main__":
    main()
