"""Étape 5 : évaluation du modèle, prédictions et métriques."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_DIR = Path("data/processed_data")
MODEL_PATH = Path("models/models/gbr_model.pkl")
PRED_PATH = Path("data/predictions.csv")
SCORES_PATH = Path("metrics/scores.json")


def main():
    model = joblib.load(MODEL_PATH)
    X_test = pd.read_csv(DATA_DIR / "X_test_scaled.csv")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").values.ravel()

    y_pred = model.predict(X_test)

    pd.DataFrame({"y_true": y_test, "y_pred": y_pred}).to_csv(PRED_PATH, index=False)

    mse = mean_squared_error(y_test, y_pred)
    scores = {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "r2": float(r2_score(y_test, y_pred)),
    }
    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORES_PATH.write_text(json.dumps(scores, indent=4))
    print(json.dumps(scores, indent=4))


if __name__ == "__main__":
    main()
