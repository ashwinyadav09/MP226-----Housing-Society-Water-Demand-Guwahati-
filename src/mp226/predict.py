"""Score holdout_features.csv with the champion model.

Writes predictions/holdout_predictions.csv (record_id, prediction), so the
submitted predictions can be regenerated from the committed champion model.

Run with:
    python -m mp226.predict
"""

import joblib
import pandas as pd

from .config import ROOT, load_params
from .data import load_raw

MODEL_PATH = ROOT / "models" / "model.joblib"
PREDICTIONS_PATH = ROOT / "predictions" / "holdout_predictions.csv"


def score_holdout() -> pd.DataFrame:
    """Predict litres_per_day for every row of the holdout file."""
    features = load_params()["columns"]["features"]
    holdout = load_raw("holdout")
    model = joblib.load(MODEL_PATH)
    return pd.DataFrame(
        {"record_id": holdout["record_id"], "prediction": model.predict(holdout[features])}
    )


def main():
    predictions = score_holdout()
    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(PREDICTIONS_PATH, index=False)
    print(f"Wrote {len(predictions)} predictions to {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
