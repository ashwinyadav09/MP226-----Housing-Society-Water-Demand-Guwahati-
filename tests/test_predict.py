"""Holdout scoring with the committed champion model, on an in-memory holdout frame."""

import pandas as pd

from mp226 import predict


def test_score_holdout_returns_one_positive_prediction_per_record(monkeypatch, sample_predict_payload):
    holdout = pd.DataFrame([
        dict(sample_predict_payload, record_id="R1", date="2026-10-01"),
        dict(sample_predict_payload, record_id="R2", date="2026-10-02", tower="Tower B"),
    ])
    monkeypatch.setattr(predict, "load_raw", lambda which: holdout)

    scored = predict.score_holdout()

    assert list(scored.columns) == ["record_id", "prediction"]
    assert list(scored["record_id"]) == ["R1", "R2"]
    assert (scored["prediction"] > 0).all()
