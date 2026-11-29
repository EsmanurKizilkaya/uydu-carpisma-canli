"""Train a small MLP on the ESA Kelvins collision-avoidance CDM dataset.

One example is built per event: the input is the last CDM available at least
two days before TCA; the target is the final reported log10 risk for that event.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "train_data.csv"
MODEL_PATH = ROOT / "models" / "risk_mlp.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
MIN_LEAD_DAYS = 2.0
RANDOM_STATE = 42


def _make_event_table(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    required = {"event_id", "risk", "time_to_tca"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Veri dosyasında gerekli sütunlar yok: {sorted(missing)}")

    raw = raw.copy()
    raw["time_to_tca"] = pd.to_numeric(raw["time_to_tca"], errors="coerce")
    raw["risk"] = pd.to_numeric(raw["risk"], errors="coerce")
    raw = raw.dropna(subset=["event_id", "time_to_tca", "risk"])

    # Earliest time_to_tca is the final CDM. The predictor row must still be
    # available at least two days before TCA, matching the challenge setup.
    ordered = raw.sort_values(["event_id", "time_to_tca"], ascending=[True, True])
    targets = (
        ordered.groupby("event_id", sort=False).head(1).set_index("event_id")["risk"]
        .rename("target_risk")
    )
    eligible = raw.loc[raw["time_to_tca"] >= MIN_LEAD_DAYS]
    inputs = (
        eligible.sort_values(["event_id", "time_to_tca"], ascending=[True, True])
        .groupby("event_id", sort=False)
        .head(1)
        .set_index("event_id")
    )
    table = inputs.join(targets, how="inner").reset_index()
    table = table.replace([np.inf, -np.inf], np.nan)

    # Event identifiers, target values, and free-text identifiers are not input
    # features. Categorical object type is one-hot encoded consistently below.
    excluded = {"event_id", "risk", "target_risk", "c_object_type"}
    feature_columns = [c for c in table.columns if c not in excluded]
    for column in feature_columns:
        table[column] = pd.to_numeric(table[column], errors="coerce")

    # Remove unusable columns, then impute the remaining values inside the
    # training pipeline so no validation information leaks into preprocessing.
    feature_columns = [
        c for c in feature_columns
        if table[c].notna().mean() >= 0.50 and table[c].nunique(dropna=True) > 1
    ]
    if not feature_columns:
        raise ValueError("Eğitim için kullanılabilir sayısal özellik bulunamadı.")
    return table, feature_columns


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} bulunamadı. Önce `python prepare_data.py` komutunu çalıştırın."
        )

    raw = pd.read_csv(DATA_PATH, low_memory=False)
    events, features = _make_event_table(raw)
    if len(events) < 100:
        raise ValueError(f"Eğitim için çok az olay bulundu: {len(events)}")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_idx, test_idx = next(
        splitter.split(events[features], events["target_risk"], groups=events["event_id"])
    )
    X_train = events.iloc[train_idx][features]
    X_test = events.iloc[test_idx][features]
    y_train = events.iloc[train_idx]["target_risk"].to_numpy(dtype=float)
    y_test = events.iloc[test_idx]["target_risk"].to_numpy(dtype=float)

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    solver="adam",
                    alpha=0.001,
                    learning_rate_init=0.001,
                    max_iter=500,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=25,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    risk_min = float(np.min(y_train))
    risk_max = float(np.max(y_train))
    predictions = np.clip(model.predict(X_test), risk_min, risk_max)
    baseline = np.full_like(y_test, np.median(y_train))
    high_true = y_test >= -6.0
    high_pred = predictions >= -6.0
    metrics = {
        "dataset": "ESA Kelvins Collision Avoidance Challenge (2015-2019 CDMs)",
        "target": "final event risk, log10 scale",
        "input_definition": "last CDM with time_to_tca >= 2 days",
        "split": "GroupShuffleSplit by event_id, 80/20",
        "events_total": int(len(events)),
        "events_risk_ge_1e_minus_4": int((events["target_risk"] >= -4.0).sum()),
        "events_train": int(len(train_idx)),
        "events_test": int(len(test_idx)),
        "test_events_risk_ge_1e_minus_4": int((y_test >= -4.0).sum()),
        "features": features,
        "feature_count": len(features),
        "mlp_layers": [64, 32],
        "epochs_run": int(model.named_steps["mlp"].n_iter_),
        "mae_log10": float(mean_absolute_error(y_test, predictions)),
        "rmse_log10": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "baseline_median_mae_log10": float(mean_absolute_error(y_test, baseline)),
        "baseline_median_rmse_log10": float(np.sqrt(mean_squared_error(y_test, baseline))),
        "test_target_mean_log10": float(np.mean(y_test)),
        "test_target_median_log10": float(np.median(y_test)),
        "random_state": RANDOM_STATE,
        "risk_min_log10": risk_min,
        "risk_max_log10": risk_max,
        "indicator_high_threshold_log10": -6.0,
        "indicator_medium_threshold_log10": -10.0,
        "test_high_indicator_events": int(high_true.sum()),
        "high_indicator_precision": float(precision_score(high_true, high_pred, zero_division=0)),
        "high_indicator_recall": float(recall_score(high_true, high_pred, zero_division=0)),
        "high_indicator_f1": float(f1_score(high_true, high_pred, zero_division=0)),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features, "metadata": metrics}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"\nModel kaydedildi: {MODEL_PATH}")


if __name__ == "__main__":
    main()
