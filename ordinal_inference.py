
from pathlib import Path
import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

DEFAULT_MODEL_DIR = (
    Path(__file__).resolve().parent
    / "models"
    / "weighted_ordinal_catboost"
)

def load_ordinal_model(model_dir=DEFAULT_MODEL_DIR):
    model_dir = Path(model_dir)

    with open(model_dir / "schema.json") as f:
        schema = json.load(f)

    models = {}

    for threshold in schema["thresholds"]:
        model = CatBoostClassifier()
        model.load_model(
            str(model_dir / f"threshold_gt_{threshold}.cbm")
        )
        models[threshold] = model

    return models, schema


def predict_ordinal(X_new, models, schema):
    required = schema["feature_columns"]
    missing = [c for c in required if c not in X_new.columns]

    if missing:
        raise ValueError(
            f"Missing {len(missing)} features: {missing[:15]}"
        )

    X = X_new.loc[:, required].copy()

    for col in schema["categorical_columns"]:
        X[col] = X[col].fillna("Unknown").astype(str)

    thresholds = schema["thresholds"]

    q = np.column_stack([
        models[k].predict_proba(X)[:, 1]
        for k in thresholds
    ])

    # Ensure cumulative probabilities are monotonic
    q = np.minimum.accumulate(q, axis=1)

    probabilities = np.column_stack([
        1 - q[:, 0],
        q[:, 0] - q[:, 1],
        q[:, 1] - q[:, 2],
        q[:, 2] - q[:, 3],
        q[:, 3]
    ])

    classes = np.asarray(schema["classes"])

    expected = probabilities @ classes

    median_class = classes[
        np.argmax(
            np.cumsum(probabilities, axis=1) >= 0.5,
            axis=1
        )
    ]

    return pd.DataFrame({
        "predicted_moaas": median_class,
        "expected_moaas": expected,
        **{
            f"prob_moaas_{cls}": probabilities[:, i]
            for i, cls in enumerate(classes)
        }
    })
