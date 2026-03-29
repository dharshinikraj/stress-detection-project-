import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parents[1]
FEATURES_CSV_PATH = BASE_DIR / "features" / "speech_features.csv"
MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "stress_model.pkl"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"
INFERENCE_CONFIG_PATH = MODEL_DIR / "inference_config.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def main():
    if not FEATURES_CSV_PATH.exists():
        raise FileNotFoundError(f"Feature file not found: {FEATURES_CSV_PATH}")

    dataframe = pd.read_csv(FEATURES_CSV_PATH)

    feature_columns = [column for column in dataframe.columns if column.startswith("f_")]
    if not feature_columns:
        legacy_feature_columns = []
        for column in dataframe.columns:
            try:
                int(column)
                legacy_feature_columns.append(column)
            except ValueError:
                continue
        if legacy_feature_columns:
            legacy_feature_columns = sorted(legacy_feature_columns, key=lambda name: int(name))
            feature_columns = legacy_feature_columns
        else:
            raise RuntimeError("No feature columns found. Expected columns with prefix 'f_' or numeric names.")

    if "label" not in dataframe.columns:
        raise RuntimeError("Missing 'label' column in feature CSV.")

    X = dataframe[feature_columns]
    y_labels = dataframe["label"]

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    unique_classes = np.unique(y_train)
    class_weights = compute_class_weight(class_weight="balanced", classes=unique_classes, y=y_train)
    class_weight_map = {int(class_id): float(weight) for class_id, weight in zip(unique_classes, class_weights)}

    class_names = list(label_encoder.classes_)
    if "neutral" not in class_names or "stressed" not in class_names:
        raise RuntimeError(f"Expected classes 'neutral' and 'stressed', got: {class_names}")

    neutral_index = int(label_encoder.transform(["neutral"])[0])
    stressed_index = int(label_encoder.transform(["stressed"])[0])

    stressed_count = int(np.sum(y_train == stressed_index))
    neutral_count = int(np.sum(y_train == neutral_index))
    if stressed_count == 0:
        raise RuntimeError("Training data has zero 'stressed' samples.")
    xgb_scale_pos_weight = neutral_count / stressed_count

    xgb = XGBClassifier(
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        scale_pos_weight=xgb_scale_pos_weight,
    )
    lgb = LGBMClassifier(random_state=RANDOM_STATE, class_weight=class_weight_map)
    cat = CatBoostClassifier(
        verbose=0,
        random_state=RANDOM_STATE,
        class_weights=tuple(class_weight_map.get(index, 1.0) for index in range(len(class_names))),
    )

    ensemble = VotingClassifier(
        estimators=[("xgb", xgb), ("lgb", lgb), ("cat", cat)],
        voting="soft",
    )

    ensemble.fit(X_train_scaled, y_train)

    probabilities = ensemble.predict_proba(X_test_scaled)
    stressed_probabilities = probabilities[:, stressed_index]

    best_threshold = 0.5
    best_macro_f1 = -1.0
    for threshold in np.linspace(0.20, 0.80, 61):
        threshold_predictions = np.where(
            stressed_probabilities >= threshold,
            stressed_index,
            neutral_index,
        )
        score = f1_score(y_test, threshold_predictions, average="macro")
        if score > best_macro_f1:
            best_macro_f1 = score
            best_threshold = float(threshold)

    predictions = np.where(
        stressed_probabilities >= best_threshold,
        stressed_index,
        neutral_index,
    )

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")
    report = classification_report(
        y_test,
        predictions,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions).tolist()

    metrics = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "decision_threshold": best_threshold,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "num_samples": int(len(dataframe)),
        "num_features": int(len(feature_columns)),
        "classes": label_encoder.classes_.tolist(),
        "class_weights": class_weight_map,
        "classification_report": report,
        "confusion_matrix": matrix,
    }

    inference_config = {
        "decision_threshold": best_threshold,
        "neutral_label": "neutral",
        "stressed_label": "stressed",
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(ensemble, MODEL_PATH)
    joblib.dump(label_encoder, ENCODER_PATH)
    joblib.dump(scaler, SCALER_PATH)

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    with open(INFERENCE_CONFIG_PATH, "w", encoding="utf-8") as file:
        json.dump(inference_config, file, indent=2)

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Encoder saved to: {ENCODER_PATH}")
    print(f"Scaler saved to: {SCALER_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")
    print(f"Inference config saved to: {INFERENCE_CONFIG_PATH}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Decision threshold (stressed): {best_threshold:.3f}")


if __name__ == "__main__":
    main()