import os
import sys
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from features.extract_features import extract_features

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "model" / "stress_model.pkl"
ENCODER_PATH = BASE_DIR / "model" / "label_encoder.pkl"
SCALER_PATH = BASE_DIR / "model" / "scaler.pkl"
INFERENCE_CONFIG_PATH = BASE_DIR / "model" / "inference_config.json"


@lru_cache(maxsize=1)
def load_artifacts():
	model = joblib.load(MODEL_PATH)
	encoder = joblib.load(ENCODER_PATH)
	scaler = joblib.load(SCALER_PATH)
	return model, encoder, scaler


@lru_cache(maxsize=1)
def load_inference_config():
	if not INFERENCE_CONFIG_PATH.exists():
		return {
			"decision_threshold": 0.2,
			"neutral_label": "neutral",
			"stressed_label": "stressed",
		}

	with open(INFERENCE_CONFIG_PATH, "r", encoding="utf-8") as file:
		config = json.load(file)

	return {
		"decision_threshold": float(config.get("decision_threshold", 0.5)),
		"neutral_label": config.get("neutral_label", "neutral"),
		"stressed_label": config.get("stressed_label", "stressed"),
	}


def _run_inference(file_path, model, encoder, scaler, config):
	"""Returns (label, stressed_probability)."""
	features = extract_features(file_path)
	features = np.array(features, dtype=np.float32).reshape(1, -1)

	if hasattr(scaler, "feature_names_in_"):
		input_frame = pd.DataFrame(features, columns=scaler.feature_names_in_)
		features = scaler.transform(input_frame)
	else:
		features = scaler.transform(features)

	model_input = features
	if hasattr(model, "feature_names_in_"):
		model_input = pd.DataFrame(features, columns=model.feature_names_in_)

	if hasattr(model, "predict_proba"):
		stressed_label = config["stressed_label"]
		neutral_label = config["neutral_label"]
		threshold = config["decision_threshold"]

		stressed_index = int(encoder.transform([stressed_label])[0])
		neutral_index = int(encoder.transform([neutral_label])[0])
		stressed_probability = float(model.predict_proba(model_input)[0][stressed_index])

		predicted_index = stressed_index if stressed_probability >= threshold else neutral_index
		return encoder.inverse_transform([predicted_index])[0], stressed_probability

	prediction = model.predict(model_input)
	return encoder.inverse_transform([int(prediction[0])])[0], None


def predict_label(file_path, model=None, encoder=None, scaler=None):
	if model is None or encoder is None or scaler is None:
		model, encoder, scaler = load_artifacts()
	config = load_inference_config()
	label, _ = _run_inference(file_path, model, encoder, scaler, config)
	return label


def predict_label_with_confidence(file_path, model=None, encoder=None, scaler=None):
	"""Returns (label, stressed_probability_0_to_1)."""
	if model is None or encoder is None or scaler is None:
		model, encoder, scaler = load_artifacts()
	config = load_inference_config()
	return _run_inference(file_path, model, encoder, scaler, config)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python webapp/predict.py <audio-file-path>")

    file_path = sys.argv[1]
    label = predict_label(file_path)
    print(label)


if __name__ == "__main__":
    main()