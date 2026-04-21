from flask import Flask, request, jsonify, send_from_directory, Response
import os
import sys
import tempfile
from werkzeug.utils import secure_filename

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
web_dir = os.path.join(base_dir, "webapp")

sys.path.append(base_dir)

from webapp.predict import load_inference_config, predict_label, predict_label_with_confidence

app = Flask(__name__, static_folder=web_dir)

ALLOWED_AUDIO_EXTENSIONS = {".wav"}


@app.route("/")
def home():
    return send_from_directory(web_dir, "index.html")


@app.route("/script.js")
def script():
    return send_from_directory(web_dir, "script.js")


@app.route("/styles.css")
def styles():
    return send_from_directory(web_dir, "styles.css")


@app.route("/favicon.ico")
def favicon():
    favicon_path = os.path.join(web_dir, "favicon.ico")
    if os.path.exists(favicon_path):
        return send_from_directory(web_dir, "favicon.ico")
    return Response(status=204)


@app.route("/favicon.svg")
def favicon_svg():
    return send_from_directory(web_dir, "favicon.svg")


@app.route("/predict", methods=["POST"])
def predict():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file found in request"}), 400

    file = request.files["audio"]
    if not file or file.filename == "":
        return jsonify({"error": "Empty audio file"}), 400

    filename = secure_filename(file.filename)
    extension = os.path.splitext(filename)[1].lower()
    if extension not in ALLOWED_AUDIO_EXTENSIONS:
        return jsonify(
            {
                "error": (
                    "Unsupported audio format. Please upload a .wav file."
                )
            }
        ), 400

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=extension, dir=base_dir) as tmp_file:
            temp_path = tmp_file.name

        file.save(temp_path)

        label, stressed_prob = predict_label_with_confidence(temp_path)
        stress_score = round(float(stressed_prob) * 100, 1)
        confidence = round(float(stressed_prob if label == "stressed" else 1.0 - stressed_prob) * 100, 1)

        return jsonify(
            {
                "prediction": label,
                "confidence": confidence,
                "stress_score": stress_score,
                "stressed_probability": round(float(stressed_prob), 4),
            }
        )
    except Exception as error:
        return jsonify(
            {
                "error": (
                    f"Prediction failed: {str(error)}. "
                    "Please upload a .wav file (PCM) for reliable decoding."
                )
            }
        ), 500
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.route("/diag")
def diag():
    config = load_inference_config()
    sample_path = os.path.join(
        base_dir,
        "dataset",
        "RAVDESS",
        "Audio_Speech_Actors_01-24",
        "Actor_01",
        "03-01-01-01-01-01-01.wav",
    )

    sample_prediction = None
    if os.path.exists(sample_path):
        sample_prediction = predict_label(sample_path)

    return jsonify(
        {
            "config": config,
            "sample_file": sample_path,
            "sample_prediction": sample_prediction,
        }
    )


if __name__ == "__main__":
    app.run(debug=False)