import os
import sys
import traceback
from pathlib import Path

import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from features.extract_features import EXPECTED_FEATURE_COUNT, extract_features

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_CSV_PATH = BASE_DIR / "features" / "speech_features.csv"


def get_ravdess_label(filename):
    emotion = int(filename.split("-")[2])
    return "neutral" if emotion in {1, 2} else "stressed"


def get_tess_label(filename):
    lowered_name = filename.lower()
    return "neutral" if "neutral" in lowered_name else "stressed"


def get_savee_label(filename):
    lowered_name = filename.lower()
    return "neutral" if "_n" in lowered_name else "stressed"


def iter_wav_files(folder_path):
    for path in folder_path.rglob("*.wav"):
        yield path


def process_dataset(folder_path, dataset_type, label_func, rows, failures):
    processed_count = 0
    for file_path in iter_wav_files(folder_path):
        try:
            label = label_func(file_path.name)
            feature_vector = extract_features(str(file_path))
            row = {f"f_{index}": float(value) for index, value in enumerate(feature_vector)}
            row["label"] = label
            row["dataset"] = dataset_type
            row["file_path"] = str(file_path.relative_to(BASE_DIR))
            rows.append(row)
            processed_count += 1
        except Exception as error:
            failures.append(
                {
                    "dataset": dataset_type,
                    "file_path": str(file_path),
                    "error": str(error),
                    "trace": traceback.format_exc(limit=1).strip(),
                }
            )
    return processed_count


def main():
    rows = []
    failures = []

    dataset_config = [
        (DATASET_DIR / "RAVDESS", "ravdess", get_ravdess_label),
        (DATASET_DIR / "TESS", "tess", get_tess_label),
        (DATASET_DIR / "SAVEE", "savee", get_savee_label),
    ]

    total_processed = 0
    for folder_path, dataset_type, label_func in dataset_config:
        if not folder_path.exists():
            failures.append(
                {
                    "dataset": dataset_type,
                    "file_path": str(folder_path),
                    "error": "Dataset folder not found",
                    "trace": "",
                }
            )
            continue
        total_processed += process_dataset(folder_path, dataset_type, label_func, rows, failures)

    if not rows:
        raise RuntimeError("No valid audio files were processed. Cannot create dataset.")

    dataframe = pd.DataFrame(rows)

    feature_columns = [f"f_{index}" for index in range(EXPECTED_FEATURE_COUNT)]
    missing_columns = [column for column in feature_columns if column not in dataframe.columns]
    if missing_columns:
        raise RuntimeError(f"Missing expected feature columns: {missing_columns}")

    ordered_columns = feature_columns + ["label", "dataset", "file_path"]
    dataframe = dataframe[ordered_columns]
    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(OUTPUT_CSV_PATH, index=False)

    print(f"Saved features to: {OUTPUT_CSV_PATH}")
    print(f"Processed files: {total_processed}")
    print(f"Failed files: {len(failures)}")

    if failures:
        print("Sample failures:")
        for failure in failures[:5]:
            print(f"- [{failure['dataset']}] {failure['file_path']} -> {failure['error']}")


if __name__ == "__main__":
    main()