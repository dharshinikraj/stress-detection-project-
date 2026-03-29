import librosa
import numpy as np

TARGET_SAMPLE_RATE = 22050
LOAD_DURATION_SECONDS = 3.0
LOAD_OFFSET_SECONDS = 0.5
EXPECTED_FEATURE_COUNT = 45


def extract_features(file_path, target_sample_rate=TARGET_SAMPLE_RATE):
    audio, sample_rate = librosa.load(
        file_path,
        sr=target_sample_rate,
        duration=LOAD_DURATION_SECONDS,
        offset=LOAD_OFFSET_SECONDS,
        mono=True
    )

    if audio.size == 0:
        raise ValueError("Audio is empty after loading")

    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40).T, axis=0)
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sample_rate))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=sample_rate))
    zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(y=audio))
    chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sample_rate))
    rms = np.mean(librosa.feature.rms(y=audio))

    features = np.hstack((
        mfcc,
        spectral_centroid,
        spectral_bandwidth,
        zero_crossing_rate,
        chroma,
        rms
    )).astype(np.float32)

    if features.shape[0] != EXPECTED_FEATURE_COUNT:
        raise ValueError(f"Expected {EXPECTED_FEATURE_COUNT} features, got {features.shape[0]}")

    if np.isnan(features).any() or np.isinf(features).any():
        raise ValueError("Extracted features contain invalid numeric values")

    return features