"""
utils.py
--------
Shared constants, file paths, and small helper functions used across
preprocess.py, train.py, predict.py, and app.py.

Keeping these in one place avoids duplicate code and makes the whole
project easier to maintain (single source of truth).
"""

import os
import numpy as np

# ----------------------------------------------------------------
# PROJECT PATHS
# ----------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")          # raw RAVDESS audio goes here
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")        # trained models saved here
ASSETS_DIR = os.path.join(BASE_DIR, "assets")              # images / plots for the app

CNN_MODEL_PATH = os.path.join(MODEL_DIR, "model.h5")
MLP_MODEL_PATH = os.path.join(MODEL_DIR, "mlp_model.pkl")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
FEATURES_CACHE_PATH = os.path.join(MODEL_DIR, "features.npz")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")
HISTORY_PATH = os.path.join(MODEL_DIR, "history.json")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

# ----------------------------------------------------------------
# AUDIO / FEATURE SETTINGS
# ----------------------------------------------------------------
SAMPLE_RATE = 22050        # Hz — RAVDESS is recorded at 48kHz, we downsample for speed
DURATION = 3               # seconds — clips are padded/trimmed to this length
N_MFCC = 40                 # number of MFCC coefficients to extract
MAX_PAD_LEN = 130           # time-steps after padding (~3s at hop_length=512)

# ----------------------------------------------------------------
# RAVDESS EMOTION LABELS
# ----------------------------------------------------------------
# RAVDESS encodes the emotion as the 3rd number in the filename, e.g.
# 03-01-06-01-02-01-12.wav -> emotion code "06" = fearful
RAVDESS_EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]

# Emoji + color per emotion, used purely for a nicer UI
EMOTION_STYLE = {
    "neutral":   {"emoji": "😐", "color": "#9CA3AF"},
    "calm":      {"emoji": "😌", "color": "#60A5FA"},
    "happy":     {"emoji": "😄", "color": "#FBBF24"},
    "sad":       {"emoji": "😢", "color": "#818CF8"},
    "angry":     {"emoji": "😠", "color": "#F87171"},
    "fearful":   {"emoji": "😨", "color": "#A78BFA"},
    "disgust":   {"emoji": "🤢", "color": "#4ADE80"},
    "surprised": {"emoji": "😲", "color": "#F472B6"},
}


def parse_emotion_from_filename(filename: str):
    """
    Extract the emotion label from a RAVDESS filename.
    RAVDESS format: modality-vocalChannel-emotion-intensity-statement-repetition-actor.wav
    """
    try:
        parts = filename.split("-")
        emotion_code = parts[2]
        return RAVDESS_EMOTION_MAP.get(emotion_code)
    except (IndexError, AttributeError):
        return None


def pad_or_truncate(feature: np.ndarray, max_len: int = MAX_PAD_LEN) -> np.ndarray:
    """
    Ensure every MFCC matrix has the same shape (n_mfcc, max_len) so it can be
    fed into a CNN / MLP as a fixed-size input. Shorter clips are zero-padded,
    longer clips are truncated.
    """
    if feature.shape[1] < max_len:
        pad_width = max_len - feature.shape[1]
        feature = np.pad(feature, pad_width=((0, 0), (0, pad_width)), mode="constant")
    else:
        feature = feature[:, :max_len]
    return feature
