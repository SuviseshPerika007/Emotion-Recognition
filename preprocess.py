"""
preprocess.py
-------------
Data pipeline for the RAVDESS dataset:

    1. Load .wav files from dataset/
    2. Clean / trim silence
    3. Resample to a consistent sample rate
    4. Extract MFCC features
    5. Pad/truncate to a fixed length
    6. Normalize
    7. Cache everything to a single .npz file so training is fast to re-run

Run directly to build the feature cache:
    python preprocess.py
"""

import os
import glob
import numpy as np
import librosa
from tqdm import tqdm

from utils import (
    DATASET_DIR, SAMPLE_RATE, N_MFCC, MAX_PAD_LEN,
    FEATURES_CACHE_PATH, parse_emotion_from_filename, pad_or_truncate,
)


def find_wav_files(dataset_dir: str = DATASET_DIR):
    """Recursively find every .wav file under the dataset directory."""
    pattern = os.path.join(dataset_dir, "**", "*.wav")
    files = glob.glob(pattern, recursive=True)
    return sorted(files)


def load_and_clean_audio(file_path: str, sr: int = SAMPLE_RATE):
    """
    Load an audio file, resample it to `sr`, and trim leading/trailing
    silence so the model focuses on the actual speech.
    """
    audio, _ = librosa.load(file_path, sr=sr, mono=True)
    audio, _ = librosa.effects.trim(audio, top_db=25)
    return audio


def extract_mfcc(audio: np.ndarray, sr: int = SAMPLE_RATE, n_mfcc: int = N_MFCC):
    """Extract MFCC features and pad/truncate to a fixed shape."""
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    mfcc = pad_or_truncate(mfcc, MAX_PAD_LEN)
    return mfcc


def normalize_features(features: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-variance normalization per feature matrix."""
    mean = features.mean()
    std = features.std() + 1e-8
    return (features - mean) / std


def build_dataset(dataset_dir: str = DATASET_DIR, save_cache: bool = True):
    """
    Walk through the RAVDESS dataset, extract MFCC features for every file,
    and return (X, y) arrays. Also caches the result to disk so re-running
    training doesn't require re-processing every audio file.
    """
    wav_files = find_wav_files(dataset_dir)
    if not wav_files:
        raise FileNotFoundError(
            f"No .wav files found in '{dataset_dir}'. "
            "Download RAVDESS and extract it into the dataset/ folder first "
            "(see README.md for instructions)."
        )

    X, y = [], []
    print(f"Found {len(wav_files)} audio files. Extracting MFCC features...")

    for file_path in tqdm(wav_files, desc="Processing audio"):
        label = parse_emotion_from_filename(os.path.basename(file_path))
        if label is None:
            continue  # skip files that don't match the RAVDESS naming pattern

        try:
            audio = load_and_clean_audio(file_path)
            mfcc = extract_mfcc(audio)
            mfcc = normalize_features(mfcc)
            X.append(mfcc)
            y.append(label)
        except Exception as e:
            print(f"  Skipping {file_path}: {e}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    if save_cache:
        np.savez_compressed(FEATURES_CACHE_PATH, X=X, y=y)
        print(f"Cached features to {FEATURES_CACHE_PATH}")

    return X, y


def load_cached_dataset():
    """Load previously extracted features from the .npz cache, if it exists."""
    if not os.path.exists(FEATURES_CACHE_PATH):
        return None, None
    data = np.load(FEATURES_CACHE_PATH, allow_pickle=True)
    return data["X"], data["y"]


if __name__ == "__main__":
    X, y = build_dataset()
    print(f"Feature matrix shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Unique emotions found: {sorted(set(y))}")
