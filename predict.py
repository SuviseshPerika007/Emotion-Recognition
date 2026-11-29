"""
predict.py
----------
Loads the best saved model (CNN or MLP, whichever won during training)
and runs inference on a single .wav file. Used by app.py, but can also
be run standalone:

    python predict.py path/to/audio.wav
"""

import sys
import json
import numpy as np
import joblib
import tensorflow as tf

from utils import (
    CNN_MODEL_PATH, MLP_MODEL_PATH, LABEL_ENCODER_PATH, SCALER_PATH,
    METRICS_PATH, EMOTIONS,
)
from preprocess import load_and_clean_audio, extract_mfcc, normalize_features


class EmotionPredictor:
    """Wraps model loading + inference behind a simple `.predict(path)` API."""

    def __init__(self):
        self.label_encoder = joblib.load(LABEL_ENCODER_PATH)
        self.best_model_name = self._get_best_model_name()

        if self.best_model_name == "cnn":
            self.model = tf.keras.models.load_model(CNN_MODEL_PATH)
        else:
            self.model = joblib.load(MLP_MODEL_PATH)
            self.scaler = joblib.load(SCALER_PATH)

    @staticmethod
    def _get_best_model_name() -> str:
        try:
            with open(METRICS_PATH) as f:
                metrics = json.load(f)
            return metrics.get("best_model", "cnn")
        except FileNotFoundError:
            return "cnn"  # sensible default if metrics.json hasn't been generated yet

    def _extract_features(self, audio_path: str) -> np.ndarray:
        audio = load_and_clean_audio(audio_path)
        mfcc = extract_mfcc(audio)
        mfcc = normalize_features(mfcc)
        return mfcc

    def predict(self, audio_path: str) -> dict:
        """
        Returns a dict:
            {
              "emotion": "happy",
              "confidence": 0.87,
              "probabilities": {"happy": 0.87, "sad": 0.02, ...}
            }
        """
        mfcc = self._extract_features(audio_path)

        if self.best_model_name == "cnn":
            x = mfcc[np.newaxis, ..., np.newaxis]  # (1, n_mfcc, time, 1)
            probs = self.model.predict(x, verbose=0)[0]
        else:
            x = mfcc.reshape(1, -1)
            x = self.scaler.transform(x)
            probs = self.model.predict_proba(x)[0]

        # Map probabilities back to class names in a stable order
        classes = self.label_encoder.inverse_transform(np.arange(len(EMOTIONS)))
        prob_dict = {cls: float(p) for cls, p in zip(classes, probs)}

        top_idx = int(np.argmax(probs))
        predicted_emotion = classes[top_idx]

        return {
            "emotion": predicted_emotion,
            "confidence": float(probs[top_idx]),
            "probabilities": prob_dict,
            "model_used": self.best_model_name,
        }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py path/to/audio.wav")
        sys.exit(1)

    predictor = EmotionPredictor()
    result = predictor.predict(sys.argv[1])
    print(json.dumps(result, indent=2))
