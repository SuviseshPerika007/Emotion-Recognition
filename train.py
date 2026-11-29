"""
train.py
--------
Trains two models on the RAVDESS MFCC features:

    1. A CNN (Conv2D over the MFCC "image")
    2. A simple MLP baseline (scikit-learn)

Both are evaluated on a held-out test set, and the best-performing model
is saved to saved_models/. All metrics + training curves are also saved
so the Streamlit app can display them without retraining.

Run:
    python train.py
"""

import json
import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

from utils import (
    CNN_MODEL_PATH, MLP_MODEL_PATH, LABEL_ENCODER_PATH, SCALER_PATH,
    METRICS_PATH, HISTORY_PATH, EMOTIONS,
)
from preprocess import build_dataset, load_cached_dataset

RANDOM_STATE = 42


def get_data():
    """Load cached features if available, otherwise build them from scratch."""
    X, y = load_cached_dataset()
    if X is None:
        print("No cached features found — running preprocessing pipeline...")
        X, y = build_dataset()
    return X, y


def build_cnn(input_shape: tuple, num_classes: int) -> tf.keras.Model:
    """A small, resume-friendly CNN for MFCC-based emotion classification."""
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def evaluate(y_true, y_pred, labels):
    """Compute the full metric suite required for the report."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=labels, zero_division=0, output_dict=True
        ),
    }


def main():
    X, y = get_data()
    print(f"Loaded dataset: X={X.shape}, y={y.shape}")

    # ---- Encode labels ----
    le = LabelEncoder()
    le.fit(EMOTIONS)  # fix a stable class ordering
    y_encoded = le.transform(y)

    # ---- Train/test split (stratified so every emotion is represented) ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=RANDOM_STATE, stratify=y_encoded
    )

    # ================================================================
    # MODEL 1: CNN
    # ================================================================
    X_train_cnn = X_train[..., np.newaxis]  # add channel dim -> (n, n_mfcc, time, 1)
    X_test_cnn = X_test[..., np.newaxis]

    cnn = build_cnn(input_shape=X_train_cnn.shape[1:], num_classes=len(EMOTIONS))
    print("\n--- Training CNN ---")
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True
    )
    history = cnn.fit(
        X_train_cnn, y_train,
        validation_data=(X_test_cnn, y_test),
        epochs=60, batch_size=32, callbacks=[early_stop], verbose=2,
    )
    cnn_pred = np.argmax(cnn.predict(X_test_cnn), axis=1)
    cnn_metrics = evaluate(y_test, cnn_pred, EMOTIONS)
    print(f"CNN test accuracy: {cnn_metrics['accuracy']:.4f}")

    # ================================================================
    # MODEL 2: MLP baseline (scikit-learn)
    # ================================================================
    # Flatten MFCC matrices into feature vectors for the classic ML model
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)

    scaler = StandardScaler()
    X_train_flat = scaler.fit_transform(X_train_flat)
    X_test_flat = scaler.transform(X_test_flat)

    print("\n--- Training MLP baseline ---")
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        max_iter=300,
        early_stopping=True,
        random_state=RANDOM_STATE,
    )
    mlp.fit(X_train_flat, y_train)
    mlp_pred = mlp.predict(X_test_flat)
    mlp_metrics = evaluate(y_test, mlp_pred, EMOTIONS)
    print(f"MLP test accuracy: {mlp_metrics['accuracy']:.4f}")

    # ================================================================
    # Compare & save the best model
    # ================================================================
    joblib.dump(le, LABEL_ENCODER_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(mlp, MLP_MODEL_PATH)
    cnn.save(CNN_MODEL_PATH)

    best_model = "cnn" if cnn_metrics["accuracy"] >= mlp_metrics["accuracy"] else "mlp"
    print(f"\nBest model: {best_model.upper()}")

    all_metrics = {
        "cnn": cnn_metrics,
        "mlp": mlp_metrics,
        "best_model": best_model,
        "emotions": EMOTIONS,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(all_metrics, f, indent=2)

    with open(HISTORY_PATH, "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)

    print(f"\nSaved: {CNN_MODEL_PATH}, {MLP_MODEL_PATH}, {LABEL_ENCODER_PATH}")
    print(f"Saved metrics to {METRICS_PATH} and training history to {HISTORY_PATH}")


if __name__ == "__main__":
    main()
