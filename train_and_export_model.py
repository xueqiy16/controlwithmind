"""
train_and_export_model.py — Training & Export Pipeline (optimised).

Loads Muse 2 EEG CSV files, extracts FFT-based features via shared_dsp,
trains a compact dense classifier, validates with leave-one-file-out,
reports metrics, and exports to TFLite.
"""

import os
import glob
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight

from shared_dsp import features, NUM_FEATURES

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_DIR = "cursorselection_data/XQ"
FS = 256                                    # Muse 2 sampling rate (Hz)
WINDOW_SIZE = 2.0                           # seconds
STEP_SIZE = 1.0                             # seconds
SAMPLES_PER_WINDOW = int(FS * WINDOW_SIZE)  # 512
STEP_SAMPLES = int(FS * STEP_SIZE)          # 256
NUM_CLASSES = 4

CLASS_MAP = {
    "blink": 0,
    "right": 1,
    "left":  2,
    "background": 3,
}

EEG_CHANNELS = ["TP9_RAW", "AF7_RAW", "AF8_RAW", "TP10_RAW"]

SAVED_MODEL_DIR = "brain_keyboard_saved_model"
TFLITE_PATH = "brain_keyboard_model.tflite"


# ---------------------------------------------------------------------------
# Step 1 — Load CSV
# ---------------------------------------------------------------------------

def load_csv(filepath):
    """Read a Muse 2 CSV and return raw EEG as numpy array (4, n_samples)."""
    df = pd.read_csv(filepath)
    df = df[df["PACKET_TYPE"] == "EEG"]
    raw = df[EEG_CHANNELS].to_numpy(dtype=np.float64)   # (n_samples, 4)
    return raw.T                                          # (4, n_samples)


# ---------------------------------------------------------------------------
# Step 2 — Sliding-Window Segmentation
# ---------------------------------------------------------------------------

def segment_windows(data_4ch):
    """Slide 512-sample windows with 256-sample step.  Returns list of (4, 512)."""
    n_samples = data_4ch.shape[1]
    windows = []
    start = 0
    while start + SAMPLES_PER_WINDOW <= n_samples:
        windows.append(data_4ch[:, start:start + SAMPLES_PER_WINDOW])
        start += STEP_SAMPLES
    return windows


# ---------------------------------------------------------------------------
# Step 3 — Feature Extraction  (uses shared_dsp)
# ---------------------------------------------------------------------------

def _extract_single_window(window_4ch):
    """Flatten a (4, 512) window and return 65-D float32 feature vector."""
    flat = window_4ch.T.flatten().tolist()   # 2048 values, sample-major
    feat = features(flat)
    return np.array(feat[:NUM_FEATURES], dtype=np.float32)


def extract_features_batch(windows):
    """Extract features for a list of windows.

    Uses a process pool for parallelism on multi-core machines.
    Falls back to sequential if the pool fails (e.g. on some CI environments).
    """
    n = len(windows)
    out = np.empty((n, NUM_FEATURES), dtype=np.float32)

    try:
        with ProcessPoolExecutor() as pool:
            futures = {pool.submit(_extract_single_window, w): i
                       for i, w in enumerate(windows)}
            for future in as_completed(futures):
                idx = futures[future]
                out[idx] = future.result()
    except Exception:
        # Fallback: sequential
        for i, w in enumerate(windows):
            out[i] = _extract_single_window(w)

    return out


# ---------------------------------------------------------------------------
# Step 4 — Dataset Construction & Leave-One-File-Out Split
# ---------------------------------------------------------------------------

def infer_label(filename):
    """Return integer class label from the filename."""
    base = os.path.basename(filename).lower()
    for key, label in CLASS_MAP.items():
        if key in base:
            return label
    raise ValueError(f"Cannot infer class from filename: {filename}")


def build_dataset():
    """Load all CSVs, segment, extract features.

    Returns file_data dict  { filepath : (X_array, label_int) }
    """
    csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {DATA_DIR}/")

    file_data = {}
    for fpath in csv_files:
        label = infer_label(fpath)
        print(f"  Loading {os.path.basename(fpath)} → class {label} ...", end=" ")
        raw = load_csv(fpath)
        windows = segment_windows(raw)
        feats = extract_features_batch(windows)
        print(f"{feats.shape[0]} windows")
        file_data[fpath] = (feats, label)

    return file_data


def leave_one_file_out_split(file_data):
    """First 4 files per class → train, 5th → validation."""
    class_files = {c: [] for c in range(NUM_CLASSES)}
    for fpath, (feats, label) in file_data.items():
        class_files[label].append((fpath, feats))

    for c in class_files:
        class_files[c].sort(key=lambda x: x[0])

    train_X, train_y, val_X, val_y = [], [], [], []

    for c in range(NUM_CLASSES):
        files = class_files[c]
        if len(files) < 5:
            raise ValueError(
                f"Class {c} has only {len(files)} files; need at least 5."
            )
        for _fpath, feats in files[:4]:
            train_X.append(feats)
            train_y.append(np.full(feats.shape[0], c, dtype=np.int32))
        _fpath, feats = files[4]
        val_X.append(feats)
        val_y.append(np.full(feats.shape[0], c, dtype=np.int32))

    return (np.concatenate(train_X), np.concatenate(train_y),
            np.concatenate(val_X),   np.concatenate(val_y))


# ---------------------------------------------------------------------------
# Step 5 — Model Architecture
# ---------------------------------------------------------------------------

def build_model():
    """Build a small dense classifier (Input → 32 → Dropout → 16 → 4)."""
    inputs = tf.keras.Input(shape=(NUM_FEATURES,), name="eeg_input")
    x = tf.keras.layers.Dense(32, activation="relu")(inputs)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(16, activation="relu")(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------------------
# Step 6 — Evaluation
# ---------------------------------------------------------------------------

def evaluate(model, X_val, y_val):
    """Print validation accuracy, classification report, and confusion matrix."""
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\nValidation accuracy : {val_acc:.4f}")
    print(f"Validation loss     : {val_loss:.4f}")

    y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)

    label_names = ["blink", "right", "left", "background"]
    print("\n--- Classification Report (Validation) ---")
    print(classification_report(y_val, y_pred, target_names=label_names))

    print("--- Confusion Matrix (Validation) ---")
    cm = confusion_matrix(y_val, y_pred)
    print(f"{'':>12s}", end="")
    for name in label_names:
        print(f"{name:>12s}", end="")
    print()
    for i, row in enumerate(cm):
        print(f"{label_names[i]:>12s}", end="")
        for val in row:
            print(f"{val:>12d}", end="")
        print()
    print()


# ---------------------------------------------------------------------------
# Step 7 — Export to TFLite
# ---------------------------------------------------------------------------

def export_model(model):
    """Save full TF model and convert to TFLite (float32)."""
    keras_path = SAVED_MODEL_DIR + ".keras"
    model.save(keras_path)
    print(f"Saved Keras model   to {keras_path}")

    model.export(SAVED_MODEL_DIR)
    print(f"Exported SavedModel to {SAVED_MODEL_DIR}/")

    converter = tf.lite.TFLiteConverter.from_saved_model(SAVED_MODEL_DIR)
    tflite_model = converter.convert()

    with open(TFLITE_PATH, "wb") as f:
        f.write(tflite_model)
    print(f"Saved TFLite model  to {TFLITE_PATH}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Brain-Controlled Word Keyboard — Training Pipeline")
    print("=" * 60)

    print("\n[1/7] Loading CSV files ...")
    file_data = build_dataset()

    print("\n[2/7] Leave-one-file-out split ...")
    X_train, y_train, X_val, y_val = leave_one_file_out_split(file_data)
    print(f"  Training   samples: {X_train.shape[0]}")
    print(f"  Validation samples: {X_val.shape[0]}")
    label_names = ["blink", "right", "left", "background"]
    print("  Per-class training counts:")
    for c in range(NUM_CLASSES):
        count = np.sum(y_train == c)
        print(f"    {label_names[c]:>11s}: {count}")

    print("\n[3/7] Building model ...")
    model = build_model()
    model.summary()

    print("\n[4/7] Training ...")
    class_weights_array = compute_class_weight(
        "balanced", classes=np.unique(y_train), y=y_train
    )
    class_weight = {c: float(class_weights_array[i]) for i, c in enumerate(np.unique(y_train))}
    early_stop = tf.keras.callbacks.EarlyStopping(
        patience=8, restore_best_weights=True
    )
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32,
        class_weight=class_weight,
        callbacks=[early_stop],
    )

    print("\n[5/7] Evaluation ...")
    train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
    print(f"Training accuracy   : {train_acc:.4f}")
    evaluate(model, X_val, y_val)

    print("[6/7] Exporting TensorFlow model ...")
    export_model(model)

    print("\n[7/7] Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
