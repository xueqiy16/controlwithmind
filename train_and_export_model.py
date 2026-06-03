"""
train_and_export_model.py

Brain-Controlled Word Keyboard — Training & Export Pipeline
============================================================
Loads Muse 2 EEG CSV files, extracts FFT-based features using the same
dsp.generate_features() function used at runtime, trains a small dense
neural-network classifier (4 classes: blink, left, right, background),
validates with leave-one-file-out, reports metrics, and exports to TFLite.
"""

import os
import glob
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report

import dsp  # same Edge Impulse DSP module used at runtime

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_DIR = "cursorselection_data/XQ"
FS = 256                        # sampling rate (Hz)
WINDOW_SIZE = 2.0               # seconds
STEP_SIZE = 1.0                 # seconds
SAMPLES_PER_WINDOW = int(FS * WINDOW_SIZE)   # 512
STEP_SAMPLES = int(FS * STEP_SIZE)           # 256
# NUM_FEATURES is discovered at runtime (see discover_num_features() below) so
# it always matches whatever the DSP block actually produces — currently 148
# (4 channels × 37 features), not the legacy hard-coded 65, which silently
# dropped AF8 and TP10.
NUM_FEATURES = None
NUM_CLASSES = 4

CLASS_MAP = {
    "blink": 0,
    "right": 1,
    "left":  2,
    "background": 3,
}

EEG_CHANNELS = ["TP9_RAW", "AF7_RAW", "AF8_RAW", "TP10_RAW"]

# ---------------------------------------------------------------------------
# Step 1 — Load CSV
# ---------------------------------------------------------------------------

def load_csv(filepath):
    """Read a Muse 2 CSV and return raw EEG as numpy array (4, n_samples)."""
    df = pd.read_csv(filepath)
    # Keep only EEG rows
    df = df[df["PACKET_TYPE"] == "EEG"]
    raw = df[EEG_CHANNELS].to_numpy(dtype=np.float64)  # (n_samples, 4)
    return raw.T  # (4, n_samples)


# ---------------------------------------------------------------------------
# Step 2 — Sliding-Window Segmentation
# ---------------------------------------------------------------------------

def segment_windows(data_4ch):
    """
    Slide 512-sample windows with 256-sample step over (4, n_samples).
    Returns list of windows, each of shape (4, 512).
    """
    n_samples = data_4ch.shape[1]
    windows = []
    start = 0
    while start + SAMPLES_PER_WINDOW <= n_samples:
        windows.append(data_4ch[:, start:start + SAMPLES_PER_WINDOW])
        start += STEP_SAMPLES
    return windows


# ---------------------------------------------------------------------------
# Step 3 — Feature Extraction  (identical to runtime)
# ---------------------------------------------------------------------------

def features(raw_data):
    """Exact copy of the features() function from virtualkeyboard.py."""
    implementation_version = 4

    raw_data = np.array(raw_data)

    axes = ['TP9', 'AF7', 'AF8', 'TP10']
    sampling_freq = 250

    scale_axes = 1
    input_decimation_ratio = 1
    filter_type = 'none'
    filter_cutoff = 0
    filter_order = 0
    analysis_type = 'FFT'
    draw_graphs = False

    fft_length = 64

    spectral_peaks_count = 0
    spectral_peaks_threshold = 0
    spectral_power_edges = "0"

    do_log = True
    do_fft_overlap = True
    extra_low_freq = False

    wavelet_level = 2
    wavelet = "rbio3.1"

    output = dsp.generate_features(
        implementation_version, draw_graphs, raw_data, axes, sampling_freq,
        scale_axes, input_decimation_ratio, filter_type, filter_cutoff,
        filter_order, analysis_type, fft_length, spectral_peaks_count,
        spectral_peaks_threshold, spectral_power_edges, do_log,
        do_fft_overlap, wavelet_level, wavelet, extra_low_freq,
    )

    return output["features"]


def extract_features_from_window(window_4ch):
    """
    Flatten a (4, 512) window into 1-D, run features(), and return the
    full feature vector as float32. NUM_FEATURES is discovered once in
    main() so we no longer truncate to 65 (which dropped AF8 and TP10).
    """
    flat = window_4ch.T.flatten().tolist()  # 512 × 4 = 2048 values, 1-D
    feats = features(flat)
    return np.array(feats, dtype=np.float32)


def discover_num_features():
    """Run one dummy window through features() to learn its true output size."""
    dummy = np.zeros((4, SAMPLES_PER_WINDOW), dtype=np.float64)
    # Add a tiny non-zero perturbation so log10/skew don't hit degenerate paths.
    dummy[:, 0] = 1.0
    flat = dummy.T.flatten().tolist()
    feats = features(flat)
    return len(feats)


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
    """
    Load all CSVs, segment, extract features.
    Returns:
        file_data : dict  { filepath : (X_array, label_int) }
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
        feats = np.stack([extract_features_from_window(w) for w in windows])
        print(f"{feats.shape[0]} windows")
        file_data[fpath] = (feats, label)

    return file_data


def leave_one_file_out_split(file_data):
    """
    For each class, first 4 files → train, 5th file → validation.
    Returns X_train, y_train, X_val, y_val.
    """
    class_files = {c: [] for c in range(NUM_CLASSES)}
    for fpath, (feats, label) in file_data.items():
        class_files[label].append((fpath, feats))

    # Sort files within each class by name to ensure deterministic ordering
    for c in class_files:
        class_files[c].sort(key=lambda x: x[0])

    train_X, train_y, val_X, val_y = [], [], [], []

    for c in range(NUM_CLASSES):
        files = class_files[c]
        if len(files) < 5:
            raise ValueError(
                f"Class {c} has only {len(files)} files; need at least 5."
            )
        # First 4 → train, 5th → val
        for fpath, feats in files[:4]:
            train_X.append(feats)
            train_y.append(np.full(feats.shape[0], c, dtype=np.int32))
        fpath, feats = files[4]
        val_X.append(feats)
        val_y.append(np.full(feats.shape[0], c, dtype=np.int32))

    X_train = np.concatenate(train_X)
    y_train = np.concatenate(train_y)
    X_val   = np.concatenate(val_X)
    y_val   = np.concatenate(val_y)

    return X_train, y_train, X_val, y_val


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
    """Print training/validation accuracy and confusion matrix."""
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

SAVED_MODEL_DIR = "brain_keyboard_saved_model"
TFLITE_PATH = "brain_keyboard_model.tflite"


def export_model(model):
    """Save full TF model and convert to TFLite (float32)."""
    # Keras 3.x: use .keras for native format, then export SavedModel for TFLite
    keras_path = SAVED_MODEL_DIR + ".keras"
    model.save(keras_path)
    print(f"Saved Keras model   to {keras_path}")

    # Export SavedModel for TFLite conversion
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
    global NUM_FEATURES

    print("=" * 60)
    print("Brain-Controlled Word Keyboard — Training Pipeline")
    print("=" * 60)

    # --- Discover real feature count from the DSP block ---
    NUM_FEATURES = discover_num_features()
    print(f"\nDSP block produces {NUM_FEATURES} features per window "
          f"(was previously truncated to 65, dropping AF8 + TP10).")

    # --- Data ---
    print("\n[1/7] Loading CSV files ...")
    file_data = build_dataset()

    print("\n[2/7] Leave-one-file-out split ...")
    X_train, y_train, X_val, y_val = leave_one_file_out_split(file_data)
    print(f"  Training   samples: {X_train.shape[0]}")
    print(f"  Validation samples: {X_val.shape[0]}")

    # --- Model ---
    print("\n[3/7] Building model ...")
    model = build_model()
    model.summary()

    # --- Train ---
    print("\n[4/7] Training ...")
    early_stop = tf.keras.callbacks.EarlyStopping(
        patience=8, restore_best_weights=True
    )
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32,
        callbacks=[early_stop],
    )

    # --- Evaluate ---
    print("\n[5/7] Evaluation ...")
    train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
    print(f"Training accuracy   : {train_acc:.4f}")
    evaluate(model, X_val, y_val)

    # --- Export ---
    print("[6/7] Exporting TensorFlow model ...")
    export_model(model)

    print("\n[7/7] Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
