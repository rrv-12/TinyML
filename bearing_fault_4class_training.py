"""
Complete CNN Training Pipeline for Bearing Fault Detection
4-Class Classification:
  0 - Healthy (Normal)
  1 - Inner Race Fault
  2 - Outer Race Fault
  3 - Ball Bearing Fault

Data: .mat files from CWRU Bearing Dataset
Target: Arduino Nano 33 BLE deployment
"""

import os
import glob
import numpy as np
import scipy.io
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

# ==================== CONFIGURATION ====================
WINDOW_SIZE = 1024
OVERLAP = 512
NUM_CLASSES = 4
BATCH_SIZE = 32
EPOCHS = 100
SAMPLE_RATE = 12000

RAW_DATA_PATH = './raw'
OUTPUT_MODEL_PATH = './models'
os.makedirs(OUTPUT_MODEL_PATH, exist_ok=True)

LABEL_NAMES = {
    0: "Healthy",
    1: "Inner_Race_Fault",
    2: "Outer_Race_Fault",
    3: "Ball_Bearing_Fault"
}

# ==================== LABEL EXTRACTION ====================

def extract_fault_label(filename):
    basename = os.path.basename(filename).upper()
    basename = basename.replace('.MAT', '')
    if 'NORMAL' in basename or basename.startswith('N_') or basename.startswith('N0'):
        return 0
    elif basename.startswith('IR'):
        return 1
    elif basename.startswith('OR'):
        return 2
    elif basename.startswith('B') and not basename.startswith('BA'):
        return 3
    else:
        if 'INNER' in basename:   return 1
        elif 'OUTER' in basename: return 2
        elif 'BALL' in basename:  return 3
        elif 'HEALTHY' in basename: return 0
        else:
            print(f"WARNING: Could not identify fault type for {filename}. Defaulting to Class 3.")
            return 3


def load_mat_file(filepath, signal_type='DE'):
    try:
        mat_data = scipy.io.loadmat(filepath)
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None
    keys = [k for k in mat_data.keys() if not k.startswith('__')]
    signal_key = None
    for key in keys:
        if f'{signal_type}_time' in key:
            signal_key = key; break
    if signal_key is None:
        for key in keys:
            if 'time' in key.lower() and signal_type.lower() in key.lower():
                signal_key = key; break
    if signal_key is None:
        for key in keys:
            if 'time' in key.lower():
                signal_key = key
                print(f"  Note: Using {signal_key} for {filepath}"); break
    if signal_key:
        return mat_data[signal_key].flatten()
    else:
        print(f"ERROR: No time series data found in {filepath}")
        return None


def segment_signal(signal, window_size, overlap):
    if signal is None or len(signal) < window_size:
        return np.array([])
    step = window_size - overlap
    return np.array([signal[s:s+window_size] for s in range(0, len(signal)-window_size+1, step)])


def load_all_data(data_path, window_size, overlap, signal_type='DE'):
    mat_files = glob.glob(os.path.join(data_path, '*.mat'))
    if len(mat_files) == 0:
        raise ValueError(f"No .mat files found in {data_path}")

    print(f"Found {len(mat_files)} .mat files")
    print("\n" + "="*60)
    print("FILE CLASSIFICATION:")
    print("="*60)

    all_segments, all_labels = [], []
    label_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    file_distribution = {0: [], 1: [], 2: [], 3: []}

    for mat_file in sorted(mat_files):
        filename = os.path.basename(mat_file)
        label = extract_fault_label(mat_file)
        file_distribution[label].append(filename)
        print(f"\n{filename}\n  → Class {label}: {LABEL_NAMES[label]}")
        try:
            signal = load_mat_file(mat_file, signal_type)
            if signal is None:
                print(f"  ⚠ Skipping (no valid signal)"); continue
            segments = segment_signal(signal, window_size, overlap)
            if len(segments) == 0:
                print(f"  ⚠ Skipping (signal too short)"); continue
            all_segments.append(segments)
            all_labels.extend([label] * len(segments))
            label_counts[label] += len(segments)
            print(f"  ✓ Generated {len(segments)} segments")
        except Exception as e:
            print(f"  ✗ Error: {e}"); continue

    print("\n" + "="*60 + "\nDATASET SUMMARY:\n" + "="*60)
    missing_classes = []
    for label in range(NUM_CLASSES):
        print(f"\nClass {label} - {LABEL_NAMES[label]}:")
        print(f"  Files: {len(file_distribution[label])}")
        for f in file_distribution[label]:
            print(f"    • {f}")
        print(f"  Segments: {label_counts[label]}")
        if label_counts[label] == 0:
            missing_classes.append(label)

    if missing_classes:
        print("\n⚠ WARNING: Missing data for classes:")
        for label in missing_classes:
            print(f"  - Class {label}: {LABEL_NAMES[label]}")

    if len(all_segments) == 0:
        raise ValueError("No valid segments generated!")

    X = np.vstack(all_segments).reshape(-1, window_size, 1)
    y = np.array(all_labels)
    print(f"\nFinal Dataset: {X.shape}, Labels: {y.shape}, Total: {len(y)}\n")
    return X, y, LABEL_NAMES, file_distribution


# ==================== PREPROCESSING ====================

def normalize_data(X_train, X_test):
    n_tr, n_t, n_f = X_train.shape
    scaler = StandardScaler()
    X_train_n = scaler.fit_transform(X_train.reshape(-1, n_f)).reshape(n_tr, n_t, n_f)
    X_test_n  = scaler.transform(X_test.reshape(-1, n_f)).reshape(X_test.shape[0], n_t, n_f)
    return X_train_n, X_test_n, scaler


def augment_data(X, y, augmentation_factor=2):
    X_aug, y_aug = [], []
    for i in range(len(X)):
        X_aug.append(X[i]); y_aug.append(y[i])
        for _ in range(augmentation_factor - 1):
            sample = X[i].copy()
            t = np.random.randint(0, 3)
            if   t == 0: sample = sample + np.random.normal(0, 0.05, sample.shape)
            elif t == 1: sample = np.roll(sample, np.random.randint(-50, 50), axis=0)
            elif t == 2: sample = sample * np.random.uniform(0.9, 1.1)
            X_aug.append(sample); y_aug.append(y[i])
    return np.array(X_aug), np.array(y_aug)


# ==================== MODEL ====================

def build_lightweight_cnn(input_shape, num_classes):
    return keras.Sequential([
        # Input layer
        keras.layers.Input(shape=input_shape),
        
        # First convolutional block
        keras.layers.Conv1D(8, kernel_size=16, activation='relu', padding='same'),
        keras.layers.MaxPooling1D(pool_size=8),
        keras.layers.Dropout(0.1),
        
        # Second convolutional block
        keras.layers.Conv1D(16, kernel_size=8, activation='relu', padding='same'),
        keras.layers.MaxPooling1D(pool_size=8),
        keras.layers.Dropout(0.1),
        
        # Flatten and dense layers
        keras.layers.Flatten(),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dropout(0.1),
        keras.layers.Dense(num_classes, activation='softmax')
    ])


def train_model(X_train, y_train, X_val, y_val, num_classes):
    from sklearn.utils.class_weight import compute_class_weight
    model = build_lightweight_cnn((X_train.shape[1], X_train.shape[2]), num_classes)
    cw = dict(enumerate(compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)))
    print("\nClass weights:")
    for c, w in cw.items(): print(f"  Class {c} ({LABEL_NAMES[c]}): {w:.2f}")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    history = model.fit(
        X_train, y_train, batch_size=BATCH_SIZE, epochs=EPOCHS,
        validation_data=(X_val, y_val), class_weight=cw, verbose=1,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6),
            keras.callbacks.ModelCheckpoint(os.path.join(OUTPUT_MODEL_PATH, 'best_model.h5'),
                                            monitor='val_accuracy', save_best_only=True)
        ]
    )
    return model, history


# ==================== TFLITE CONVERSION ====================

def convert_to_tflite(model, X_test):
    print("\nConverting to TensorFlow Lite (INT8)...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    def rep_data():
        for i in range(min(100, len(X_test))):
            yield [X_test[i:i+1].astype(np.float32)]
    converter.representative_dataset = rep_data
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type  = tf.int8
    converter.inference_output_type = tf.int8
    try:
        tflite_model = converter.convert()
        print("✓ INT8 quantized model created")
    except Exception as e:
        print(f"INT8 failed ({e}), falling back to float quantization...")
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
    tflite_path = os.path.join(OUTPUT_MODEL_PATH, 'model.tflite')
    with open(tflite_path, 'wb') as f: f.write(tflite_model)
    print(f"✓ Saved: {tflite_path}  ({len(tflite_model)/1024:.2f} KB)")
    return tflite_model, tflite_path


def convert_to_c_array(tflite_path):
    print("\nConverting to C array...")
    with open(tflite_path, 'rb') as f: tflite_model = f.read()
    hex_array = ', '.join([f'0x{b:02x}' for b in tflite_model])
    c_code = f"""// Auto-generated model for Bearing Fault Detection
// Size: {len(tflite_model)} bytes | Classes: Healthy, Inner Race, Outer Race, Ball Bearing

#ifndef MODEL_DATA_H
#define MODEL_DATA_H

const unsigned char model_data[] = {{
  {hex_array}
}};
const unsigned int model_data_len = {len(tflite_model)};

#endif  // MODEL_DATA_H
"""
    c_path = os.path.join(OUTPUT_MODEL_PATH, 'model_data.h')
    with open(c_path, 'w') as f: f.write(c_code)
    print(f"✓ C array saved: {c_path}")
    return c_path


# ==================== QUANTIZATION ERROR ANALYSIS ====================

def analyze_quantization_error(model, tflite_path, X_test, y_test, label_names):
    """
    Compares float32 Keras model vs INT8 TFLite model and reports:
    - Overall accuracy drop
    - Per-class accuracy difference
    - Probability MAE and max error
    - Prediction mismatch rate
    - Verdict: EXCELLENT / ACCEPTABLE / MODERATE / HIGH ERROR
    """
    print("\n" + "="*60)
    print("   QUANTIZATION ERROR ANALYSIS")
    print("="*60)

    # ── 1. Float32 predictions ─────────────────────────────────────
    print("\n[1/4] Float32 model predictions...")
    float_probs = model.predict(X_test, verbose=0)
    float_preds = np.argmax(float_probs, axis=1)
    float_acc   = np.mean(float_preds == y_test) * 100
    print(f"  Float32 Accuracy: {float_acc:.2f}%")

    # ── 2. INT8 TFLite predictions ─────────────────────────────────
    print("\n[2/4] INT8 TFLite model predictions...")
    interp = tf.lite.Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    inp_d = interp.get_input_details()[0]
    out_d = interp.get_output_details()[0]
    inp_scale, inp_zero = inp_d['quantization']
    out_scale, out_zero = out_d['quantization']

    quant_probs = []
    for i in range(len(X_test)):
        sample = X_test[i:i+1].astype(np.float32)
        # quantize input
        if inp_d['dtype'] == np.int8:
            q = (np.round(sample / inp_scale + inp_zero).astype(np.int8)
                 if inp_scale != 0 else sample.astype(np.int8))
        else:
            q = sample
        interp.set_tensor(inp_d['index'], q)
        interp.invoke()
        out = interp.get_tensor(out_d['index'])
        # dequantize output
        if out_d['dtype'] == np.int8:
            probs = ((out.astype(np.float32) - out_zero) * out_scale
                     if out_scale != 0 else out.astype(np.float32))
        else:
            probs = out.astype(np.float32)
        probs = np.clip(probs, 0, None)
        s = probs.sum()
        if s > 0: probs /= s
        quant_probs.append(probs[0])

    quant_probs = np.array(quant_probs)
    quant_preds = np.argmax(quant_probs, axis=1)
    quant_acc   = np.mean(quant_preds == y_test) * 100
    print(f"  INT8 Accuracy: {quant_acc:.2f}%")

    # ── 3. Error metrics ───────────────────────────────────────────
    print("\n[3/4] Computing error metrics...")
    acc_drop      = float_acc - quant_acc
    mismatches    = int(np.sum(float_preds != quant_preds))
    mismatch_rate = mismatches / len(y_test) * 100
    prob_err      = np.abs(float_probs - quant_probs)
    mae           = float(prob_err.mean())
    max_err       = float(prob_err.max())

    # ── 4. Print report ────────────────────────────────────────────
    print("\n[4/4] Full report:")
    print("\n" + "="*60)
    print("           QUANTIZATION ERROR REPORT")
    print("="*60)
    print(f"\n  {'Metric':<30} {'Float32':>9} {'INT8':>9} {'Diff':>9}")
    print("  " + "-"*57)
    print(f"  {'Overall Accuracy (%)':<30} {float_acc:>9.2f} {quant_acc:>9.2f} {acc_drop:>+9.2f}")
    print(f"  {'Mean Confidence (%)':<30} {float_probs.max(1).mean()*100:>9.2f} {quant_probs.max(1).mean()*100:>9.2f}")

    print(f"\n  Prediction Mismatches : {mismatches} / {len(y_test)}  ({mismatch_rate:.2f}%)")
    print(f"  Probability MAE       : {mae:.6f}")
    print(f"  Probability Max Error : {max_err:.6f}")

    print("\n  Per-Class Accuracy:")
    print(f"  {'Class':<24} {'Float32':>8} {'INT8':>8} {'Drop':>8}")
    print("  " + "-"*50)
    for i in range(NUM_CLASSES):
        mask = (y_test == i)
        if mask.sum() == 0: continue
        fa   = np.mean(float_preds[mask] == y_test[mask]) * 100
        qa   = np.mean(quant_preds[mask] == y_test[mask]) * 100
        drop = fa - qa
        flag = " ⚠" if abs(drop) > 5 else ""
        print(f"  {label_names[i]:<24} {fa:>7.2f}% {qa:>7.2f}% {drop:>+7.2f}%{flag}")

    # ── Verdict ────────────────────────────────────────────────────
    if   acc_drop <= 1.0: verdict, icon = "EXCELLENT",   "✅"
    elif acc_drop <= 3.0: verdict, icon = "ACCEPTABLE",  "✅"
    elif acc_drop <= 5.0: verdict, icon = "MODERATE",    "⚠️ "
    else:                 verdict, icon = "HIGH ERROR",  "❌"

    print("\n" + "="*60)
    print("  VERDICT")
    print("="*60)
    print(f"\n  {icon} Quantization Level : {verdict}")
    print(f"     Accuracy Drop      : {acc_drop:+.2f}%")
    print(f"     Mismatch Rate      : {mismatch_rate:.2f}%")
    print(f"     Probability MAE    : {mae:.6f}")

    if   acc_drop <= 1.0: print("\n  ✅ Excellent! Quantization has negligible impact. Safe to deploy on Arduino.")
    elif acc_drop <= 3.0: print("\n  ✅ Acceptable. Small accuracy drop is normal for INT8 quantization.")
    elif acc_drop <= 5.0: print("\n  ⚠️  Noticeable drop. Model still works but consider QAT (see tip).")
    else:                 print("\n  ❌ Large drop! Re-train with Quantization-Aware Training (QAT).")

    if acc_drop > 3.0:
        print("\n  💡 TIP - Use QAT to reduce quantization error:")
        print("     import tensorflow_model_optimization as tfmot")
        print("     q_model = tfmot.quantization.keras.quantize_model(model)")
        print("     q_model.fit(X_train, y_train, epochs=10)  # fine-tune")
        print("     # Then convert to TFLite — accuracy drop will be much smaller")

    print("="*60)

    # ── Save plot ──────────────────────────────────────────────────
    _plot_quantization_error(float_probs, quant_probs, float_preds,
                             quant_preds, y_test, label_names,
                             float_acc, quant_acc, acc_drop, verdict)

    return {
        'float_accuracy': float_acc,
        'quant_accuracy': quant_acc,
        'accuracy_drop' : acc_drop,
        'mismatch_rate' : mismatch_rate,
        'prob_mae'      : mae,
        'prob_max_error': max_err,
        'verdict'       : verdict
    }

def _plot_quantization_error(float_probs, quant_probs, float_preds,
                              quant_preds, y_test, label_names,
                              float_acc, quant_acc, acc_drop, verdict):
    """4-panel quantization error visualisation."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Quantization Error Analysis: Float32 vs INT8 TFLite',
                 fontsize=14, fontweight='bold')
    class_names = [label_names[i] for i in range(NUM_CLASSES)]

    # Panel 1 – Overall accuracy bar
    ax = axes[0, 0]
    bars = ax.bar(['Float32', 'INT8'],
                  [float_acc, quant_acc],
                  color=['#2196F3', '#FF9800'], width=0.4, edgecolor='white', linewidth=1.5)
    for bar, val in zip(bars, [float_acc, quant_acc]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 2,
                f'{val:.2f}%', ha='center', va='top',
                fontsize=13, fontweight='bold', color='white')
    ax.set_ylim(max(0, min(float_acc, quant_acc) - 10), 108)
    ax.axhline(float_acc, color='#2196F3', linestyle='--', alpha=0.5, label='Float32 baseline')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Overall Accuracy')
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)

    # Panel 2 – Per-class accuracy
    ax = axes[0, 1]
    f_accs, q_accs = [], []
    for i in range(NUM_CLASSES):
        mask = (y_test == i)
        if mask.sum() == 0:
            f_accs.append(0); q_accs.append(0); continue
        f_accs.append(np.mean(float_preds[mask] == y_test[mask]) * 100)
        q_accs.append(np.mean(quant_preds[mask] == y_test[mask]) * 100)
    x, w = np.arange(NUM_CLASSES), 0.35
    ax.bar(x-w/2, f_accs, w, label='Float32', color='#2196F3', alpha=0.85)
    ax.bar(x+w/2, q_accs, w, label='INT8',    color='#FF9800', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace('_', '\n') for n in class_names], fontsize=8)
    ax.set_ylabel('Accuracy (%)'); ax.set_title('Per-Class Accuracy')
    ax.legend(fontsize=9); ax.set_ylim(0, 115); ax.grid(axis='y', alpha=0.3)

    # Panel 3 – Probability error distribution
    ax = axes[1, 0]
    errs = np.abs(float_probs - quant_probs).flatten()
    ax.hist(errs, bins=60, color='#9C27B0', edgecolor='white', linewidth=0.3, alpha=0.85)
    ax.axvline(errs.mean(), color='red', linestyle='--', linewidth=1.8,
               label=f'Mean = {errs.mean():.5f}')
    ax.axvline(np.percentile(errs, 95), color='orange', linestyle='--', linewidth=1.8,
               label=f'95th pct = {np.percentile(errs, 95):.5f}')
    ax.set_xlabel('|Float32 prob − INT8 prob|'); ax.set_ylabel('Count')
    ax.set_title('Probability Error Distribution\n(lower = better)')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    # Panel 4 – Summary table
    ax = axes[1, 1]; ax.axis('off')
    v_color = {'EXCELLENT': '#4CAF50', 'ACCEPTABLE': '#8BC34A',
                'MODERATE': '#FF9800', 'HIGH ERROR': '#F44336'}.get(verdict, '#9E9E9E')
    rows = [
        ["Metric",              "Float32",           "INT8"],
        ["Accuracy",            f"{float_acc:.2f}%", f"{quant_acc:.2f}%"],
        ["Accuracy Drop",       "—",                 f"{acc_drop:+.2f}%"],
        ["Mismatch Rate",       "—",                 f"{np.mean(float_preds!=quant_preds)*100:.2f}%"],
        ["Prob MAE",            "—",                 f"{errs.mean():.6f}"],
        ["Prob Max Error",      "—",                 f"{errs.max():.6f}"],
        ["Verdict",             "—",                 verdict],
    ]
    table = ax.table(cellText=rows[1:], colLabels=rows[0],
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1, 2.2)
    for j in range(3):
        table[0, j].set_facecolor('#37474F')
        table[0, j].set_text_props(color='white', fontweight='bold')
    for j in range(3):
        table[len(rows)-1, j].set_facecolor(v_color)
        table[len(rows)-1, j].set_text_props(color='white', fontweight='bold')
    ax.set_title('Quantization Summary', fontweight='bold', pad=15)

    plt.tight_layout()
    path = os.path.join(OUTPUT_MODEL_PATH, 'quantization_error_analysis.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Quantization error plot saved: {path}")


# ==================== EVALUATION ====================

def evaluate_model(model, X_test, y_test, label_names):
    from sklearn.metrics import classification_report, confusion_matrix
    print("\n" + "="*60 + "\nMODEL EVALUATION\n" + "="*60)
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_acc*100:.2f}%  |  Test Loss: {test_loss:.4f}")
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=[label_names[i] for i in sorted(label_names)],
                                digits=4))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    return test_acc


def plot_training_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 10))
    for ax, key, title in [(ax1, 'accuracy', 'Accuracy'), (ax2, 'loss', 'Loss')]:
        ax.plot(history.history[key],         label='Train',      linewidth=2)
        ax.plot(history.history[f'val_{key}'], label='Validation', linewidth=2)
        ax.set_title(f'Model {title}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Epoch'); ax.set_ylabel(title)
        ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_MODEL_PATH, 'training_history.png'), dpi=300)
    print("✓ Training history saved")


def plot_confusion_matrix(y_test, y_pred, label_names):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    labels = [label_names[i] for i in sorted(label_names)]
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]),
           xticklabels=labels, yticklabels=labels,
           title='Confusion Matrix', ylabel='True Label', xlabel='Predicted Label')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_MODEL_PATH, 'confusion_matrix.png'), dpi=300)
    print("✓ Confusion matrix saved")


# ==================== MAIN ====================

def main():
    print("="*70)
    print("BEARING FAULT DETECTION - 4-CLASS CNN TRAINING")
    print("="*70)
    for label, name in LABEL_NAMES.items():
        print(f"  {label}: {name}")
    print("="*70)

    # 1. Load
    print("\n[1/7] Loading and classifying data...")
    X, y, label_names, file_dist = load_all_data(RAW_DATA_PATH, WINDOW_SIZE, OVERLAP)
    unique, counts = np.unique(y, return_counts=True)
    print("Class Distribution:")
    for lbl, cnt in zip(unique, counts):
        print(f"  {label_names[lbl]}: {cnt} ({cnt/len(y)*100:.1f}%)")

    # 2. Split
    print("\n[2/7] Splitting data...")
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val,   X_test, y_val,   y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    print(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

    # 3. Augment
    print("\n[3/7] Augmenting data...")
    X_train_aug, y_train_aug = augment_data(X_train, y_train, augmentation_factor=2)
    print(f"Augmented training size: {len(X_train_aug)}")

    # 4. Normalise
    print("\n[4/7] Normalizing data...")
    X_train_n, X_val_n, scaler = normalize_data(X_train_aug, X_val)
    X_test_n = scaler.transform(X_test.reshape(-1, 1)).reshape(X_test.shape)

    # 5. Train
    print("\n[5/7] Training model...")
    model, history = train_model(X_train_n, y_train_aug, X_val_n, y_val, NUM_CLASSES)

    # 6. Evaluate
    print("\n[6/7] Evaluating model...")
    test_acc = evaluate_model(model, X_test_n, y_test, label_names)
    plot_training_history(history)
    y_pred = np.argmax(model.predict(X_test_n, verbose=0), axis=1)
    plot_confusion_matrix(y_test, y_pred, label_names)

    # 7. Convert
    print("\n[7/7] Converting for Arduino...")
    tflite_model, tflite_path = convert_to_tflite(model, X_test_n)
    c_path = convert_to_c_array(tflite_path)

    # ✨ Quantization error analysis
    quant_results = analyze_quantization_error(model, tflite_path, X_test_n, y_test, label_names)

    # Save info
    info_path = os.path.join(OUTPUT_MODEL_PATH, 'model_info.txt')
    with open(info_path, 'w') as f:
        f.write("BEARING FAULT DETECTION - MODEL INFO\n" + "="*50 + "\n\n")
        for lbl, name in label_names.items():
            f.write(f"  Class {lbl}: {name}\n")
        f.write(f"\nFloat32 Accuracy : {test_acc*100:.2f}%\n")
        f.write(f"INT8 Accuracy    : {quant_results['quant_accuracy']:.2f}%\n")
        f.write(f"Accuracy Drop    : {quant_results['accuracy_drop']:+.2f}%\n")
        f.write(f"Verdict          : {quant_results['verdict']}\n")
        f.write(f"Window Size      : {WINDOW_SIZE}\n")
        f.write(f"Model Size       : {len(tflite_model)/1024:.2f} KB\n")

    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"  Float32 Accuracy : {test_acc*100:.2f}%")
    print(f"  INT8 Accuracy    : {quant_results['quant_accuracy']:.2f}%")
    print(f"  Accuracy Drop    : {quant_results['accuracy_drop']:+.2f}%")
    print(f"  Verdict          : {quant_results['verdict']}")
    print(f"\nOutput files (all in ./models/):")
    print(f"  • best_model.h5")
    print(f"  • model.tflite")
    print(f"  • model_data.h              ← copy to Arduino folder")
    print(f"  • training_history.png")
    print(f"  • confusion_matrix.png")
    print(f"  • quantization_error_analysis.png  ← NEW")
    print(f"  • model_info.txt")
    print("="*70)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n{'='*70}\nERROR OCCURRED!\n{str(e)}\n{'='*70}")
        raise
