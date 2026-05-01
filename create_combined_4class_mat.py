"""
Create one MATLAB .mat test file containing real bearing samples from all 4 classes.

This script does not generate synthetic data. It loads the CWRU .mat files from
./raw, cuts them into the same 1024-point windows used by the training script,
then selects 10 real windows per class for 40 total test data points.
"""

from __future__ import annotations

import argparse
import glob
import os
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import scipy.io


WINDOW_SIZE = 1024
OVERLAP = 512
SAMPLES_PER_CLASS = 10
RANDOM_SEED = 42

RAW_DATA_PATH = "raw"
OUTPUT_MAT_PATH = "combined_4class_40_test.mat"

LABEL_NAMES = {
    0: "Healthy",
    1: "Inner_Race_Fault",
    2: "Outer_Race_Fault",
    3: "Ball_Bearing_Fault",
}


@dataclass(frozen=True)
class WindowSample:
    values: np.ndarray
    label: int
    source_file: str
    start_index: int


def extract_fault_label(filename: str) -> int:
    basename = os.path.basename(filename).upper().replace(".MAT", "")
    if "NORMAL" in basename or basename.startswith("N_") or basename.startswith("N0"):
        return 0
    if basename.startswith("IR"):
        return 1
    if basename.startswith("OR"):
        return 2
    if basename.startswith("B") and not basename.startswith("BA"):
        return 3
    if "INNER" in basename:
        return 1
    if "OUTER" in basename:
        return 2
    if "BALL" in basename:
        return 3
    if "HEALTHY" in basename:
        return 0
    raise ValueError(f"Could not identify fault class for {filename}")


def load_mat_signal(filepath: str, signal_type: str = "DE") -> np.ndarray:
    mat_data = scipy.io.loadmat(filepath)
    keys = [key for key in mat_data.keys() if not key.startswith("__")]

    signal_key = None
    for key in keys:
        if f"{signal_type}_time" in key:
            signal_key = key
            break

    if signal_key is None:
        for key in keys:
            if "time" in key.lower() and signal_type.lower() in key.lower():
                signal_key = key
                break

    if signal_key is None:
        for key in keys:
            if "time" in key.lower():
                signal_key = key
                break

    if signal_key is None:
        raise ValueError(f"No time-series data found in {filepath}")

    return mat_data[signal_key].flatten().astype(np.float32)


def segment_signal(signal: np.ndarray, window_size: int, overlap: int) -> list[tuple[np.ndarray, int]]:
    if len(signal) < window_size:
        return []
    step = window_size - overlap
    return [
        (signal[start : start + window_size], start)
        for start in range(0, len(signal) - window_size + 1, step)
    ]


def load_real_windows(raw_path: str, window_size: int, overlap: int) -> dict[int, list[WindowSample]]:
    mat_files = sorted(glob.glob(os.path.join(raw_path, "*.mat")))
    if not mat_files:
        raise FileNotFoundError(f"No .mat files found in {raw_path}")

    by_class: dict[int, list[WindowSample]] = {label: [] for label in LABEL_NAMES}
    for mat_file in mat_files:
        label = extract_fault_label(mat_file)
        signal = load_mat_signal(mat_file)
        for values, start_index in segment_signal(signal, window_size, overlap):
            by_class[label].append(
                WindowSample(
                    values=values,
                    label=label,
                    source_file=os.path.basename(mat_file),
                    start_index=start_index,
                )
            )

    return by_class


def select_balanced_samples(
    by_class: dict[int, list[WindowSample]],
    samples_per_class: int,
    seed: int,
) -> list[WindowSample]:
    rng = np.random.default_rng(seed)
    selected: list[WindowSample] = []

    for label in sorted(LABEL_NAMES):
        candidates = by_class[label]
        if len(candidates) < samples_per_class:
            raise ValueError(
                f"Class {label} ({LABEL_NAMES[label]}) only has {len(candidates)} "
                f"windows, but {samples_per_class} were requested."
            )

        # Spread selection across source files so we do not cluster too many picks
        # on one file when multiple files exist for the same class.
        by_file: dict[str, list[WindowSample]] = defaultdict(list)
        for sample in candidates:
            by_file[sample.source_file].append(sample)

        for file_samples in by_file.values():
            rng.shuffle(file_samples)

        class_selected: list[WindowSample] = []
        file_order = list(by_file.keys())
        rng.shuffle(file_order)

        while len(class_selected) < samples_per_class:
            made_progress = False
            for source_file in file_order:
                if not by_file[source_file]:
                    continue
                class_selected.append(by_file[source_file].pop())
                made_progress = True
                if len(class_selected) == samples_per_class:
                    break

            if not made_progress:
                raise ValueError(
                    f"Class {label} ({LABEL_NAMES[label]}) ran out of unique windows "
                    f"before reaching {samples_per_class} samples."
                )

            # Re-shuffle each pass so repeated file usage stays mixed.
            rng.shuffle(file_order)

        selected.extend(class_selected)

    # Shuffle the final file so classes are mixed, while true labels remain saved.
    final_order = rng.permutation(len(selected))
    return [selected[int(index)] for index in final_order]


def compute_reference_stats(by_class: dict[int, list[WindowSample]]) -> tuple[float, float]:
    all_windows = np.vstack(
        [sample.values for label in sorted(by_class) for sample in by_class[label]]
    ).astype(np.float32)
    mean = float(all_windows.mean())
    std = float(all_windows.std())
    if std == 0.0:
        raise ValueError("Reference standard deviation is zero; cannot normalize data.")
    return mean, std


def save_mat_file(
    samples: list[WindowSample],
    mean: float,
    std: float,
    output_path: str,
    window_size: int,
    samples_per_class: int,
) -> None:
    x_test = np.vstack([sample.values for sample in samples]).astype(np.float32)
    y_test = np.array([sample.label for sample in samples], dtype=np.int32).reshape(-1, 1)
    source_files = np.array([sample.source_file for sample in samples], dtype=object).reshape(-1, 1)
    start_indices = np.array([sample.start_index for sample in samples], dtype=np.int32).reshape(-1, 1)
    class_names = np.array([LABEL_NAMES[index] for index in sorted(LABEL_NAMES)], dtype=object)

    scipy.io.savemat(
        output_path,
        {
            "X_test": x_test,
            "y_test": y_test,
            "class_names": class_names,
            "source_files": source_files,
            "source_start_indices": start_indices,
            "window_size": np.array([[window_size]], dtype=np.int32),
            "samples_per_class": np.array([[samples_per_class]], dtype=np.int32),
            "normalization_mean": np.array([[mean]], dtype=np.float32),
            "normalization_std": np.array([[std]], dtype=np.float32),
            "label_note": "0=Healthy, 1=Inner_Race_Fault, 2=Outer_Race_Fault, 3=Ball_Bearing_Fault",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a real 4-class, 40-window MATLAB test file from raw CWRU .mat data."
    )
    parser.add_argument("--raw-path", default=RAW_DATA_PATH, help="Folder containing raw .mat files.")
    parser.add_argument("--output", default=OUTPUT_MAT_PATH, help="Output .mat file path.")
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE, help="Samples per data point.")
    parser.add_argument("--overlap", type=int, default=OVERLAP, help="Overlap between windows.")
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=SAMPLES_PER_CLASS,
        help="Real windows to pull from each class.",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Seed for reproducible selection.")
    args = parser.parse_args()

    by_class = load_real_windows(args.raw_path, args.window_size, args.overlap)
    selected = select_balanced_samples(by_class, args.samples_per_class, args.seed)
    mean, std = compute_reference_stats(by_class)
    save_mat_file(selected, mean, std, args.output, args.window_size, args.samples_per_class)

    print(f"Saved: {args.output}")
    print(f"Shape: X_test=({len(selected)}, {args.window_size}), y_test=({len(selected)}, 1)")
    print("Class counts:")
    for label in sorted(LABEL_NAMES):
        count = sum(sample.label == label for sample in selected)
        print(f"  {label} - {LABEL_NAMES[label]}: {count}")
    print("Source-file usage:")
    for label in sorted(LABEL_NAMES):
        file_counts: dict[str, int] = defaultdict(int)
        for sample in selected:
            if sample.label == label:
                file_counts[sample.source_file] += 1
        print(f"  {LABEL_NAMES[label]}:")
        for source_file in sorted(file_counts):
            print(f"    {source_file}: {file_counts[source_file]}")
    print(f"Normalization stats saved in MAT file: mean={mean:.8f}, std={std:.8f}")


if __name__ == "__main__":
    main()
