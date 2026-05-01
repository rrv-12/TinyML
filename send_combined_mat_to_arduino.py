"""
Send every window from combined_4class_40_test.mat to the Arduino sketch over serial.

The Arduino sketch must already be uploaded and listening at 115200 baud.
This script sends one 1024-sample row at a time using the sketch's 'R' command,
then reads back the predicted class printed by Arduino.
"""

from __future__ import annotations

import argparse
import re
import time

import numpy as np
import scipy.io
import serial


DEFAULT_PORT = "COM11"
DEFAULT_BAUD = 115200
DEFAULT_WINDOW = 1024
DEFAULT_TIMEOUT = 45.0
DEFAULT_MAT_FILE = "combined_4class_40_test.mat"

CLASS_NAMES = {
    0: "Healthy",
    1: "Inner_Race_Fault",
    2: "Outer_Race_Fault",
    3: "Ball_Bearing_Fault",
}


def matlab_string(value: object) -> str:
    arr = np.asarray(value)
    if arr.dtype.kind in {"U", "S"}:
        return "".join(arr.astype(str).flatten()).strip()
    if arr.size == 1:
        return matlab_string(arr.item())
    return str(value)


def load_combined_mat(mat_path: str, window_size: int) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    mat = scipy.io.loadmat(mat_path, squeeze_me=True)
    if "X_test" not in mat:
        raise KeyError(f"{mat_path} does not contain X_test")

    x_test = np.asarray(mat["X_test"], dtype=np.float32)
    if x_test.ndim == 1:
        x_test = x_test.reshape(1, -1)
    if x_test.shape[0] == window_size and x_test.shape[1] != window_size:
        x_test = x_test.T
    if x_test.shape[1] != window_size:
        raise ValueError(f"Expected X_test shape (N, {window_size}), got {x_test.shape}")

    y_test = None
    if "y_test" in mat:
        y_test = np.asarray(mat["y_test"], dtype=np.int32).reshape(-1)
        if len(y_test) != len(x_test):
            raise ValueError(f"y_test length {len(y_test)} does not match X_test rows {len(x_test)}")

    source_files = [""] * len(x_test)
    if "source_files" in mat:
        raw_sources = np.asarray(mat["source_files"], dtype=object).reshape(-1)
        source_files = [matlab_string(item) for item in raw_sources]
        if len(source_files) != len(x_test):
            source_files = [""] * len(x_test)

    return x_test, y_test, source_files


def send_window(ser: serial.Serial, window: np.ndarray, chunk_size: int, inter_chunk_delay: float) -> None:
    payload = ",".join(f"{value:.6f}" for value in window) + "\n"
    ser.reset_input_buffer()
    ser.reset_output_buffer()
    ser.write(b"R\n")
    time.sleep(0.8)

    payload_bytes = payload.encode("ascii")
    for start in range(0, len(payload_bytes), chunk_size):
        ser.write(payload_bytes[start : start + chunk_size])
        time.sleep(inter_chunk_delay)


def read_arduino_result(ser: serial.Serial, timeout_s: float) -> tuple[list[str], int | None, str | None]:
    lines: list[str] = []
    predicted_index = None
    predicted_name = None
    deadline = time.time() + timeout_s

    pattern = re.compile(r"Predicted class:\s*(\d+)\s*->\s*(.+)")

    while time.time() < deadline:
        line = ser.readline().decode(errors="ignore").strip()
        if not line:
            continue

        lines.append(line)
        match = pattern.search(line)
        if match:
            predicted_index = int(match.group(1))
            predicted_name = match.group(2).strip()
            break

    return lines, predicted_index, predicted_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Send all rows from a combined MAT file to Arduino.")
    parser.add_argument("--port", default=DEFAULT_PORT, help="Arduino COM port, for example COM11.")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="Serial baud rate.")
    parser.add_argument("--mat-file", default=DEFAULT_MAT_FILE, help="Combined MATLAB file path.")
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW, help="Samples per row.")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="Seconds to wait per prediction.")
    parser.add_argument("--chunk-size", type=int, default=64, help="Bytes per serial write chunk.")
    parser.add_argument(
        "--inter-chunk-delay",
        type=float,
        default=0.03,
        help="Delay in seconds between serial write chunks.",
    )
    args = parser.parse_args()

    x_test, y_test, source_files = load_combined_mat(args.mat_file, args.window_size)

    ser = serial.Serial(args.port, args.baud, timeout=1)
    time.sleep(2)

    try:
        print(f"Connected to {args.port} @ {args.baud}")
        print(f"Sending {len(x_test)} windows from {args.mat_file}\n")

        correct = 0
        for index, window in enumerate(x_test):
            source = source_files[index] if index < len(source_files) and source_files[index] else "-"
            true_label = int(y_test[index]) if y_test is not None else None
            true_name = CLASS_NAMES.get(true_label, "unknown") if true_label is not None else "unknown"

            print(f"[{index + 1}/{len(x_test)}] source={source} true={true_label}:{true_name}")
            send_window(ser, window, args.chunk_size, args.inter_chunk_delay)
            lines, predicted_index, predicted_name = read_arduino_result(ser, args.timeout)

            for line in lines:
                print(f"  {line}")

            if predicted_index is None:
                print("  No prediction received before timeout.\n")
                continue

            if true_label is not None and predicted_index == true_label:
                correct += 1

            if true_label is not None:
                status = "OK" if predicted_index == true_label else "MISMATCH"
                print(f"  Summary: predicted={predicted_index}:{predicted_name}  expected={true_label}:{true_name}  {status}\n")
            else:
                print(f"  Summary: predicted={predicted_index}:{predicted_name}\n")

        if y_test is not None:
            accuracy = correct / len(x_test) * 100.0
            print(f"Finished. Arduino accuracy on {len(x_test)} sent windows: {accuracy:.2f}%")
        else:
            print(f"Finished. Sent {len(x_test)} windows to Arduino.")

    finally:
        ser.close()


if __name__ == "__main__":
    main()
