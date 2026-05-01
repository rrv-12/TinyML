import time
import serial
import scipy.io
import numpy as np

PORT = "COM11"  # Change to your Arduino COM port
BAUD = 115200
WINDOW = 1024
MAT_FILE = "raw/IR014_1_175.mat"  # Change file as needed


def get_signal_from_mat(path: str) -> np.ndarray:
    mat = scipy.io.loadmat(path)
    keys = [k for k in mat.keys() if "time" in k.lower() and not k.startswith("__")]
    if not keys:
        raise ValueError("No time-series key found in MAT file.")
    return mat[keys[0]].flatten().astype(np.float32)


def main() -> None:
    signal = get_signal_from_mat(MAT_FILE)
    if len(signal) < WINDOW:
        raise ValueError(f"Need at least {WINDOW} samples, got {len(signal)}")

    x = signal[:WINDOW]
    payload = ",".join(f"{v:.6f}" for v in x) + "\n"

    ser = serial.Serial(PORT, BAUD, timeout=1)
    time.sleep(2)
    ser.reset_input_buffer()
    ser.reset_output_buffer()

    ser.write(b"R\n")
    time.sleep(0.8)

    # Send in chunks to avoid dropping bytes on USB CDC serial.
    payload_bytes = payload.encode("ascii")
    chunk_size = 64
    for i in range(0, len(payload_bytes), chunk_size):
        ser.write(payload_bytes[i:i + chunk_size])
        time.sleep(0.03)

    print(f"Sent {WINDOW} samples from: {MAT_FILE}")
    print("Waiting for Arduino response...\n")

    got_received = False
    got_prediction = False
    t_end = time.time() + 45
    while time.time() < t_end:
        line = ser.readline().decode(errors="ignore").strip()
        if line:
            print(line)
            if "Received samples:" in line:
                got_received = True
            if "Predicted class:" in line:
                got_prediction = True
                break

    if not got_received:
        print("\nDid not receive 'Received samples:' from Arduino.")
        print("Check COM port, close Arduino Serial Monitor, and try again.")
    elif not got_prediction:
        print("\nReceived sample count, but no prediction before timeout.")
        print("Try increasing timeout or checking Arduino loop output.")

    ser.close()


if __name__ == "__main__":
    main()
