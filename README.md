# CNN for Bearing Fault Detection on Arduino Nano 33 BLE

Complete pipeline for training and deploying a Convolutional Neural Network (CNN) for bearing fault detection on Arduino Nano 33 BLE using vibration data from .mat files.

## 📁 Project Files

1. **bearing_fault_cnn_training.py** - Main training script
2. **Arduino_CNN_Inference.ino** - Arduino sketch for inference
3. **DEPLOYMENT_GUIDE.md** - Complete step-by-step guide
4. **verify_setup.py** - Setup verification script
5. **requirements.txt** - Python dependencies

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Install Python dependencies
pip install -r requirements.txt

# Verify setup
python verify_setup.py
```

### 2. Prepare Data

```bash
# Create data folder
mkdir raw

# Copy all your .mat files to raw/ folder
cp /path/to/your/*.mat raw/
```

### 3. Train Model

```bash
python bearing_fault_cnn_training.py
```

This will:
- Load and process all .mat files
- Train a lightweight CNN
- Generate model files for Arduino deployment
- Output files to `models/` folder

### 4. Deploy to Arduino

1. Copy `models/model_data.h` to Arduino sketch folder
2. Open `Arduino_CNN_Inference.ino` in Arduino IDE
3. Install required libraries:
   - Chirale_TensorFlowLite
4. Upload to Arduino Nano 33 BLE
5. Open Serial Monitor (115200 baud)
6. Type `T` to test with dummy data

## 📊 Expected Results

**Training:**
- Accuracy: 85-98%
- Training time: 5-15 minutes
- Model size: 50-100 KB

**Arduino Inference:**
- Inference time: 50-150 ms
- RAM usage: 30-50 KB
- Flash usage: ~100 KB

## 🎯 Fault Classes

Default classification (modify in script if needed):
- Class 0: Normal (no fault)
- Class 1: Small fault (0.007")
- Class 2: Medium fault (0.014")
- Class 3: Large fault (0.021")

## 🔧 Key Parameters

Adjust in `bearing_fault_cnn_training.py`:

```python
WINDOW_SIZE = 1024    # Signal window size
OVERLAP = 512         # Window overlap
NUM_CLASSES = 4       # Number of fault types
EPOCHS = 50          # Training epochs
```

Must match in Arduino sketch:
```cpp
#define WINDOW_SIZE 1024
#define NUM_CLASSES 4
```

## 📦 Output Files

After training, you'll find in `models/`:
- `best_model.h5` - Keras model
- `model.tflite` - TensorFlow Lite model
- `model_data.h` - C array for Arduino ⭐
- `training_history.png` - Training visualization

## 🔌 Hardware Requirements

- **Arduino Nano 33 BLE** or Nano 33 BLE Sense
- USB cable for programming
- (Optional) ADXL345 or MPU6050 accelerometer
- (Built-in LSM9DS1 IMU available on BLE Sense)

## 💻 Software Requirements

**Python:**
- Python 3.11+
- TensorFlow 2.8+
- NumPy, SciPy, scikit-learn, Matplotlib

**Arduino:**
- Arduino IDE 2.3+
- Chirale_TensorFlowLite library

## 🛠 Exceptions Encountered And Fixes Applied

During debugging on Arduino Nano 33 BLE, these issues occurred and were fixed:

1. **`Arduino_TensorFlowLite` missing from Library Manager**
- Cause: Old library is deprecated/removed from recent Arduino setup.
- Fix: Switched to `Chirale_TensorFlowLite`.

2. **Serial Monitor timeout / COM port not connecting**
- Error example: `Could not connect to COM10 serial port`.
- Cause: Nano 33 BLE frequently re-enumerates COM ports after upload/reset, or another app keeps port busy.
- Fix: Re-select active COM port after upload/reset and keep only one serial tool open.

3. **Model init freeze during startup**
- Last log line was around `Loading model...`.
- Cause: Runtime/library mismatch and model buffer handling sensitivity.
- Fix: Updated sketch runtime and model initialization path.

4. **`Input tensor index out of range!` / `Output tensor index out of range!`**
- Cause: `ArduTFLite` wrapper path behaved incorrectly for this INT8 model flow.
- Fix: Rewrote sketch to use direct TensorFlow Lite Micro interpreter API from `Chirale_TensorFlowLite` (INT8-safe input/output handling).

5. **`R` command receiving too few samples**
- Example: `Received samples: 1`.
- Cause: Not sending full frame.
- Fix: Send all `1024` comma-separated values for serial inference mode.

Current working sketch:
- `Arduino_4Class_Inference/Arduino_4Class_Fixed/Arduino_4Class_Fixed.ino`

## 🐛 Troubleshooting

### Training Issues

**"No .mat files found"**
- Ensure files are in `./raw` folder

**Model too large (>100KB)**
- Reduce WINDOW_SIZE to 512
- Remove one Conv1D layer
- Increase quantization

### Arduino Issues

**"Sketch too large"**
- Model exceeds flash memory
- Retrain with smaller parameters

**"AllocateTensors() failed"**
- Increase kTensorArenaSize
- Or reduce model size

**Wrong predictions**
- Verify WINDOW_SIZE matches training
- Check data normalization
- Verify sampling rate

See DEPLOYMENT_GUIDE.md for complete troubleshooting.

## 📈 Performance Tips

1. **Faster inference:** Reduce window size
2. **Better accuracy:** More training data, larger window
3. **Smaller model:** Fewer layers, lower filters
4. **Real-time:** Use built-in IMU, optimize sampling

## 🔄 Workflow Summary

```
Raw .mat Files (./raw)
        |
        v
Load + Label + Segment Windows (WINDOW_SIZE=1024)
        |
        v
Train 4-Class CNN (Python)
        |
        v
Convert to INT8 TFLite (models/model.tflite)
        |
        v
Convert to C Header (models/model_data.h)
        |
        v
Use Updated Arduino Sketch
(Arduino_4Class_Inference/Arduino_4Class_Fixed/Arduino_4Class_Fixed.ino)
        |
        v
Compile/Upload on Nano 33 BLE
(Chirale_TensorFlowLite runtime)
        |
        v
Open Serial Monitor @115200
        |
        +--> T : Dummy smoke test (runtime check)
        |
        +--> R : Real inference input
               (send full 1024 comma-separated values)
        |
        v
Prediction + Inference Time + Stats
```

## 📚 Resources

- [TensorFlow Lite Micro](https://www.tensorflow.org/lite/microcontrollers)
- [Arduino Nano 33 BLE Docs](https://docs.arduino.cc/hardware/nano-33-ble)
- [CWRU Bearing Dataset](https://engineering.case.edu/bearingdatacenter)

## 🤝 Contributing

Feel free to:
- Optimize the model architecture
- Add more preprocessing techniques
- Improve Arduino code
- Add support for more sensors

## 📝 License

Use freely for educational and research purposes.

## ⚠️ Important Notes

1. **WINDOW_SIZE must match** between Python training and Arduino code
2. **Sampling rate** should match training data (typically 12kHz)
3. **Memory constraints**: Arduino has 256KB RAM total
4. **Model size limit**: Keep under 100KB for reliable operation
5. **Test thoroughly** before production deployment

---

**Ready to start?** Run `python verify_setup.py` first!
