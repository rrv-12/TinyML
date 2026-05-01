# Complete Guide: CNN for Bearing Fault Detection on Arduino Nano 33 BLE

## Overview
This guide walks you through the complete process of training a CNN model on vibration data (.mat files) and deploying it to Arduino Nano 33 BLE for real-time bearing fault detection.

---

## Prerequisites

### Software Requirements
- Python 3.13 or higher
- Arduino IDE 2.0 or higher
- Git (optional)

### Python Libraries
```bash
pip install numpy scipy scikit-learn tensorflow matplotlib
```

### Arduino Libraries
Install via Arduino Library Manager:
- `Arduino_TensorFlowLite`
- `Arduino_LSM9DS1` (if using built-in IMU on Nano 33 BLE Sense)

### Hardware
- Arduino Nano 33 BLE or Nano 33 BLE Sense
- USB cable for programming
- (Optional) External accelerometer (ADXL345, MPU6050) if not using BLE Sense

---

## Step-by-Step Instructions

### Step 1: Organize Your Data

1. **Create project directory structure:**
```
bearing-fault-detection/
├── raw/                    # Put all .mat files here
│   ├── B007_1_123.mat
│   ├── B014_1_190.mat
│   ├── B021_1_227.mat
│   └── ... (more files)
├── models/                 # Will be created automatically
├── bearing_fault_cnn_training.py
└── Arduino_CNN_Inference.ino
```

2. **Copy all your .mat files into the `raw/` folder**

3. **Understand your data labels:**
   - The script automatically extracts labels from filenames
   - Default mapping:
     - B007 → Class 1 (Small fault: 0.007" diameter)
     - B014 → Class 2 (Medium fault: 0.014" diameter)
     - B021 → Class 3 (Large fault: 0.021" diameter)
     - Normal → Class 0 (No fault)

4. **If your filenames are different**, modify the `extract_fault_label()` function in the Python script

---

### Step 2: Configure Training Parameters

Open `bearing_fault_cnn_training.py` and adjust these parameters if needed:

```python
# Key parameters to adjust
WINDOW_SIZE = 1024      # Smaller = less memory, faster inference
OVERLAP = 512           # 50% overlap between windows
NUM_CLASSES = 4         # Adjust based on your fault types
BATCH_SIZE = 32
EPOCHS = 50             # Increase for better accuracy
```

**Important Notes:**
- **WINDOW_SIZE**: Must fit in Arduino memory (256KB total)
  - 1024 samples ≈ 4KB (recommended)
  - 2048 samples ≈ 8KB (maximum recommended)
- **NUM_CLASSES**: Will auto-detect from your data
- Smaller window = faster inference but may reduce accuracy

---

### Step 3: Train the Model

1. **Run the training script:**
```bash
cd bearing-fault-detection
python bearing_fault_cnn_training.py
```

2. **Monitor the training process:**
   - The script will show progress for each step:
     - [1/6] Loading data
     - [2/6] Splitting data
     - [3/6] Normalizing data
     - [4/6] Training model
     - [5/6] Evaluating model
     - [6/6] Converting for Arduino

3. **Expected output:**
```
Training samples: 5000
Validation samples: 1000
Test samples: 1000

Model Summary:
Total params: 15,234
Trainable params: 15,234
...

Test Accuracy: 95.30%

Output files:
  • Keras model: ./models/best_model.h5
  • TFLite model: ./models/model.tflite
  • C array for Arduino: ./models/model_data.h
  • Training plot: ./models/training_history.png
```

4. **Check the results:**
   - **Test accuracy** should be > 85% (ideally > 90%)
   - **Model size** should be < 100KB (check console output)
   - View `training_history.png` to ensure model converged

---

### Step 4: Troubleshooting Training Issues

#### Issue: "No .mat files found"
**Solution:** Ensure .mat files are in the `raw/` folder and the path is correct

#### Issue: Low accuracy (< 70%)
**Solutions:**
- Increase `EPOCHS` to 100
- Increase `WINDOW_SIZE` to 2048
- Add more training data
- Check if labels are correctly extracted (print them during loading)

#### Issue: Model too large (> 100KB)
**Solutions:**
- Reduce `WINDOW_SIZE` to 512
- Remove one convolutional layer in `build_lightweight_cnn()`
- Comment out the third Conv1D block

#### Issue: "Out of memory" during training
**Solutions:**
- Reduce `BATCH_SIZE` to 16 or 8
- Process fewer files at once
- Reduce `WINDOW_SIZE`

---

### Step 5: Prepare Arduino Sketch

1. **Create Arduino project folder:**
```
Arduino_CNN_Inference/
├── Arduino_CNN_Inference.ino
└── model_data.h  (copy from models/ folder)
```

2. **Copy the model file:**
```bash
cp models/model_data.h Arduino_CNN_Inference/
```

3. **Open the sketch in Arduino IDE**

4. **Update configuration if needed:**
```cpp
#define WINDOW_SIZE 1024  // Must match Python training
#define NUM_CLASSES 4     // Must match Python training

// Adjust tensor arena if needed
constexpr int kTensorArenaSize = 30 * 1024;  // 30KB
```

5. **Update class labels** to match your dataset:
```cpp
const char* class_labels[] = {
  "Normal",
  "Fault_007",
  "Fault_014", 
  "Fault_021"
};
```

---

### Step 6: Upload to Arduino

1. **Connect Arduino Nano 33 BLE via USB**

2. **Select board:** Tools → Board → Arduino Nano 33 BLE

3. **Select port:** Tools → Port → (your Arduino port)

4. **Install TensorFlow Lite library:**
   - Sketch → Include Library → Manage Libraries
   - Search: "Arduino_TensorFlowLite"
   - Install the latest version

5. **Compile and upload:**
   - Click "Upload" button or Ctrl+U
   - Wait for compilation (may take 2-3 minutes)

6. **Expected compile output:**
```
Sketch uses 245,632 bytes (93%) of program storage space
Global variables use 52,416 bytes (19%) of dynamic memory
```

**Note:** If you see "Sketch too large" error, the model is too big. Go back to Step 4, Issue: "Model too large"

---

### Step 7: Test the System

1. **Open Serial Monitor:**
   - Tools → Serial Monitor
   - Set baud rate to 115200

2. **You should see:**
```
=================================
Bearing Fault Detection - CNN
Arduino Nano 33 BLE
=================================
✓ Model loaded successfully
✓ Tensors allocated
Input shape: 1 x 1024 x 1
Output shape: 1 x 4
Arena used: 28,456 bytes

✓ Initialization complete!
Ready for inference...
```

3. **Test with dummy data:**
   - Type `T` in Serial Monitor and press Enter
   - You should see:
```
--- Testing with dummy data ---
Data collected (dummy data for testing)
Probabilities: [0.2345, 0.4532, 0.1234, 0.1889]
Predicted: Fault_014 (45.32%)
Inference time: 124.5 ms
```

4. **Commands:**
   - `T` - Test with dummy sinusoidal data
   - `R` - Read real data from Serial (1024 comma-separated values)
   - `C` - Continuous monitoring mode
   - `H` - Show help

---

### Step 8: Send Real Data for Testing

#### Method 1: From Python Script

Create a test script `send_test_data.py`:

```python
import serial
import numpy as np
import scipy.io

# Open serial connection
ser = serial.Serial('COM3', 115200)  # Change COM3 to your port
time.sleep(2)

# Load a test .mat file
mat_data = scipy.io.loadmat('raw/B007_1_123.mat')
signal = mat_data['X123_DE_time'].flatten()

# Take first 1024 samples
test_data = signal[:1024]

# Send command
ser.write(b'R')
time.sleep(0.5)

# Send data as comma-separated values
data_string = ','.join([str(x) for x in test_data])
ser.write(data_string.encode())

# Read response
while True:
    if ser.in_waiting:
        response = ser.readline().decode('utf-8').strip()
        print(response)
```

Run:
```bash
python send_test_data.py
```

#### Method 2: Manual Serial Input
1. Press `R` in Serial Monitor
2. Send 1024 comma-separated values
3. Not practical for real use, but good for understanding

---

### Step 9: Connect Real Vibration Sensor (Optional)

If you want real-time monitoring, connect an accelerometer:

#### Using Built-in IMU (Nano 33 BLE Sense only)

Add to Arduino sketch:
```cpp
#include <Arduino_LSM9DS1.h>

void setup() {
  // ... existing setup code ...
  
  if (!IMU.begin()) {
    Serial.println("Failed to initialize IMU!");
    while (1);
  }
}

void collectVibrationData() {
  for (int i = 0; i < WINDOW_SIZE; i++) {
    if (IMU.accelerationAvailable()) {
      float x, y, z;
      IMU.readAcceleration(x, y, z);
      
      // Use magnitude or single axis
      vibration_buffer[i] = sqrt(x*x + y*y + z*z);
      
      delayMicroseconds(83);  // ~12kHz sampling rate
    }
  }
}
```

#### Using External ADXL345
Connect:
- VCC → 3.3V
- GND → GND
- SDA → A4
- SCL → A5

Add ADXL345 library and modify `collectVibrationData()` accordingly.

---

### Step 10: Performance Optimization

#### If inference is too slow (> 200ms):

1. **Reduce window size:**
```python
WINDOW_SIZE = 512  # Re-train model
```

2. **Remove a convolutional layer** in Python script

3. **Increase tensor arena** in Arduino (if memory allows):
```cpp
constexpr int kTensorArenaSize = 40 * 1024;
```

#### If accuracy is low in real-time:

1. **Ensure sampling rate matches training:**
   - Training data is typically 12kHz
   - Arduino sampling should match this

2. **Check sensor orientation and mounting**

3. **Add signal preprocessing** (bandpass filter, etc.)

---

## Complete File Checklist

After completing all steps, you should have:

- [x] `bearing_fault_cnn_training.py` - Training script
- [x] `raw/` folder with all .mat files
- [x] `models/best_model.h5` - Trained Keras model
- [x] `models/model.tflite` - TensorFlow Lite model
- [x] `models/model_data.h` - C array for Arduino
- [x] `models/training_history.png` - Training visualization
- [x] `Arduino_CNN_Inference/Arduino_CNN_Inference.ino` - Arduino sketch
- [x] `Arduino_CNN_Inference/model_data.h` - Model data (copy)

---

## Expected Performance

**Training (on PC):**
- Time: 5-15 minutes (depends on dataset size)
- Accuracy: 85-98% (depends on data quality)

**Inference (on Arduino):**
- Time: 50-150ms per prediction
- Memory: ~30-50KB RAM, ~100KB flash
- Accuracy: Same as test accuracy from training

---

## Common Issues and Solutions

### Compilation Errors

**Error: "model_data.h: No such file"**
- Copy `models/model_data.h` to Arduino sketch folder

**Error: "undefined reference to `tflite::...`"**
- Install Arduino_TensorFlowLite library

**Error: "Sketch too large"**
- Model is too big, retrain with smaller parameters

### Runtime Errors

**Arduino not responding:**
- Check USB connection
- Press reset button
- Re-upload sketch

**"AllocateTensors() failed"**
- Increase `kTensorArenaSize`
- Or reduce model complexity

**Wrong predictions:**
- Check window size matches training
- Verify data normalization
- Check sensor data quality

---

## Next Steps

1. **Improve accuracy:**
   - Collect more training data
   - Add data augmentation
   - Try different architectures

2. **Add features:**
   - LCD display for results
   - LED indicators for fault types
   - BLE notifications to phone
   - SD card logging

3. **Deploy in production:**
   - 3D print enclosure
   - Add power management
   - Implement watchdog timer
   - Add OTA updates via BLE

---

## Resources

- [TensorFlow Lite for Microcontrollers](https://www.tensorflow.org/lite/microcontrollers)
- [Arduino Nano 33 BLE Documentation](https://docs.arduino.cc/hardware/nano-33-ble)
- [CWRU Bearing Dataset](https://engineering.case.edu/bearingdatacenter)

---

## Support

If you encounter issues:
1. Check this guide thoroughly
2. Verify all file paths are correct
3. Check Serial Monitor for error messages
4. Ensure libraries are up to date

Good luck with your project! 🚀
