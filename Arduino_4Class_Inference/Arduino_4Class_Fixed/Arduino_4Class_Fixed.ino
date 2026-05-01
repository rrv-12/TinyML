/*
 * Bearing Fault Detection - 4-Class Classification
 * Arduino Nano 33 BLE
 *
 * Uses Chirale_TensorFlowLite directly (no ArduTFLite wrapper),
 * so INT8 models are handled correctly.
 */

#include <Arduino.h>
#include <math.h>
#include <string.h>

#include <Chirale_TensorFlowLite.h>
#include <tensorflow/lite/micro/all_ops_resolver.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>

#include "model_data.h"

#define WINDOW_SIZE 1024
#define NUM_CLASSES 4

constexpr int kTensorArenaSize = 60 * 1024;
alignas(16) byte tensor_arena[kTensorArenaSize];
alignas(16) uint8_t model_data_aligned[model_data_len];

tflite::AllOpsResolver resolver;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

const char* labels[NUM_CLASSES] = {
  "Healthy",
  "Inner_Race",
  "Outer_Race",
  "Ball_Bearing"
};

float vibration_buffer[WINDOW_SIZE];
bool model_ready = false;
unsigned long total_predictions = 0;
unsigned long class_count[NUM_CLASSES] = {0, 0, 0, 0};
unsigned long total_time_us = 0;

void printHeader();
void printHelp();
void printInfo();
void printStats();
void resetStats();
void collectDummyData();
void readSerialData();
bool initModel();
int runInference();
void normalizeBuffer(float* mean_out, float* std_out);

void setup() {
  Serial.begin(115200);
  delay(1500);

  printHeader();

  Serial.println(F("Classes:"));
  for (int i = 0; i < NUM_CLASSES; i++) {
    Serial.print(F("  ["));
    Serial.print(i);
    Serial.print(F("] "));
    Serial.println(labels[i]);
  }
  Serial.println();

  model_ready = initModel();

  if (model_ready) {
    Serial.println(F("Model initialized successfully."));
  } else {
    Serial.println(F("Model initialization failed."));
  }

  Serial.println();
  printHelp();
}

void loop() {
  if (Serial.available() <= 0) {
    delay(10);
    return;
  }

  char cmd = Serial.read();
  while (Serial.available()) {
    Serial.read();
    delay(1);
  }

  switch (cmd) {
    case 't':
    case 'T':
      Serial.println();
      Serial.println(F("=== TEST MODE ==="));
      collectDummyData();
      runInference();
      break;

    case 'r':
    case 'R':
      Serial.println();
      Serial.println(F("=== SERIAL INPUT MODE ==="));
      readSerialData();
      runInference();
      break;

    case 's':
    case 'S':
      printStats();
      break;

    case 'x':
    case 'X':
      resetStats();
      break;

    case 'i':
    case 'I':
      printInfo();
      break;

    case 'h':
    case 'H':
      printHelp();
      break;

    default:
      Serial.println(F("Unknown command. Press H for help."));
      break;
  }
}

bool initModel() {
  Serial.println(F("Loading model with TFLM..."));
  memcpy(model_data_aligned, model_data, model_data_len);

  model = tflite::GetModel(model_data_aligned);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println(F("Schema version mismatch."));
    return false;
  }

  interpreter = new tflite::MicroInterpreter(model, resolver, tensor_arena, kTensorArenaSize);
  if (interpreter == nullptr) {
    Serial.println(F("Interpreter creation failed."));
    return false;
  }

  TfLiteStatus alloc = interpreter->AllocateTensors();
  if (alloc != kTfLiteOk) {
    Serial.println(F("AllocateTensors failed."));
    return false;
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  if (input == nullptr || output == nullptr) {
    Serial.println(F("Input/output tensor not found."));
    return false;
  }

  Serial.print(F("Input bytes: "));
  Serial.println(input->bytes);
  Serial.print(F("Output bytes: "));
  Serial.println(output->bytes);
  Serial.print(F("Input type: "));
  Serial.println(input->type);
  Serial.print(F("Output type: "));
  Serial.println(output->type);

  return true;
}

void normalizeBuffer(float* mean_out, float* std_out) {
  float mean = 0.0f;
  for (int i = 0; i < WINDOW_SIZE; i++) {
    mean += vibration_buffer[i];
  }
  mean /= WINDOW_SIZE;

  float variance = 0.0f;
  for (int i = 0; i < WINDOW_SIZE; i++) {
    float diff = vibration_buffer[i] - mean;
    variance += diff * diff;
  }
  variance /= WINDOW_SIZE;

  float std_dev = sqrt(variance);
  if (std_dev < 1e-8f) {
    std_dev = 1e-8f;
  }

  *mean_out = mean;
  *std_out = std_dev;
}

int runInference() {
  if (!model_ready) {
    Serial.println(F("Model is not ready."));
    return -1;
  }

  float mean = 0.0f;
  float std_dev = 1.0f;
  normalizeBuffer(&mean, &std_dev);

  // Fill input tensor from normalized data.
  // For input [1, 1024, 1], flat length is 1024 elements.
  for (int i = 0; i < WINDOW_SIZE; i++) {
    float normalized = (vibration_buffer[i] - mean) / std_dev;

    if (input->type == kTfLiteInt8) {
      float s = input->params.scale;
      int z = input->params.zero_point;
      int32_t q = (s > 0.0f) ? (int32_t)round(normalized / s) + z : 0;
      if (q < -128) q = -128;
      if (q > 127) q = 127;
      input->data.int8[i] = (int8_t)q;
    } else if (input->type == kTfLiteFloat32) {
      input->data.f[i] = normalized;
    } else {
      Serial.println(F("Unsupported input type."));
      return -1;
    }
  }

  unsigned long start_us = micros();
  TfLiteStatus invoke = interpreter->Invoke();
  unsigned long elapsed_us = micros() - start_us;

  if (invoke != kTfLiteOk) {
    Serial.println(F("Inference failed."));
    return -1;
  }

  float probs[NUM_CLASSES];
  int predicted = 0;
  float max_prob = -1000000.0f;

  for (int i = 0; i < NUM_CLASSES; i++) {
    if (output->type == kTfLiteInt8) {
      float s = output->params.scale;
      int z = output->params.zero_point;
      probs[i] = (output->data.int8[i] - z) * s;
    } else if (output->type == kTfLiteFloat32) {
      probs[i] = output->data.f[i];
    } else {
      probs[i] = -1.0f;
    }

    if (probs[i] > max_prob) {
      max_prob = probs[i];
      predicted = i;
    }
  }

  Serial.println();
  Serial.println(F("--- Results ---"));
  Serial.print(F("Inference time: "));
  Serial.print(elapsed_us / 1000.0f, 2);
  Serial.println(F(" ms"));

  for (int i = 0; i < NUM_CLASSES; i++) {
    Serial.print(F("  ["));
    Serial.print(i);
    Serial.print(F("] "));
    Serial.print(labels[i]);
    Serial.print(F(": "));
    Serial.println(probs[i], 6);
  }

  Serial.print(F("Predicted class: "));
  Serial.print(predicted);
  Serial.print(F(" -> "));
  Serial.println(labels[predicted]);
  Serial.println();

  total_predictions++;
  class_count[predicted]++;
  total_time_us += elapsed_us;

  return predicted;
}

void collectDummyData() {
  Serial.println(F("Generating dummy vibration signal..."));
  for (int i = 0; i < WINDOW_SIZE; i++) {
    float sig1 = sin(2.0f * PI * i / 50.0f);
    float sig2 = 0.5f * sin(2.0f * PI * i / 100.0f);
    float noise = random(-100, 100) / 1000.0f;
    vibration_buffer[i] = sig1 + sig2 + noise;
  }
  Serial.println(F("Dummy data ready."));
}

void readSerialData() {
  Serial.println(F("Send 1024 comma-separated values."));

  String data = "";
  int count = 0;
  unsigned long timeout_at = millis() + 30000;

  while (count < WINDOW_SIZE && millis() < timeout_at) {
    if (Serial.available() <= 0) {
      delay(1);
      continue;
    }

    char c = Serial.read();
    if (c == ',' || c == '\n' || c == '\r') {
      if (data.length() > 0) {
        vibration_buffer[count] = data.toFloat();
        data = "";
        count++;
      }
    } else if (c != ' ') {
      data += c;
    }
  }

  Serial.print(F("Received samples: "));
  Serial.println(count);
}

void printHeader() {
  Serial.println();
  Serial.println(F("===================================="));
  Serial.println(F("  BEARING FAULT DETECTION"));
  Serial.println(F("  4-Class CNN"));
  Serial.println(F("===================================="));
  Serial.println(F("Serial ready at 115200 baud"));
  Serial.println();
}

void printHelp() {
  Serial.println(F("===================================="));
  Serial.println(F("  COMMANDS"));
  Serial.println(F("===================================="));
  Serial.println(F("  T - Test with dummy data"));
  Serial.println(F("  R - Read 1024 values from Serial"));
  Serial.println(F("  S - Show statistics"));
  Serial.println(F("  X - Reset statistics"));
  Serial.println(F("  I - System info"));
  Serial.println(F("  H - Help"));
  Serial.println(F("===================================="));
  Serial.println();
}

void printInfo() {
  Serial.println();
  Serial.println(F("===================================="));
  Serial.println(F("  SYSTEM INFO"));
  Serial.println(F("===================================="));
  Serial.print(F("Model ready: "));
  Serial.println(model_ready ? F("YES") : F("NO"));
  Serial.print(F("Window size: "));
  Serial.println(WINDOW_SIZE);
  Serial.print(F("Classes: "));
  Serial.println(NUM_CLASSES);
  Serial.print(F("Tensor arena: "));
  Serial.print(kTensorArenaSize / 1024);
  Serial.println(F(" KB"));
  Serial.println(F("===================================="));
  Serial.println();
}

void printStats() {
  Serial.println();
  Serial.println(F("===================================="));
  Serial.println(F("  STATISTICS"));
  Serial.println(F("===================================="));
  Serial.print(F("Total predictions: "));
  Serial.println(total_predictions);

  if (total_predictions > 0) {
    Serial.print(F("Average inference time: "));
    Serial.print((total_time_us / total_predictions) / 1000.0f, 2);
    Serial.println(F(" ms"));

    for (int i = 0; i < NUM_CLASSES; i++) {
      Serial.print(F("  "));
      Serial.print(labels[i]);
      Serial.print(F(": "));
      Serial.println(class_count[i]);
    }
  }

  Serial.println(F("===================================="));
  Serial.println();
}

void resetStats() {
  total_predictions = 0;
  total_time_us = 0;
  for (int i = 0; i < NUM_CLASSES; i++) {
    class_count[i] = 0;
  }
  Serial.println(F("Statistics reset."));
}
