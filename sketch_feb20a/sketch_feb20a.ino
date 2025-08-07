#include <Arduino.h>
#include <DHT.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "lstm_model_data.h"  // Your model header file

#define LDR_PIN 34  // Explicit GPIO pin for ESP32

#define DHT_PIN 5
#define SPEAKER_PIN 15
#define DHT_TYPE DHT11

DHT dht(DHT_PIN, DHT_TYPE);

const int inputSize = 3;
const int outputSize = 3;
const int tensorArenaSize = 32 * 1024;  // 32 KB tensor arena
uint8_t tensorArena[tensorArenaSize];

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// Simple error reporter implementation
class SimpleErrorReporter : public tflite::ErrorReporter {
public:
  int Report(const char* format, va_list args) override {
    char buffer[128];
    vsnprintf(buffer, sizeof(buffer), format, args);
    Serial.println(buffer);
    return 0;
  }
};

SimpleErrorReporter error_reporter_instance;
tflite::ErrorReporter* error_reporter = &error_reporter_instance;

void playCalmMusic() {
  tone(SPEAKER_PIN, 440, 500);  // A4
  delay(1000);
}

void playEnergeticMusic() {
  tone(SPEAKER_PIN, 880, 300);
  delay(600);
  tone(SPEAKER_PIN, 660, 300);
  delay(600);
}

void playRelaxingMusic() {
  tone(SPEAKER_PIN, 330, 1000);  // E4
  delay(1200);
}

void environmentPrediction(float sensorData[]) {
  for (int i = 0; i < inputSize; i++) {
    input->data.f[i] = sensorData[i];
  }
  TfLiteStatus status = interpreter->Invoke();
  if (status != kTfLiteOk) {
    error_reporter->Report("Invoke failed!");
    return;
  }
  float calm = output->data.f[0];
  float energetic = output->data.f[1];
  float stressful = output->data.f[2];
  Serial.printf("Calm: %.2f, Energetic: %.2f, Stressful: %.2f\n", calm, energetic, stressful);
  if (calm > energetic && calm > stressful) {
    playCalmMusic();
  } else if (energetic > calm && energetic > stressful) {
    playEnergeticMusic();
  } else {
    playRelaxingMusic();
  }
}

void setup() {
  Serial.begin(115200);
  dht.begin();
  pinMode(LDR_PIN, INPUT);

  pinMode(SPEAKER_PIN, OUTPUT);

  // Load the model
  model = tflite::GetModel(lstm_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    error_reporter->Report("Model schema mismatch");
    while (1);
  }

  // Set up operation resolver
  static tflite::MicroMutableOpResolver<5> resolver;
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddReshape();
  resolver.AddDequantize();
  // LSTM support might not be available; test with AllOpsResolver if needed
  // static tflite::AllOpsResolver resolver;

  // Initialize interpreter (adjusted constructor)
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensorArena, tensorArenaSize);
  interpreter = &static_interpreter;

  // Allocate tensors
  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    error_reporter->Report("Tensor allocation failed");
    while (1);
  }

  input = interpreter->input(0);
  output = interpreter->output(0);
}

void loop() {
  int light = analogRead(LDR_PIN);
 
  float temp = dht.readTemperature();

  if (isnan(temp)) {
    Serial.println("Failed to read DHT");
    return;
  }

  float sensorData[inputSize] = {
    light / 4095.0,  // Normalized for ESP32 ADC range
 
    (temp - 20) / 15.0  // Assuming temp range 20-35°C
  };

  environmentPrediction(sensorData);
  delay(2000);
}