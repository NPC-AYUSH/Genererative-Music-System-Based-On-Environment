#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/array.h"
#include "lstm_model_data.h"  // contains lstm_model_data and lstm_model_data_len

constexpr int tensor_arena_size = 2 * 1024;
uint8_t tensor_arena[tensor_arena_size];

tflite::MicroInterpreter* interpreter;
TfLiteTensor* input;
TfLiteTensor* output;

void setup() {
  Serial.begin(115200);
  delay(2000);

  const tflite::Model* model = tflite::GetModel(lstm_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema mismatch!");
    return;
  }

  static tflite::MicroMutableOpResolver<4> resolver;
  resolver.AddBuiltin(tflite::BuiltinOperator_FULLY_CONNECTED, tflite::ops::micro::Register_FULLY_CONNECTED());
  resolver.AddBuiltin(tflite::BuiltinOperator_SOFTMAX, tflite::ops::micro::Register_SOFTMAX());
  resolver.AddBuiltin(tflite::BuiltinOperator_RESHAPE, tflite::ops::micro::Register_RESHAPE());
  resolver.AddBuiltin(tflite::BuiltinOperator_DEQUANTIZE, tflite::ops::micro::Register_DEQUANTIZE());

  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, tensor_arena_size);
  interpreter = &static_interpreter;
  interpreter->AllocateTensors();

  input = interpreter->input(0);
  output = interpreter->output(0);
}

void loop() {
  float x = static_cast<float>(millis() % 1000) / 1000.0f * 3.14159f * 2.0f;
  input->data.f[0] = x;

  interpreter->Invoke();

  float y = output->data.f[0];
  Serial.print("Input: ");
  Serial.print(x, 4);
  Serial.print(" | Output: ");
  Serial.println(y, 4);

  delay(500);
}
