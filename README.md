
# 🎵 AI-Based Generative Music System using LSTM

This project implements a real-time generative music system that uses an LSTM neural network to compose melodies based on environmental conditions. The system reads inputs from sensors (temperature, light, etc.) via an ESP32 and uses a trained LSTM model to generate music sequences accordingly.

---

## 🚀 Features

- ✅ **LSTM-based music generation** trained on MIDI datasets.
- 🌡️ **Real-time environment sensing** via ESP32 (DHT11, LDR, etc.).
- 🔊 **Music output** through ESP32 using DAC/I2S audio or tone playback.
- 🧠 Offline-trained model embedded in Arduino code as C arrays.

---

## 🧠 LSTM Model

- **Notebook**: [`training music.ipynb`](./training%20music.ipynb)
- **Dataset**: [`processed_music_dataset.csv`](./processed_music_dataset.csv)
- **Model Conversion**: Trained with TensorFlow/Keras → Converted to `.tflite` → Transformed into `.cc`/`.h` files for embedded deployment.

---

## 🛠️ Hardware

- **Microcontroller**: ESP32
- **Sensors**: 
  - DHT11 (Temperature & Humidity)
  - LDR (Light Intensity)
- **Audio Output**: DAC/I2S to speaker

---

## 📁 Repository Structure

```
.
├── sketch_feb20a/               # Arduino sketch folder (use this one)
│   ├── sketch_feb20a.ino        # Main Arduino code
│   ├── lstm_model_data.cc       # Embedded model data
│   └── lstm_model_data.h
├── training music.ipynb         # Model training notebook
├── processed_music_dataset.csv  # Preprocessed music data
├── sketch_apr7a/                # Incomplete version (not recommended)
└── README.md
```

---

## 📦 How to Run

1. Train the LSTM model using the Jupyter notebook.
2. Convert the `.h5` or `.tflite` model into a `.cc` file (use `xxd -i model.tflite > lstm_model_data.cc`).
3. Open the `sketch_feb20a` folder in Arduino IDE.
4. Upload to ESP32 with connected sensors and speaker.

---

## 🎯 Applications

- Ambient soundscapes
- Mood-responsive installations
- Generative music therapy

---

## 📜 License

MIT License. See `LICENSE` file for details.

---

## 👤 Authors

- Ayush Harinkhede (Exam No: T1900503104)
- Aryan Havaldar
- Guided by Mr. L.P. Patil

