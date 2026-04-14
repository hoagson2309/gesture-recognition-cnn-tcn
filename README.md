# Real-Time Gesture Recognition using CNN + TCN

## 📌 Project Overview

This project implements a real-time hand gesture recognition system using:

* **Convolutional Neural Networks (CNN)** for spatial feature extraction
* **Temporal Convolutional Networks (TCN)** for sequence modeling

The system recognizes dynamic hand gestures from webcam input.

---

## 🎯 Objectives

* Build a gesture recognition model using deep learning
* Combine spatial (CNN) and temporal (TCN) features
* Perform real-time prediction using a webcam

---

## 🖐️ Supported Gestures

* 👍 Thumbs Up
* 👎 Thumbs Down
* ✋ Stop

---

## 🧠 Model Architecture

1. **CNN (per frame)**
   Extracts visual features such as hand shape and edges

2. **TimeDistributed Layer**
   Applies CNN to each frame in the sequence

3. **Temporal Convolution (Conv1D)**
   Learns motion patterns across frames

4. **Dense Layer**
   Outputs gesture classification

---

## 📊 Results

* Training Accuracy: ~98%
* Validation Accuracy: up to 100%

⚠️ Note: Dataset is small (24 videos), so validation results may vary.

---

## 📁 Dataset

* 8 videos per gesture (total 24 videos)
* Each video: ~1–2 seconds
* Recorded using a smartphone
* Preprocessed into sequences of 16 frames

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

---

## ▶️ Run Real-Time Prediction

```bash
python src/webcam.py
```

Press **ESC** to exit.

---

## 🧪 How it Works

* Webcam captures frames continuously
* Frames are stored in a buffer (16 frames)
* Model predicts gesture from sequence
* Prediction + confidence displayed in real-time

---

## 🚀 Future Improvements

* Add more gesture classes
* Increase dataset size
* Improve robustness to lighting/background
* Use MediaPipe for hand tracking

---

## 👨‍💻 Author

Son Cao
