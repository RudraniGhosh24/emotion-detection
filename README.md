# Real-Time Emotion Detection using Raspberry Pi with Voice Command

> **BCA Capstone Project**  
> Lovely Professional University, Punjab (April 2019)  
> Authors: Rudrani Ghosh, Prerna Kumari, Ankur Jha, Dinesh Reddy, Abhay Kumar  
> Supervisor: Dr. Narinder Singh Rana

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-orange.svg)](https://tensorflow.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-green.svg)](https://opencv.org)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

This project implements a **real-time facial emotion recognition system** using deep learning. It detects human faces through a webcam, classifies the facial expression into one of **seven emotions**, and displays the result in real time. The system was originally built to run on a **Raspberry Pi 3B+** with voice command activation via a Bluetooth microphone.

### Supported Emotions

| Emotion    | Icon |
|------------|------|
| Happy      | :smile: |
| Sad        | :cry: |
| Angry      | :angry: |
| Surprised  | :open_mouth: |
| Neutral    | :neutral_face: |
| Fearful    | :fearful: |
| Disgusted  | :nauseated_face: |

### Demo

Try the browser-based demo (no installation required):  
**[https://www.rudranig.com/emotion-detector](https://www.rudranig.com/emotion-detector)**

---

## Architecture

```
USB Webcam / Pi Camera
        |
        v
OpenCV Haar Cascade (Face Detection)
        |
        v
Face Crop + Resize (224x224)
        |
        v
MobileNetV2 (Transfer Learning)
        |
        v
Softmax Classifier (7 emotions)
        |
        v
Tkinter GUI + gTTS Voice Feedback
```

---

## Hardware Requirements (Original Setup)

| Component        | Specification                  | Cost (INR) |
|------------------|--------------------------------|------------|
| Raspberry Pi     | Model 3B+ (1GB RAM)            | 3,000      |
| USB Webcam       | 720p or higher                 | 500        |
| Bluetooth Mic    | For voice commands             | 650        |
| USB Mouse        | Basic navigation               | 400        |
| USB Keyboard     | Text input                     | 250        |
| HDMI Monitor     | Display output                 | 1,500      |
| HDMI Cable       | Pi to monitor connection       | 300        |
| **Total**        |                                | **6,800**  |

> **Note:** The system also runs on any desktop/laptop with a webcam — no Raspberry Pi required.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/RudraniGhosh24/emotion-detection.git
cd emotion-detection
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the **FER-2013 dataset** or collect your own images:

```
images/raw/
    happy/          # ~500+ images
    sad/            # ~500+ images
    angry/          # ~500+ images
    surprise/       # ~500+ images
    neutral/        # ~500+ images
    fearful/        # ~500+ images
    disgusted/      # ~500+ images
```

> **Dataset Sources:**
> - [FER-2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)
> - [AffectNet](http://mohammadmahoor.com/affectnet/)
> - Custom image collection via web scraping

### 5. Preprocess images (crop faces)

```bash
python face_crop.py --input_dir images/raw --output_dir images/processed
```

### 6. Train the model

```bash
python train_model.py --data_dir images/processed --epochs 50 --fine_tune
```

This generates:
- `models/retrained_graph.pb` — Frozen inference graph
- `models/retrained_labels.txt` — Emotion label mapping
- `models/model.h5` — Keras model (optional)

### 7. Run the application

```bash
python emotion_detector.py
```

**Voice Commands:**
- Say **"Start"** to begin detection
- Say **"Stop"** to end detection
- Or use the GUI buttons

---

## Project Structure

```
emotion-detection/
|
|-- emotion_detector.py      # Main application (GUI + real-time detection)
|-- face_crop.py             # Face detection & cropping utility
|-- train_model.py           # Transfer learning training script
|-- requirements.txt         # Python dependencies
|-- README.md                # This file
|
|-- images/
|   |-- raw/                 # Original downloaded images
|   |-- processed/           # Cropped & aligned face images
|
|-- models/
|   |-- retrained_graph.pb   # Frozen TensorFlow graph
|   |-- retrained_labels.txt # Class labels
|   |-- model.h5             # Keras model checkpoint
|
|-- data/                    # Dataset documentation
```

---

## Key Features

- :camera: **Real-time face detection** using OpenCV Haar Cascades
- :brain: **Deep learning classification** with MobileNetV2 transfer learning
- :microphone: **Voice command activation** via Google Speech Recognition
- :loudspeaker: **Text-to-speech feedback** using gTTS
- :art: **Tkinter GUI** for easy interaction
- :gear: **Embedded system support** — runs on Raspberry Pi
- :lock: **Privacy-first** — all processing is local, no cloud upload

---

## Methodology

### 1. Face Detection
We use OpenCV's Haar Cascade classifier (`haarcascade_frontalface_default.xml`) to detect faces in each video frame. This is fast enough for real-time processing on embedded hardware.

### 2. Face Preprocessing
Detected faces are cropped and resized to **224x224 pixels** (MobileNet input size). We add 20% padding around the face to ensure full facial features are captured.

### 3. Model Architecture
- **Base:** MobileNetV2 (pre-trained on ImageNet)
- **Custom Head:**
  - Global Average Pooling
  - Dropout (0.5)
  - Dense layer (128 units, ReLU)
  - Dropout (0.3)
  - Softmax output (7 classes)

### 4. Training Strategy
- **Phase 1:** Freeze base model, train only the classification head for ~50 epochs
- **Phase 2:** Unfreeze base model, fine-tune with a lower learning rate (1e-5)
- **Data Augmentation:** Rotation, shift, shear, zoom, horizontal flip

### 5. Inference
The frozen graph (`retrained_graph.pb`) is loaded into a TensorFlow session for fast inference. Each face crop is normalized and passed through the network to get emotion probabilities.

---

## Results

The original thesis project achieved the following on a validation split:

| Metric              | Value        |
|---------------------|--------------|
| Validation Accuracy | ~65-75%      |
| Inference Speed     | ~10-15 FPS   |
| Model Size          | ~14 MB       |
| Input Size          | 224 x 224    |

> **Note:** Accuracy depends heavily on dataset quality and size. Using FER-2013 (~35K images) typically yields ~65-70% accuracy. Larger datasets like AffectNet can push this higher.

---

## Future Scope

- :shopping_cart: **Retail analytics** — measure customer satisfaction in real time
- :hospital: **Healthcare** — emotion tracking for psychological patients
- :video_game: **Gaming** — adaptive gameplay based on player emotions
- :classical_building: **Education** — student engagement monitoring
- :speech_balloon: **Human-Computer Interaction** — emotion-aware interfaces

---

## Web Demo

A browser-based version using **TensorFlow.js** and **face-api.js** is available at:

**[https://www.rudranig.com/emotion-detector](https://www.rudranig.com/emotion-detector)**

This demo runs entirely in the browser — no data is sent to any server.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgements

- Dr. Narinder Singh Rana (Supervisor)
- Lovely Professional University
- Raspberry Pi Foundation
- TensorFlow & OpenCV communities
- FER-2013 dataset creators
