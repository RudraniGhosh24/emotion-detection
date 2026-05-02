# Models

This directory contains the trained emotion detection models.

## Files

### After Training

| File                    | Description                              | Size (typical) |
|-------------------------|------------------------------------------|----------------|
| `retrained_graph.pb`    | Frozen TensorFlow graph for inference    | ~14 MB         |
| `retrained_labels.txt`  | Class label mapping (one per line)       | ~50 bytes      |
| `model.h5`              | Keras model checkpoint                   | ~14 MB         |
| `best_model.h5`         | Best model during training               | ~14 MB         |
| `training_history.png`  | Accuracy & loss curves plot              | ~50 KB         |

## Training

To generate these files, run:

```bash
python train_model.py --data_dir images/processed --epochs 50 --fine_tune
```

## Inference

The `emotion_detector.py` script loads `retrained_graph.pb` and `retrained_labels.txt` for real-time emotion classification.

## Pre-trained Models

If you want to skip training, you can download pre-trained emotion recognition models:

- **FER-2013 MobileNet:** Search on Kaggle or GitHub for community-trained models
- **face-api.js models:** The web demo at [rudranig.com/emotion-detector](https://www.rudranig.com/emotion-detector) uses models from the [face-api.js](https://github.com/justadudewhohacks/face-api.js) project

## Model Architecture

```
Input (224 x 224 x 3)
    |
MobileNetV2 (pre-trained on ImageNet)
    |
GlobalAveragePooling2D
    |
Dropout (0.5)
    |
Dense (128 units, ReLU)
    |
Dropout (0.3)
    |
Dense (7 units, Softmax)  →  [angry, disgusted, fearful, happy, neutral, sad, surprised]
```
