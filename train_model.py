#!/usr/bin/env python3
"""
Emotion Classification Model Training Script

Trains a MobileNet-based image classifier on cropped face images
for 7-class emotion recognition:
    - happy, sad, angry, surprised, neutral, fearful, disgusted

This script uses transfer learning with TensorFlow's MobileNetV2
pre-trained on ImageNet, fine-tuned on the emotion dataset.

Usage:
    python train_model.py --data_dir images/processed --epochs 50

Output:
    models/retrained_graph.pb    - Frozen inference graph
    models/retrained_labels.txt  - Label mapping
    models/model.h5              - Keras model (optional)
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


# Suppress TensorFlow warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def build_model(num_classes, input_shape=(224, 224, 3)):
    """
    Build transfer learning model using MobileNetV2.
    """
    # Load pre-trained MobileNetV2 without top layers
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
        alpha=1.0,
    )

    # Freeze base model layers initially
    base_model.trainable = False

    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation="softmax", name="final_result")(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model, base_model


def prepare_data(data_dir, img_size=(224, 224), batch_size=32, validation_split=0.2):
    """
    Prepare training and validation data generators.
    """
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode="nearest",
        validation_split=validation_split,
    )

    # Only rescaling for validation
    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=validation_split,
    )

    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        shuffle=True,
    )

    validation_generator = val_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
    )

    return train_generator, validation_generator


def freeze_graph(model, output_path):
    """
    Freeze Keras model to a TensorFlow frozen graph (.pb file).
    """
    # Get the concrete function
    full_model = tf.function(lambda x: model(x))
    full_model = full_model.get_concrete_function(
        tf.TensorSpec(model.inputs[0].shape, model.inputs[0].dtype)
    )

    # Freeze
    frozen_func = convert_variables_to_constants_v2(full_model)
    frozen_graph_def = frozen_func.graph.as_graph_def()

    # Save
    with tf.io.gfile.GFile(output_path, "wb") as f:
        f.write(frozen_graph_def.SerializeToString())

    print(f"Frozen graph saved to: {output_path}")


# For TF2 compatibility
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2


def plot_history(history, output_dir="."):
    """
    Plot training history (accuracy and loss curves).
    """
    # Accuracy
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train")
    plt.plot(history.history["val_accuracy"], label="Validation")
    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train")
    plt.plot(history.history["val_loss"], label="Validation")
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_history.png"))
    plt.close()
    print(f"Training plots saved to: {output_dir}/training_history.png")


def main():
    parser = argparse.ArgumentParser(
        description="Train emotion classification model using transfer learning."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="images/processed",
        help="Directory containing processed face images organized by emotion",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size (default: 32)",
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=224,
        help="Image size (default: 224 for MobileNet)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models",
        help="Directory to save trained models",
    )
    parser.add_argument(
        "--fine_tune",
        action="store_true",
        help="Fine-tune the base model after initial training",
    )

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    img_shape = (args.img_size, args.img_size, 3)

    # Prepare data
    print("Preparing data generators...")
    train_gen, val_gen = prepare_data(
        args.data_dir,
        img_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
    )

    num_classes = len(train_gen.class_indices)
    class_labels = list(train_gen.class_indices.keys())
    print(f"Found {num_classes} classes: {class_labels}")
    print(f"Training samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")

    # Save label mapping
    labels_path = os.path.join(args.output_dir, "retrained_labels.txt")
    with open(labels_path, "w") as f:
        for label in class_labels:
            f.write(label + "\n")
    print(f"Labels saved to: {labels_path}")

    # Build model
    print("\nBuilding model...")
    model, base_model = build_model(num_classes, input_shape=img_shape)
    model.summary()

    # Callbacks
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ModelCheckpoint(
            os.path.join(args.output_dir, "best_model.h5"),
            monitor="val_accuracy",
            save_best_only=True,
        ),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
    ]

    # Phase 1: Train top layers only
    print("\nPhase 1: Training classification head...")
    history = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    # Phase 2: Fine-tune (optional)
    if args.fine_tune:
        print("\nPhase 2: Fine-tuning base model...")
        base_model.trainable = True

        # Re-compile with lower learning rate
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        fine_tune_epochs = args.epochs // 2
        history_fine = model.fit(
            train_gen,
            epochs=fine_tune_epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1,
        )

        # Merge histories
        for key in history.history:
            history.history[key].extend(history_fine.history[key])

    # Save Keras model
    keras_path = os.path.join(args.output_dir, "model.h5")
    model.save(keras_path)
    print(f"\nKeras model saved to: {keras_path}")

    # Save frozen graph for inference
    pb_path = os.path.join(args.output_dir, "retrained_graph.pb")
    print("Freezing graph...")
    freeze_graph(model, pb_path)

    # Plot training history
    plot_history(history, output_dir=args.output_dir)

    # Evaluate on validation set
    print("\nEvaluating model...")
    val_loss, val_acc = model.evaluate(val_gen, verbose=0)
    print(f"Validation Accuracy: {val_acc * 100:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")

    print("\nTraining complete!")
    print(f"Model files saved in: {args.output_dir}/")


if __name__ == "__main__":
    main()
