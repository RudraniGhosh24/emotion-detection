#!/usr/bin/env python3
"""
Face Crop and Alignment Utility

This script preprocesses raw emotion images by:
1. Detecting faces using Haar Cascades
2. Aligning and cropping faces to a consistent size
3. Saving processed images for model training

Usage:
    python face_crop.py --input_dir images/raw --output_dir images/processed

The expected input structure is:
    images/raw/
        happy/
            img1.jpg
            img2.jpg
            ...
        sad/
            img1.jpg
            ...
        angry/
            ...
        surprise/
            ...
        neutral/
            ...
"""

import cv2
import os
import argparse
from pathlib import Path


def detect_and_crop_face(image_path, output_path, target_size=(224, 224)):
    """
    Detect face in image, crop and resize to target_size.
    Returns True if face was found and processed, False otherwise.
    """
    # Load image
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Could not load image: {image_path}")
        return False

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Load Haar Cascade
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    if len(faces) == 0:
        print(f"No face detected in: {image_path}")
        return False

    # Use the largest face
    largest_face = max(faces, key=lambda f: f[2] * f[3])
    x, y, w, h = largest_face

    # Add padding (20% on each side)
    padding_x = int(w * 0.2)
    padding_y = int(h * 0.2)

    x1 = max(0, x - padding_x)
    y1 = max(0, y - padding_y)
    x2 = min(img.shape[1], x + w + padding_x)
    y2 = min(img.shape[0], y + h + padding_y)

    # Crop face
    face_crop = img[y1:y2, x1:x2]

    # Resize to target size
    face_resized = cv2.resize(face_crop, target_size)

    # Save processed image
    cv2.imwrite(str(output_path), face_resized)
    return True


def process_directory(input_dir, output_dir, target_size=(224, 224)):
    """
    Process all images in input_dir and save to output_dir
    maintaining the same folder structure.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    total_images = 0
    successful_crops = 0

    for emotion_dir in input_path.iterdir():
        if not emotion_dir.is_dir():
            continue

        emotion_name = emotion_dir.name
        output_emotion_dir = output_path / emotion_name
        output_emotion_dir.mkdir(parents=True, exist_ok=True)

        for img_file in emotion_dir.iterdir():
            if img_file.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
                continue

            total_images += 1
            output_file = output_emotion_dir / img_file.name

            if detect_and_crop_face(img_file, output_file, target_size):
                successful_crops += 1
                print(f"Processed: {emotion_name}/{img_file.name}")
            else:
                print(f"Skipped: {emotion_name}/{img_file.name}")

    print(f"\n{'='*50}")
    print(f"Processing complete!")
    print(f"Total images: {total_images}")
    print(f"Successful face crops: {successful_crops}")
    print(f"Failed/Skipped: {total_images - successful_crops}")
    print(f"{'='*50}")


def main():
    parser = argparse.ArgumentParser(
        description="Crop and align faces from raw emotion images."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="images/raw",
        help="Directory containing raw emotion images organized by folder",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="images/processed",
        help="Directory to save processed face crops",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=224,
        help="Target image size (default: 224 for MobileNet)",
    )

    args = parser.parse_args()

    process_directory(args.input_dir, args.output_dir, target_size=(args.size, args.size))


if __name__ == "__main__":
    main()
