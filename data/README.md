# Dataset

This directory is intended for the emotion recognition dataset.

## Recommended Dataset: FER-2013

The **FER-2013 (Facial Expression Recognition 2013)** dataset is the most commonly used dataset for 7-class emotion recognition.

### Download

**Kaggle:** [FER-2013 Dataset](https://www.kaggle.com/datasets/msambare/fer2013)

### Structure

After downloading and extracting, organize the images as:

```
images/raw/
    angry/
        100.jpg
        101.jpg
        ...
    disgusted/
        200.jpg
        ...
    fearful/
        300.jpg
        ...
    happy/
        400.jpg
        ...
    neutral/
        500.jpg
        ...
    sad/
        600.jpg
        ...
    surprised/
        700.jpg
        ...
```

### Statistics

| Emotion    | Training Images | Test Images |
|------------|-----------------|-------------|
| Angry      | 3,995           | 958         |
| Disgusted  | 436             | 111         |
| Fearful    | 4,097           | 1,024       |
| Happy      | 7,215           | 1,774       |
| Neutral    | 4,965           | 1,233       |
| Sad        | 4,830           | 1,247       |
| Surprised  | 3,171           | 831         |
| **Total**  | **28,709**      | **7,178**   |

## Alternative Datasets

### AffectNet
- **Size:** ~1M images
- **Classes:** 8 emotions (including contempt)
- **URL:** [AffectNet](http://mohammadmahoor.com/affectnet/)
- **Note:** Requires academic access request

### RAF-DB
- **Size:** ~30K images
- **Classes:** 7 basic + 11 compound emotions
- **URL:** [Real-world Affective Faces Database](http://whdeng.cn/RAF/model1.html)

### Custom Dataset

You can also collect your own images:

1. Search for facial expression images on the web
2. Ensure each image contains exactly one face
3. Organize into folders by emotion label
4. Aim for at least **500 images per class** for good results

## Preprocessing

After organizing raw images, run the face crop utility:

```bash
python face_crop.py --input_dir images/raw --output_dir images/processed
```

This will:
- Detect faces using Haar Cascades
- Add 20% padding around each face
- Resize to 224x224 pixels
- Save processed images for training
