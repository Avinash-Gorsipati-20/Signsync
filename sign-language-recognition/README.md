# Real-Time Sign Language Recognition System

A production-oriented, modular ASL recognition project that classifies hand gestures from MediaPipe hand landmarks in real time, converts predictions into words and sentences, and optionally speaks the generated text aloud.

## Project Overview

This project uses a webcam, MediaPipe Hands, and a supervised machine learning pipeline to recognize ASL hand signs from 21 hand landmarks. Each hand pose is represented by 63 numeric features $(21 \times 3)$, then classified by a trained model. The application overlays predictions on the live video feed, builds words from stable character predictions, and provides text-to-speech output.

## Problem Statement

Image-based sign language recognition often requires heavier models and more compute. This project uses landmark-based classification, which is faster, lighter, and more practical for real-time deployment on commodity hardware.

## Dataset Description

The project expects an ASL landmark dataset in CSV format with the structure:

```text
x1,y1,z1,x2,y2,z2,...,x21,y21,z21,label
```

Each row contains:

- 63 landmark features
- 1 label column

Place the file at `dataset/asl_landmarks.csv`.

## Architecture Diagram

```mermaid
flowchart TD
    A[Webcam] --> B[OpenCV Frame Capture]
    B --> C[MediaPipe Hands]
    C --> D[21 Landmarks]
    D --> E[63 Landmark Features]
    E --> F[Scaler]
    F --> G[Trained Classifier]
    G --> H[Predicted Letter]
    H --> I[Word Builder]
    I --> J[Sentence Builder]
    J --> K[Text-to-Speech]
```

## Workflow

1. Load the CSV dataset.
2. Inspect shape, data types, missing values, and class distribution.
3. Encode labels and scale features.
4. Split the dataset into train and test partitions.
5. Train and compare Random Forest, SVM, and MLP models.
6. Select the best-performing model.
7. Evaluate the model with accuracy, precision, recall, F1 score, confusion matrix, and classification report.
8. Run real-time inference through the webcam.
9. Build words and sentences from repeated character predictions.
10. Convert the final text to speech.

## Technologies Used

- Python
- OpenCV
- MediaPipe
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- pyttsx3
- Streamlit

## Installation Steps

```bash
pip install -r requirements.txt
```

Recommended Python version: 3.10 or 3.11.

## Training Instructions

1. Place the dataset at `dataset/asl_landmarks.csv`.
2. Run preprocessing and training:

```bash
python main.py preprocess
python main.py train
```

Artifacts are saved to `models/` and `reports/`.

## Real-Time Prediction Instructions

Run the webcam loop:

```bash
python main.py predict --camera-index 0 --speak
```

Run the Streamlit dashboard:

```bash
python main.py streamlit
```

## Results

The pipeline generates:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Model Comparison Plot
- Class Performance Report

Target performance: 95%+ accuracy, depending on dataset quality and class balance.

## Future Scope

- Full ASL A-Z coverage
- Dynamic gesture recognition
- Sentence prediction
- Transformer-based sequence models
- Mobile deployment
- Web deployment
- Voice assistant integration

## Project Structure

```text
sign-language-recognition/
├── dataset/
│   └── asl_landmarks.csv
├── models/
│   ├── best_model.h5
│   ├── scaler.pkl
│   └── label_encoder.pkl
├── notebooks/
│   └── experimentation.ipynb
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── word_builder.py
│   ├── speech.py
│   └── app.py
├── reports/
│   ├── confusion_matrix.png
│   ├── accuracy_plot.png
│   └── model_comparison.png
├── demo/
│   └── demo_video.mp4
├── requirements.txt
├── README.md
└── main.py
```
