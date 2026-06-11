# Stress Detection from Speech Using Machine Learning

## 📌 Project Overview

This project is a Machine Learning-based Stress Detection System that analyzes human speech signals to identify stress levels. The system extracts important acoustic features such as pitch, tone, energy, and speech characteristics from audio recordings and uses machine learning algorithms to classify whether a person is stressed or not.

The project demonstrates the application of Artificial Intelligence, Digital Signal Processing (DSP), and Machine Learning in mental health monitoring and human-computer interaction.

---

## 🎯 Objectives

* Detect stress from speech recordings.
* Extract meaningful audio features from voice samples.
* Train machine learning models for stress classification.
* Compare multiple algorithms and evaluate their performance.
* Build a practical AI application with real-world relevance.

---

## 🛠️ Technologies Used

### Programming Language

* Python

### Libraries

* NumPy
* Pandas
* Librosa
* Scikit-learn
* Matplotlib
* Seaborn
* XGBoost
* LightGBM
* CatBoost

### Development Environment

* VS Code
* Jupyter Notebook

---

## 📂 Project Structure

```
Stress-Detection/
│
├── data/
│   ├── audio_files/
│   └── extracted_features.csv
│
├── notebooks/
│   └── feature_extraction.ipynb
│
├── models/
│   └── trained_models.pkl
│
├── src/
│   ├── feature_extraction.py
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── results/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── performance_report.txt
│
├── requirements.txt
└── README.md
```

---

## 🔊 Feature Extraction

The following speech features are extracted:

### Basic Features

* Pitch
* Zero Crossing Rate (ZCR)
* Root Mean Square Energy (RMS)

### Spectral Features

* Spectral Centroid
* Spectral Bandwidth
* Spectral Contrast
* Spectral Rolloff

### Advanced Features

* MFCC (Mel-Frequency Cepstral Coefficients)
* Chroma Features
* Tonnetz Features

These features capture variations in speech that may indicate stress.

---

## 🤖 Machine Learning Models

The project evaluates multiple machine learning algorithms:

1. Random Forest
2. XGBoost
3. LightGBM
4. CatBoost
5. Support Vector Machine (SVM)

Performance comparison helps identify the best model for stress detection.

---

## 📊 Evaluation Metrics

The models are evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score
* ROC-AUC Score
* Confusion Matrix

---

## 🚀 Workflow

1. Collect speech recordings.
2. Preprocess audio signals.
3. Extract acoustic features.
4. Create feature dataset.
5. Train machine learning models.
6. Evaluate model performance.
7. Compare results and select the best model.
8. Predict stress levels for new speech samples.

---

## 💡 Applications

* Mental Health Monitoring
* Employee Wellness Systems
* Call Center Analytics
* Smart Assistants
* Healthcare Support Systems
* Human-Computer Interaction Research

---

## ⚖️ Ethical Considerations

* Voice recordings should be collected with consent.
* Predictions should not be used as medical diagnoses.
* User privacy and data security must be maintained.
* Bias in datasets should be minimized to ensure fair predictions.

---

## 📈 Future Enhancements

* Deep Learning models (CNN, LSTM, Transformers)
* Real-time stress detection
* Mobile application deployment
* Multilingual speech support
* Integration with wearable devices
* Emotion and stress combined analysis

---

## 👨‍💻 Author

Developed as an AI & Data Science Mini Project focusing on speech analysis, machine learning, and stress detection using voice signals.
