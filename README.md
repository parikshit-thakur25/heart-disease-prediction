# 🫀 Heart Disease Prediction — Full-Stack ML Web Application

A complete, production-ready Machine Learning and Full-Stack Web Application for predicting heart disease risk based on clinical patient features. Built using **Python, scikit-learn, Flask, HTML5, CSS3, and JavaScript**.

[![Live Application](https://img.shields.io/badge/Live_Demo-Render-10b981?style=for-the-badge&logo=render&logoColor=white)](https://heart-disease-prediction-f37g.onrender.com)
[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/parikshit-thakur25/heart-disease-prediction)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-v1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-v3.0+-000000?style=for-the-badge&logo=flask&logoColor=white)

---

## 🌐 Live Demo & Repository

- 🔗 **Live Web Application**: [https://heart-disease-prediction-f37g.onrender.com](https://heart-disease-prediction-f37g.onrender.com)
- 📂 **GitHub Source Code**: [https://github.com/parikshit-thakur25/heart-disease-prediction](https://github.com/parikshit-thakur25/heart-disease-prediction)

![CardioVision AI Interface](docs/cardiovision-ui.png)

---

## 🚀 Key Features

- **Clinical Feature Engineering & KNN Imputation**: Replaces flat median imputation with `KNNImputer`, missingness indicator flags, and domain-derived features (`HeartRateReserve`, `MaxHRRatio`, `OldpeakAbs`, `AgeOldpeak`).
- **7 Machine Learning Classifiers Tuned & Calibrated**: Evaluated Logistic Regression, Extra Trees, HistGradientBoosting, Random Forest, Support Vector Machine (SVM), KNN, and Naive Bayes via 5-Fold Stratified `GridSearchCV`.
- **High Diagnostic Accuracy**: Selected **Calibrated Extra Trees** achieving **88.59% Accuracy**, **91.18% Recall (Sensitivity)**, **89.86% F1-Score**, and **93.52% ROC-AUC** on the held-out test set.
- **Explainable RESTful Flask Backend**: Provides `/api/predict` (with per-patient biomarker risk driver contributions) and `/api/model-info` for live metrics.
- **Clean Clinical Web Interface**: Features a dedicated overview landing page with an animated network background, Light/Dark theme toggle, 11-biomarker diagnostic console, calibrated risk bar, and per-patient contributing factor breakdown.
- **Automated Testing**: Comprehensive unit test suite built with `pytest` covering API endpoints, explainability output, and input validation.

---

## 📊 Dataset & Feature Schema

The dataset combines clinical records from 5 heart disease datasets (918 total patient records) with 11 predictor features:

| Feature Name | Description | Type / Range |
| :--- | :--- | :--- |
| `Age` | Patient age in years | Continuous (28 - 77) |
| `Sex` | Biological sex | Categorical (`M`, `F`) |
| `ChestPainType` | Chest pain type | Categorical (`TA`, `ATA`, `NAP`, `ASY`) |
| `RestingBP` | Resting blood pressure (mm Hg) | Continuous (90 - 200) |
| `Cholesterol` | Serum cholesterol (mg/dl) | Continuous (100 - 600) |
| `FastingBS` | Fasting blood sugar > 120 mg/dl | Binary (`0` = Normal, `1` = Elevated) |
| `RestingECG` | Resting electrocardiographic results | Categorical (`Normal`, `ST`, `LVH`) |
| `MaxHR` | Maximum heart rate achieved (bpm) | Continuous (60 - 202) |
| `ExerciseAngina` | Exercise-induced angina | Categorical (`Y`, `N`) |
| `Oldpeak` | ST depression induced by exercise | Continuous (-2.6 - 6.2) |
| `ST_Slope` | Peak exercise ST segment slope | Categorical (`Up`, `Flat`, `Down`) |

---

## 📈 Model Performance & Metrics Comparison

Candidate algorithms were tuned and compared using 5-Fold Stratified `GridSearchCV`:

| Model Algorithm | CV Accuracy | CV Recall | CV F1-Score | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| 🥇 **Extra Trees (Selected + Calibrated)** | **85.56%** | **89.41%** | **87.32%** | **93.55%** |
| 🥈 HistGradientBoosting | 86.11% | 89.41% | 87.74% | 93.10% |
| 🥉 Random Forest Classifier | 86.11% | 90.16% | 87.84% | 93.06% |
| 4️⃣ Logistic Regression | 85.83% | 88.92% | 87.47% | 92.77% |
| 5️⃣ Support Vector Machine (SVM) | 86.24% | 91.14% | 88.09% | 92.60% |
| 6️⃣ Gaussian Naive Bayes | 84.61% | 86.22% | 86.13% | 91.38% |
| 7️⃣ K-Nearest Neighbors (KNN) | 83.25% | 85.47% | 84.97% | 90.16% |

---

## 📁 Repository Structure

```
heart-disease-prediction/
├── data/
│   ├── heart.csv               # Standard 918-instance Heart Disease dataset
│   └── README.md
├── src/
│   ├── eda.py                  # Exploratory Data Analysis & summary stats
│   ├── data_preprocessing.py  # ColumnTransformer & Train/Test split pipeline
│   └── train_model.py          # Cross-Validation trainer & model serializer
├── models/
│   ├── best_model.joblib       # Serialized calibrated pipeline artifact
│   ├── model_metadata.json     # Tuned metrics & feature baselines
│   └── README.md
├── backend/
│   ├── app.py                  # Flask REST API server
│   └── tests/
│       └── test_api.py         # Pytest API unit tests
├── frontend/
│   ├── index.html              # Overview landing page & diagnostic console
│   ├── style.css               # Light/Dark themes & responsive layout
│   └── script.js               # Theme, network canvas & API controller
├── docs/
│   └── model_card.md           # Model Card & ethical disclosure documentation
├── requirements.txt            # Python dependencies specification
├── .gitignore                  # Excluded files list
└── README.md                   # Project master documentation
```

---

## ⚙️ Local Setup & Quickstart Guide

### 1. Clone the Repository
```bash
git clone https://github.com/parikshit-thakur25/heart-disease-prediction.git
cd heart-disease-prediction
```

### 2. Set Up Python Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run Exploratory Data Analysis & Model Training
```bash
python src/eda.py
python src/train_model.py
```

### 4. Run Automated Unit Tests
```bash
pytest backend/tests/test_api.py
```

### 5. Launch the Web Application
```bash
python backend/app.py
```
Open your browser and navigate to `http://127.0.0.1:5000`.

---

## ⚠️ Educational & Medical Disclaimer

This application is created solely for **educational, portfolio, and demonstration purposes**. The prediction scores and risk classifications generated by this machine learning model must NOT be used as medical advice or clinical diagnosis. Always consult a qualified physician or healthcare provider for medical advice.

---

## 📄 License

Distributed under the MIT License.
