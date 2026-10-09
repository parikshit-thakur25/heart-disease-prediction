# 🫀 Heart Disease Prediction — Full-Stack ML Web Application

A complete, production-ready Machine Learning and Full-Stack Web Application for predicting heart disease risk based on clinical patient features. Built using **Python, scikit-learn, Flask, HTML5, CSS3, and JavaScript**.

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-v1.3+-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-v3.0+-000000?style=flat&logo=flask&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue.svg)

---

## 🚀 Key Features

- **Robust ML Pipeline**: Automated pre-processing with median missing-value imputation, standard feature scaling, and one-hot categorical encoding.
- **6 Machine Learning Classifiers Evaluated**: Evaluated Logistic Regression, K-Nearest Neighbors, Decision Trees, Random Forests, Support Vector Machines (SVM), and Naive Bayes using 5-Fold Stratified Cross-Validation.
- **High Diagnostic Accuracy**: Selected **Support Vector Classifier (SVM)** achieving **86.96% Accuracy**, **88.24% Recall (Sensitivity)**, and **93.54% ROC-AUC**.
- **RESTful Flask Backend**: Microservice providing endpoint `/api/predict` with input validation, risk categorization, and confidence scores.
- **Glassmorphism UI**: Interactive, modern dark-themed web interface with dynamic form validation, loading states, and risk meter visualization.
- **Automated Testing**: Comprehensive unit test suite built with `pytest` covering API endpoints and data validation.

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

Candidate algorithms were selected and compared using 5-Fold Stratified Cross-Validation:

| Model Algorithm | CV Accuracy | CV Recall | CV F1-Score | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| 🥇 **Support Vector Machine (Selected)** | **85.70%** | **90.16%** | **87.53%** | **91.48%** |
| 🥈 Random Forest Classifier | 85.15% | 89.92% | 87.06% | 92.54% |
| 🥉 Logistic Regression | 85.15% | 87.45% | 86.75% | 92.19% |
| 4️⃣ K-Nearest Neighbors (KNN) | 84.20% | 87.94% | 86.05% | 88.53% |
| 5️⃣ Gaussian Naive Bayes | 83.93% | 85.48% | 85.52% | 91.52% |
| 6️⃣ Decision Tree Classifier | 81.06% | 83.26% | 83.01% | 85.48% |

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
│   ├── best_model.joblib       # Serialized best trained pipeline artifact
│   └── README.md
├── backend/
│   ├── app.py                  # Flask REST API server
│   └── tests/
│       └── test_api.py         # Pytest API unit tests
├── frontend/
│   ├── index.html              # Modern responsive HTML5 UI
│   ├── style.css               # Glassmorphism dark CSS styling
│   └── script.js               # Frontend Form & Fetch API controller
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
git clone https://github.com/YOUR_USERNAME/heart-disease-prediction.git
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

## 🌐 Public Deployment

The application is configured for deployment on cloud platforms like **Render**, **Railway**, or **Heroku** using `gunicorn`:
```bash
gunicorn --bind 0.0.0.0:$PORT backend.app:app
```

---

## ⚠️ Educational & Medical Disclaimer

This application is created solely for **educational, portfolio, and demonstration purposes**. The prediction scores and risk classifications generated by this machine learning model must NOT be used as medical advice or clinical diagnosis. Always consult a qualified physician or healthcare provider for medical advice.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
