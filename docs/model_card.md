# Model Card: Heart Disease Prediction Classifier (SVM)

## 1. Model Details
- **Developer**: Parikshit (CSE Portfolio Project)
- **Model Architecture**: Support Vector Machine (SVM) with Radial Basis Function (RBF) Kernel
- **Preprocessing Pipeline**: 
  - `SimpleImputer` (Median strategy for numerical features `RestingBP`, `Cholesterol`)
  - `StandardScaler` (Standardization of continuous variables)
  - `OneHotEncoder` (Dummy encoding for categorical attributes)
- **Model Release Date**: October 2026
- **License**: MIT License

## 2. Intended Use
- **Primary Intended Use**: Educational demonstration, academic research, and machine learning portfolio reference.
- **Out-of-Scope Uses**: Clinical diagnosis, emergency medical triage, or prescribing treatment plans. Must not be used in actual hospital or healthcare decision systems without clinical validation and regulatory compliance.

## 3. Dataset & Features
- **Dataset Source**: UCI Machine Learning Repository (Combined 5 Heart Disease datasets: Cleveland, Hungarian, Switzerland, Long Beach VA, Statlog).
- **Total Samples**: 918 patients (734 training split, 184 held-out test split).
- **Input Features (11)**:
  1. `Age` (Years)
  2. `Sex` (`M`: Male, `F`: Female)
  3. `ChestPainType` (`TA`: Typical Angina, `ATA`: Atypical Angina, `NAP`: Non-Anginal Pain, `ASY`: Asymptomatic)
  4. `RestingBP` (Resting blood pressure in mm Hg)
  5. `Cholesterol` (Serum cholesterol in mg/dl)
  6. `FastingBS` (Fasting blood sugar > 120 mg/dl: 1 = True, 0 = False)
  7. `RestingECG` (`Normal`, `ST`, `LVH`)
  8. `MaxHR` (Maximum heart rate achieved)
  9. `ExerciseAngina` (`Y`: Yes, `N`: No)
  10. `Oldpeak` (ST depression induced by exercise)
  11. `ST_Slope` (`Up`, `Flat`, `Down`)
- **Target Variable**: `HeartDisease` (0 = No Disease, 1 = Heart Disease Present)

## 4. Evaluation Metrics & Performance
- **Validation Protocol**: 5-Fold Stratified Cross-Validation on training set.
- **Held-out Test Performance (184 unseen samples)**:
  - **Accuracy**: 86.96%
  - **Precision**: 88.24%
  - **Recall (Sensitivity)**: 88.24%
  - **F1-Score**: 88.24%
  - **ROC-AUC Score**: 93.54%

## 5. Model Comparison Summary
| Candidate Algorithm | CV Accuracy | CV Recall | CV F1-Score | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Support Vector Machine (Selected)** | **85.70%** | **90.16%** | **87.53%** | **91.48%** |
| Random Forest | 85.15% | 89.92% | 87.06% | 92.54% |
| Logistic Regression | 85.15% | 87.45% | 86.75% | 92.19% |
| K-Nearest Neighbors (KNN) | 84.20% | 87.94% | 86.05% | 88.53% |
| Gaussian Naive Bayes | 83.93% | 85.48% | 85.52% | 91.52% |
| Decision Tree | 81.06% | 83.26% | 83.01% | 85.48% |

## 6. Caveats & Ethical Considerations
- **Demographic Bias**: The dataset contains ~79% male records, reflecting historical clinical sampling biases.
- **Implicit Missing Values**: Cholesterol values recorded as 0 in 172 records were treated as missing and imputed using median statistics.
