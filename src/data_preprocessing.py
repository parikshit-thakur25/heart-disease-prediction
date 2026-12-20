import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

RAW_NUM_COLS = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak', 'FastingBS']
RAW_CAT_COLS = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
RAW_FEATURES = RAW_NUM_COLS + RAW_CAT_COLS

ENGINEERED_NUM_COLS = [
    'Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak',
    'HeartRateReserve', 'MaxHRRatio', 'OldpeakAbs', 'AgeOldpeak',
    'CholesterolMissing', 'RestingBPMissing'
]
CAT_COLS = ['Sex', 'ChestPainType', 'FastingBS', 'RestingECG', 'ExerciseAngina', 'ST_Slope']


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Computes domain-specific cardiovascular features from the 11 raw clinical inputs
    so training and inference share identical transformations without data leakage.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        for col in ['RestingBP', 'Cholesterol', 'Age', 'MaxHR', 'Oldpeak']:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # Preserve missingness signal from physiologically invalid 0s
        df['RestingBP'] = df['RestingBP'].replace(0, np.nan)
        df['Cholesterol'] = df['Cholesterol'].replace(0, np.nan)
        df['CholesterolMissing'] = df['Cholesterol'].isna().astype(float)
        df['RestingBPMissing'] = df['RestingBP'].isna().astype(float)

        # Cardiovascular reserve & workload interactions
        predicted_max_hr = np.maximum(220.0 - df['Age'], 1.0)
        df['HeartRateReserve'] = predicted_max_hr - df['MaxHR']
        df['MaxHRRatio'] = df['MaxHR'] / predicted_max_hr
        df['OldpeakAbs'] = np.abs(df['Oldpeak'])
        df['AgeOldpeak'] = df['Age'] * np.maximum(df['Oldpeak'], 0.0)
        return df


def load_data(filepath="data/heart.csv"):
    """
    Loads raw CSV data and normalizes physiologically invalid 0s to NaN.
    """
    df = pd.read_csv(filepath)
    df['RestingBP'] = df['RestingBP'].replace(0, np.nan)
    df['Cholesterol'] = df['Cholesterol'].replace(0, np.nan)
    return df


def get_preprocessor():
    """
    Creates the ColumnTransformer preprocessing pipeline with KNN imputation,
    standard scaling, and one-hot categorical encoding.
    """
    num_pipeline = Pipeline(steps=[
        ('imputer', KNNImputer(n_neighbors=5, weights='distance')),
        ('scaler', StandardScaler())
    ])

    cat_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', num_pipeline, ENGINEERED_NUM_COLS),
        ('cat', cat_pipeline, CAT_COLS)
    ])

    return preprocessor, ENGINEERED_NUM_COLS, CAT_COLS


def prepare_data(filepath="data/heart.csv", test_size=0.2, random_state=42):
    """
    Loads data, splits into stratified Train and Test sets, and returns splits.
    """
    df = load_data(filepath)
    X = df.drop(columns=['HeartDisease'])
    y = df['HeartDisease']

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = prepare_data()
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape:  {X_test.shape}")
    print(f"y_train class distribution: {y_train.value_counts().to_dict()}")
    print(f"y_test class distribution:  {y_test.value_counts().to_dict()}")
