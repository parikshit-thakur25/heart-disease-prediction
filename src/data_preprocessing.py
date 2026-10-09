import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def load_data(filepath="data/heart.csv"):
    """
    Loads raw CSV data and replaces physiological invalid 0s with NaN for imputation.
    """
    df = pd.read_csv(filepath)
    
    # RestingBP and Cholesterol of 0 are physiologically impossible and represent missing records
    df['RestingBP'] = df['RestingBP'].replace(0, np.nan)
    df['Cholesterol'] = df['Cholesterol'].replace(0, np.nan)
    
    return df

def get_preprocessor():
    """
    Creates a scikit-learn ColumnTransformer preprocessing pipeline.
    Prevents data leakage by ensuring imputation and scaling are fit only on training data.
    """
    num_cols = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
    cat_cols = ['Sex', 'ChestPainType', 'FastingBS', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
    
    # Pipeline for numerical features: Median Imputation -> Standard Scaling
    num_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Pipeline for categorical features: Most Frequent Imputation -> One-Hot Encoding
    cat_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
    ])
    
    # Combine feature transformers
    preprocessor = ColumnTransformer(transformers=[
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ])
    
    return preprocessor, num_cols, cat_cols

def prepare_data(filepath="data/heart.csv", test_size=0.2, random_state=42):
    """
    Loads data, splits into Train and Test sets with stratification, and returns split datasets.
    """
    df = load_data(filepath)
    
    X = df.drop(columns=['HeartDisease'])
    y = df['HeartDisease']
    
    # Stratified Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = prepare_data()
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape:  {X_test.shape}")
    print(f"y_train class distribution: {y_train.value_counts().to_dict()}")
    print(f"y_test class distribution:  {y_test.value_counts().to_dict()}")
