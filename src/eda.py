import pandas as pd
import numpy as np

def run_eda(csv_path="data/heart.csv"):
    df = pd.read_csv(csv_path)
    
    print("==================================================")
    print("      HEART DISEASE DATASET EDA SUMMARY           ")
    print("==================================================")
    print(f"Shape of Dataset: {df.shape[0]} rows x {df.shape[1]} columns\n")
    
    print("--- FIRST 5 ROWS ---")
    print(df.head(), "\n")
    
    print("--- DATA TYPES & NON-NULL COUNTS ---")
    print(df.info(), "\n")
    
    print("--- MISSING / ZERO VALUES CHECK ---")
    missing_real = df.isnull().sum()
    zero_bp = (df['RestingBP'] == 0).sum()
    zero_chol = (df['Cholesterol'] == 0).sum()
    print("Explicit NULL values:", missing_real.to_dict())
    print(f"Implicit Missing (RestingBP == 0): {zero_bp}")
    print(f"Implicit Missing (Cholesterol == 0): {zero_chol}\n")
    
    print("--- SUMMARY STATISTICS (NUMERICAL) ---")
    print(df.describe().T, "\n")
    
    print("--- CATEGORICAL COLUMNS VALUE COUNTS ---")
    cat_cols = ['Sex', 'ChestPainType', 'FastingBS', 'RestingECG', 'ExerciseAngina', 'ST_Slope', 'HeartDisease']
    for col in cat_cols:
        print(f"\nValue counts for '{col}':")
        print(df[col].value_counts(normalize=True).round(4) * 100)
    
    print("\n==================================================")

if __name__ == "__main__":
    run_eda()
