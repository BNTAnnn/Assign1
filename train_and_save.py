import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import pickle
import json
import os

def main():
    print("=== Training and Saving Model ===")
    dataset_path = 'vietnam_housing_dataset.csv'
    
    if not os.path.exists(dataset_path):
        print(f"Error: {dataset_path} not found in workspace.")
        return
        
    print(f"Loading dataset: {dataset_path}...")
    df = pd.read_csv(dataset_path)
    print(f"Loaded {df.shape[0]} observations, {df.shape[1]} columns.")
    
    # 1. Preprocessing: Extract City from Address
    print("Extracting City from Address...")
    df['City'] = df['Address'].apply(
        lambda x: str(x).split(',')[-1].strip() if pd.notnull(x) else 'Unknown'
    )
    df.drop('Address', axis=1, inplace=True)
    
    # 2. Define columns
    num_cols = ['Area', 'Frontage', 'Access Road', 'Floors', 'Bedrooms', 'Bathrooms']
    cat_cols = ['House direction', 'Balcony direction', 'Legal status', 'Furniture state', 'City']
    target_col = 'Price'
    
    # Calculate and store medians & modes for future input imputation
    medians = {}
    modes = {}
    categories = {}
    
    print("Imputing missing values...")
    for col in num_cols:
        median_val = float(df[col].median())
        df[col] = df[col].fillna(median_val)
        medians[col] = median_val
        
    for col in cat_cols:
        # Fill missing values before mode to ensure consistent categories
        df[col] = df[col].fillna("Unknown")
        mode_val = str(df[col].mode()[0])
        modes[col] = mode_val
        
        # Get unique values for frontend dropdown select lists
        unique_vals = sorted(list(df[col].unique()))
        categories[col] = unique_vals
        
    # 3. Label Encoding
    print("Label Encoding categorical columns...")
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        
    # 4. Prepare features and target
    X = df[num_cols + cat_cols]
    y = df[target_col]
    
    # 5. Train Random Forest Model (matching the best notebook configurations)
    print("Training Random Forest Regressor (n_estimators=100)...")
    model_rf = RandomForestRegressor(n_estimators=100, random_state=42)
    model_rf.fit(X, y)
    print("Model training complete.")
    
    # 6. Save model and metadata to model_data.pkl
    model_data = {
        'model': model_rf,
        'encoders': label_encoders,
        'medians': medians,
        'modes': modes,
        'feature_names': list(X.columns),
        'num_cols': num_cols,
        'cat_cols': cat_cols
    }
    
    import gzip
    os.makedirs('api', exist_ok=True)
    model_file = os.path.join('api', 'model_data.pkl.gz')
    with gzip.open(model_file, 'wb') as f:
        pickle.dump(model_data, f)
    print(f"Saved compressed model and metadata to '{model_file}'.")
    
    # Save categories JSON for frontend consumption
    categories_file = os.path.join('api', 'categories.json')
    with open(categories_file, 'w', encoding='utf-8') as f:
        json.dump(categories, f, ensure_ascii=False, indent=4)
    print(f"Saved frontend category options to '{categories_file}'.")
    
    print("All tasks completed successfully!")

if __name__ == '__main__':
    main()
