from flask import Flask, render_template, jsonify, request
import pickle
import os
import json
import numpy as np
import pandas as pd
import gzip

# Define paths relative to this file (api/index.py -> parent folder is root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
template_dir = os.path.join(BASE_DIR, 'templates')

app = Flask(__name__, template_folder=template_dir)

# Global variables for model and metadata
model_data = None
model = None
encoders = None
medians = None
modes = None
feature_names = None
num_cols = None
cat_cols = None

# Load model data
def load_model():
    global model_data, model, encoders, medians, modes, feature_names, num_cols, cat_cols
    model_file = os.path.join(BASE_DIR, 'model_data.pkl.gz')
    
    if os.path.exists(model_file):
        try:
            with gzip.open(model_file, 'rb') as f:
                model_data = pickle.load(f)
            model = model_data['model']
            encoders = model_data['encoders']
            medians = model_data['medians']
            modes = model_data['modes']
            feature_names = model_data['feature_names']
            num_cols = model_data['num_cols']
            cat_cols = model_data['cat_cols']
            print("Model loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    else:
        print(f"Warning: '{model_file}' not found.")
        return False

# Load model at startup
load_model()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/categories', methods=['GET'])
def get_categories():
    categories_file = os.path.join(BASE_DIR, 'categories.json')
    if os.path.exists(categories_file):
        try:
            with open(categories_file, 'r', encoding='utf-8') as f:
                categories = json.load(f)
            return jsonify(categories)
        except Exception as e:
            return jsonify({"error": f"Failed to load categories: {str(e)}"}), 500
    else:
        return jsonify({"error": "Categories metadata file not found. Run training script first."}), 404

@app.route('/predict', methods=['POST'])
def predict():
    global model, encoders, medians, modes, feature_names
    
    # Reload model if it failed to load at startup
    if model is None:
        if not load_model():
            return jsonify({"error": "Model file not found or failed to load. Please train the model first."}), 500

    try:
        raw_input = request.json
        if not raw_input:
            return jsonify({"error": "No input data provided"}), 400
            
        processed_input = {}
        
        # Process numerical columns
        for col in num_cols:
            val = raw_input.get(col)
            if val is None or val == '':
                processed_input[col] = medians[col]
            else:
                try:
                    processed_input[col] = float(val)
                except ValueError:
                    processed_input[col] = medians[col]
                    
        # Process categorical columns
        for col in cat_cols:
            val = raw_input.get(col)
            if val is None or val == '':
                val = modes[col]
            
            val = str(val).strip()
            
            # Encode category
            try:
                encoded_val = encoders[col].transform([val])[0]
                processed_input[col] = int(encoded_val)
            except ValueError:
                # If category is unseen, default to the mode category
                try:
                    encoded_val = encoders[col].transform([modes[col]])[0]
                    processed_input[col] = int(encoded_val)
                except Exception:
                    processed_input[col] = 0  # Fallback to index 0

        # Convert to DataFrame with correct column order
        input_df = pd.DataFrame([processed_input])
        input_df = input_df[feature_names]
        
        # Predict price
        prediction = model.predict(input_df)[0]
        predicted_price = round(float(prediction), 2)
        
        return jsonify({
            "status": "success",
            "prediction": predicted_price,
            "unit": "Tỷ VNĐ"
        })
        
    except Exception as e:
        return jsonify({"error": f"Prediction error: {str(e)}"}), 500

if __name__ == '__main__':
    # Running Flask app on port 5000
    app.run(debug=True, host='0.0.0.0', port=5000)
