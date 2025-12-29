import numpy as np
import pandas as pd
from flask import Flask, request, render_template, jsonify, flash, redirect, url_for
import joblib
import json
import os
import subprocess
import sys
import threading
from flask import send_from_directory
from datetime import datetime

# Global variables for model training
model = None
training_in_progress = False
training_output = []

# Try to load the model if it exists
try:
    model = joblib.load('student_performance_model.pkl')
    print("Model loaded successfully!")
except (FileNotFoundError, EOFError) as e:
    print(f"No existing model found: {e}")
    model = None

app = Flask(__name__)

def train_model_async():
    """Run the model training in a separate process"""
    global training_in_progress, training_output, model
    training_in_progress = True
    training_output = []
    
    try:
        # Run model_train.py as a subprocess
        result = subprocess.run(
            [sys.executable, 'model_train.py'],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(os.path.abspath(__file__))
        )
        
        if result.returncode == 0:
            training_output.append("Training completed successfully!")
            # Reload the model after training
            model = joblib.load('student_performance_model.pkl')
        else:
            training_output.append(f"Error during training: {result.stderr}")
            
    except Exception as e:
        training_output.append(f"Exception during training: {str(e)}")
    finally:
        training_in_progress = False

@app.route('/')
def home():
    model_exists = os.path.exists('student_performance_model.pkl')
    return render_template('index.html', model_exists=model_exists)

# Add this new route
@app.route('/model_dashboard')
def model_dashboard():
    try:
        # Load model metrics
        metrics_path = os.path.join('models', 'model_metrics.json')
        if not os.path.exists(metrics_path):
            return "Model metrics not found. Please train the model first.", 404
            
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
        
        # Get feature importance image
        feature_importance_img = 'feature_importance.png' if os.path.exists('reports/figures/feature_importance.png') else None
        
        # Get model comparison image
        model_comparison_img = 'model_comparison.png' if os.path.exists('reports/figures/model_comparison.png') else None
        
        return render_template(
            'model_dashboard.html',
            metrics=metrics,
            feature_importance_img=feature_importance_img,
            model_comparison_img=model_comparison_img,
            now=datetime.now()
        )
    except Exception as e:
        return f"An error occurred: {str(e)}", 500

# Add this to serve static files from the reports directory
@app.route('/reports/figures/<path:filename>')
def serve_figure(filename):
    return send_from_directory('reports/figures', filename)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. Capture all form data into a dictionary 
        input_data = {
            'age': int(request.form.get('age')),
            'Medu': int(request.form.get('Medu')),
            'Fedu': int(request.form.get('Fedu')),
            'traveltime': int(request.form.get('traveltime')),
            'studytime': int(request.form.get('studytime')),
            'failures': int(request.form.get('failures')),
            'absences': int(request.form.get('absences')),
            'G1': int(request.form.get('G1')),
            'Mjob': request.form.get('Mjob'),
            'Fjob': request.form.get('Fjob'),
            'internet': request.form.get('internet'),
            'higher': request.form.get('higher'),
            'romantic': request.form.get('romantic')
        }
        
        # 2. Convert to DataFrame (Pipeline requires this for ColumnTransformer)
        all_features = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures', 'absences', 'G1', 
                'Mjob', 'Fjob', 'internet', 'higher', 'romantic']
        input_df = pd.DataFrame([input_data])
        input_df = input_df[all_features] # Reorder columns to match training
        prediction = model.predict(input_df)
        
        # 3. Predict
        prediction = model.predict(input_df)
        output = round(prediction[0], 2)

        return render_template('index.html', prediction_text=f'Predicted Final Grade (G3): {output}')
    
    except Exception as e:
        return render_template('index.html', prediction_text=f"Error in prediction: {str(e)}")

@app.route('/train', methods=['POST'])
def train_model():
    """Endpoint to start model training"""
    global training_in_progress
    
    if training_in_progress:
        return jsonify({
            'status': 'error',
            'message': 'Training is already in progress.'
        }), 400
    
    # Check if dataset exists
    if not os.path.exists('uploads/student-mat.csv'):
        return jsonify({
            'status': 'error',
            'message': 'Dataset not found. Please upload the student-mat.csv file first.'
        }), 400
    
    # Start training in a separate thread
    thread = threading.Thread(target=train_model_async)
    thread.daemon = True
    thread.start()
    
    return jsonify({
        'status': 'success',
        'message': 'Model training started.'
    })

@app.route('/training_status')
def get_training_status():
    """Endpoint to check training status"""
    return jsonify({
        'in_progress': training_in_progress,
        'output': '\n'.join(training_output)
    })

@app.route('/check_model')
def check_model():
    """Endpoint to check if model exists"""
    return jsonify({
        'exists': os.path.exists('student_performance_model.pkl')
    })

if __name__ == "__main__":
    # Create necessary directories if they don't exist
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports/figures', exist_ok=True)
    os.makedirs('uploads', exist_ok=True)
    
    # Try to load the model if it exists
    if os.path.exists('student_performance_model.pkl'):
        try:
            model = joblib.load('student_performance_model.pkl')
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            model = None
    
    app.run(debug=True)