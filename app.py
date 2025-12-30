import numpy as np
import pandas as pd
from flask import Flask, request, render_template, jsonify, flash, redirect, url_for
import joblib
import json
import os
import subprocess
import sys
import threading
from flask import send_from_directory, send_file

from datetime import datetime

# Global variables for model training
model = None
training_in_progress = False
training_output = []

# Try to load the model if it exists
try:
    model = joblib.load(os.path.join('models', 'student_performance_model.pkl'))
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
            # Reload model after training
            model = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'student_performance_model.pkl'))
        else:
            training_output.append(f"Error during training: {result.stderr}")
            
    except Exception as e:
        training_output.append(f"Exception during training: {str(e)}")
    finally:
        training_in_progress = False

@app.route('/')
def home():
    model_exists = os.path.exists(os.path.join('models', 'student_performance_model.pkl'))

    metrics = None
    feature_importance_img = None
    model_comparison_img = None

    metrics_path = os.path.join('models', 'model_metrics.json')
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)

            if os.path.exists('reports/figures/feature_importance.png'):
                feature_importance_img = 'feature_importance.png'

            if os.path.exists('reports/figures/model_comparison.png'):
                model_comparison_img = 'model_comparison.png'
        except Exception:
            metrics = None

    return render_template(
        'index.html',
        model_exists=model_exists,
        metrics=metrics,
        feature_importance_img=feature_importance_img,
        model_comparison_img=model_comparison_img
    )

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

@app.route('/reports/figures/<path:filename>')
def serve_figure(filename):
    return send_from_directory('reports/figures', filename)

@app.route('/predict_page')
def predict_page():
    model_exists = os.path.exists(os.path.join('models', 'student_performance_model.pkl'))
    return render_template('predict.html', prediction_text=None, model_exists=model_exists)

@app.route('/predict', methods=['POST'])
def predict():
    try:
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

        all_features = [
            'age', 'Medu', 'Fedu', 'traveltime', 'studytime',
            'failures', 'absences', 'G1', 'Mjob', 'Fjob',
            'internet', 'higher', 'romantic'
        ]
        input_df = pd.DataFrame([input_data])
        input_df = input_df[all_features]

        prediction = model.predict(input_df)
        output = round(prediction[0], 2)

        model_exists = os.path.exists(os.path.join('models', 'student_performance_model.pkl'))
        return render_template('predict.html', prediction_text=f'Predicted Final Grade (G3): {output}', model_exists=model_exists)

    except Exception as e:
        model_exists = os.path.exists(os.path.join('models', 'student_performance_model.pkl'))
        return render_template('predict.html', prediction_text=f"Error in prediction: {str(e)}", model_exists=model_exists)

@app.route('/train_page')
def train_page():
    model_exists = os.path.exists(os.path.join('models', 'student_performance_model.pkl'))
    return render_template('train.html', model_exists=model_exists)

@app.route('/table_records', methods=['GET', 'POST'])
def table_records():
    csv_path = os.path.join('uploads', 'student-mat.csv')
    if not os.path.exists(csv_path):
        return "Dataset not found. Please upload the student-mat.csv file first.", 404

    df = pd.read_csv(csv_path)

    # Handle export before filtering
    if request.method == 'GET' and request.args.get('export') == '1':
        return send_file(csv_path, as_attachment=True, download_name='student-mat.csv')

    if request.method == 'POST':
        action = request.form.get('action')

        if action == 'add':
            new_row = {}
            for col in df.columns:
                new_row[col] = request.form.get(col)
            df.loc[len(df)] = new_row
            df.to_csv(csv_path, index=False)
            return redirect(url_for('table_records'))

        if action == 'delete':
            try:
                row_index = int(request.form.get('row_index'))
            except (TypeError, ValueError):
                return redirect(url_for('table_records'))

            if 0 <= row_index < len(df):
                df = df.drop(df.index[row_index])
                df.to_csv(csv_path, index=False)
            return redirect(url_for('table_records'))

        if action == 'edit':
            try:
                row_index = int(request.form.get('row_index'))
            except (TypeError, ValueError):
                return redirect(url_for('table_records'))

            if 0 <= row_index < len(df):
                for col in df.columns:
                    df.at[df.index[row_index], col] = request.form.get(col)
                df.to_csv(csv_path, index=False)
            return redirect(url_for('table_records'))

        if action == 'import':
            file = request.files.get('file')
            if file and file.filename.lower().endswith('.csv'):
                file.save(csv_path)
            return redirect(url_for('table_records'))

    query = request.args.get('q', '').strip()
    column = request.args.get('column', '').strip()
    edit_index = request.args.get('edit')
    edit_row = None

    filtered_df = df
    if query:
        if column and column in df.columns:
            mask = df[column].astype(str).str.contains(query, case=False, na=False)
            filtered_df = df[mask]
        else:
            mask = df.apply(lambda row: row.astype(str).str.contains(query, case=False, na=False).any(), axis=1)
            filtered_df = df[mask]

    if edit_index is not None:
        try:
            ei = int(edit_index)
            if 0 <= ei < len(df):
                edit_row = df.iloc[ei].to_dict()
        except (TypeError, ValueError):
            edit_row = None

    preview_limit = 100
    preview_df = filtered_df.head(preview_limit)

    rows = list(enumerate(preview_df.to_dict(orient='records')))
    columns = list(preview_df.columns)

    return render_template(
        'table_records.html',
        columns=columns,
        rows=rows,
        query=query,
        selected_column=column,
        edit_index=edit_index,
        edit_row=edit_row
    )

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
        'exists': os.path.exists(os.path.join('models', 'student_performance_model.pkl'))
    })

@app.route('/top_models')
def top_models():
    metrics_path = os.path.join('models', 'model_metrics.json')
    if not os.path.exists(metrics_path):
        return jsonify({
            'status': 'error',
            'message': 'Model metrics not found. Please train the model first.'
        }), 404

    with open(metrics_path, 'r') as f:
        metrics = json.load(f)

    models_dict = metrics.get('metrics', {})
    items = []
    for name, m in models_dict.items():
        items.append({
            'name': name,
            'test_r2': m.get('test_r2'),
            'test_mae': m.get('test_mae'),
            'test_rmse': m.get('test_rmse')
        })

    items_sorted = sorted(
        items,
        key=lambda x: (x['test_r2'] is not None, x['test_r2']),
        reverse=True
    )
    top = items_sorted[:5]

    best_name = metrics.get('best_model')
    best_details = models_dict.get(best_name, {}) if best_name else {}

    return jsonify({
        'best_model': best_name,
        'best_model_details': best_details,
        'models': top
    })

if __name__ == "__main__":
    # Create necessary directories if they don't exist
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports/figures', exist_ok=True)
    os.makedirs('uploads', exist_ok=True)
    
    # Try to load model if it exists
    if os.path.exists(os.path.join('models', 'student_performance_model.pkl')):
        try:
            model = joblib.load(os.path.join('models', 'student_performance_model.pkl'))
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            model = None
    
    app.run(debug=True)