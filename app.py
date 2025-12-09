import numpy as np
from flask import Flask, request, render_template
import joblib

app = Flask(__name__)

# Load the trained model
model = joblib.load('student_performance_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get data from form (Order: studytime, failures, absences, G1)
    # We removed G2 because your dataset doesn't have it
    features = [float(x) for x in request.form.values()]
    
    final_features = [np.array(features)]
    prediction = model.predict(final_features)
    
    output = round(prediction[0], 2)

    return render_template('index.html', prediction_text=f'Predicted Final Grade (G3): {output}')

if __name__ == "__main__":
    app.run(debug=True)