import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# 1. LOAD YOUR REAL DATA
# We use sep=',' because your file is comma-separated
data = pd.read_csv('student-mat.csv', sep=',')

print("Dataset Preview:")
print(data.head())

# 2. PREPARE FEATURES (X) AND TARGET (y)
# Note: Your file does not have 'G2', so we removed it from the features list.
features = ['studytime', 'failures', 'absences', 'G1']
X = data[features]
y = data['G3']

# Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. COMPARE ALGORITHMS
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
}

best_model = None
best_score = -float("inf") 
results = {}

print("\n--- Model Comparison Results ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    score = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    
    results[name] = score
    print(f"{name}: R2 Score = {score:.4f} (Error: {mae:.2f})")
    
    if score > best_score:
        best_score = score
        best_model = model

print(f"\nWinner: {best_model} with score {best_score:.4f}")

# 4. SAVE THE BEST MODEL
joblib.dump(best_model, 'student_performance_model.pkl')
print("Model saved as 'student_performance_model.pkl'")