import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import os

def load_and_prepare_data():
    """Load and prepare the student performance dataset."""
    print("Loading and preparing data...")
    data = pd.read_csv('student-mat.csv', sep=',')
    
    # Select features
    numeric_features = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures', 'absences', 'G1']
    categorical_features = ['Mjob', 'Fjob', 'internet', 'higher', 'romantic']
    all_features = numeric_features + categorical_features
    
    X = data[all_features]
    y = data['G3']
    
    return X, y, numeric_features, categorical_features

def create_preprocessor(numeric_features, categorical_features):
    """Create preprocessing pipeline."""
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    return preprocessor

def get_models():
    """Define models to compare with their parameter grids for tuning."""
    models = {
        'Linear Regression': {
            'model': LinearRegression(),
            'params': {}
        },
        'Ridge': {
            'model': Ridge(),
            'params': {
                'model__alpha': [0.1, 1.0, 10.0]
            }
        },
        'Decision Tree': {
            'model': DecisionTreeRegressor(random_state=42),
            'params': {
                'model__max_depth': [None, 5, 10, 20],
                'model__min_samples_split': [2, 5, 10]
            }
        },
        'Random Forest': {
            'model': RandomForestRegressor(random_state=42, n_jobs=-1),
            'params': {
                'model__n_estimators': [100, 200],
                'model__max_depth': [None, 10, 20],
                'model__min_samples_split': [2, 5],
                'model__max_features': ['sqrt', 'log2']
            }
        },
        'Gradient Boosting': {
            'model': GradientBoostingRegressor(random_state=42),
            'params': {
                'model__n_estimators': [100],
                'model__learning_rate': [0.05, 0.1],
                'model__max_depth': [3, 5]
            }
        },
        'Support Vector Machine': {
            'model': SVR(),
            'params': {
                'model__C': [0.1, 1, 10],
                'model__kernel': ['linear', 'rbf']
            }
        }
    }
    return models

def tune_and_evaluate_model(pipeline, X, y, param_grid, cv=5):
    """Tune hyperparameters and evaluate model performance."""
    # Perform grid search with cross-validation
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring='r2',
        n_jobs=-1,
        verbose=1
    )
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Fit the grid search
    print(f"  Tuning hyperparameters...")
    grid_search.fit(X_train, y_train)
    
    # Get best model and predictions
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    
    # Calculate metrics
    cv_scores = cross_val_score(best_model, X, y, cv=cv, scoring='r2')
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    return {
        'model': best_model,
        'cv_r2_mean': cv_scores.mean(),
        'cv_r2_std': cv_scores.std(),
        'test_mae': mae,
        'test_rmse': rmse,
        'test_r2': r2,
        'best_params': grid_search.best_params_
    }

def evaluate_models(X, y, models_dict, preprocessor, cv=5):
    """Evaluate models using cross-validation and hyperparameter tuning."""
    results = {}
    
    for name, model_info in models_dict.items():
        print(f"\nEvaluating {name}...")
        
        # Create pipeline
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', model_info['model'])
        ])
        
        # Get parameter grid with proper prefix
        param_grid = {}
        for param, values in model_info['params'].items():
            param_grid[f'model__{param.split("__")[-1]}'] = values
        
        # Skip tuning if no parameters to tune
        if not param_grid:
            print("  No hyperparameters to tune, using default parameters.")
            # Evaluate with default parameters
            cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring='r2')
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            
            results[name] = {
                'model': pipeline,
                'cv_r2_mean': cv_scores.mean(),
                'cv_r2_std': cv_scores.std(),
                'test_mae': mean_absolute_error(y_test, y_pred),
                'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
                'test_r2': r2_score(y_test, y_pred),
                'best_params': {}
            }
        else:
            # Tune and evaluate with hyperparameter optimization
            model_results = tune_and_evaluate_model(
                pipeline, X, y, param_grid, cv
            )
            results[name] = model_results
        
        # Print results
        print(f"  Best Parameters: {results[name].get('best_params', {})}")
        print(f"  CV R²: {results[name]['cv_r2_mean']:.4f} (±{results[name]['cv_r2_std']:.4f})")
        print(f"  Test MAE: {results[name]['test_mae']:.4f}, "
              f"RMSE: {results[name]['test_rmse']:.4f}, "
              f"R²: {results[name]['test_r2']:.4f}")
    
    return results

def analyze_feature_importance(model, preprocessor, numeric_features, categorical_features):
    """Analyze and plot feature importance for the best model."""
    # Get feature names after preprocessing
    numeric_feature_names = numeric_features
    categorical_feature_names = []
    
    # Get categorical feature names after one-hot encoding
    if 'cat' in model.named_steps['preprocessor'].named_transformers_:
        ohe = model.named_steps['preprocessor'].named_transformers_['cat']
        if hasattr(ohe, 'get_feature_names_out'):
            categorical_feature_names = list(ohe.get_feature_names_out(categorical_features))
    
    # Combine all feature names
    all_feature_names = numeric_feature_names + categorical_feature_names
    
    # Get feature importances if available
    if hasattr(model.named_steps['model'], 'feature_importances_'):
        importances = model.named_steps['model'].feature_importances_
        
        # Create a DataFrame for visualization
        feature_importance = pd.DataFrame({
            'feature': all_feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        # Plot feature importance
        plt.figure(figsize=(12, 8))
        sns.barplot(x='importance', y='feature', data=feature_importance.head(15))
        plt.title('Top 15 Most Important Features')
        plt.tight_layout()
        
        # Save the plot
        os.makedirs('reports/figures', exist_ok=True)
        plot_path = 'reports/figures/feature_importance.png'
        plt.savefig(plot_path)
        plt.close()
        
        # Save feature importance to CSV
        feature_importance.to_csv('reports/feature_importance.csv', index=False)
        
        print(f"\nFeature importance analysis saved to {plot_path} and reports/feature_importance.csv")
        
        return feature_importance
    else:
        print("\nFeature importance not available for this model type.")
        return None

def save_best_model(results, preprocessor, numeric_features, categorical_features, filename='student_performance_model.pkl'):
    """Save the best model based on test R² score and analyze feature importance."""
    best_model_name = max(results.items(), key=lambda x: x[1]['test_r2'])[0]
    best_model = results[best_model_name]['model']
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Save the model
    model_path = os.path.join('models', filename)
    joblib.dump(best_model, model_path)
    print(f"\nBest model ({best_model_name}) saved to {model_path}")
    
    # Analyze feature importance for the best model
    print("\nAnalyzing feature importance...")
    feature_importance = analyze_feature_importance(
        best_model, preprocessor, numeric_features, categorical_features
    )
    
    # Save model metrics
    metrics = {
        'best_model': best_model_name,
        'best_params': results[best_model_name].get('best_params', {}),
        'metrics': {k: {mk: mv for mk, mv in v.items() if mk != 'model'} 
                   for k, v in results.items()}
    }
    
    if feature_importance is not None:
        metrics['top_features'] = feature_importance.head(10).to_dict('records')
    
    metrics_path = os.path.join('models', 'model_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    return best_model_name, model_path

def plot_model_comparison(results):
    """Create a bar plot comparing model performance."""
    # Prepare data for plotting
    models = list(results.keys())
    r2_scores = [results[m]['test_r2'] for m in models]
    
    # Create figure
    plt.figure(figsize=(12, 6))
    sns.barplot(x=models, y=r2_scores)
    plt.title('Model Comparison (R² Score)')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1)
    plt.tight_layout()
    
    # Save the plot
    os.makedirs('reports/figures', exist_ok=True)
    plot_path = 'reports/figures/model_comparison.png'
    plt.savefig(plot_path)
    plt.close()
    
    print(f"\nModel comparison plot saved to {plot_path}")

def main():
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports/figures', exist_ok=True)
    
    print("Starting model training and evaluation...")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Load and prepare data
    X, y, numeric_features, categorical_features = load_and_prepare_data()
    
    # Create preprocessor
    preprocessor = create_preprocessor(numeric_features, categorical_features)
    
    # Get models to evaluate with their parameter grids
    models_dict = get_models()
    
    # Evaluate models with hyperparameter tuning
    print("\nEvaluating models with hyperparameter tuning...")
    results = evaluate_models(X, y, models_dict, preprocessor, cv=5)
    
    # Save the best model and analyze feature importance
    print("\nSaving the best model and analyzing feature importance...")
    best_model_name, model_path = save_best_model(
        results, preprocessor, numeric_features, categorical_features
    )
    
    # Create comparison plot
    print("\nGenerating model comparison plot...")
    plot_model_comparison(results)
    
    print("\nModel training and evaluation completed successfully!")
    print(f"Best model: {best_model_name}")
    print(f"Model saved to: {model_path}")

if __name__ == "__main__":
    main()