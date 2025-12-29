import pandas as pd
import numpy as np
import os

# Create sample student performance data
def create_sample_data():
    np.random.seed(42)
    
    # Number of samples
    n = 400
    
    # Generate random data for each feature
    data = {
        'school': np.random.choice(['GP', 'MS'], size=n, p=[0.8, 0.2]),
        'sex': np.random.choice(['F', 'M'], size=n, p=[0.5, 0.5]),
        'age': np.random.randint(15, 23, size=n),
        'address': np.random.choice(['U', 'R'], size=n, p=[0.7, 0.3]),
        'famsize': np.random.choice(['LE3', 'GT3'], size=n, p=[0.6, 0.4]),
        'Pstatus': np.random.choice(['T', 'A'], size=n, p=[0.9, 0.1]),
        'Medu': np.random.randint(0, 5, size=n),  # Mother's education (0-4)
        'Fedu': np.random.randint(0, 5, size=n),  # Father's education (0-4)
        'Mjob': np.random.choice(['teacher', 'health', 'services', 'at_home', 'other'], 
                               size=n, p=[0.1, 0.15, 0.2, 0.25, 0.3]),
        'Fjob': np.random.choice(['teacher', 'health', 'services', 'at_home', 'other'], 
                               size=n, p=[0.1, 0.1, 0.3, 0.2, 0.3]),
        'reason': np.random.choice(['home', 'reputation', 'course', 'other'], 
                                 size=n, p=[0.2, 0.3, 0.3, 0.2]),
        'guardian': np.random.choice(['mother', 'father', 'other'], 
                                   size=n, p=[0.6, 0.3, 0.1]),
        'traveltime': np.random.randint(1, 5, size=n),  # 1-4
        'studytime': np.random.randint(1, 5, size=n),   # 1-4
        'failures': np.random.randint(0, 4, size=n),    # 0-3
        'schoolsup': np.random.choice(['yes', 'no'], size=n, p=[0.3, 0.7]),
        'famsup': np.random.choice(['yes', 'no'], size=n, p=[0.6, 0.4]),
        'paid': np.random.choice(['yes', 'no'], size=n, p=[0.4, 0.6]),
        'activities': np.random.choice(['yes', 'no'], size=n, p=[0.6, 0.4]),
        'nursery': np.random.choice(['yes', 'no'], size=n, p=[0.7, 0.3]),
        'higher': np.random.choice(['yes', 'no'], size=n, p=[0.8, 0.2]),
        'internet': np.random.choice(['yes', 'no'], size=n, p=[0.8, 0.2]),
        'romantic': np.random.choice(['yes', 'no'], size=n, p=[0.3, 0.7]),
        'famrel': np.random.randint(1, 6, size=n),  # 1-5
        'freetime': np.random.randint(1, 6, size=n),  # 1-5
        'goout': np.random.randint(1, 6, size=n),  # 1-5
        'Dalc': np.random.randint(1, 6, size=n),  # 1-5
        'Walc': np.random.randint(1, 6, size=n),  # 1-5
        'health': np.random.randint(1, 6, size=n),  # 1-5
        'absences': np.random.randint(0, 94, size=n),  # 0-93
        'G1': np.random.randint(0, 21, size=n),  # 0-20
        'G2': np.random.randint(0, 21, size=n),  # 0-20
    }
    
    # Calculate G3 (final grade) with some correlation to G1 and G2
    data['G3'] = np.clip(
        (data['G1'] * 0.4 + data['G2'] * 0.5 + 
         np.random.normal(0, 2, size=n) +  # Some noise
         data['studytime'] * 0.5 +  # More study time helps
         data['failures'] * -2 +  # More failures hurt
         np.where(data['internet'] == 'yes', 0.5, 0) +  # Internet helps
         np.where(data['higher'] == 'yes', 1, -1)  # Higher education goal helps
        ).astype(int),
        0, 20  # Clamp between 0-20
    )
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Save to CSV
    filepath = os.path.join('uploads', 'student-mat.csv')
    df.to_csv(filepath, index=False)
    print(f"Sample dataset created at {filepath}")
    print(f"Dataset shape: {df.shape}")
    
    return df

if __name__ == "__main__":
    create_sample_data()
