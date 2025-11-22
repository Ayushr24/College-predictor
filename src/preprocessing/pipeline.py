import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib
import os

def load_data(filepath):
    return pd.read_csv(filepath)

def preprocess_data(df):
    # Define columns
    numeric_features = ['GPA', 'SAT', 'ACT', 'AP_Courses', 'LeadershipRoles', 
                        'VolunteeringHours', 'ClubMemberships', 'EssayLength', 
                        'EssaySentiment', 'RecommendationStrength', 'NumRecommendations',
                        'GPA_SAT_Ratio', 'Total_Extracurriculars']
    
    categorical_features = ['Gender', 'Ethnicity', 'SocioeconomicStatus', 'FirstGeneration', 'SportsParticipation']
    
    # Preprocessing pipelines
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    return preprocessor

def process_and_save(input_path, output_dir):
    df = load_data(input_path)
    
    # Feature Engineering
    df['GPA_SAT_Ratio'] = df['GPA'] / df['SAT']
    df['Total_Extracurriculars'] = df['LeadershipRoles'] + df['ClubMemberships'] + df['SportsParticipation']

    X = df.drop(['AdmissionProbability', 'Admitted'], axis=1)
    y_prob = df['AdmissionProbability']
    y_class = df['Admitted']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y_class, test_size=0.2, random_state=42, stratify=y_class)
    
    # Fit preprocessor
    preprocessor = preprocess_data(df)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Save artifacts
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    joblib.dump(preprocessor, os.path.join(output_dir, 'preprocessor.joblib'))
    np.save(os.path.join(output_dir, 'X_train.npy'), X_train_processed)
    np.save(os.path.join(output_dir, 'X_test.npy'), X_test_processed)
    np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(output_dir, 'y_test.npy'), y_test)
    
    print("Preprocessing complete. Artifacts saved.")

if __name__ == "__main__":
    process_and_save('d:/xtreme/data/university_admission_data.csv', 'd:/xtreme/data/processed')
