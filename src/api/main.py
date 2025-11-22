from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib
import numpy as np
import os

app = FastAPI(title="University Admission Predictor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Load artifacts
MODEL_DIR = 'd:/xtreme/models'
DATA_DIR = 'd:/xtreme/data/processed'

try:
    model = joblib.load(os.path.join(MODEL_DIR, 'best_model.joblib'))
    preprocessor = joblib.load(os.path.join(DATA_DIR, 'preprocessor.joblib'))
    print("Model and preprocessor loaded successfully.")
except Exception as e:
    print(f"Error loading artifacts: {e}")
    model = None
    preprocessor = None

class StudentProfile(BaseModel):
    Gender: str
    Ethnicity: str
    SocioeconomicStatus: str
    FirstGeneration: int
    GPA: float
    SAT: int
    ACT: int
    AP_Courses: int
    LeadershipRoles: int
    VolunteeringHours: int
    ClubMemberships: int
    SportsParticipation: int
    EssayLength: int
    EssaySentiment: float
    RecommendationStrength: float
    NumRecommendations: int

@app.get("/")
def read_root():
    return {"message": "Welcome to the University Admission Predictor API"}

@app.post("/predict")
def predict_admission(profile: StudentProfile):
    if not model or not preprocessor:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    # Convert input to DataFrame
    data = profile.dict()
    df = pd.DataFrame([data])
    
    # Feature Engineering (Must match training pipeline)
    # Note: In pipeline.py we moved this BEFORE preprocessor. 
    # So we must do it here too.
    df['GPA_SAT_Ratio'] = df['GPA'] / df['SAT']
    df['Total_Extracurriculars'] = df['LeadershipRoles'] + df['ClubMemberships'] + df['SportsParticipation']
    
    try:
        # Preprocess
        X_processed = preprocessor.transform(df)
        
        # Predict
        probability = model.predict_proba(X_processed)[0][1]
        prediction = int(probability > 0.75) # Threshold
        
        return {
            "admission_probability": round(float(probability), 4),
            "prediction": "Admitted" if prediction == 1 else "Rejected"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
