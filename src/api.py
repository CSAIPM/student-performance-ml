from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Student Performance Predictor")

MODEL_PATH = r"C:\Users\desal\student-performance-ml\src\model.joblib"
model = joblib.load(MODEL_PATH)

class StudentInput(BaseModel):
    attendance: float
    assignments: float
    quizzes: float
    study_hours: float

@app.post("/predict")
def predict(input: StudentInput):
    df = pd.DataFrame([input.dict()])
    pred = model.predict(df)[0]
    return {"predicted_score": float(pred)}