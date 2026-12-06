import pandas as pd
import joblib

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(
    title="Student Performance Prediction API",
    description="Predict whether a student will pass or fail",
    version="0.1.0",
)

model = joblib.load("best_model.pkl")


class StudentData(BaseModel):
    study_hours: float
    attendance_pct: float
    assignment_score: float
    internal_marks: float
    internet_access: str


@app.get("/")
def home():
    return {"message": "Student Performance API is running"}


@app.post("/predict")
def predict(data: StudentData):

    input_data = pd.DataFrame(
        [
            {
                "study_hours": data.study_hours,
                "attendance_pct": data.attendance_pct,
                "assignment_score": data.assignment_score,
                "internal_marks": data.internal_marks,
                "internet_access": data.internet_access,
            }
        ]
    )

    prediction = model.predict(input_data)[0]

    return {"prediction": str(prediction)}
