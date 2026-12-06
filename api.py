import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

app = FastAPI(title="Student Performance Prediction API")
model = joblib.load("best_model.pkl")
FEATURES = list(model.feature_names_in_)

@app.get("/")
def home():
    return {"message": "Student Prediction API is running"}

@app.get("/features")
def features():
    return {"required_features": FEATURES}

@app.post("/predict")
def predict(data: dict):
    missing = [f for f in FEATURES if f not in data]
    extra = [f for f in data if f not in FEATURES]
    if missing or extra:
        raise HTTPException(status_code=400, detail={
            "missing_features": missing,
            "unexpected_features": extra
        })
    try:
        row = pd.DataFrame([[data[f] for f in FEATURES]], columns=FEATURES)
        prediction = model.predict(row)[0]
        return {"prediction": str(prediction)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
