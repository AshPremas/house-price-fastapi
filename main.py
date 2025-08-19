# main.py
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List
import numpy as np
import joblib

app = FastAPI(title="House Price Prediction API")

# Load model
model = None

@app.on_event("startup")
def load_model():
    global model
    model = joblib.load("model.pkl")

# Pydantic Schemas
class PredictionInput(BaseModel):
    area: float
    bedrooms: int
    bathrooms: int
    stories: int

class PredictionOutput(BaseModel):
    prediction: float

# API Endpoints
@app.get("/")
def health_check():
    return {"status": "healthy", "message": "House Price Prediction API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        X = np.array([[input_data.area,
                       input_data.bedrooms,
                       input_data.bathrooms,
                       input_data.stories]], dtype=float)
        y_pred = model.predict(X)
        return {"prediction": float(y_pred[0])}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# HTML
@app.get("/demo", response_class=HTMLResponse)
def demo_form():
    return """
<!DOCTYPE html>
<html>
<head>
  <title>House Price Predictor</title>
  <style>
    body { font-family: Arial, sans-serif; background: #f9f9f9; display: flex; justify-content: center; padding: 50px;}
    .container { background: white; padding: 30px; border-radius: 10px; box-shadow: 0px 4px 10px rgba(0,0,0,0.1); width: 350px; }
    h2 { text-align: center; margin-bottom: 20px; }
    label { display: block; margin-top: 10px; }
    input { width: 100%; padding: 8px; margin-top: 5px; border: 1px solid #ccc; border-radius: 5px; }
    button { width: 100%; margin-top: 20px; padding: 10px; background: #007BFF; color: white; border: none; border-radius: 5px; cursor: pointer; }
    button:hover { background: #0056b3; }
    #result { margin-top: 20px; font-weight: bold; text-align: center; }
  </style>
</head>
<body>
  <div class="container">
    <h2>House Price Prediction</h2>
    <label>Area (sq ft):</label>
    <input type="number" id="area" placeholder="e.g. 2000">

    <label>Bedrooms:</label>
    <input type="number" id="bedrooms" placeholder="e.g. 3">

    <label>Bathrooms:</label>
    <input type="number" id="bathrooms" placeholder="e.g. 2">

    <label>Stories:</label>
    <input type="number" id="stories" placeholder="e.g. 2">

    <button onclick="predict()">Predict Price</button>
    <div id="result"></div>
  </div>

  <script>
    async function predict() {
      const payload = {
        area: parseFloat(document.getElementById('area').value),
        bedrooms: parseInt(document.getElementById('bedrooms').value),
        bathrooms: parseInt(document.getElementById('bathrooms').value),
        stories: parseInt(document.getElementById('stories').value)
      };

      const res = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      const data = await res.json();
      document.getElementById('result').innerText = "Estimated Price: $" + data.prediction.toFixed(2);
    }
  </script>
</body>
</html>
"""
