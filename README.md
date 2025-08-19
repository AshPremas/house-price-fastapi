# House Price Prediction – FastAPI Inference

## Problem
Predict house prices from four inputs: `square_footage`, `bedrooms`, `bathrooms`, `age_years`.

## Dataset Choice
The dataset used is Housing.csv, which contains important features for house price prediction. These features directly influence property values and make the dataset suitable for a regression task.

## Model
Algorithm: Linear Regression

Features used: area, bedrooms, bathrooms, stories

Metrics (test set):

RMSE = <1567718.610600157>

R² Score = <0.5137585349037072>

## How to Run

# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Train the model (creates model.pkl)
python train_model.py

# 3. Run the FastAPI app
uvicorn main:app --reload

