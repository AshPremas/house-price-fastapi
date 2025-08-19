# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import joblib

# Load dataset
df = pd.read_csv("Housing.csv")

# Select features & target
X = df[["area", "bedrooms", "bathrooms", "stories"]]
y = df["price"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Model trained successfully")
print("Root Mean Squared Error:", rmse)
print("R² Score:", r2)

# Save trained model
joblib.dump(model, "model.pkl")
print("Model saved as model.pkl")
