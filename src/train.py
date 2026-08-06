import os
import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Load dataset
df = pd.read_csv("data/student.csv")

# Features and target
X = df[["pthours"]]
y = df["salary"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Create model directory if it doesn't exist
os.makedirs("model", exist_ok=True)

# Save model
joblib.dump(model, "model/model.pkl")

print("✅ Model trained and saved successfully!")