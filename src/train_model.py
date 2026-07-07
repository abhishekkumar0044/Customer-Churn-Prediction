import joblib
import pandas as pd

# Load trained model and scaler
model = joblib.load("../models/customer_churn_model.pkl")
scaler = joblib.load("../models/scaler.pkl")

print("Model Loaded Successfully")
print("Scaler Loaded Successfully")

print("\nProject uses:")
print("- Logistic Regression")
print("- StandardScaler")
print("- Customer Churn Prediction")