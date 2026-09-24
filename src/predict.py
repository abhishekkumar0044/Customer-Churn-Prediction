import joblib
import pandas as pd


model = joblib.load("models/customer_churn_model.pkl")
scaler = joblib.load("models/scaler.pkl")
encoders = joblib.load("models/encoders.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")


def predict_customer(data):

    df = pd.DataFrame([data])

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    for column, encoder in encoders.items():
        df[column] = encoder.transform(df[column])

    df = df[feature_columns]

    data_scaled = scaler.transform(df)

    prediction = model.predict(data_scaled)[0]
    probability = model.predict_proba(data_scaled)[0][1]

    return prediction, probability


if __name__ == "__main__":

    customer = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.0,
        "TotalCharges": 840.0
    }

    prediction, probability = predict_customer(customer)

    print("Prediction:", "Churn" if prediction == 1 else "No Churn")
    print("Churn Probability:", round(probability * 100, 2), "%")