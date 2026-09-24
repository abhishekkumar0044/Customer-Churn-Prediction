# Customer Churn Prediction

## Objective

The main objective of this project is to predict whether a telecom customer is likely to leave the service or continue using it.

The project uses customer information such as services, contract details, tenure and billing information to understand customer churn patterns and build a machine learning model for prediction.

## Dataset

The dataset used in this project is the Telco Customer Churn dataset.

* Total records: 7043
* Total features: 21
* Target column: Churn

The dataset contains information about customer demographics, services, contract details and billing information.

During data cleaning, the `TotalCharges` column was converted into numeric format. Rows with missing values were removed before further analysis.

## Data Analysis

Exploratory Data Analysis (EDA) was performed to understand the dataset and identify patterns related to customer churn.

The following analysis was performed:

* Churn distribution
* Gender vs Churn
* Contract type vs Churn
* Internet service vs Churn
* Payment method vs Churn
* Monthly charges distribution
* Monthly charges vs Churn
* Customer tenure distribution
* Tenure vs Churn
* Correlation analysis

These visualizations helped in understanding how different customer characteristics and services are related to churn.

## Data Preprocessing

Before training the machine learning models, the data was prepared using the following steps:

* Removed the `customerID` column.
* Converted the `Churn` column into numerical values.
* Converted categorical columns into numerical values using Label Encoding.
* Split the dataset into training and testing data.
* Applied StandardScaler to scale the features.

The data was divided into 80% training data and 20% testing data.

## Machine Learning Models

The following machine learning models were used:

* Logistic Regression
* Random Forest
* XGBoost

The models were evaluated using different performance metrics.

## Model Evaluation

The evaluation included:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* ROC Curve
* ROC-AUC

The final Logistic Regression model achieved:

* Accuracy: 79.39%
* ROC-AUC: 0.835

ROC-AUC was calculated using the predicted probabilities from the model.

## Best Model

After evaluating the models, Logistic Regression was selected as the final model used for the prediction part of the project.

The model was then trained and saved for making predictions on new customer data.

## Saved Model Files

The following files are stored in the `models` folder:

* `customer_churn_model.pkl`
* `scaler.pkl`
* `encoders.pkl`
* `feature_columns.pkl`

These files contain the trained model and the preprocessing information required to make predictions on new customer data.

## Customer Prediction

A separate `predict.py` script was created to make predictions for individual customers.

The prediction process takes customer information as input and returns:

* Churn prediction
* Estimated churn probability

The saved model, scaler and encoders are loaded during prediction.

## Streamlit Dashboard

A Streamlit dashboard was created to make the project easier to use and understand.

The dashboard contains the following sections:

### Overview

Shows basic customer statistics and churn distribution.

### Customer Analysis

Shows churn patterns based on:

* Gender
* Contract type
* Internet service
* Payment method

### Customer Behavior

Shows:

* Monthly charges distribution
* Monthly charges vs churn
* Customer tenure distribution
* Tenure vs churn
* Correlation analysis

### Model Performance

Shows:

* Accuracy
* ROC-AUC
* Confusion Matrix
* ROC Curve
* Important features

### Churn Prediction

Allows the user to enter customer details and get a churn prediction along with the estimated churn probability.

## Tools and Technologies

The following tools and libraries were used in the project:

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* XGBoost
* Joblib
* Plotly
* Streamlit
* Jupyter Notebook

## Project Structure

```text
CustomerChurn Prediction
│
├── data
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── dashboard
│   └── app.py
│
├── models
│   ├── customer_churn_model.pkl
│   ├── scaler.pkl
│   ├── encoders.pkl
│   └── feature_columns.pkl
│
├── notebooks
│   └── CustomerChurnPrediction.ipynb
│
├── reports
│   └── Project_Report.md
│
├── src
│   ├── predict.py
│   └── train_model.py
│
├── README.md
└── requirements.txt
```

## Conclusion

This project helped me understand the complete process of developing a machine learning project, starting from data cleaning and analysis to model training, evaluation and prediction.

I also gained practical experience in Python, data analysis, machine learning, model evaluation and Streamlit dashboard development.

The project can be further improved by trying additional models, hyperparameter tuning and deploying the dashboard online.
