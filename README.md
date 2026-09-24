# Customer Churn Prediction

## Overview

This project is based on customer churn prediction for a telecom company.

The main aim of this project is to find out whether a customer is likely to leave the service or not. I used the Telco Customer Churn dataset and performed data cleaning, exploratory data analysis, data preprocessing, model training and evaluation.

A Streamlit dashboard is also included in the project to view customer churn patterns and make predictions for individual customers.

## Dataset

The dataset used in this project is the Telco Customer Churn dataset.

- Total records: 7043
- Total features: 21
- Target column: Churn
- Data includes customer details, services, contracts and billing information.

During data cleaning, the `TotalCharges` column was converted into numeric format. Rows with missing values were removed before further analysis.

## Project Objectives

The main objectives of this project are:

- Understand the factors related to customer churn.
- Clean and prepare the dataset for analysis.
- Perform exploratory data analysis.
- Train machine learning models for churn prediction.
- Compare model performance using different evaluation metrics.
- Save the trained model for future predictions.
- Create a dashboard to analyze the data and make customer-level predictions.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Plotly
- Streamlit
- Jupyter Notebook

## Project Workflow

The project was completed in the following steps:

1. Data Loading
2. Data Cleaning
3. Exploratory Data Analysis
4. Data Preprocessing
5. Feature Encoding
6. Train-Test Split
7. Feature Scaling
8. Model Training
9. Model Evaluation
10. Model Saving
11. Customer Churn Prediction
12. Streamlit Dashboard

## Exploratory Data Analysis

Different charts were created to understand customer churn patterns.

Some of the analysis performed includes:

- Churn distribution
- Gender vs Churn
- Contract type vs Churn
- Internet service vs Churn
- Payment method vs Churn
- Monthly charges distribution
- Monthly charges vs Churn
- Customer tenure distribution
- Tenure vs Churn
- Correlation analysis

These plots helped in understanding how different customer characteristics and services are related to churn.

## Machine Learning Models

The following models were used during the project:

- Logistic Regression
- Random Forest
- XGBoost

After evaluating the models, Logistic Regression was selected as the final model used for the prediction part of the project.

## Model Performance

The final Logistic Regression model gave the following results on the test data:

- Accuracy: 79.39%
- ROC-AUC: 0.835

Other evaluation metrics were also checked during model evaluation, including:

- Precision
- Recall
- F1 Score
- Confusion Matrix
- ROC Curve

ROC-AUC was used as an important metric while comparing the model performance.

## Saved Model Files

The trained model and preprocessing files are saved inside the `models` folder.

These include:

- `customer_churn_model.pkl`
- `scaler.pkl`
- `encoders.pkl`
- `feature_columns.pkl`

These files are used by the prediction script to make predictions for new customer data.

## Streamlit Dashboard

A Streamlit dashboard has been created for this project.

The dashboard contains the following sections:

### Overview

Shows basic customer statistics such as:

- Total customers
- Churned customers
- Churn rate
- Average monthly charges
- Customer churn distribution

### Customer Analysis

This section shows churn patterns based on:

- Gender
- Contract type
- Internet service
- Payment method

### Customer Behavior

This section contains analysis of:

- Monthly charges
- Customer tenure
- Monthly charges vs churn
- Tenure vs churn
- Correlation between numerical variables

### Model Performance

This section shows:

- Model accuracy
- ROC-AUC score
- Confusion matrix
- ROC curve
- Top important features

### Churn Prediction

This section allows the user to enter customer information such as:

- Gender
- Tenure
- Internet service
- Contract
- Payment method
- Monthly charges
- Total charges
- Other customer services

After entering the details, the dashboard gives a churn prediction along with the estimated churn probability.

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