import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import sys
from pathlib import Path
from sklearn.metrics import confusion_matrix, roc_curve, auc

# =========================================================
# PROJECT PATH
# =========================================================

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))


# =========================================================
# PAGE SETTINGS
# =========================================================

st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="📊",
    layout="wide"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* =========================
   MAIN PAGE
   ========================= */

.stApp {
    background-color: #f4f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}


/* =========================
   HEADINGS
   ========================= */

h1 {
    font-size: 34px !important;
    font-weight: 750 !important;
    color: #172554;
}

h2 {
    font-size: 26px !important;
    font-weight: 700 !important;
    color: #1e3a8a;
}

h3 {
    font-size: 21px !important;
    font-weight: 650 !important;
    color: #334155;
}


/* =========================
   SIDEBAR
   ========================= */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #172554 0%,
        #1e3a8a 55%,
        #312e81 100%
    );
}

[data-testid="stSidebar"] h1 {
    color: white !important;
    font-size: 24px !important;
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: white !important;
}

[data-testid="stSidebar"] .stRadio label {
    color: white !important;
    font-weight: 500;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.20);
}


/* =========================
   KPI CARDS
   ========================= */

[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #dbe4f0;
    box-shadow: 0 5px 18px rgba(30, 58, 138, 0.08);
}

[data-testid="stMetricLabel"] {
    color: #64748b !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #172554 !important;
    font-weight: 750 !important;
}


/* =========================
   CHART CONTAINERS
   ========================= */

[data-testid="stPlotlyChart"] {
    background: white;
    padding: 10px;
    border-radius: 16px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 4px 15px rgba(15, 23, 42, 0.06);
}


/* =========================
   BUTTONS
   ========================= */

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(
        90deg,
        #2563eb,
        #4f46e5
    );
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 650;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(
        90deg,
        #1d4ed8,
        #4338ca
    );
    color: white;
}


/* =========================
   PREDICTION FORM
   ========================= */

[data-testid="stForm"] {
    background: white;
    padding: 24px;
    border-radius: 16px;
    border: 1px solid #dbe4f0;
    box-shadow: 0 5px 18px rgba(15, 23, 42, 0.07);
}


/* =========================
   INPUT FIELDS
   ========================= */

[data-baseweb="select"] > div {
    border-radius: 8px;
}

[data-testid="stNumberInput"] input {
    border-radius: 8px;
}


/* =========================
   SUCCESS / ERROR BOX
   ========================= */

[data-testid="stAlert"] {
    border-radius: 12px;
}


/* =========================
   DIVIDER
   ========================= */

hr {
    border-color: #dbe4f0;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.title("📊 Churn Dashboard")

    st.write("Navigation")

    page = st.radio(
        "Go to",
        [
            "Overview",
            "Customer Analysis",
            "Customer Behavior",
            "Model Performance",
            "Churn Prediction"
        ]
    )

    st.divider()

    st.caption("Customer Churn Prediction")
    st.caption("Data Analytics Project")
    st.caption("Built with Python & Streamlit")


# =========================================================
# LOAD DATASET
# =========================================================

DATA_PATH = (
    project_root
    / "data"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

df = pd.read_csv(DATA_PATH)


# =========================================================
# DATA CLEANING
# =========================================================

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df.dropna(inplace=True)


# =========================================================
# KPI CALCULATIONS
# =========================================================

total_customers = len(df)

churned_customers = (
    df["Churn"] == "Yes"
).sum()

churn_rate = (
    churned_customers / total_customers
) * 100

average_monthly_charges = df["MonthlyCharges"].mean()


# =========================================================
# OVERVIEW
# =========================================================

if page == "Overview":

    st.title("📊 Customer Churn Analysis Dashboard")

    st.write(
        "Interactive dashboard for analyzing customer churn patterns "
        "using the Telco Customer Churn dataset."
    )

    st.divider()

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "👥 Total Customers",
            f"{total_customers:,}"
        )

    with col2:
        st.metric(
            "🔴 Churned Customers",
            f"{churned_customers:,}"
        )

    with col3:
        st.metric(
            "📉 Churn Rate",
            f"{churn_rate:.2f}%"
        )

    with col4:
        st.metric(
            "💰 Avg Monthly Charges",
            f"${average_monthly_charges:.2f}"
        )

    st.divider()

    # CHURN DISTRIBUTION

    st.header("📌 Customer Churn Distribution")

    churn_data = (
        df["Churn"]
        .value_counts()
        .reset_index()
    )

    churn_data.columns = [
        "Churn",
        "Customers"
    ]

    fig_churn = px.bar(
        churn_data,
        x="Churn",
        y="Customers",
        color="Churn",
        text="Customers",
        title="Customer Churn Distribution",
        color_discrete_map={
            "No": "#2563eb",
            "Yes": "#ef4444"
        }
    )

    fig_churn.update_traces(
        textposition="outside"
    )

    fig_churn.update_layout(
        xaxis_title="Churn Status",
        yaxis_title="Number of Customers",
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(
        fig_churn,
        use_container_width=True
    )


# =========================================================
# CUSTOMER ANALYSIS
# =========================================================

elif page == "Customer Analysis":

    st.title("👥 Customer Analysis")

    st.write(
        "Analysis of customer characteristics and services "
        "associated with churn."
    )

    st.divider()

    # GENDER VS CHURN

    st.subheader("👤 Gender vs Customer Churn")

    gender_churn = (
        df.groupby(["gender", "Churn"])
        .size()
        .reset_index(name="Count")
    )

    fig_gender = px.bar(
        gender_churn,
        x="gender",
        y="Count",
        color="Churn",
        barmode="group",
        title="Gender vs Customer Churn",
        color_discrete_map={
            "No": "#2563eb",
            "Yes": "#ef4444"
        }
    )

    fig_gender.update_layout(
        xaxis_title="Gender",
        yaxis_title="Number of Customers",
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(
        fig_gender,
        use_container_width=True
    )

    # CONTRACT VS CHURN

    st.subheader("📄 Contract Type vs Customer Churn")

    fig_contract = px.histogram(
        df,
        x="Contract",
        color="Churn",
        barmode="group",
        title="Contract Type vs Customer Churn",
        color_discrete_map={
            "No": "#2563eb",
            "Yes": "#ef4444"
        }
    )

    fig_contract.update_layout(
        xaxis_title="Contract Type",
        yaxis_title="Number of Customers",
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(
        fig_contract,
        use_container_width=True
    )

    st.divider()

    # INTERNET SERVICE

    st.subheader("🌐 Internet Service vs Customer Churn")

    fig_internet = px.histogram(
        df,
        x="InternetService",
        color="Churn",
        barmode="group",
        title="Internet Service vs Customer Churn",
        color_discrete_map={
            "No": "#2563eb",
            "Yes": "#ef4444"
        }
    )

    fig_internet.update_layout(
        xaxis_title="Internet Service",
        yaxis_title="Number of Customers",
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(
        fig_internet,
        use_container_width=True
    )

    st.divider()

    # PAYMENT METHOD

    st.subheader("💳 Payment Method vs Customer Churn")

    fig_payment = px.histogram(
        df,
        x="PaymentMethod",
        color="Churn",
        barmode="group",
        title="Payment Method vs Customer Churn",
        color_discrete_map={
            "No": "#2563eb",
            "Yes": "#ef4444"
        }
    )

    fig_payment.update_layout(
        xaxis_title="Payment Method",
        yaxis_title="Number of Customers",
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(
        fig_payment,
        use_container_width=True
    )


# =========================================================
# CUSTOMER BEHAVIOR
# =========================================================

elif page == "Customer Behavior":

    st.title("📈 Customer Behavior Analysis")

    st.write(
        "Analysis of customer tenure, monthly charges "
        "and numerical relationships."
    )

    st.divider()

    # MONTHLY CHARGES DISTRIBUTION

    st.subheader("💰 Monthly Charges Distribution")

    fig_monthly = px.histogram(
        df,
        x="MonthlyCharges",
        nbins=30,
        title="Distribution of Monthly Charges"
    )

    fig_monthly.update_traces(
        marker_color="#6366f1"
    )

    fig_monthly.update_layout(
        xaxis_title="Monthly Charges",
        yaxis_title="Number of Customers",
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(
        fig_monthly,
        use_container_width=True
    )

    st.divider()

    # MONTHLY CHARGES VS CHURN

    st.subheader("💰 Monthly Charges vs Churn")

    fig_monthly_churn = px.box(
        df,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        title="Monthly Charges vs Customer Churn",
        color_discrete_map={
            "No": "#2563eb",
            "Yes": "#ef4444"
        }
    )

    fig_monthly_churn.update_layout(
        xaxis_title="Churn Status",
        yaxis_title="Monthly Charges",
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(
        fig_monthly_churn,
        use_container_width=True
    )

    st.divider()

    # TENURE DISTRIBUTION

    st.subheader("📅 Customer Tenure Distribution")

    fig_tenure = px.histogram(
        df,
        x="tenure",
        nbins=30,
        title="Distribution of Customer Tenure"
    )

    fig_tenure.update_traces(
        marker_color="#14b8a6"
    )

    fig_tenure.update_layout(
        xaxis_title="Tenure (Months)",
        yaxis_title="Number of Customers",
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(
        fig_tenure,
        use_container_width=True
    )

    st.divider()

    # TENURE VS CHURN

    st.subheader("📅 Customer Tenure vs Churn")

    fig_tenure_churn = px.box(
        df,
        x="Churn",
        y="tenure",
        color="Churn",
        title="Customer Tenure vs Customer Churn",
        color_discrete_map={
            "No": "#2563eb",
            "Yes": "#ef4444"
        }
    )

    fig_tenure_churn.update_layout(
        xaxis_title="Churn Status",
        yaxis_title="Tenure (Months)",
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(
        fig_tenure_churn,
        use_container_width=True
    )

    st.divider()

    # CORRELATION ANALYSIS

    st.header("🔥 Correlation Analysis")

    numeric_df = df.select_dtypes(
        include="number"
    )

    correlation_matrix = numeric_df.corr()

    fig_corr = px.imshow(
        correlation_matrix,
        text_auto=".2f",
        aspect="auto",
        title="Correlation Heatmap",
        color_continuous_scale="Blues"
    )

    fig_corr.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(
        fig_corr,
        use_container_width=True
    )


# =========================================================
# MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.title("🤖 Model Performance")

    st.write(
        "Performance evaluation of the Logistic Regression "
        "customer churn prediction model."
    )

    st.divider()

    # MODEL METRICS

    model_col1, model_col2, model_col3 = st.columns(3)

    with model_col1:
        st.metric(
            "🤖 Model",
            "Logistic Regression"
        )

    with model_col2:
        st.metric(
            "🎯 Accuracy",
            "79.39%"
        )

    with model_col3:
        st.metric(
            "📈 ROC-AUC",
            "0.835"
        )

    st.write(
        "The Logistic Regression model was selected based on "
        "ROC-AUC performance during model evaluation."
    )

    st.divider()

    # LOAD MODEL

    model = joblib.load(
        project_root
        / "models"
        / "customer_churn_model.pkl"
    )

    scaler = joblib.load(
        project_root
        / "models"
        / "scaler.pkl"
    )

    encoders = joblib.load(
        project_root
        / "models"
        / "encoders.pkl"
    )

    feature_columns = joblib.load(
        project_root
        / "models"
        / "feature_columns.pkl"
    )

    evaluation_data = df.copy()

    evaluation_data.drop(
        "customerID",
        axis=1,
        inplace=True
    )

    evaluation_data["Churn"] = evaluation_data["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    for column, encoder in encoders.items():

        evaluation_data[column] = encoder.transform(
            evaluation_data[column]
        )

    X = evaluation_data[feature_columns]

    y = evaluation_data["Churn"]

    X_scaled = scaler.transform(X)

    y_pred = model.predict(X_scaled)

    # CONFUSION MATRIX

    st.header("📊 Confusion Matrix")

    cm = confusion_matrix(
        y,
        y_pred
    )

    fig_cm = px.imshow(
        cm,
        text_auto=True,
        x=["No Churn", "Churn"],
        y=["No Churn", "Churn"],
        labels={
            "x": "Predicted",
            "y": "Actual",
            "color": "Count"
        },
        title="Confusion Matrix",
        color_continuous_scale="Blues"
    )

    fig_cm.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(
        fig_cm,
        use_container_width=True
    )

    st.divider()

    # ROC CURVE

    st.header("📈 ROC Curve - Logistic Regression")

    y_probability = model.predict_proba(
        X_scaled
    )[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y,
        y_probability
    )

    roc_auc = auc(
        fpr,
        tpr
    )

    roc_data = pd.DataFrame({
        "False Positive Rate": fpr,
        "True Positive Rate": tpr
    })

    fig_roc = px.line(
        roc_data,
        x="False Positive Rate",
        y="True Positive Rate",
        title="ROC Curve - Logistic Regression"
    )

    fig_roc.update_traces(
        line=dict(
            color="#4f46e5",
            width=3
        )
    )

    fig_roc.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=1,
        y1=1,
        line=dict(
            color="#94a3b8",
            dash="dash"
        )
    )

    fig_roc.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(
        fig_roc,
        use_container_width=True
    )

    roc_col1, roc_col2 = st.columns(2)

    with roc_col1:
        st.metric(
            "ROC-AUC Score",
            f"{roc_auc:.3f}"
        )

    with roc_col2:
        st.info(
            "ROC-AUC measures how well the model separates "
            "churned and non-churned customers."
        )

    st.divider()

    # FEATURE IMPORTANCE

    st.header("🎯 Top 10 Important Features")

    feature_importance = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": abs(model.coef_[0])
    })

    feature_importance = (
        feature_importance
        .sort_values(
            by="Importance",
            ascending=False
        )
        .head(10)
    )

    fig_importance = px.bar(
        feature_importance.sort_values(
            by="Importance",
            ascending=True
        ),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 10 Important Features"
    )

    fig_importance.update_traces(
        marker_color="#8b5cf6"
    )

    fig_importance.update_layout(
        xaxis_title="Importance",
        yaxis_title="Feature",
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(
        fig_importance,
        use_container_width=True
    )


# =========================================================
# CHURN PREDICTION
# =========================================================

elif page == "Churn Prediction":

    st.title("🔮 Live Customer Churn Prediction")

    st.write(
        "Enter customer information below to predict "
        "the probability of customer churn."
    )

    st.divider()

    # IMPORT PREDICTION FUNCTION

    from src.predict import predict_customer

    # CUSTOMER INPUT FORM

    with st.form("customer_prediction_form"):

        st.subheader("👤 Customer Information")

        col1, col2, col3 = st.columns(3)

        # -----------------------------------------
        # COLUMN 1
        # -----------------------------------------

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1]
            )

            partner = st.selectbox(
                "Partner",
                ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Dependents",
                ["Yes", "No"]
            )

            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

        # -----------------------------------------
        # COLUMN 2
        # -----------------------------------------

        with col2:

            multiple_lines = st.selectbox(
                "Multiple Lines",
                [
                    "No",
                    "Yes",
                    "No phone service"
                ]
            )

            internet_service = st.selectbox(
                "Internet Service",
                [
                    "DSL",
                    "Fiber optic",
                    "No"
                ]
            )

            online_security = st.selectbox(
                "Online Security",
                [
                    "No",
                    "Yes",
                    "No internet service"
                ]
            )

            online_backup = st.selectbox(
                "Online Backup",
                [
                    "No",
                    "Yes",
                    "No internet service"
                ]
            )

            device_protection = st.selectbox(
                "Device Protection",
                [
                    "No",
                    "Yes",
                    "No internet service"
                ]
            )

            tech_support = st.selectbox(
                "Tech Support",
                [
                    "No",
                    "Yes",
                    "No internet service"
                ]
            )

        # -----------------------------------------
        # COLUMN 3
        # -----------------------------------------

        with col3:

            streaming_tv = st.selectbox(
                "Streaming TV",
                [
                    "No",
                    "Yes",
                    "No internet service"
                ]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                [
                    "No",
                    "Yes",
                    "No internet service"
                ]
            )

            contract = st.selectbox(
                "Contract",
                [
                    "Month-to-month",
                    "One year",
                    "Two year"
                ]
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                [
                    "Yes",
                    "No"
                ]
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0,
                step=1.0
            )

            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0,
                step=10.0
            )

        predict_button = st.form_submit_button(
            "🔮 Predict Customer Churn"
        )


    # =====================================================
    # PREDICTION RESULT
    # =====================================================

    if predict_button:

        customer = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }

        prediction, probability = predict_customer(
            customer
        )

        st.divider()

        st.subheader("🔮 Prediction Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            if prediction == 1:

                st.error(
                    "⚠️ Customer is likely to Churn"
                )

            else:

                st.success(
                    "✅ Customer is likely to Stay"
                )

        with result_col2:

            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

        st.write("Churn Probability")

        st.progress(
            float(probability)
        )

        if probability >= 0.5:

            st.warning(
                "The model estimates a higher probability of churn "
                "for this customer."
            )

        else:

            st.info(
                "The model estimates a lower probability of churn "
                "for this customer."
            )