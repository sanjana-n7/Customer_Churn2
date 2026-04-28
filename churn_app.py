import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# Page Config
st.set_page_config(page_title="Churn Prediction", layout="wide")

# Styling
st.markdown("""
<style>
.stButton>button {
 width: 100%;
 background-color: #FF4B4B;
 color: white;
 font-weight: bold;
 padding: 0.5rem;
 border-radius: 10px;
}
.prediction-box {
 padding: 1.5rem;
 border-radius: 10px;
 text-align: center;
 font-size: 1.3rem;
 font-weight: bold;
}
.churn { background-color: #ffebee; color: #c62828; }
.no-churn { background-color: #e8f5e9; color: #2e7d32; }
</style>
""", unsafe_allow_html=True)

# ============================
# LOAD MODELS
# ============================
@st.cache_resource
def load_model():
    try:
        xgb_model = joblib.load("customer_churn_model.pkl")
        rf_model = joblib.load("rf_model.pkl")

        encoders = joblib.load("churn_encoders.pkl")

        xgb_metrics = joblib.load("xgb_metrics.pkl")
        rf_metrics = joblib.load("rf_metrics.pkl")

        return xgb_model, rf_model, encoders, xgb_metrics, rf_metrics

    except:
        st.error("Model files not found. Run training code first.")
        return None, None, None, None, None


xgb_model, rf_model, encoders, xgb_metrics, rf_metrics = load_model()

# ============================
# UI
# ============================
st.title("📊 Customer Churn Prediction")
st.markdown("---")

if xgb_model is not None:

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior Citizen", [0,1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])

    with col2:
        tenure = st.slider("Tenure", 0, 72, 12)
        contract = st.selectbox("Contract", ["Month-to-month","One year","Two year"])
        monthly_charges = st.number_input("Monthly Charges", 0.0, 150.0, 50.0)
        total_charges = st.number_input("Total Charges", 0.0, 10000.0, monthly_charges*tenure)
        device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])

    if st.button("Predict"):

        input_df = pd.DataFrame([{
            'gender': gender,
            'SeniorCitizen': senior_citizen,
            'Partner': partner,
            'Dependents': dependents,
            'tenure': tenure,
            'PhoneService': phone_service,
            'MultipleLines': multiple_lines,
            'InternetService': internet_service,
            'OnlineSecurity': online_security,
            'OnlineBackup': online_backup,
            'DeviceProtection': device_protection,
            'TechSupport': tech_support,
            'StreamingTV': streaming_tv,
            'StreamingMovies': streaming_movies,
            'Contract': contract,
            'PaperlessBilling': paperless_billing,
            'PaymentMethod': payment_method,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges
        }])

        input_df['gender'] = input_df['gender'].map({'Male':1,'Female':0})
        input_df['Partner'] = input_df['Partner'].map({'Yes':1,'No':0})
        input_df['Dependents'] = input_df['Dependents'].map({'Yes':1,'No':0})
        input_df['PhoneService'] = input_df['PhoneService'].map({'Yes':1,'No':0})
        input_df['PaperlessBilling'] = input_df['PaperlessBilling'].map({'Yes':1,'No':0})

        for col, encoder in encoders.items():
            if col in input_df.columns:
                input_df[col] = encoder.transform(input_df[col])

        # XGBoost
        xgb_pred = xgb_model.predict(input_df)[0]
        xgb_prob = xgb_model.predict_proba(input_df)[0][1]

        st.subheader("XGBoost Result")
        if xgb_pred == 1:
            st.error("Will Churn")
            xgb_result = "Churn"
        else:
            st.success("Will Stay")
            xgb_result = "No Churn"

        st.write(f"Accuracy: {xgb_metrics['accuracy']:.2f}")
        st.write(f"Precision: {xgb_metrics['precision']:.2f}")
        st.write(f"Recall: {xgb_metrics['recall']:.2f}")
        st.write(f"F1 Score: {xgb_metrics['f1']:.2f}")

        # Random Forest
        rf_pred = rf_model.predict(input_df)[0]
        rf_prob = rf_model.predict_proba(input_df)[0][1]

        st.subheader("Random Forest Result")
        if rf_pred == 1:
            st.error("Will Churn")
            rf_result = "Churn"
        else:
            st.success("Will Stay")
            rf_result = "No Churn"

        st.write(f"Accuracy: {rf_metrics['accuracy']:.2f}")
        st.write(f"Precision: {rf_metrics['precision']:.2f}")
        st.write(f"Recall: {rf_metrics['recall']:.2f}")
        st.write(f"F1 Score: {rf_metrics['f1']:.2f}")

        # ============================
        # FINAL DECISION (UPDATED)
        # ============================
        st.markdown("---")
        st.subheader("Final Decision")

        if xgb_result == rf_result:
            final_result = xgb_result

            if final_result == "Churn":
                confidence = (xgb_prob + rf_prob) / 2
            else:
                confidence = ((1 - xgb_prob) + (1 - rf_prob)) / 2

        else:
            if xgb_metrics['f1'] > rf_metrics['f1']:
                final_result = xgb_result
                prob = xgb_prob
            else:
                final_result = rf_result
                prob = rf_prob

            if final_result == "Churn":
                confidence = prob
            else:
                confidence = 1 - prob

        if final_result == "Churn":
            st.error(f"Final Prediction: {final_result}")
            color = "red"
        else:
            st.success(f"Final Prediction: {final_result}")
            color = "green"

        # Confidence
        st.subheader("Confidence Score")
        confidence_percent = confidence * 100
        st.write(f"Confidence: {confidence_percent:.2f}%")

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=confidence_percent,
                number={'suffix': "%"},
                title={'text': "Model Confidence %"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': color}
                }
            )
        )

        st.plotly_chart(fig)