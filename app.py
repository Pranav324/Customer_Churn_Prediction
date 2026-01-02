import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="centered"
)

# --------------------------------------------------
# Title
# --------------------------------------------------
st.title("📊 Customer Churn Prediction")

st.markdown(
    """
    This application predicts **customer churn** and explains predictions using  
    **SHAP (SHapley Additive exPlanations)** for transparency and business trust.
    """
)

st.divider()

# --------------------------------------------------
# Load Model
# --------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("model/churn_pipeline2.pkl")

model = load_model()
st.success("✅ Model loaded successfully")

# --------------------------------------------------
# Helper: Get Feature Names after Preprocessing
# --------------------------------------------------
def get_feature_names(preprocessor):
    feature_names = []

    # Numeric features
    num_features = preprocessor.transformers_[0][2]
    feature_names.extend(num_features)

    # Categorical features (OneHotEncoded)
    cat_transformer = preprocessor.transformers_[1][1]
    cat_features = preprocessor.transformers_[1][2]

    ohe_features = cat_transformer.named_steps["onehot"].get_feature_names_out(cat_features)
    feature_names.extend(ohe_features)

    return feature_names

preprocessor = model.named_steps["preprocessor"]
feature_names = get_feature_names(preprocessor)

# --------------------------------------------------
# Input Form
# --------------------------------------------------
st.header("🧾 Customer Information")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        SeniorCitizen = st.selectbox("Senior Citizen", ["Yes", "No"])
        Partner = st.selectbox("Partner", ["Yes", "No"])
        Dependents = st.selectbox("Dependents", ["Yes", "No"])
        PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
        MultipleLines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        OnlineSecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])

    with col2:
        OnlineBackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        DeviceProtection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        TechSupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
        PaymentMethod = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    st.subheader("💰 Billing & Feedback")

    tenure = st.number_input("Tenure (months)", 0, 100, 12)
    MonthlyCharges = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
    TotalCharges = st.number_input("Total Charges", 0.0, 10000.0, 800.0)
    SentimentScore = st.slider("Customer Feedback Sentiment Score", -1.0, 1.0, 0.0)
    SentimentLabel = st.selectbox("Customer Feedback Sentiment", ["Positive", "Neutral", "Negative"])

    submitted = st.form_submit_button("🔍 Predict Churn")

# --------------------------------------------------
# Prediction & SHAP Explanation
# --------------------------------------------------
if submitted:

    SeniorCitizen_val = 1 if SeniorCitizen == "Yes" else 0

    # Input DataFrame (MUST match training schema)
    input_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": SeniorCitizen_val,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges,
        "SentimentScore": SentimentScore,
        "SentimentLabel": SentimentLabel,

        # Required legacy columns
        "CustomerFeedback": "",
        "PromptInput": ""
    }])

    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.divider()
    st.header("📊 Prediction Result")

    if prediction == 1:
        st.error("⚠️ Customer is likely to CHURN")
    else:
        st.success("✅ Customer is NOT likely to churn")

    st.metric("Churn Probability", f"{probability * 100:.2f}%")

    # --------------------------------------------------
    # Risk Indicator
    # --------------------------------------------------
    if probability > 0.7:
        st.error("🚨 High Churn Risk")
    elif probability > 0.4:
        st.warning("⚠️ Medium Churn Risk")
    else:
        st.success("🟢 Low Churn Risk")

    # --------------------------------------------------
    # Probability Graph
    # --------------------------------------------------
    st.subheader("📈 Probability Distribution")

    prob_df = pd.DataFrame({
        "Outcome": ["No Churn", "Churn"],
        "Probability": [1 - probability, probability]
    })

    st.bar_chart(prob_df.set_index("Outcome"))

    # --------------------------------------------------
    # SHAP Explanation
    # --------------------------------------------------
    st.subheader("📊 SHAP – Feature Impact on Prediction")

    # Transform input
    X_transformed = preprocessor.transform(input_data)

    # Background for SHAP
    background = np.zeros((50, X_transformed.shape[1]))

    # Create explainer
    explainer = shap.Explainer(
        model.named_steps["classifier"],
        background,
        feature_names=feature_names  # 🔥 IMPORTANT
    )

    # Compute SHAP values
    shap_values = explainer(X_transformed)

    # --- SHAP BAR PLOT WITH FEATURE NAMES ---
    fig, ax = plt.subplots(figsize=(8, 6))
    shap.plots.bar(shap_values[0], show=False)
    st.pyplot(fig)

    # SHAP Feature Table (REAL feature names)
    shap_df = pd.DataFrame({
        "Feature": feature_names,
        "Impact": shap_values.values[0]
    }).sort_values(by="Impact", key=abs, ascending=False)

    # st.subheader("📋 Top Feature Contributions (SHAP)")
    # st.dataframe(shap_df.head(10))

    
    st.subheader("📉 Feature Direction Impact")

    shap_df["Direction"] = shap_df["Impact"].apply(
        lambda x: "Increase Churn Risk" if x > 0 else "Decrease Churn Risk"
    )

    st.dataframe(shap_df.head(10))
    
    st.subheader("📊 Local Feature Contribution")

    top_features = shap_df.head(8)

    st.bar_chart(
            top_features.set_index("Feature")["Impact"]
        )
        
        
    st.subheader("📝 Business Explanation")

    top_positive = shap_df[shap_df["Impact"] > 0].head(3)
    top_negative = shap_df[shap_df["Impact"] < 0].head(3)

    st.write("🔺 **Churn Risk Increased Due To:**")
    for _, row in top_positive.iterrows():
        st.write(f"- {row['Feature']}")

    st.write("🔻 **Churn Risk Reduced Due To:**")
    for _, row in top_negative.iterrows():
        st.write(f"- {row['Feature']}")

    st.subheader("🎯 Churn Risk Gauge")

    st.progress(min(int(probability * 100), 100))
    st.write(f"Churn Probability: **{probability*100:.2f}%**")
    
  





