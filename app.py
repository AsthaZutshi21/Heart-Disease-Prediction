
import streamlit as st
import numpy as np
import pickle
import pandas as pd

# Load saved objects
@st.cache_resource
def load_assets():
    with open("heart_disease_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

try:
    model, scaler = load_assets()
except FileNotFoundError:
    st.error("Model files not found. Please run the training script first to generate pickle files.")

# App layout configuration
st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️", layout="centered")

st.markdown("""
    <div style='background-color:#E53935;padding:15px;border-radius:10px;margin-bottom:25px'>
    <h1 style='color:white;text-align:center;'>❤️ Heart Disease Prediction System</h1>
    <p style='color:white;text-align:center;'>Enter the clinical parameters below to evaluate heart health risk status.</p>
    </div>
""", unsafe_allow_html=True)

# Organizing Inputs into Layout Columns
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 1, 120, 45)
    sex = st.selectbox("Gender", options=[("Male", 1), ("Female", 0)], format_func=lambda x: x[0])[1]
    cp = st.selectbox("Chest Pain Type", 
                      options=[("Typical Angina", 0), 
                               ("Atypical Angina", 1), 
                               ("Non-anginal Pain", 2), 
                               ("Asymptomatic", 3)], 
                      format_func=lambda x: x[0])[1]
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=120)
    chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[("False", 0), ("True", 1)], format_func=lambda x: x[0])[1]

with col2:
    restecg = st.selectbox("Resting Electrocardiographic Results", 
                           options=[("Normal", 0), 
                                    ("ST-T wave abnormality", 1), 
                                    ("Left ventricular hypertrophy", 2)], 
                           format_func=lambda x: x[0])[1]
    thalach = st.number_input("Maximum Heart Rate Achieved", min_value=50, max_value=250, value=150)
    exang = st.selectbox("Exercise Induced Angina", options=[("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
    oldpeak = st.slider("ST depression induced by exercise relative to rest", 0.0, 10.0, 1.0, step=0.1)
    slope = st.selectbox("Slope of the Peak Exercise ST Segment", 
                         options=[("Upsloping", 0), 
                                  ("Flat", 1), 
                                  ("Downsloping", 2)], 
                         format_func=lambda x: x[0])[1]
    ca = st.selectbox("Number of Major Vessels Colored by Flourosopy", options=[0, 1, 2, 3, 4], index=0)
    thal = st.selectbox("Thalassemia Type", 
                        options=[("Normal", 1), 
                                 ("Fixed Defect", 2), 
                                 ("Reversible Defect", 3)], 
                        format_func=lambda x: x[0])[1]

# Feature preparation
input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])

st.markdown("<hr>", unsafe_allow_html=True)

# Prediction Logic
if st.button("Run Diagnostic Prediction", use_container_width=True):
    # Transform input using scaled parameters
    scaled_input = scaler.transform(input_data)
    prediction = model.predict(scaled_input)
    probability = model.predict_proba(scaled_input)[0][1]
    
    st.subheader("Diagnostic Evaluation Result:")
    if prediction[0] == 1:
        st.error(f"High Risk: The patient has a high probability of heart disease ({probability*100:.1f}% confidence).")
        st.warning("Recommendation: Please consult a cardiologist for further evaluation and comprehensive diagnostic testing.")
    else:
        st.success(f"Low Risk: The patient has a low probability of heart disease ({(1 - probability)*100:.1f}% confidence).")
        st.info("Recommendation: Continue maintaining a healthy lifestyle, regular physical activities, and periodic check-ups.")
