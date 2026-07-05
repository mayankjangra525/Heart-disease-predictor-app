
import streamlit as st
import pandas as pd
import joblib
 
# ---- Load trained artifacts (produced by your notebook) ----
model = joblib.load('HeartDisease.pkl')
scaler = joblib.load('scaler.pkl')
final_feature = joblib.load('final_feature.pkl')
numeric_col = joblib.load('numeric_col.pkl')
 
st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️", layout="centered")
 
st.title("❤️ Heart Disease Prediction Made by Mayank Jangra")
 
st.divider()
 
col1, col2 = st.columns(2)
 
with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=50)
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=120)
    cholesterol = st.number_input("Cholesterol (mg/dl)", min_value=50, max_value=600, value=200)
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", options=["No", "Yes"])
    max_hr = st.number_input("Max Heart Rate Achieved", min_value=50, max_value=250, value=150)
 
with col2:
    sex = st.selectbox("Sex", options=["Male", "Female"])
    chest_pain = st.selectbox("Chest Pain Type", options=["ATA", "NAP", "ASY", "TA"])
    resting_ecg = st.selectbox("Resting ECG", options=["Normal", "ST", "LVH"])
    exercise_angina = st.selectbox("Exercise-Induced Angina", options=["No", "Yes"])
    st_slope = st.selectbox("ST Slope", options=["Up", "Flat", "Down"])
    oldpeak = st.number_input("Oldpeak (ST depression)", min_value=-3.0, max_value=10.0, value=1.0, step=0.1)
 
st.divider()
 
if st.button("Predict", type="primary", use_container_width=True):
 
    # ---- Replicate the exact manual feature engineering from the notebook ----
 
    # Cholesterol_type bins: [0,200,240,inf) -> Desirable / Borderline High / High
    if cholesterol < 200:
        chol_type = "Desirable"
    elif cholesterol < 240:
        chol_type = "Borderline High"
    else:
        chol_type = "High"
 
    # Build the one-hot-equivalent row manually, matching pd.get_dummies(drop_first=True) columns
    row = {
        "Age": age,
        "RestingBP": resting_bp,
        "FastingBS": 1 if fasting_bs == "Yes" else 0,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_M": 1 if sex == "Male" else 0,
        "ChestPainType_ATA": 1 if chest_pain == "ATA" else 0,
        "ChestPainType_NAP": 1 if chest_pain == "NAP" else 0,
        "RestingECG_Normal": 1 if resting_ecg == "Normal" else 0,
        "RestingECG_ST": 1 if resting_ecg == "ST" else 0,
        "ExerciseAngina_Y": 1 if exercise_angina == "Yes" else 0,
        "ST_Slope_Flat": 1 if st_slope == "Flat" else 0,
        "ST_Slope_Up": 1 if st_slope == "Up" else 0,
        "Cholesterol_type_Borderline High": 1 if chol_type == "Borderline High" else 0,
        "Cholesterol_type_High": 1 if chol_type == "High" else 0,
    }
 
    X_input = pd.DataFrame([row])[final_feature]
 
    # Apply the same StandardScaler fitted in train_model.py to the numeric columns only
    X_input[numeric_col] = scaler.transform(X_input[numeric_col])
 
    prediction = model.predict(X_input)[0]
    probability = model.predict_proba(X_input)[0][1]
 
    st.divider()
    if prediction == 1:
        st.error(f"⚠️ Prediction: Heart Disease Likely  (probability: {probability:.1%})")
    else:
        st.success(f"✅ Prediction: No Heart Disease  (probability: {probability:.1%})")
 
    with st.expander("See the exact feature values sent to the model"):
        st.dataframe(X_input.T.rename(columns={0: "value"}))
 
st.divider()
st.caption("Model: Logistic Regression | Test Accuracy: 90.76% | Features selected via Pearson (numeric) + Chi-square (categorical)")
 
