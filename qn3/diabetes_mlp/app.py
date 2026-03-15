import streamlit as st
import numpy as np
import joblib

from tensorflow.keras.models import load_model

model = load_model("model.h5", compile=False)
scaler = joblib.load("scaler.pkl")

st.title("🩺 Diabetes Prediction using MLP")

st.write("Enter patient medical details")

col1, col2 = st.columns(2)

with col1:
    Pregnancies = st.number_input("Pregnancies", 0, 20)
    Glucose = st.number_input("Glucose", 0, 200)
    BloodPressure = st.number_input("Blood Pressure", 0, 150)
    SkinThickness = st.number_input("Skin Thickness", 0, 100)

with col2:
    Insulin = st.number_input("Insulin", 0, 900)
    BMI = st.number_input("BMI", 0.0, 70.0)
    DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function", 0.0, 3.0)
    Age = st.number_input("Age", 1, 120)

if st.button("Predict"):

    input_data = np.array([[Pregnancies, Glucose, BloodPressure,
                            SkinThickness, Insulin, BMI,
                            DiabetesPedigreeFunction, Age]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    if prediction[0][0] > 0.5:
        st.error("Person is likely Diabetic")
    else:
        st.success("Person is not Diabetic")