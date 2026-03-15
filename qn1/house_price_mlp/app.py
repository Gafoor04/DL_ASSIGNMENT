import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

model = load_model("model.h5", compile=False)
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="House Price Predictor", layout="wide")

st.title("🏠 House Price Prediction using MLP")

col1, col2 = st.columns(2)

with col1:

    MedInc = st.number_input("Median Income", value=5.0)
    HouseAge = st.number_input("House Age", value=20.0)
    AveRooms = st.number_input("Average Rooms", value=6.0)
    AveBedrms = st.number_input("Average Bedrooms", value=1.0)

with col2:

    Population = st.number_input("Population", value=900.0)
    AveOccup = st.number_input("Average Occupancy", value=3.0)
    Latitude = st.number_input("Latitude", value=34.0)
    Longitude = st.number_input("Longitude", value=-118.0)

st.write("")

if st.button("Predict Price"):

    input_data = np.array([[MedInc,HouseAge,AveRooms,AveBedrms,
                            Population,AveOccup,Latitude,Longitude]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    price = prediction[0][0] * 100000

    st.markdown("### 💰 Predicted House Price")

    st.success(f"${price:,.2f}")