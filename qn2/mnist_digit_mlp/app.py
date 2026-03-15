import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("model.h5", compile=False)

st.set_page_config(page_title="MNIST Digit Classifier", layout="centered")

st.title("✍️ Handwritten Digit Recognition using MLP")

st.write("Upload a MNIST digit image (28x28)")

uploaded_file = st.file_uploader("Upload Image", type=["png","jpg","jpeg"])

if uploaded_file is not None:

    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)

    # Ensure size is 28x28
    img = cv2.resize(img, (28,28))

    # Normalize pixel values
    img_norm = img / 255.0

    # Reshape for model
    img_input = img_norm.reshape(1,28,28)

    # Predict
    prediction = model.predict(img_input)
    digit = np.argmax(prediction)

    # Display processed image
    st.image(img, caption="Input Image", width=150)

    # Show prediction
    st.success(f"Predicted Digit: {digit}")