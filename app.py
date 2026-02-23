import streamlit as st
import pickle
import pandas as pd

# -----------------------------
# Load Saved Model Files
# -----------------------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
label_encoder = pickle.load(open("label_encoder.pkl", "rb"))

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(page_title="Weather Prediction App", page_icon="🌦")

st.title("🌦 Weather Prediction App")
st.write("This app predicts the weather condition based on input features.")

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("Enter Weather Details")

precipitation = st.sidebar.number_input("Precipitation", min_value=0.0, step=0.1)
temp_max = st.sidebar.number_input("Maximum Temperature", step=0.1)
temp_min = st.sidebar.number_input("Minimum Temperature", step=0.1)
wind = st.sidebar.number_input("Wind Speed", min_value=0.0, step=0.1)
year = st.sidebar.number_input("Year", min_value=2000, max_value=2035, step=1)
month = st.sidebar.number_input("Month", min_value=1, max_value=12, step=1)
day = st.sidebar.number_input("Day", min_value=1, max_value=31, step=1)

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("Predict Weather"):

    # Create DataFrame in correct column order
    input_data = pd.DataFrame({
        'precipitation': [precipitation],
        'temp_max': [temp_max],
        'temp_min': [temp_min],
        'wind': [wind],
        'year': [year],
        'month': [month],
        'day': [day]
    })

    # Scale input data
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)

    # Convert numeric label back to original weather label
    weather_result = label_encoder.inverse_transform(prediction)

    st.success(f"Predicted Weather: {weather_result[0]}")