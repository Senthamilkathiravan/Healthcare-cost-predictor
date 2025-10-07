import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("rf_tuned.pkl")

# Streamlit UI
st.set_page_config(page_title="Health care cost Predictor", layout="centered")
st.title("💰 Health care cost Predictor")
st.write("Enter the details to estimate normalized medical charges:")

# User inputs
age = st.number_input("Age", value=0.0, step=0.1)
sex_input = st.selectbox("Sex", options=["Male", "Female"])
bmi = st.number_input("BMI", value=0.0, step=0.1)
children = st.number_input("Number of Children", min_value=0, step=1)
smoker_input = st.selectbox("Smoker", options=["Yes", "No"])
region_input = st.selectbox("Region", options=["southeast", "southwest", "northeast", "northwest"])

# Map inputs to numeric values
sex = 1 if sex_input == "Male" else 0
smoker = 1 if smoker_input == "Yes" else 0
region_map = {"southeast": 0, "southwest": 1, "northeast": 2, "northwest": 3}
region = region_map[region_input]

# Predict
if st.button("Predict Charges"):
    input_data = pd.DataFrame([[
        age, sex, bmi, children, smoker, region
    ]], columns=["age", "sex", "bmi", "children", "smoker", "region"])

    prediction = model.predict(input_data)[0]

    st.success(f"📈 Predicted  Charges: **{prediction:.4f}**")
