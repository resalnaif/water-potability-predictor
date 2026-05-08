import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Water Potability Predictor", page_icon="💧")

st.title("💧 Water Potability Predictor")
st.markdown("Enter water quality measurements below:")

@st.cache_resource
def load_artifacts():
    model = joblib.load("lab_style_water_model.joblib")
    scaler = joblib.load("lab_style_scaler.joblib")
    features = joblib.load("lab_style_features.joblib")
    feature_means = joblib.load("lab_style_feature_means.joblib")
    return model, scaler, features, feature_means

model, scaler, features, feature_means = load_artifacts()

col1, col2 = st.columns(2)
user_input = {}

with col1:
    user_input['ph'] = st.number_input("pH", min_value=0.0, max_value=14.0, value=float(feature_means['ph']), format="%.2f")
    user_input['Hardness'] = st.number_input("Hardness", value=float(feature_means['Hardness']), format="%.2f")
    user_input['Solids'] = st.number_input("Solids", value=float(feature_means['Solids']), format="%.2f")
    user_input['Chloramines'] = st.number_input("Chloramines", value=float(feature_means['Chloramines']), format="%.2f")

with col2:
    user_input['Sulfate'] = st.number_input("Sulfate", value=float(feature_means['Sulfate']), format="%.2f")
    user_input['Conductivity'] = st.number_input("Conductivity", value=float(feature_means['Conductivity']), format="%.2f")
    user_input['Organic_carbon'] = st.number_input("Organic Carbon", value=float(feature_means['Organic_carbon']), format="%.2f")
    user_input['Trihalomethanes'] = st.number_input("Trihalomethanes", value=float(feature_means['Trihalomethanes']), format="%.2f")
    user_input['Turbidity'] = st.number_input("Turbidity", value=float(feature_means['Turbidity']), format="%.2f")

if st.button("Predict", type="primary"):
    input_df = pd.DataFrame([user_input])
    input_scaled = scaler.transform(input_df)
    
    prob_potable = model.predict_proba(input_scaled)[0][1]
    
    st.divider()
    st.subheader("Prediction Result")
    
    ph_value = user_input['ph']
    if ph_value < 6.5 or ph_value > 8.5:
        st.error("❌ NOT POTABLE")
    else:
        if prob_potable >= 0.40:
            st.success(f"✅ POTABLE - Water is safe to drink")
        else:
            st.error(f"❌ NOT POTABLE - Water is not safe to drink")