import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load Best Model
model = joblib.load("best_model.pkl")

# Page Config
st.set_page_config(
    page_title="House Price Prediction",
    layout="wide"
)

# Title
st.title("🏠 House Price Prediction Dashboard")

st.markdown("---")

# MODEL COMPARISON SECTION
st.header("📊 Model Performance Comparison")

model_data = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],

    "R2 Score": [
        0.649,
        0.508,
        0.630
    ],

    "MAE": [
        979679.69,
        1130823.62,
        1007154.66
    ],

    "MSE": [
        1.771751e12,
        2.488602e12,
        1.871757e12
    ]
})

st.dataframe(model_data)

st.success("✅ Best Model: Linear Regression")

st.markdown("---")

# INPUT SECTION
st.header("🏡 Enter House Features")

col1, col2 = st.columns(2)

with col1:
    area = st.number_input("Area", min_value=500)

    bedrooms = st.slider("Bedrooms", 1, 10)

    bathrooms = st.slider("Bathrooms", 1, 10)

    stories = st.slider("Stories", 1, 5)

    parking = st.slider("Parking", 0, 5)

with col2:
    mainroad = st.selectbox("Main Road", [0, 1])

    guestroom = st.selectbox("Guest Room", [0, 1])

    basement = st.selectbox("Basement", [0, 1])

    airconditioning = st.selectbox("Air Conditioning", [0, 1])

    prefarea = st.selectbox("Preferred Area", [0, 1])

furnishingstatus = st.selectbox(
    "Furnishing Status",
    [0, 1, 2]
)

# Prediction Button
if st.button("🔮 Predict House Price"):

    features = np.array([[
        area,
        bedrooms,
        bathrooms,
        stories,
        mainroad,
        guestroom,
        basement,
        0,
        airconditioning,
        parking,
        prefarea,
        furnishingstatus
    ]])

    prediction = model.predict(features)

    st.markdown("---")

    st.subheader("💰 Predicted House Price")

    st.success(f"₹ {prediction[0]:,.2f}")

# Chart
st.markdown("---")

st.header("📈 Model R2 Score Visualization")

chart_data = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],

    "R2 Score": [
        0.649,
        0.508,
        0.630
    ]
})

st.bar_chart(chart_data.set_index("Model"))