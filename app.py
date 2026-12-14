import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Motor Claim Predictor",
    page_icon="🚗",
    layout="centered"
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "gradient_boosting_model.joblib")

@st.cache_resource
def load_model_data():
    return joblib.load(MODEL_PATH)

try:
    model_data = load_model_data()
    model = model_data["model"]
    feature_columns = model_data["feature_columns"]
    rare_category_map = model_data["rare_category_map"]
    power_threshold = model_data["power_threshold"]
    density_threshold = model_data["density_threshold"]
except Exception as error:
    st.error("The trained model could not be loaded. Keep app.py and the .joblib file in the same folder.")
    st.exception(error)
    st.stop()

st.title("🚗 Motor Claim Predictor")
st.write(
    "Enter the driver, vehicle and location details below to estimate the probability "
    "of at least one motor insurance claim during the selected exposure period."
)
st.info(
    "Academic project demonstration: this model uses the features and preprocessing "
    "from the uploaded Machine Learning notebook. It is not an insurance pricing tool."
)

with st.form("claim_prediction_form"):
    st.subheader("Driver details")
    c1, c2 = st.columns(2)
    with c1:
        driver_age = st.number_input("Driver age (years)", min_value=18, max_value=100, value=35, step=1)
        bonus_malus = st.number_input("Bonus-Malus", min_value=50, max_value=350, value=100, step=1)
    with c2:
        exposure = st.number_input("Exposure period (years)", min_value=0.01, max_value=1.0, value=1.0, step=0.05)

    st.subheader("Vehicle details")
    c1, c2 = st.columns(2)
    with c1:
        vehicle_age = st.number_input("Vehicle age (years)", min_value=0, max_value=100, value=5, step=1)
        vehicle_power = st.number_input("Vehicle power category", min_value=1, max_value=15, value=6, step=1)
        vehicle_brand = st.selectbox("Vehicle brand", [f"B{i}" for i in [1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14]])
    with c2:
        fuel_type = st.selectbox("Fuel type", ["Regular", "Diesel"])
        area = st.selectbox("Area", ["A", "B", "C", "D", "E", "F"])

    st.subheader("Location details")
    c1, c2 = st.columns(2)
    with c1:
        density = st.number_input("Population density", min_value=1, max_value=100000, value=500, step=10)
    with c2:
        region_options = [
            "Alsace", "Aquitaine", "Auvergne", "Basse-Normandie", "Bourgogne",
            "Bretagne", "Centre", "Champagne-Ardenne", "Corse", "Franche-Comte",
            "Haute-Normandie", "Ile-de-France", "Languedoc-Roussillon", "Limousin",
            "Midi-Pyrenees", "Nord-Pas-de-Calais", "Pays-de-la-Loire", "Picardie",
            "Poitou-Charentes", "Provence-Alpes-Cotes-D'Azur", "Rhone-Alpes"
        ]
        region = st.selectbox("Region", region_options)

    submitted = st.form_submit_button("Predict Claim Probability", use_container_width=True)

if submitted:
    # Match the feature preparation used when the model was trained.
    input_data = pd.DataFrame([{
        "Exposure": float(exposure),
        "VehPower": int(vehicle_power),
        "VehAge": int(vehicle_age),
        "DrivAge": int(driver_age),
        "BonusMalus": int(bonus_malus),
        "VehBrand": vehicle_brand,
        "VehGas": fuel_type,
        "Area": area,
        "Density": int(density),
        "Region": region,
    }])

    for column, rare_values in rare_category_map.items():
        input_data[column] = input_data[column].where(
            ~input_data[column].isin(rare_values), "Other"
        )

    input_data["YoungDriver"] = (input_data["DrivAge"] < 25).astype(int)
    input_data["PowerfulVehicle"] = (input_data["VehPower"] >= power_threshold).astype(int)
    input_data["HighDensity"] = (input_data["Density"] >= density_threshold).astype(int)
    input_data["YoungPowerfulDriver"] = (
        input_data["YoungDriver"] * input_data["PowerfulVehicle"]
    )

    categorical_columns = ["VehBrand", "VehGas", "Area", "Region"]
    encoded_input = pd.get_dummies(
        input_data, columns=categorical_columns, dtype=int
    )
    encoded_input = encoded_input.reindex(columns=feature_columns, fill_value=0)

    try:
        probability = float(model.predict_proba(encoded_input)[0][1])
        st.subheader("Prediction result")
        st.metric(
            label="Estimated claim probability for the selected exposure period",
            value=f"{probability * 100:.2f}%"
        )
        st.progress(min(max(probability, 0.0), 1.0))
        if probability >= 0.5:
            st.warning("The model classifies this example as: Claim.")
        else:
            st.success("The model classifies this example as: No Claim.")

        st.caption(
            "This probability is for the entered exposure period. The model was trained "
            "on historical policy records; it should not be interpreted as a guaranteed "
            "future outcome or an approved insurance risk score."
        )
        with st.expander("See the processed model input"):
            st.dataframe(encoded_input, use_container_width=True)
    except Exception as error:
        st.error("Prediction failed. Please check the entered values and model file.")
        st.exception(error)

st.divider()
st.caption("Machine Learning Fundamentals | Case Study 31 | Motor Claim Predictor")
