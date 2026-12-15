import streamlit as st
import sys
import os
import joblib
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.feature_engineering import haversine

st.set_page_config(page_title="NYC Taxi Trip Predictor", page_icon="🚕", layout="wide")
st.title("NYC Taxi Trip Duration Predictor")
st.caption("Estimate trip duration from pickup/drop-off coordinates and pickup details.")

model_path = os.path.join(ROOT_DIR, "model", "model.pkl")
if not os.path.isfile(model_path):
    st.error("Model file not found. Check that model/model.pkl exists.")
    st.stop()

try:
    model = joblib.load(model_path)
except (OSError, ValueError, EOFError) as error:
    st.error(f"Could not load the saved model: {error}")
    st.stop()

left, right = st.columns(2)

with left:
    st.subheader("Trip details")
    pickup_lat = st.number_input("Pickup latitude", min_value=-90.0, max_value=90.0, value=40.75)
    pickup_lon = st.number_input("Pickup longitude", min_value=-180.0, max_value=180.0, value=-73.98)
    dropoff_lat = st.number_input("Drop-off latitude", min_value=-90.0, max_value=90.0, value=40.78)
    dropoff_lon = st.number_input("Drop-off longitude", min_value=-180.0, max_value=180.0, value=-73.99)
    passengers = st.slider("Passengers", 1, 6, 1)
    hour = st.slider("Pickup hour", 0, 23, 12)
    weekday = st.slider("Pickup weekday (Monday = 0)", 0, 6, 2)

distance = float(haversine(pickup_lon, pickup_lat, dropoff_lon, dropoff_lat))

with right:
    st.subheader("Pickup and drop-off points")
    map_df = pd.DataFrame({
        "lat": [pickup_lat, dropoff_lat],
        "lon": [pickup_lon, dropoff_lon],
    })
    st.map(map_df)
    st.metric("Straight-line distance", f"{distance:.2f} km")

if st.button("Predict trip duration", type="primary", use_container_width=True):
    if distance <= 0:
        st.warning("Pickup and drop-off coordinates must be different.")
    else:
        # Keep this feature order consistent with the saved training pipeline.
        features = np.array([[distance, passengers, hour, weekday]], dtype=float)
        prediction_seconds = float(model.predict(features)[0])

        if not np.isfinite(prediction_seconds) or prediction_seconds <= 0:
            st.warning("The model returned an invalid duration estimate for these inputs.")
        else:
            duration_minutes = prediction_seconds / 60.0

            st.subheader("Prediction")
            metric1, metric2 = st.columns(2)
            metric1.metric("Estimated duration", f"{duration_minutes:.1f} minutes")
            metric2.metric("Straight-line distance", f"{distance:.2f} km")

            # This is a simple illustrative calculation, not a trained fare model.
            example_fare = 2.5 + (distance * 1.5) + (duration_minutes * 0.3)
            st.metric("Illustrative fare (not model output)", f"${example_fare:.2f}")
            st.caption(
                "The duration is predicted by the saved model. The fare is only a fixed-rate "
                "example and is not trained on taxi fare records."
            )
