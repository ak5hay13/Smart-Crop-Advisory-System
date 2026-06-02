import joblib
import numpy as np

# Load models
crop_model = joblib.load("models/crop_model.pkl")
yield_model = joblib.load("models/yield_model.pkl")
fert_model = joblib.load("models/fertilizer_model.pkl")

print("Models Loaded Successfully")

# -----------------------------
# Test Crop Recommendation
# -----------------------------

crop_input = [90, 42, 43, 20.8, 82.0, 6.5, 202.9]

crop_prediction = crop_model.predict([crop_input])

print("Recommended Crop:", crop_prediction[0])


# -----------------------------
# Test Yield Prediction
# -----------------------------

yield_input = [1,1997,2,3,73814,56708,2051.4,7024878.38,22882.34]

yield_prediction = yield_model.predict([yield_input])

print("Predicted Yield:", yield_prediction[0])


# -----------------------------
# Test Fertilizer Recommendation
# -----------------------------

fert_input = [26,52,38,1,1,37,0,0]

fert_prediction = fert_model.predict([fert_input])

print("Recommended Fertilizer:", fert_prediction[0])
