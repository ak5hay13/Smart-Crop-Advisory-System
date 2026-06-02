import joblib
import numpy as np

crop_model = joblib.load("models/crop_model.pkl")
yield_model = joblib.load("models/yield_model.pkl")
fert_model = joblib.load("models/fertilizer_model.pkl")


def predict_crop(features):
    prediction = crop_model.predict([features])
    return prediction[0]


def predict_yield(features):
    prediction = yield_model.predict([features])
    return prediction[0]


def predict_fertilizer(features):
    prediction = fert_model.predict([features])
    return prediction[0]