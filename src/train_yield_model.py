import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
import joblib

data = pd.read_csv("datasets/crop_yield.csv")
data["Crop"] = data["Crop"].str.strip()
data["Season"] = data["Season"].str.strip()
data["State"] = data["State"].str.strip()
le_crop = LabelEncoder()
le_season = LabelEncoder()
le_state = LabelEncoder()

data["Crop"] = le_crop.fit_transform(data["Crop"])
data["Season"] = le_season.fit_transform(data["Season"])
data["State"] = le_state.fit_transform(data["State"])

X = data.drop("Yield", axis=1)
y = data["Yield"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=200, random_state=42)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

score = r2_score(y_test, y_pred)

print("Yield Prediction R2 Score:", score)
joblib.dump(model, "models/yield_model.pkl")

joblib.dump(le_crop, "models/crop_encoder.pkl")
joblib.dump(le_season, "models/season_encoder.pkl")
joblib.dump(le_state, "models/state_encoder.pkl")

print("Yield Prediction Model Trained")