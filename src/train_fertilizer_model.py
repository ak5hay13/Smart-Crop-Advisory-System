import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load dataset
data = pd.read_csv("datasets/fertilizer_dataset.csv")

# Remove extra spaces in column names
data.columns = data.columns.str.strip()

# Encode categorical columns
le_district = LabelEncoder()
le_soil = LabelEncoder()
le_crop = LabelEncoder()
le_fertilizer = LabelEncoder()

data["District_Name"] = le_district.fit_transform(data["District_Name"])
data["Soil_color"] = le_soil.fit_transform(data["Soil_color"])
data["Crop"] = le_crop.fit_transform(data["Crop"])
data["Fertilizer"] = le_fertilizer.fit_transform(data["Fertilizer"])

# Features and target
X = data.drop("Fertilizer", axis=1)
y = data["Fertilizer"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestClassifier(
    n_estimators=500,
    max_depth=15,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Fertilizer Recommendation Accuracy:", accuracy)
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "models/fertilizer_model.pkl")

# Save encoders
joblib.dump(le_district, "models/district_encoder.pkl")
joblib.dump(le_soil, "models/soil_encoder.pkl")
joblib.dump(le_crop, "models/fcrop_encoder.pkl")
joblib.dump(le_fertilizer, "models/fertilizer_encoder.pkl")

print("Fertilizer Recommendation Model Trained")