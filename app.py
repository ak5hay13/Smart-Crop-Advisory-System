from flask import Flask, render_template, request, redirect, session
import joblib
import numpy as np
import sqlite3

app = Flask(__name__)
app.secret_key = "smartcrop"

# -----------------------------
# Load Models
# -----------------------------

crop_model = joblib.load("models/crop_model.pkl")
yield_model = joblib.load("models/yield_model.pkl")
fert_model = joblib.load("models/fertilizer_model.pkl")

# encoders
crop_encoder = joblib.load("models/crop_encoder.pkl")
season_encoder = joblib.load("models/season_encoder.pkl")
state_encoder = joblib.load("models/state_encoder.pkl")

district_encoder = joblib.load("models/district_encoder.pkl")
soil_encoder = joblib.load("models/soil_encoder.pkl")
fcrop_encoder = joblib.load("models/fcrop_encoder.pkl")
fert_encoder = joblib.load("models/fertilizer_encoder.pkl")


# -----------------------------
# Database
# -----------------------------

def get_db():
    conn = sqlite3.connect("database/users.db")
    return conn


# -----------------------------
# Home
# -----------------------------

@app.route("/")
def home():
    return render_template("login.html")


# -----------------------------
# Register
# -----------------------------

@app.route("/register", methods=["GET","POST"])
def register():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        conn = get_db()
        cursor = conn.cursor()

        cursor.execute(
        "INSERT INTO users(username,password) VALUES (?,?)",
        (username,password)
        )

        conn.commit()
        conn.close()

        return redirect("/")

    return render_template("register.html")


# -----------------------------
# Login
# -----------------------------

@app.route("/login", methods=["POST"])
def login():

    username = request.form["username"]
    password = request.form["password"]

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute(
    "SELECT * FROM users WHERE username=? AND password=?",
    (username,password)
    )

    user = cursor.fetchone()

    if user:
        session["user"] = username
        return redirect("/dashboard")

    return "Invalid Login"


# -----------------------------
# Dashboard
# -----------------------------

@app.route("/dashboard")
def dashboard():

    if "user" not in session:
        return redirect("/")

    return render_template("dashboard.html")


# -----------------------------
# Crop Recommendation
# -----------------------------

@app.route("/crop", methods=["GET","POST"])
def crop():
    result = None
    if request.method == "POST":
        N = float(request.form["N"])
        P = float(request.form["P"])
        K = float(request.form["K"])
        temperature = float(request.form["temperature"])
        humidity = float(request.form["humidity"])
        ph = float(request.form["ph"])
        rainfall = float(request.form["rainfall"])
        features = [[N,P,K,temperature,humidity,ph,rainfall]]
        prediction = crop_model.predict(features)[0]
        result = prediction
    return render_template("crop.html", result=result)


# -----------------------------
# Yield Prediction
# -----------------------------

@app.route("/yield", methods=["GET","POST"])
def yield_prediction():
    result = None
    if request.method == "POST":
        crop = crop_encoder.transform([request.form["crop"]])[0]
        season = season_encoder.transform([request.form["season"]])[0]
        state = state_encoder.transform([request.form["state"]])[0]
        year = int(request.form["year"])
        area = float(request.form["area"])
        production = float(request.form["production"])
        rainfall = float(request.form["rainfall"])
        fertilizer = float(request.form["fertilizer"])
        pesticide = float(request.form["pesticide"])
        features = [[crop,year,season,state,area,production,rainfall,fertilizer,pesticide]]
        prediction = yield_model.predict(features)[0]
        result = prediction
    return render_template("yield.html", result=result)


# -----------------------------
# Fertilizer Recommendation
# -----------------------------

@app.route("/fertilizer", methods=["GET","POST"])
def fertilizer():
    result = None
    if request.method == "POST":
        district = district_encoder.transform([request.form["district"]])[0]
        soil = soil_encoder.transform([request.form["soil"]])[0]
        crop = fcrop_encoder.transform([request.form["crop"]])[0]
        nitrogen = float(request.form["nitrogen"])
        phosphorus = float(request.form["phosphorus"])
        potassium = float(request.form["potassium"])
        ph = float(request.form["ph"])
        rainfall = float(request.form["rainfall"])
        temp = float(request.form["temperature"])
        features = [[district,soil,nitrogen,phosphorus,potassium,ph,rainfall,temp,crop]]
        pred = fert_model.predict(features)[0]
        fertilizer_name = fert_encoder.inverse_transform([pred])[0]
        result = fertilizer_name
    return render_template("fertilizer.html", result=result)


# -----------------------------
# Run App
# -----------------------------

if __name__ == "__main__":
    app.run(debug=True)