from flask import Flask, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

# -----------------------------
# Load Trained Model
# -----------------------------
MODEL_PATH = "model/model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model not found! Please run train.py first.")

model = joblib.load(MODEL_PATH)

# -----------------------------
# Home Route
# -----------------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "ML Model API is Running Successfully!"
    })

# -----------------------------
# Health Check
# -----------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy"
    })

# -----------------------------
# Prediction Route
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        required = [
            "Pclass",
            "Sex",
            "Age",
            "SibSp",
            "Parch",
            "Fare",
            "Embarked"
        ]

        # Check Missing Fields
        missing = [i for i in required if i not in data]

        if missing:
            return jsonify({
                "error": f"Missing fields: {missing}"
            }), 400

        df = pd.DataFrame([data])

        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0]

        confidence = round(max(probability) * 100, 2)

        return jsonify({
            "prediction": int(prediction),
            "confidence": f"{confidence}%"
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


# -----------------------------
# Run App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)