from flask import Flask, jsonify, request

from src.predict import predict_from_record

app = Flask(__name__)
MODEL_PATH = "models/heart_disease_model.joblib"


@app.get("/")
def index():
    return "Heart Disease Prediction API"


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    if not payload:
        return jsonify({"error": "Provide a JSON object with feature values."}), 400

    prediction = predict_from_record(MODEL_PATH, payload)
    label = "Likely heart disease" if prediction == 1 else "No significant heart disease risk"
    return jsonify({"prediction": prediction, "label": label})


if __name__ == "__main__":
    app.run(debug=True)
