from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model saat startup
model  = joblib.load("model/random_forest_model.pkl")
scaler = joblib.load("model/scaler.pkl")
feature_names = joblib.load("model/feature_names.pkl")

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", result=None)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = [float(request.form.get(f)) for f in feature_names]
        input_array = np.array(input_data).reshape(1, -1)
        input_scaled = scaler.transform(input_array)
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]
        label = "Berisiko Diabetes" if prediction == 1 else "Tidak Berisiko Diabetes"
        result = {
            "label": label,
            "is_risk": bool(prediction == 1),
            "risk_percent": round(probability * 100, 1),
            "input_data": dict(zip(feature_names, input_data)),
        }
        return render_template("index.html", result=result)
    except Exception as e:
        return render_template("index.html", result=None, error=str(e))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
