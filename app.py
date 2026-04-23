from flask import Flask, request, jsonify
import numpy as np
import joblib
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load trained model
model = joblib.load("rainfall_model.pkl")

# ✅ Home route
@app.route('/')
def home():
    return "Backend is running 🚀"

# ✅ Predict route (separate function)
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['rainfall']

    arr = np.array(data).reshape(1, -1)

    prediction = model.predict(arr)[0]
    probability = max(model.predict_proba(arr)[0])

    return jsonify({
        "category": prediction,
        "probability": float(probability)
    })

if __name__ == "__main__":
    app.run(debug=True)