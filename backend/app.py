from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import os

app = Flask(__name__)
CORS(app)

# Get current directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load ML model and scaler
model = pickle.load(open(os.path.join(BASE_DIR, 'model', 'house_price_model.pkl'), 'rb'))
scaler = pickle.load(open(os.path.join(BASE_DIR, 'model', 'scaler.pkl'), 'rb'))


# Home Route
@app.route('/')
def home():
    return jsonify({
        "message": "House Price Prediction API Running",
        "endpoint": "/predict",
        "method": "POST"
    })


# Prediction API

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        bedrooms = float(data['bedrooms'])
        bathrooms = float(data['bathrooms'])
        livingArea = float(data['livingArea'])
        condition = float(data['condition'])
        schoolsNearby = float(data['schoolsNearby'])

        features = np.array([[bedrooms, bathrooms, livingArea, condition, schoolsNearby]])

        scaled_features = scaler.transform(features)
        prediction = model.predict(scaled_features)[0]

        return jsonify({
            "predicted_price": round(float(prediction), 2)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })


if __name__ == '__main__':
    app.run(debug=True)