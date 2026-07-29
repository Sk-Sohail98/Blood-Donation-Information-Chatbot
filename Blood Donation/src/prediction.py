import os
import pickle
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
PRED_MODEL_PATH = os.path.join(MODELS_DIR, "donor_prediction_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "model_scaler.pkl")

class DonorPredictor:
    def __init__(self):
        self.load_artifacts()

    def load_artifacts(self):
        if not os.path.exists(PRED_MODEL_PATH) or not os.path.exists(SCALER_PATH):
            raise FileNotFoundError("Prediction model or scaler missing in models/ directory. Run train_prediction_model.py first.")

        with open(PRED_MODEL_PATH, "rb") as f:
            self.model = pickle.load(f)

        with open(SCALER_PATH, "rb") as f:
            self.scaler = pickle.load(f)

    def predict(self, recency, frequency, monetary, time_since_first):
        """
        Input features:
        - Recency: months since last donation
        - Frequency: total number of donations
        - Monetary: total blood donated in c.c. (typically frequency * 250 c.c.)
        - Time: months since first donation
        """
        import pandas as pd
        features_df = pd.DataFrame([[recency, frequency, monetary, time_since_first]],
                                   columns=['Recency', 'Frequency', 'Monetary', 'Time'])
        features_scaled = self.scaler.transform(features_df)

        # Get probability of donating again (class 1)
        prob = self.model.predict_proba(features_scaled)[0][1]
        prediction = int(self.model.predict(features_scaled)[0])

        prob_percent = prob * 100

        # Construct actionable recommendations
        advice = []
        if recency < 3:
            advice.append("⚠️ You recently donated blood! Ensure you wait at least 12 weeks (3 months) for men or 16 weeks (4 months) for women before your next donation.")
        elif recency >= 3 and recency <= 12:
            advice.append("✅ You are in the optimal window for donating blood again! Check local blood drives.")
        else:
            advice.append("📢 It has been over a year since your last donation. We warmly encourage you to schedule a donation appointment!")

        if frequency > 5:
            advice.append("🌟 You are a dedicated high-frequency donor! Thank you for your regular contributions to saving lives.")
        elif frequency == 1:
            advice.append("🩸 You've donated once before! Making a second donation significantly increases your impact.")

        if prediction == 1:
            status = "High Likelihood to Donate"
            category = "Likely Donor"
        else:
            status = "Low to Moderate Likelihood to Donate"
            category = "Dormant / Intermittent Donor"

        return {
            "prediction": prediction,
            "probability": prob_percent,
            "status": status,
            "category": category,
            "advice": advice,
            "inputs": {
                "Recency": recency,
                "Frequency": frequency,
                "Monetary": monetary,
                "Time": time_since_first
            }
        }

if __name__ == "__main__":
    predictor = DonorPredictor()
    res = predictor.predict(recency=2, frequency=10, monetary=2500, time_since_first=30)
    print("Test Prediction Output:", res)
