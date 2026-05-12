from fastapi import FastAPI
import pickle

app = FastAPI()

# Load models
funding_model = pickle.load(open("funding_model.pkl", "rb"))
success_model = pickle.load(open("success_model.pkl", "rb"))

@app.get("/")
def home():
    return {"message": "AI API is running"}

@app.post("/predict")
def predict(data: dict):

    # Funding prediction
    funding_input = [[
        data['requested_fund'],
        data['trust_score']
    ]]

    predicted_funding = funding_model.predict(funding_input)[0]

    # Success probability
    success_input = [[
        data['innovation_score'],
        data['business_model_score'],
        data['market_readiness_level'],
        data['team_size']
    ]]

    success_prob = success_model.predict_proba(success_input)[0][1]

    # Risk level
    score = (predicted_funding / data['requested_fund']) * 100

    if score > 80:
        risk = "Low"
    elif score > 50:
        risk = "Medium"
    else:
        risk = "High"

    return {
        "predicted_funding": float(predicted_funding),
        "success_probability": float(success_prob),
        "risk_level": risk
    }