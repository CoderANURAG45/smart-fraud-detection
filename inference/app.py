from fastapi import FastAPI
from inference.schemas import PredictionRequest, PredictionResponse
from inference.model import predict
from src.rule_engine import run_all_rules
from src.risk_engine import calculate_risk


app = FastAPI(
    title="Smart Fraud Detection API",
    description="Detects fraud in emails and documents using Transformer models",
    version="1.0.0"
)


@app.post("/predict", response_model=PredictionResponse)
def predict_fraud(request: PredictionRequest):
    text = request.text

    # Get model prediction
    result = predict(text)

    prediction = result["prediction"]
    confidence = result["confidence"]

    # Run rule engine
    flags = run_all_rules(text)

    # Calculate risk score
    risk_score, risk_level = calculate_risk(confidence, flags)


    return {
        "prediction": prediction,
        "confidence": round(confidence, 3),
        "risk_score": risk_score,
        "risk_level": risk_level,
        "flags": flags
    }

