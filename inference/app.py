from fastapi import FastAPI
from inference.schemas import PredictionRequest, PredictionResponse
from inference.model import predict

app = FastAPI(
    title="Smart Fraud Detection API",
    description="Detects fraud in emails and documents using Transformer models",
    version="1.0.0"
)


@app.post("/predict", response_model=PredictionResponse)
def predict_fraud(request: PredictionRequest):
    result = predict(request.text)
    return result
