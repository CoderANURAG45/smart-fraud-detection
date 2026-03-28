from pydantic import BaseModel
from typing import List


class PredictionRequest(BaseModel):
    text: str


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    risk_score: float
    risk_level: str
    flags: List[str]