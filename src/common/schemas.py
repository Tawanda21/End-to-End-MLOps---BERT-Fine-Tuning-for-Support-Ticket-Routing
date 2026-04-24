from typing import List

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    tickets: List[str] = Field(..., min_length=1, description="List of ticket texts")


class PredictionResult(BaseModel):
    label: str
    confidence: float


class PredictionResponse(BaseModel):
    predictions: List[PredictionResult]
