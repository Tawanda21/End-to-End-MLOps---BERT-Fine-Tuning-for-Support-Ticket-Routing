from fastapi import FastAPI, HTTPException

from src.app.inference import TicketRouter
from src.common.schemas import PredictionRequest, PredictionResponse, PredictionResult


app = FastAPI(title="Support Ticket Router", version="0.1.0")
router = TicketRouter()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_ready": router.is_ready}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        predictions = router.predict(request.tickets)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    typed = [PredictionResult(**pred) for pred in predictions]
    return PredictionResponse(predictions=typed)
