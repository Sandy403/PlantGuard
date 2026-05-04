from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from ..llm_service import llm_service
import logging

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/explain",
    tags=["explain"],
)

class ExplainRequest(BaseModel):
    disease_name: str
    confidence: float

@router.post("")
async def explain_disease(request: ExplainRequest):
    """
    Get detailed AI insights about a predicted plant disease.
    """
    try:
        logger.info(f"Received explanation request for: {request.disease_name} (confidence: {request.confidence})")
        insights = llm_service.get_disease_insights(request.disease_name, request.confidence)
        return insights
    except Exception as e:
        logger.error(f"Explanation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
