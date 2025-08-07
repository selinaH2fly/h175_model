from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any
import logging
from pydantic import BaseModel, RootModel

from app.services.plotter_service import plotter_service  # Importiere den Plotter-Service

logger = logging.getLogger(__name__)
router = APIRouter()

# Pydantic Models für Request/Response
class FeatureDataRequest(BaseModel):
     feature_data: Dict[str, float]   
     feature_ranges: Dict[str, Any] = {} 
class PlotResponse(BaseModel):
    success: bool
    message: str
    plot_data: Dict[str, Any]  


@router.post("/features", response_model=PlotResponse)
async def process_feature_data(request: FeatureDataRequest):
    feature_values = request.feature_data 
    feature_ranges = request.feature_ranges if hasattr(request, 'feature_ranges') else {}
    # process data and generate plot
    plot_data = plotter_service.calculate_plot(feature_values, feature_ranges)

    return PlotResponse(
        success=True,
        message="Plot data successfully calculated",
        plot_data=plot_data
    )