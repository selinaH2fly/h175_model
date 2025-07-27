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
     feature_data: Dict[str, float]   # Beispiel: {"feature1": 10.5, "feature2": 20.0}
     feature_ranges: Dict[str, Any] = {}  # Optional, Beispiel: {"feature1": [0, 20], "feature2": [10, 30]}
class PlotResponse(BaseModel):
    success: bool
    message: str
    plot_data: Dict[str, Any]  # Beispiel: {"x": [...], "y": [...]}


# Endpunkte
@router.post("/features", response_model=PlotResponse)
async def process_feature_data(request: FeatureDataRequest):
    feature_values = request.feature_data  # Zugriff auf die Daten
    feature_ranges = request.feature_ranges if hasattr(request, 'feature_ranges') else {}
    # Verarbeitung der Daten mit dem Plotter-Service
    plot_data = plotter_service.calculate_plot(feature_values, feature_ranges)
    logger.info(f"Berechnete Plot-Daten: {plot_data}")

    return PlotResponse(
        success=True,
        message="Plot-Daten erfolgreich berechnet",
        plot_data=plot_data
    )