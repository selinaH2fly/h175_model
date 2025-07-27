# backend/app/api/v1/models.py
from fastapi import APIRouter


from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime

from app.services.model_service import model_service

logger = logging.getLogger(__name__)
router = APIRouter()

# Pydantic Models für Request/Response
class LoadModelRequest(BaseModel):
    file_path: str

class LoadModelResponse(BaseModel):
    success: bool
    model_id: str
    message: str
    model_info: Dict[str, Any]
    feature_info: Dict[str, Any]

class AvailableModelsResponse(BaseModel):
    available_models: List[Dict[str, Any]]
    total_count: int

class LoadedModelsResponse(BaseModel):
    loaded_models: List[Dict[str, Any]]
    total_count: int

class ModelCompatibilityRequest(BaseModel):
    model_ids: List[str]

class ModelCompatibilityResponse(BaseModel):
    compatible: bool
    message: str
class LoadMultipleModelsRequest(BaseModel):
    file_paths: List[str]

class LoadMultipleModelsResponse(BaseModel):
    results: List[LoadModelResponse]
    success_count: int
    error_count: int
    message: str
    joint_feature_ranges: Optional[Dict[str, Any]] = None  # <--- hinzufügen
# Endpoints
@router.get("/available", response_model=AvailableModelsResponse)
async def get_available_models():
    """
    Gibt alle verfügbaren Model-Dateien zurück
    """
    try:
        available_models = model_service.get_available_models()
        
        logger.info(f"Found {len(available_models)} available models")
        
        return AvailableModelsResponse(
            available_models=available_models,
            total_count=len(available_models)
        )
        
    except Exception as e:
        logger.error(f"Error getting available models: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get available models: {str(e)}")

@router.post("/load", response_model=LoadModelResponse)
async def load_selected_model(request: LoadModelRequest):
    """
    Lädt ein ausgewähltes Model und gibt Feature-Informationen zurück
    """
    try:
        logger.info(f"Loading model from: {request.file_path}")
        
        # Model laden
        model_id = model_service.load_selected_model(request.file_path)
        
        # Feature-Informationen abrufen
        feature_info = model_service.get_model_features(model_id)
        
        # Model-Informationen für Response
        model_container = model_service.models[model_id]
        model_info = {
            "model_id": model_id,
            "model_type": type(model_container.model).__name__,
            "feature_names": model_container.feature_names,
            "target_name": getattr(model_container.model, 'target_name', 'target'),
            #"train_input_mean": model_container.model.train_input_mean.tolist() if hasattr(model_container.model.train_input_mean, 'tolist') else model_container.model.train_input_mean,
            #"train_input_std": model_container.model.train_input_std.tolist() if hasattr(model_container.model.train_input_std, 'tolist') else model_container.model.train_input_std,
            "loaded_at": datetime.now().isoformat()
        }
        
        logger.info(f"Successfully loaded model: {model_id}")
        logger.info(f"Features: {feature_info['feature_names']}")
        logger.info(f"Feature ranges: {feature_info['feature_ranges']}")
        
        return LoadModelResponse(
            success=True,
            model_id=model_id,
            message=f"Model loaded successfully",
            model_info=model_info,
            feature_info=feature_info
        )
        
    except Exception as e:
        logger.error(f"Error loading model {request.file_path}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")
    

@router.post("/load-multiple", response_model=LoadMultipleModelsResponse)
async def load_multiple_models(request: LoadMultipleModelsRequest):
    """Lädt mehrere Models auf einmal"""
    results = []
    success_count = 0
    error_count = 0
    model_ids = []
    joint_ranges= {}
    
    for file_path in request.file_paths:
        try:
            model_id = model_service.load_selected_model(file_path)
            feature_info = model_service.get_model_features(model_id)
            
            results.append(LoadModelResponse(
                success=True,
                model_id=model_id,
                message="Model loaded successfully",
                model_info={"model_id": model_id},
                feature_info=feature_info
            ))
            model_ids.append(model_id)
            success_count += 1
            
        except Exception as e:
            results.append(LoadModelResponse(
                success=False,
                model_id="",
                message=f"Failed to load: {str(e)}",
                model_info={},
                feature_info={}
            ))
            error_count += 1
    # Phase 2: Kompatibilitätsprüfung (nur wenn Models geladen wurden)
    if model_ids:
        compatibility_result = model_service.validate_model_compatibility(model_ids)
        
        if not compatibility_result["compatible"]:
            # Models sind NICHT kompatibel -> alle entladen
            logger.warning(f"Models are incompatible: {compatibility_result['message']}")
            
            # Alle geladenen Models entladen
            for model_id in model_ids:
                try:
                    model_service.unload_model(model_id)
                    logger.info(f"Unloaded incompatible model: {model_id}")
                except Exception as unload_error:
                    logger.error(f"Error unloading model {model_id}: {unload_error}")
            
            # Alle Results als Fehler markieren
            for result in results:
                if result.success:
                    result.success = False
                    result.message = f"Model unloaded due to incompatibility: {compatibility_result['message']}"
                    result.model_id = ""
                    result.feature_info = {}
            
            return LoadMultipleModelsResponse(
                results=results,
                success_count=0,
                error_count=len(results),
                message=f"Models are incompatible and were unloaded: {compatibility_result['message']}"
            )
        
        else:
            # Models sind kompatibel
            joint_ranges = model_service._calculate_joint_feature_ranges(results)
            print(f"Joint feature ranges: {joint_ranges}")
            message = "All models loaded successfully and are compatible."
    
    else:
        # Keine Models erfolgreich geladen
        message = "No models could be loaded."

    return LoadMultipleModelsResponse(
        results=results,
        success_count=success_count,
        error_count=error_count,
        message=message, 
        joint_feature_ranges=joint_ranges
    )
@router.get("/loaded", response_model=LoadedModelsResponse)
async def get_loaded_models():
    """
    Gibt alle aktuell geladenen Models zurück
    """
    try:
        loaded_models = model_service.get_loaded_models()
        
        logger.info(f"Currently {len(loaded_models)} models loaded")
        
        return LoadedModelsResponse(
            loaded_models=loaded_models,
            total_count=len(loaded_models)
        )
        
    except Exception as e:
        logger.error(f"Error getting loaded models: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get loaded models: {str(e)}")

@router.get("/features/{model_id}")
async def get_model_features(model_id: str):
    """
    Gibt Feature-Informationen für ein spezifisches Model zurück
    """
    try:
        feature_info = model_service.get_model_features(model_id)
        
        logger.info(f"Retrieved features for model: {model_id}")
        
        return feature_info
        
    except ValueError as e:
        logger.error(f"Model not found: {model_id}")
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting features for model {model_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get model features: {str(e)}")

@router.post("/validate-compatibility", response_model=ModelCompatibilityResponse)
async def validate_model_compatibility(request: ModelCompatibilityRequest):
    """
    Prüft ob die ausgewählten Models kompatibel sind
    """
    try:
        result = model_service.validate_model_compatibility(request.model_ids)
        
        logger.info(f"Compatibility check for models {request.model_ids}: {result['compatible']}")
        
        return ModelCompatibilityResponse(
            compatible=result["compatible"],
            message=result["message"]
        )
        
    except Exception as e:
        logger.error(f"Error validating compatibility: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to validate compatibility: {str(e)}")
from pydantic import BaseModel
from typing import List

class UnloadModelsRequest(BaseModel):
    model_ids: List[str]  # Liste von Model-IDs, die entladen werden sollen

@router.delete("/unload")
async def unload_models(request: UnloadModelsRequest):
    """
    Entlädt mehrere Modelle aus dem Speicher
    """
    try:
        unloaded_models = []
        not_found_models = []

        for model_id in request.model_ids:
            success = model_service.unload_model(model_id)
            if success:
                logger.info(f"Successfully unloaded model: {model_id}")
                unloaded_models.append(model_id)
            else:
                logger.warning(f"Model not found for unloading: {model_id}")
                not_found_models.append(model_id)

        if not_found_models:
            return {
                "success": False,
                "message": f"Some models could not be unloaded: {not_found_models}",
                "unloaded_models": unloaded_models,
                "not_found_models": not_found_models
            }

        return {
            "success": True,
            "message": "All models unloaded successfully",
            "unloaded_models": unloaded_models
        }

    except Exception as e:
        logger.error(f"Error unloading models: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to unload models: {str(e)}")