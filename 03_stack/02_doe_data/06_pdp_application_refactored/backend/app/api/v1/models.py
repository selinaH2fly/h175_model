# backend/app/api/v1/models.py
from fastapi import APIRouter
from app.services.model_service import ModelService

router = APIRouter()
model_service = ModelService() 

@router.get("/available")
async def get_available_models():
    """Gibt alle verfügbaren Model-Dateien aus dem trained_models Ordner zurück"""
    available_models = model_service.get_available_models()
    return {
        "available_models": available_models,
        "total_count": len(available_models)
    }

@router.get("/list")
async def list_models():
    """Gibt alle aktuell geladenen Models zurück"""
    return {"models": model_service.list_models()}

@router.post("/reload-from-directory")
async def reload_models_from_directory():
    """Lädt Models neu aus dem Ordner (für manuelle Aktualisierung)"""
    await model_service.load_models_from_directory()
    return {"success": True, "models": model_service.list_models()}