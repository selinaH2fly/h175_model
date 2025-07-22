# app/services/model_service.py
from pathlib import Path
import os

# from app._05_p10_doe_gaussian_regression.models.gpr_model import ExactGPModel_RBF, ExactGPModel_RBF_MultiLenscale, GPRModelContainer
# from filehandling import load_gpr_model

class ModelService:
    def __init__(self):
        self.models = {}
        self.trained_models_path = self._get_trained_models_path()
        # self.models: Dict[str, Modelcontainer] = {}  # model_id -> Modelcontainer
        
    def _get_trained_models_path(self) -> Path:
        """
        Bestimmt den Pfad zu den trainierten Models.
        Priorität:
        1. Environment Variable MODELS_DIRECTORY (für Container)
        2. Relative Pfad zum lokalen 05_trained_models Ordner (für lokale Entwicklung)
        3. Fallback zu ./models im aktuellen Verzeichnis
        """
        # Container/VM: Environment Variable
        models_dir_env = os.getenv("MODELS_DIRECTORY")
        if models_dir_env:
            models_dir = Path(models_dir_env)
            print(f"Using models directory from environment: {models_dir}")
            return models_dir.resolve()
        
        # Lokale Entwicklung: Relative Pfad zu 05_trained_models
        current_dir = Path(__file__).parent  # backend/app/services/
        local_models_dir = current_dir.parent.parent.parent.parent.parent / "05_trained_models"
        
        if local_models_dir.exists():
            print(f"Using local models directory: {local_models_dir}")
            return local_models_dir.resolve()
        
        # Fallback: ./models im aktuellen Working Directory
        fallback_dir = Path("./models")
        print(f"Using fallback models directory: {fallback_dir.resolve()}")
        return fallback_dir.resolve()
    
    def get_available_models(self):
        """Gibt alle verfügbaren .pth/.pkl Model-Dateien aus dem trained_models Ordner zurück"""
        if not self.trained_models_path.exists():
            print(f"Models directory not found: {self.trained_models_path}")
            return []
        
        # Rekursiv nach .pth und .pkl Dateien suchen (** = rekursiv)
        model_files = list(self.trained_models_path.glob("**/*.pth"))
        model_files.extend(list(self.trained_models_path.glob("**/*.pkl")))
        
        print(f"Found {len(model_files)} model files in {self.trained_models_path}")
        
        # Liste mit Model-Informationen erstellen
        available_models = []
        for model_file in model_files:
            try:
                # Relative path für bessere Anzeige
                relative_path = model_file.relative_to(self.trained_models_path)
                
                model_info = {
                    "file_path": str(model_file),
                    "relative_path": str(relative_path),
                    "file_name": model_file.name,
                    "file_extension": model_file.suffix,
                    "file_size": model_file.stat().st_size if model_file.exists() else 0
                }
                available_models.append(model_info)
                
            except Exception as e:
                print(f"Error reading model file {model_file}: {e}")
        
        print(f"Total available models: {len(available_models)}")
        return available_models    
