# app/services/model_service.py
from pathlib import Path
import os
import sys
from typing import List, Dict, Any
from datetime import datetime

# Add path to import GPR modules
current_dir = Path(__file__).parent
gpr_module_path = current_dir.parent.parent.parent.parent.parent / "02_doe_data" / "05_p10_doe_gaussian_regression"
sys.path.append(str(gpr_module_path))

# Import GPR classes
from gpr_model import ExactGPModel_RBF, ExactGPModel_RBF_MultiLenscale, GPRModelContainer
from file_handling import load_gpr_model


class ModelService:
    def __init__(self):
        self.models = {}
        self.trained_models_path = self._get_trained_models_path()
        
    def _get_trained_models_path(self) -> Path:
        """
        Bestimmt den Pfad zu den trainierten Models.
        Priorität:
        1. Environment Variable MODELS_DIRECTORY (für Container)
        2. Relative Pfad zum lokalen 05_trained_models Ordner (für lokale Entwicklung)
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

    
    def get_available_models(self):
        """Gibt alle verfügbaren .pth/.pkl Model-Dateien MIT Feature-Informationen zurück"""
        if not self.trained_models_path.exists():
            print(f"Models directory not found: {self.trained_models_path}")
            return []
        
        # Rekursiv nach .pth und .pkl Dateien suchen (** = rekursiv)
        model_files = list(self.trained_models_path.glob("**/*.pth"))
        model_files.extend(list(self.trained_models_path.glob("**/*.pkl")))
        
        print(f"Found {len(model_files)} model files in {self.trained_models_path}")
        
        # Liste mit Model-Informationen UND Features erstellen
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
                
                # Features aus Model extrahieren (ohne vollständiges Laden)
                try:
                    feature_info = self._extract_features_from_file(str(model_file))
                    model_info.update(feature_info)
                    print(f"Extracted features for {model_file.name}: {feature_info.get('feature_names', [])}")
                except Exception as e:
                    print(f"Warning: Could not extract features from {model_file}: {e}")
                    model_info.update({
                        "feature_names": [],
                        "target_name": "Unknown",
                        "model_type": "Unknown",
                        "features_available": False,
                        "num_features": 0
                    })
                
                available_models.append(model_info)
                
            except Exception as e:
                print(f"Error reading model file {model_file}: {e}")
        
        print(f"Total available models with features: {len(available_models)}")
        return available_models

    def _extract_features_from_file(self, file_path: str) -> Dict:
        """Extrahiert nur die Feature-Informationen aus einer Model-Datei ohne vollständiges Laden"""
        try:
            import torch
            
            # Nur das save_dict laden, nicht das komplette Model
            save_dict = torch.load(file_path, map_location='cpu')
            
            # Feature-Namen extrahieren
            feature_names = save_dict.get('feature_names', [])
            

            #####TODO TARGET NOCHMAL ANSCHAUEN NUR SO LARI FARI ####
            # Target-Name extrahieren (mit verschiedenen möglichen Keys)
            target_name = None
            possible_target_keys = ['Target', 'target', 'target_name', 'target_column', 'y_name', 'output_name']
            for key in possible_target_keys:
                if key in save_dict:
                    target_name = save_dict[key]
                    break
            
            if target_name is None:
                # Fallback: Aus Dateinamen ableiten
                filename = Path(file_path).stem.lower()
                if 'pressure' in filename:
                    target_name = 'pressure_drop'
                elif 'temperature' in filename:
                    target_name = 'temperature'
                elif 'voltage' in filename:
                    target_name = 'cell_voltage'
                elif 'anode' in filename and 'pressure' in filename:
                    target_name = 'anode_pressure_drop'
                elif 'cathode' in filename and 'pressure' in filename:
                    target_name = 'cathode_pressure_drop'
                else:
                    target_name = 'Unknown'
            
            # Weitere Metadaten extrahieren
            model_type = save_dict.get('model_type', 'Unknown')
            
            # Zusätzliche Informationen
            input_data_mean = save_dict.get('input_data_mean')
            input_data_std = save_dict.get('input_data_std')
            target_data_mean = save_dict.get('target_data_mean')
            target_data_std = save_dict.get('target_data_std')
            
            return {
                "feature_names": feature_names,
                "target_name": target_name,
                "model_type": model_type,
                "features_available": True,
                "num_features": len(feature_names),
                "input_data_mean": input_data_mean.tolist() if hasattr(input_data_mean, 'tolist') else input_data_mean,
                "input_data_std": input_data_std.tolist() if hasattr(input_data_std, 'tolist') else input_data_std,
                "target_data_mean": float(target_data_mean) if target_data_mean is not None else None,
                "target_data_std": float(target_data_std) if target_data_std is not None else None,
            }
            
        except Exception as e:
            print(f"Error extracting features from {file_path}: {e}")
            return {
                "feature_names": [],
                "target_name": "Unknown",
                "model_type": "Unknown",
                "features_available": False,
                "num_features": 0,
                "input_data_mean": None,
                "input_data_std": None,
                "target_data_mean": None,
                "target_data_std": None,
            }
    def load_selected_model(self, file_path: str) -> str:
            """
            Lädt ein ausgewähltes GPR Model und gibt die Model-ID zurück
            """
            # Generate model ID from file path
            model_id = self._generate_model_id(file_path)
            
            # Check if already loaded
            if model_id in self.models:
                print(f"Model {model_id} already loaded")
                return model_id
            
            try:
                print(f"Loading GPR model from: {file_path}")
                
                # Use load_gpr_model function 
                gpr_model_container = load_gpr_model(file_path)
                
                if gpr_model_container is None:
                    raise ValueError(f"Failed to load GPR model from {file_path}")
                
                # Store in models dictionary
                self.models[model_id] = gpr_model_container
                
                print(f"Successfully loaded GPR model: {model_id}")
                print(f"   Model type: {type(gpr_model_container.model).__name__}")
                print(f"   Feature names: {gpr_model_container.feature_names}")
                
                return model_id
                
            except Exception as e:
                print(f"Failed to load model {file_path}: {e}")
                raise ValueError(f"Failed to load model: {e}")
    def get_model_by_id(self, model_id: str) -> Any:
        """
        Gibt das Modell mit der angegebenen model_id zurück.
        """
        try:
            model = self.models.get(model_id)
            if model:
                return model
            else:
                print(f"Model with ID {model_id} not found.")
                return None
        except Exception as e:
            print(f"Error retrieving model with ID {model_id}: {e}")
            return None
        
    def get_loaded_models(self) -> List[Dict]:
        """Gibt alle aktuell geladenen GPR Models zurück"""
        loaded_models = []
        
        for model_id, gpr_container in self.models.items():
            try:
                model_info = {
                    'model_id': model_id,
                    'model_type': type(gpr_container.model).__name__,
                    'feature_names': gpr_container.feature_names,
                    'target_name': getattr(gpr_container.model, 'target_name', 'cell voltage'),
                    'loaded_at': datetime.now().isoformat(),  # You might want to store this when loading
                }
                loaded_models.append(model_info)
            except Exception as e:
                print(f"Error getting info for model {model_id}: {e}")
        
        return loaded_models
    
    def unload_model(self, model_id: str) -> bool:
        """Entlädt ein GPR Model aus dem Speicher"""
        if model_id in self.models:
            del self.models[model_id]
            print(f"Unloaded GPR model: {model_id}")
            return True
        return False
    
    def _generate_model_id(self, file_path: str) -> str:
        """Generiert eine eindeutige Model-ID basierend auf dem Dateipfad"""
        path = Path(file_path)
        
        # Try to create meaningful ID from path
        if self.trained_models_path in path.parents:
            relative_path = path.relative_to(self.trained_models_path)
        else:
            relative_path = path
        
        # Create ID from path without extension
        model_id = str(relative_path.with_suffix("")).replace("/", "_").replace("\\", "_")
        
        # Add timestamp if ID already exists
        if model_id in self.models:
            timestamp = datetime.now().strftime("%H%M%S")
            model_id = f"{model_id}_{timestamp}"
        
        return model_id
    def validate_model_compatibility(self, model_ids: List[str]) -> Dict:
        """
        Prüft ob die ausgewählten GPR Models kompatibel sind
        Basierend auf Feature-Namen Vergleich
        """
        if len(model_ids) < 2:
            return {"compatible": True, "message": "Single model selected"}
        
        # Get first model's features as reference
        first_model_container = self.models.get(model_ids[0])
        if not first_model_container:
            return {"compatible": False, "message": f"Model {model_ids[0]} not found"}
        
        reference_features = first_model_container.feature_names
        
        # Check all other models
        for model_id in model_ids[1:]:
            model_container = self.models.get(model_id)
            if not model_container:
                return {"compatible": False, "message": f"Model {model_id} not found"}
            
            model_features = model_container.feature_names
            if reference_features != model_features:
                return {
                    "compatible": False, 
                    "message": f"Feature mismatch between models."
                }
        
        return {"compatible": True, "message": "All models have compatible features"}
    
    
    def get_model_features(self, model_id: str) -> Dict:
        """Gibt Feature-Informationen für ein geladenes Model zurück"""
        if model_id not in self.models:
            raise ValueError(f"Model {model_id} not loaded")
        
        gpr_container = self.models[model_id]
        # Get feature ranges from denormalized input (similar to original code)
        try:
            denormalized_data = self.denormalize_input(gpr_container.model.train_inputs, gpr_container.input_data_mean, gpr_container.input_data_std)
            print(f"Denormalized data shape: {denormalized_data.shape}")
            feature_ranges = self._calculate_feature_ranges(denormalized_data, gpr_container.feature_names)
            print(feature_ranges)
        except Exception as e:
            print(f"Warning: Could not calculate feature ranges: {e}")
            # Fallback to default ranges
            feature_ranges = {name: (0.0, 1.0) for name in gpr_container.feature_names}
            
        return {
            'model_id': model_id,
            'feature_names': gpr_container.feature_names,
            'feature_ranges': feature_ranges,
            'target_name': getattr(gpr_container.model, 'target_name', 'target')
        }
    
    def _calculate_joint_feature_ranges(self, results):
        """Berechnet gemeinsame Feature-Ranges für mehrere Models"""
        if not results or len(results) < 2:
            return {}

        # Alle feature_ranges sammeln
        feature_ranges_list = [r.feature_info.get("feature_ranges", {}) for r in results if r.success]
        if not feature_ranges_list:
            return {}

        joint_ranges = {}
        # Alle Feature-Namen (Annahme: gleich, da kompatibel)
        feature_names = feature_ranges_list[0].keys()
        for feature in feature_names:
            mins = [fr[feature][0] for fr in feature_ranges_list if feature in fr]
            maxs = [fr[feature][1] for fr in feature_ranges_list if feature in fr]
            joint_ranges[feature] = [min(mins), max(maxs)]
        return joint_ranges

    def _calculate_feature_ranges(self, data, feature_names) -> Dict[str, tuple]:
        """Berechnet Min/Max Ranges für Features aus den Daten"""
        feature_ranges = {}
        
        for i, feature_name in enumerate(feature_names):
            try:
                if hasattr(data, 'shape') and len(data.shape) > 1:
                    # 2D array - get column
                    feature_data = data[:, i]
                else:
                    # 1D array or other format
                    feature_data = data[i] if len(data) > i else [0, 1]
                
                min_val = float(feature_data.min()) if hasattr(feature_data, 'min') else 0.0
                max_val = float(feature_data.max()) if hasattr(feature_data, 'max') else 1.0
                min_val = round(min_val, 2)
                max_val = round(max_val, 2)
                
                feature_ranges[feature_name] = (min_val, max_val)
            except Exception as e:
                print(f"Warning: Could not calculate range for {feature_name}: {e}")
                feature_ranges[feature_name] = (0.0, 1.0)
        
        return feature_ranges
    def denormalize_input(self, train_inputs, mean, std): 
        return train_inputs[0] * std + mean
    
    
model_service = ModelService()
# print(gpr_module_path)    
# ms=ModelService()
# av_model=ms.get_available_models()
# id = ms.load_selected_model(av_model[0]['file_path'])
# ms.unload_model(id)
# id1 = ms.load_selected_model(av_model[0]['file_path'])
# #id2= ms.load_selected_model(av_model[1]['file_path'])
# loaded = ms.get_loaded_models()
# #msg = ms.validate_model_compatibility([id1, id2])
# #print(msg)

# ms.get_model_features(id1)