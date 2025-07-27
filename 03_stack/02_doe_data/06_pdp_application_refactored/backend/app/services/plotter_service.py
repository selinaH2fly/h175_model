# app/services/model_service.py
from pathlib import Path
import os
import sys
from typing import List, Dict, Any
from datetime import datetime
import numpy as np
from app.services.model_service import model_service
# Add path to import GPR modules
current_dir = Path(__file__).parent
gpr_module_path = current_dir.parent.parent.parent.parent.parent / "02_doe_data" / "05_p10_doe_gaussian_regression"
sys.path.append(str(gpr_module_path))
import torch
import gpytorch
# Import GPR classes
# from gpr_model import ExactGPModel_RBF, ExacGPModel_RBF_MultiLenscale, GPRModelContainer
# from file_handling import load_gpr_model
feature_data= {"H2_concentration": 0.76,
"anode_stoich": 9.38,
"current_A":  282.61,
"pressure_anode_inlet": 1.09,
"temp_coolant_outlet": 54.8}

class PlotterService:

    ## WEITER MACHEN
    # aus frontend die feature ranges mit schicken 

    def calculate_plot(self, feature_values: Dict[str, float], feature_ranges: Dict[str, Any]) -> Dict[str, Any]:
        # Hier die Logik zur Berechnung der Plot-Daten implementieren
        loaded_models = model_service.get_loaded_models()
        model_ids = [model["model_id"] for model in loaded_models]
        models = [model_service.get_model_by_id(model_id) for model_id in model_ids]
        grids, pdps = self.get_grid_and_pdp(models, feature_values, feature_ranges)
        print(f"grids: {grids.shape}, pdps: {pdps.shape}")

        plot_data = {"models": []}

        for model_index, model in enumerate(models):
            model_data = {
                "model_id": model_ids[model_index],
                "features": []
            }

            for feature_index, feature_name in enumerate(feature_values.keys()):
                feature_data = {
                    "feature_name": feature_name,
                    "grid": grids[model_index][feature_index].tolist(),  # x-Achse
                    "pdp": pdps[model_index][feature_index].tolist()    # y-Achse
                }
                model_data["features"].append(feature_data)

            plot_data["models"].append(model_data)

        print(f"Plot Data: {plot_data}")
        return plot_data
    
    def _create_grid(self, feature_name, feature_ranges) -> np.ndarray:
        range_curr_feature = feature_ranges[feature_name]
        ### TODO Grid resolution nicht auf 100, sondrn vlt als text feld ? 
        return np.linspace(range_curr_feature[0], range_curr_feature[1], 100)
    def _merge_arrays(self, fixed_values, grid, index):

        ### TODO HIER AUCH GRID ÄNDERN
        tiled_fixed_values = np.tile(fixed_values, (100, 1))
        return np.hstack([tiled_fixed_values[:, :index], grid[:, None], tiled_fixed_values[:, index:]])
    def normalize_tensor(self, array, normalization_mean, normalization_std):
        """
        Normalizes a tensor using the provided mean and standard deviation.
        """
        for index, value in enumerate(array):
            array[index] = (value - normalization_mean.numpy()) / normalization_std.numpy()
        return array
    
    def denormalize_preds(self, predictions, mean, std): 
        predictions_denormalized = predictions * std.numpy() + mean.numpy()
        return predictions_denormalized
    def _predict(self, model, merged_array):
        merged_array_normalized = self.normalize_tensor(merged_array, model.input_data_mean, model.input_data_std)
        merged_tensor = torch.tensor(merged_array_normalized, dtype=torch.float)
        model.model.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            predictions = model.model(merged_tensor).mean.numpy()
        return self.denormalize_preds(predictions, model.target_data_mean, model.target_data_std)


    def get_grid_and_pdp(self, models, feature_values, feature_ranges) -> Dict[str, Any]:
        """
        Retrieves the grid and PDP data for the specified model IDs.
        """
        grids = []
        pdps = []

        for model in models:
            model_grids = []
            model_pdps = []

            for index, feature_name in enumerate(feature_values):
                fixed_values = [v for k, v in feature_values.items() if k != feature_name]
                grid = self._create_grid(feature_name, feature_ranges)
                merged_array = self._merge_arrays(fixed_values, grid, index)
                predictions = self._predict(model, merged_array)

                model_grids.append(grid)
                model_pdps.append(predictions)

            # Füge die Grids und PDPs für das aktuelle Modell hinzu
            grids.append(model_grids)
            pdps.append(model_pdps)

        # Konvertiere die Listen in NumPy-Arrays mit der gewünschten Form
        grids_array = np.array(grids)  # Form: (Anzahl der Modelle, Anzahl der Features, Grid-Resolution)
        pdps_array = np.array(pdps)    # Form: (Anzahl der Modelle, Anzahl der Features, Grid-Resolution)

        return grids_array, pdps_array

plotter_service = PlotterService()