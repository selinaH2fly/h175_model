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

class PlotterService:



    def calculate_plot(self, feature_values: Dict[str, float], feature_ranges: Dict[str, Any]) -> Dict[str, Any]:
        loaded_models = model_service.get_loaded_models()
        model_ids = [model["model_id"] for model in loaded_models]
        models = [model_service.get_model_by_id(model_id) for model_id in model_ids]
        grids, pdps = self.get_grid_and_pdp(models, feature_values, feature_ranges)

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
                    "pdp": pdps[model_index]['pred_mean'][feature_index].tolist(),  
                    "train_x": pdps[model_index]['train_x'][feature_index].tolist(),  
                    "train_y": pdps[model_index]['train_y'][feature_index].tolist(),  
                    "pdp_std": pdps[model_index]['pred_sd'][feature_index].tolist()  
                }
                model_data["features"].append(feature_data)

            plot_data["models"].append(model_data)


        return plot_data
    ## GRID IS FIXED VALUE 
    def _create_grid(self, feature_name, feature_ranges) -> np.ndarray:
        range_curr_feature = feature_ranges[feature_name]
        return np.linspace(range_curr_feature[0], range_curr_feature[1], 100)
    def _merge_arrays(self, fixed_values, grid, index):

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
    def _predict(self, model, merged_array, feature_index):
        merged_array_normalized = self.normalize_tensor(merged_array, model.input_data_mean, model.input_data_std)
        merged_tensor = torch.tensor(merged_array_normalized, dtype=torch.float)
        model.model.eval()
        model.likelihood.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            model_output = model.model(merged_tensor)
            predictions_mean = model.likelihood(model_output).mean.numpy()
            predictions_sd = model.likelihood(model_output).stddev.numpy()

        predictions_mean = self.denormalize_preds(predictions_mean, model.target_data_mean, model.target_data_std)
        predictions_sd = self.denormalize_preds(predictions_sd, model.target_data_mean, model.target_data_std)
        
        # Get training data for the current feature only
        train_x_full = self.denormalize_preds(model.model.train_inputs[0].numpy(), model.input_data_mean, model.input_data_std)
        train_y_full = self.denormalize_preds(model.model.train_targets.numpy(), model.target_data_mean, model.target_data_std)
        
        # Extract only the current feature column for observed data
        train_x_feature = train_x_full[:, feature_index]  # Only the current feature values
        train_y = train_y_full  # Corresponding target values

        return train_x_feature, train_y, predictions_mean, predictions_sd


    def get_grid_and_pdp(self, models, feature_values, feature_ranges) -> Dict[str, Any]:
        """
        Retrieves the grid and PDP data for the specified model IDs.
        """
        grids = []
        pdps = []

        for model in models:
            model_grids = []
            model_pdps = {
            'train_x': [],
            'train_y': [],
            'pred_mean': [],
            'pred_sd': []
            }

            for index, feature_name in enumerate(feature_values):
                fixed_values = [v for k, v in feature_values.items() if k != feature_name]
                grid = self._create_grid(feature_name, feature_ranges)
                merged_array = self._merge_arrays(fixed_values, grid, index)
                train_x, train_y, predictions_mean, predictions_sd = self._predict(model, merged_array, index)

                model_grids.append(grid)
                model_pdps['train_x'].append(train_x)
                model_pdps['train_y'].append(train_y)
                model_pdps['pred_mean'].append(predictions_mean)
                model_pdps['pred_sd'].append(predictions_sd)

            grids.append(model_grids)
            pdps.append(model_pdps)

        grids_array = np.array(grids)  # Form: (Number of Models, Number of Features, Grid-Resolution)
        pdps_structured = []
        for model_pdps in pdps:
            model_structured = {
                'train_x': np.array(model_pdps['train_x']),
                'train_y': np.array(model_pdps['train_y']),
                'pred_mean': np.array(model_pdps['pred_mean']),
                'pred_sd': np.array(model_pdps['pred_sd'])
            }
            pdps_structured.append(model_structured)

        return grids_array, pdps_structured

plotter_service = PlotterService()