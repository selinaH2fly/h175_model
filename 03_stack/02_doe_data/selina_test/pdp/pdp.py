import numpy as np
import torch
import csv
import gpytorch
import matplotlib.pyplot as plt
import time
from sklearn.inspection import PartialDependenceDisplay

from model.model import Modelcontainer
class PartialDependencePlotter(Modelcontainer):
    #def __init__(self, parent, model_container, input):
    def __init__(self, target, grid_resolution, feature_ranges, input):
        #super().__init__(parent)    

        self.target = target
        """
        self.train_inputs = model_container.model.train_inputs[0]

        self.feature_names = model_container.feature_names 
        self.input_data_mean = model_container.input_data_mean, 
        self.input_data_std = model_container.input_data_std, 
        self.target_data_mean = model_container.target_data_mean
        self.target_data_std = model_container.target_data_std"""
        self.grid_resolution = grid_resolution

        self.feature_ranges = feature_ranges
        self.input = input



    def set_default_values(self, data: dict) -> dict:
        return ({key: (value[0] + value[1]) / 2 for key, value in data.items()})



    def normalize_tensor(self, array, normalization): 
        
        for index, value in enumerate(array):
            array[index] = (value - normalization[0].numpy()) /normalization[1].numpy()
        return array

    def denormalize_preds(self, predictions, target_normalization): 
        predictions_denormalized = predictions *target_normalization[1].numpy() + target_normalization[0].numpy()
        return predictions_denormalized

    def create_subplots(self, num_features, model):
        fig, axes = plt.subplots(int(np.ceil(num_features / 2)), 2, figsize=(12, 12))
        axes = axes.flatten()

        fig.subplots_adjust(hspace=2)
        fig.suptitle('GPR DoE Model - Partial Dependence Plots')
        for ax, name in zip(axes, model.model.feature_names):  
            ax.set_xlabel(f"{name}")
            ax.set_ylabel(f'{self.target}')
        return fig, axes


    def calc_pdp(self,model_container): 
        grids = []
        pdps=[]
        for (index, value)in enumerate(self.input):
            fixed_values = [v for k, v in self.input.items() if k != value]
            #array = np.array(fixed_values).reshape(1, len(fixed_values))

            range_curr_feature = self.feature_ranges[value]
            #print(f"Current Key: {value}")
            #print(f"range_curr_feature: {range_curr_feature}")
            #print(f"Other Values: {fixed_values}")
            grid = np.linspace(range_curr_feature[0], range_curr_feature[1], self.grid_resolution)
            tiled_fixed_values = np.tile(fixed_values, (self.grid_resolution, 1))
            merged_array = np.hstack([tiled_fixed_values[:, :index], grid[:, None], tiled_fixed_values[:, index:]])
            
            # normalize for model
            merged_array_normalized = self.normalize_tensor(merged_array, model_container.input_normalization)

            # Convert to torch tensor
            merged_tensor = torch.tensor(merged_array_normalized, dtype=torch.float)

            # Compute the predictions
            model_container.model.model.eval()
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                predictions =  model_container.model.model(merged_tensor).mean.numpy()

            
            prediction_denormalized= self.denormalize_preds(predictions, model_container.target_normalization)
            grids.append(grid)
            pdps.append(prediction_denormalized)
        return grids, pdps

    def plot_pdps(self, grids, pdps, axes, model):
        for ax, grid, pred, name in zip(axes, grids, pdps, model.model.feature_names):  
            #ax.set_xlabel(f"{name}")
            line, = ax.plot(grid, pred)
            #ax.set_ylabel(f'{self.target}')
        plt.tight_layout()

        return axes
    
    
    def plot_pdps_TEST(self, axes, model):
        lines = []
        for ax, name in zip(axes, model.model.feature_names):
            line, = ax.plot([], [], label=f"{name}")
            #ax.set_xlabel(f"{name}")
            #ax.set_ylabel(f"{self.target}")
            #ax.legend()
            lines.append(line)
        return lines

        
    def get_feature_ranges(self, features, X): 
        result_dict = {}
        X = X[0] if isinstance(X, tuple) else X
        X = X.numpy()
        transposed_X = X.T
        for index, value in enumerate(features): 
            #########RRRUUUUUNDEN 
            #####
            #####
            result_dict[value] = [(transposed_X[index].min()), (transposed_X[index].max())] 
            #########RRRUUUUUNDEN 
            #####
            #####
        return result_dict
