
import numpy as np
import torch
import gpytorch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model.model import Modelcontainer
from gui.config import *

class PartialDependencePlotter(Modelcontainer):
    def __init__(self, target, grid_resolution, feature_ranges, input):

        self.target = target
        self.grid_resolution = grid_resolution
        self.feature_ranges = feature_ranges
        self.feature_ranges_two_models = None

        self.input = input
        self.first_plot_done = False



    def set_default_values(self, data: dict) -> dict:
        return ({key: round((value[0] + value[1]) / 2, 2) for key, value in data.items()})



    def normalize_tensor(self, array, normalization): 
        
        for index, value in enumerate(array):
            array[index] = (value - normalization[0].numpy()) /normalization[1].numpy()
        return array

    def denormalize_preds(self, predictions, target_normalization): 
        predictions_denormalized = predictions *target_normalization[1].numpy() + target_normalization[0].numpy()
        return predictions_denormalized

    def create_subplots(self, title, num_features, model):
        fig, axes = plt.subplots(int(np.ceil(num_features / 2)), 2, figsize=(15, 15))
        axes = axes.flatten()

        fig.subplots_adjust(hspace=0.2)
        fig.suptitle(title)
        for ax, name in zip(axes, model.model.feature_names):  
            ax.set_xlabel(f"{name}")
            ax.set_ylabel(f'{self.target}')
            ax.grid(True, zorder=1)

        return fig, axes
    
    def _create_grid(self, feature_name):
        if self.feature_ranges_two_models:
            range_curr_feature = self.feature_ranges_two_models[feature_name]

        else:  
            range_curr_feature = self.feature_ranges[feature_name]
        return np.linspace(range_curr_feature[0], range_curr_feature[1], self.grid_resolution)

    def _merge_arrays(self, fixed_values, grid, index):
        tiled_fixed_values = np.tile(fixed_values, (self.grid_resolution, 1))
        return np.hstack([tiled_fixed_values[:, :index], grid[:, None], tiled_fixed_values[:, index:]])
    
    def _predict(self, model_container, merged_array):
        if isinstance(model_container, list): 
            model_container=model_container[0]
        merged_array_normalized = self.normalize_tensor(merged_array, model_container.input_normalization)
        merged_tensor = torch.tensor(merged_array_normalized, dtype=torch.float)
        model_container.model.model.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            predictions = model_container.model.model(merged_tensor).mean.numpy()
        return self.denormalize_preds(predictions, model_container.target_normalization)

    def calc_pdp(self, model_container): 
        grids = []
        pdps=[]
        for (index, value)in enumerate(self.input):
            # fixed values for pdp 
            fixed_values = [v for k, v in self.input.items() if k != value]
            # create grid for variable value (the one which isnt a fixed value)
            grid = self._create_grid(value)
            merged_array = self._merge_arrays(fixed_values, grid, index)
            predictions = self._predict(model_container, merged_array)

            grids.append(grid)
            pdps.append(predictions)
        return grids, pdps
    
  
    def _check_extrapol(self, value, grid, model, index): 
        if index is not None: 
            if  max(list(self.feature_ranges.values())[index]) < value or value < min(list(self.feature_ranges.values())[index]):
                
                return True

        else: 
            if  max(grid) < value or value < min(grid):
                return True
                

                
    def _update_plot(self, ax, grid, pred, curr_value, col, count, index=None):
            extra_y = np.interp(curr_value, grid, pred)  
            alph=1
            if self._check_extrapol(curr_value, grid, count, index):
                col=COLORS['extrapolated_plot']
                alph=0.3
                print(f"\n\n Warning: {count}. Model extrapolated for Feature {list(self.feature_ranges.keys())[index]} \n\n")
            
            ax.scatter(curr_value, extra_y, color=col, alpha=alph, label=f'{count}. Modell ({curr_value:.2f}, {extra_y:.4f})', zorder=index)
            ax.plot(grid, pred, color=col, alpha=alph, zorder=index)
            

    def _remove_plots(self, ax, second_model=True):
        for attr in ["lines", "texts", "collections"]:
            items = getattr(ax, attr, [])
            if second_model and items:  
                items[0].remove()

            else:
                for item in items:
                    item.remove()

    def plot_pdps(self, grids, pdps, axes, figure, index=None):
        color=[COLORS['plot1'], COLORS['plot2']]
        count=1



        if index ==1: 
          self.first_plot_done = True 
 
        if index is not None:
                for index_1, (ax, grid, pred, curr_value) in enumerate(zip(axes, grids[index], pdps[index], self.input.values())): 
                    if self.first_plot_done: 
                        self._remove_plots(ax, second_model=True)     
                    self._update_plot(ax, grid, pred, curr_value, color[index], index+1, index=index_1)
                    ax.legend()
                count+=1
                self.first_plot_done = True 
        else:
            for index_2, (ax, grid, pred, curr_value) in enumerate(zip(axes, grids, pdps, self.input.values())): 
                    self._remove_plots(ax, second_model=False)
                    self._update_plot(ax, grid, pred, curr_value, color[0], count, index=index_2)
                    ax.legend()

            self.first_plot_done = False
  
  

        plt.tight_layout()

        plt.pause(0.000000000001)
        return axes, figure
  

    # get min max from denorm train input for feature ranges    
    def get_feature_ranges(self, features, X): 
        result_dict = {}
        X = X[0] if isinstance(X, tuple) else X
        X = X.numpy()
        transposed_X = X.T
        for index, value in enumerate(features): 

            result_dict[value] = [round((transposed_X[index].min()), 2), round((transposed_X[index].max()), 2)] 
 
        return result_dict
