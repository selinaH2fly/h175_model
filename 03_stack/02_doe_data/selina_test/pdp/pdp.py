import numpy as np
import torch
import csv
import gpytorch
import matplotlib.pyplot as plt
import time


class PartialDependencePlotter:
    def __init__(self, model, input, feature_names, target='voltage', input_normalization=(0, 1), target_normalization=(0, 1)):
        self.model = model
        self.input = input
        self.feature_names = feature_names
        self.target = target
        self.input_normalization = input_normalization
        self.target_normalization = target_normalization

    def create_grid(self, X, feature_index, grid_resolution=100):
        feature_min, feature_max = X[:, feature_index].min(), X[:, feature_index].max()
        return np.linspace(feature_min, feature_max, grid_resolution)

    def fix_feature_values(self, X, fixed_feature_index, fixed_value, grid_resolution):
        X_temp = np.tile(X, (grid_resolution, 1))
        X_temp[:, fixed_feature_index] = fixed_value
        return X_temp

    def partial_dependence(self, X, feature_index, fixed_feature_index=None, fixed_value=None, grid_resolution=100):
        #(100,)
        grid = self.create_grid(X, feature_index, grid_resolution)
        #(200,8)
        # Create a tiled array to hold the variations
        X_temp = np.tile(X, (grid_resolution, 1))

        # Replace the values of the feature with the grid values
        for i, value in enumerate(grid):
            X_temp[i * X.shape[0]:(i + 1) * X.shape[0], feature_index] = value

        # Fix the specific feature value if provided
        if fixed_feature_index is not None and fixed_value is not None:
            X_temp[:, fixed_feature_index] = fixed_value
        
        # Convert to torch tensor
        X_temp = torch.tensor(X_temp, dtype=torch.float)
        
        # Compute the predictions
        self.model.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            predictions = self.model(X_temp).mean.numpy()
        
        # Average the predictions across the samples for each grid value
        pdp = predictions.reshape(grid_resolution, X.shape[0]).mean(axis=1)
        
        return grid, pdp


    def plot_pdp_for_feature(self, ax, grid, pdp, feature_name, index):

        grid = grid * np.array(self.input_normalization[1][index]) + np.array(self.input_normalization[0][index])
        pdp = pdp * np.array(self.target_normalization[1]) + np.array(self.target_normalization[0])
        ax.plot(grid, pdp)
        ax.set_xlabel(feature_name)
        ax.set_ylabel(self.target)
        ax.grid(True)

    def plot(self, fixed_feature=None, fixed_value=400):
        num_features = len(self.feature_names)
        fig, axes = self.create_subplots(num_features)

        fixed_feature_index = self.feature_names.index(fixed_feature) if fixed_feature else None
        fixed_value_norm = (fixed_value - self.input_normalization[0][fixed_feature_index]) / self.input_normalization[1][fixed_feature_index] if fixed_feature else None

        train_x_np = self.input.numpy()

        for i in range(num_features):
            if i != fixed_feature_index:
                start = time.time()
                grid, pdp = self.partial_dependence(train_x_np, i, fixed_feature_index=fixed_feature_index, fixed_value=fixed_value_norm)
                end = time.time()
                print(f"time for feature: {i} ", end - start)
                self.plot_pdp_for_feature(axes[i // 2, i % 2], grid, pdp, self.feature_names[i], i)
            else:
                ax = axes[i // 2, i % 2]
                ax.text(0.5, 0.5, f'{fixed_feature} fixed at {fixed_value}', horizontalalignment='center', verticalalignment='center', transform=ax.transAxes, fontsize=12, fontweight='bold')

        y_min = np.floor((np.min([ax.get_ylim()[0] for ax in axes.flatten() if ax.get_ylim()[0] != 0]) * 0.9) * 10) / 10
        y_max = np.ceil((np.max([ax.get_ylim()[1] for ax in axes.flatten() if ax.get_ylim()[1] != 1]) * 1.1) * 10) / 10
        for ax in axes.flatten():
            ax.set_ylim([y_min, y_max])

        plt.tight_layout()
        #plt.show()
        plt.close()
        return fig, axes

    def create_subplots(self, num_features):
        fig, axes = plt.subplots(int(np.ceil(num_features / 2)), 2, figsize=(12, 12))
        fig.subplots_adjust(hspace=2)
        fig.suptitle('Partial Dependence Plots')
        return fig, axes
    




