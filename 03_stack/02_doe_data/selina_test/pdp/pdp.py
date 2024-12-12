import numpy as np
import torch
import csv
import gpytorch
import matplotlib.pyplot as plt
import time


class PartialDependencePlotter:
    #def __init__(self, parent, model_container, input):
    def __init__(self, target, model_container, input):

        ####TARGET irgendwo änders hin machen -->ÄNDERN
        self.target = target
        self.model = model_container.model
        self.train_inputs = model_container.model.train_inputs[0]

        self.feature_names = model_container.feature_names 
        self.input_data_mean = model_container.input_data_mean, 
        self.input_data_std = model_container.input_data_std, 
        self.target_data_mean = model_container.target_data_mean
        self.target_data_std = model_container.target_data_std
        self.feature_ranges = None
        self.input = input

    def get_feature_ranges(self, features, X): 
        result_dict = {}
        transposed_X = X.T
        for index, value in enumerate(features): 
            #########RRRUUUUUNDEN 
            #####
            #####
            result_dict[value] = [round(transposed_X[index].min()), round(transposed_X[index].max())] 
            #########RRRUUUUUNDEN 
            #####
            #####
        return result_dict


    def get_fixed_value(self, features, input_normalization, feature_names): 
        fixed_feature = features['fixed Value']
        fixed_value = features[f"{fixed_feature}"]
        if fixed_feature is not None:
            fixed_feature_index = feature_names.index(fixed_feature)
            fixed_value_norm = (fixed_value - input_normalization[0][fixed_feature_index]) / input_normalization[1][fixed_feature_index]

        else:
            fixed_feature_index = None
            fixed_value_norm = None
        return fixed_feature_index, fixed_value, fixed_value_norm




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

    def plot(self, input_normalization, fixed_feature=None, fixed_value=400):
        num_features = len(self.feature_names)
        fig, axes = self.create_subplots(num_features)

        fixed_feature_index = self.feature_names.index(fixed_feature) if fixed_feature else None
        fixed_value_norm = (fixed_value - input_normalization[0][fixed_feature_index]) / input_normalization[1][fixed_feature_index] if fixed_feature else None
        values = list(self.input.values())[2:]

        # In einen numpy-Array konvertieren
        test = np.array(values)
        train_x_np = test.reshape(1, 8)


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
        plt.show()
        plt.close()
        return fig, axes

    def create_subplots(self, num_features):
        fig, axes = plt.subplots(int(np.ceil(num_features / 2)), 2, figsize=(12, 12))
        fig.subplots_adjust(hspace=2)
        fig.suptitle('GPR DoE Model - Partial Dependence Plots')
        return fig, axes
    






    def partial_dependence(model, X, feature_index, fixed_feature_index=None, fixed_value=None, grid_resolution=100):
        """
        Calculate partial dependence for a given feature with one feature fixed.
        
        Parameters:
        - model: The trained gpytorch model.
        - X: The input data as a numpy array or torch tensor.
        - feature_index: The index of the feature to vary.
        - fixed_feature_index: The index of the feature to fix.
        - fixed_value: The value to fix the specified feature at.
        - grid_resolution: The number of points to evaluate.

        Returns:
        - grid: The values of the feature.
        - pdp: The partial dependence values.
        """
        # Calculate the range of the feature
        feature_min, feature_max = X[:, feature_index].min(), X[:, feature_index].max()
        grid = np.linspace(feature_min, feature_max, grid_resolution)
        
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
        model.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            predictions = model(X_temp).mean.numpy()
        
        # Average the predictions across the samples for each grid value
        pdp = predictions.reshape(grid_resolution, X.shape[0]).mean(axis=1)
        
        return grid, pdp

    # Partial dependence plots
    def plot_partial_dependence(self,model, train_x_tensor, feature_names,fixed_feature_index,fixed_value_norm, target='voltage', input_normalization=(0, 1), target_normalization=(0, 1), fixed_feature=None, fixed_value=400):

        # Making predictions
        model.eval()



        # Convert the training data to a numpy array for easier manipulation
        train_x_np = train_x_tensor.numpy()

        # Number of features
        num_features = len(feature_names)

        # Create subplots with 2 columns
        fig, axes = plt.subplots(int(np.ceil(num_features / 2)), 2, figsize=(12, 12))

        # Adjust the layout
        fig.subplots_adjust(hspace=2)

        # Create figure title
        fig.suptitle('GPR DoE Model - Partial Dependence Plots')

        # Loop through each feature and plot its partial dependence TODO: Make agnostic to the number of features
        for i in range(num_features):
            if i != fixed_feature_index:  # Skip the fixed feature

                # Calculate the partial dependence
                grid, pdp = self.partial_dependence(model, train_x_np, i, fixed_feature_index=fixed_feature_index, fixed_value=fixed_value_norm)

                # Denormalize the grid and pdp values
                grid = grid * np.array(input_normalization[1][i]) + np.array(input_normalization[0][i])
                pdp = pdp * np.array(target_normalization[1]) + np.array(target_normalization[0])

                # Plot the partial dependence
                ax = axes[i // 2, i % 2]
                ax.plot(grid, pdp)

                # Set the axes labels
                ax.set_ylabel(f'{target}')
                ax.set_xlabel(f'{feature_names[i]}')

                ax.grid(True, zorder=1)

                # Save the grid and pdp values to a .csv file
                with open(f'partial_dependence_analysis/partial_dependence_data/pdp_data_{feature_names[i]}_{fixed_feature}_{fixed_value}.csv', 'w', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerows(zip(grid, pdp))
            else:
                # Write the fixed feature value in the subplot in bold
                ax = axes[i // 2, i % 2]
                ax.text(0.5, 0.5, f'{fixed_feature} fixed at {fixed_value}', horizontalalignment='center', verticalalignment='center', transform=ax.transAxes, fontsize=12, fontweight='bold')


        # Remove empty subplot (if any)
        if len(axes.flatten()) > num_features:
            fig.delaxes(axes.flatten()[-1])

        # Unify the y-axis limits to min and max values of the subplots (excluding the fixed feature subplot!)
        y_min = np.floor((np.min([ax.get_ylim()[0] for ax in axes.flatten() if ax.get_ylim()[0] != 0]) * 0.9) * 10) / 10
        y_max = np.ceil((np.max([ax.get_ylim()[1] for ax in axes.flatten() if ax.get_ylim()[1] != 1]) * 1.1) * 10) / 10
        # y_min = 0.4
        # y_max = 0.7
        for ax in axes.flatten():
            ax.set_ylim([y_min, y_max])

        # Finalize the layout
        plt.tight_layout()

        # Draw the canvas
        fig.canvas.draw()

        # Save the figure with title according to the fixed feature value to the partial dependence plots folder
        if fixed_feature is not None:
            plt.savefig(f'partial_dependence_analysis/partial_dependence_plots/pdp_plot_{fixed_feature}_{fixed_value}.png', bbox_inches='tight')    
        else:
            plt.savefig(f'partial_dependence_analysis/partial_dependence_plots/pdp_plot.png', bbox_inches='tight')

        # Close the figure
        plt.close()