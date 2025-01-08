import numpy as np
import torch
import csv
import gpytorch
import matplotlib.pyplot as plt
import os

# Computation of partial dependence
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
    # with torch.no_grad(), gpytorch.settings.fast_pred_var():
    #     predictions = model(X_temp).mean()
    #     # predictions = model(X_temp).mean.numpy()
    
    with torch.no_grad(): #disable gradient computation
        predictions = model(X_temp)

    # Average the predictions across the samples for each grid value
    # pdp = predictions.reshape(grid_resolution, X.shape[0]).mean(axis=1)
    # Handle multi-target output
    num_targets = predictions.shape[1] if predictions.ndim > 1 else 1

    # Reshape predictions
    predictions = predictions.view(grid_resolution, X.shape[0], num_targets)

    # Average across samples for each grid value
    pdp = predictions.mean(axis=1)
    
    return grid, pdp

# Partial dependence plots
def plot_partial_dependence(model, train_x_tensor, feature_names, target='voltage', input_normalization=(0, 1), target_normalization=(0, 1), fixed_feature=None, fixed_value=400):

    # Making predictions
    model.eval()

    # Get the index of the fixed feature
    if fixed_feature is not None:
        fixed_feature_index = feature_names.index(fixed_feature)
        fixed_value_norm = (fixed_value - input_normalization[0][fixed_feature_index]) / input_normalization[1][fixed_feature_index]

    else:
        fixed_feature_index = None
        fixed_value_norm = None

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
            grid, pdp = partial_dependence(model, train_x_np, i, fixed_feature_index=fixed_feature_index, fixed_value=fixed_value_norm)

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

# def plot_partial_dependence_multi_target(
#     model, 
#     train_x_tensor, 
#     feature_names, 
#     target,  # Single target (str) or list of targets
#     input_normalization, 
#     target_normalization, 
#     fixed_feature='current_A', 
#     fixed_value=400
# ):
#     """
#     Generate partial dependence plots for single or multiple targets.
#     """
#     model.eval()

#     # Convert the training data to a numpy array for easier manipulation
#     train_x_np = train_x_tensor.numpy()

#     # Ensure `target` is iterable (wrap single target in a list)
#     targets = [target] if isinstance(target, str) else target

#     # Iterate over each target
#     for target_index, target_name in enumerate(targets):
#         # Get the normalization parameters for the current target
#         target_mean = target_normalization[0][target_index] if len(targets) > 1 else target_normalization[0]
#         target_std = target_normalization[1][target_index] if len(targets) > 1 else target_normalization[1]

#         # Number of features
#         num_features = len(feature_names)

#         # Create subplots with 2 columns
#         fig, axes = plt.subplots(int(np.ceil(num_features / 2)), 2, figsize=(12, 12))

#         # Adjust the layout
#         fig.subplots_adjust(hspace=2)

#         # Create figure title
#         fig.suptitle(f'Partial Dependence Plots - {target_name}')

#         # Loop through each feature and plot its partial dependence
#         for i in range(num_features):
#             # Calculate the partial dependence
#             grid, pdp = partial_dependence(model, train_x_np, i, 
#                                            fixed_feature_index=feature_names.index(fixed_feature) if fixed_feature else None,
#                                            fixed_value=(fixed_value - input_normalization[0][feature_names.index(fixed_feature)]) / input_normalization[1][feature_names.index(fixed_feature)] if fixed_feature else None)

#             # Denormalize the grid and pdp values
#             grid = grid * input_normalization[1][i] + input_normalization[0][i]
#             pdp = pdp * target_std + target_mean

#             # Plot the partial dependence
#             ax = axes[i // 2, i % 2]
#             ax.plot(grid, pdp)

#             # Set the axes labels
#             ax.set_ylabel(f'{target_name}')
#             ax.set_xlabel(f'{feature_names[i]}')

#             ax.grid(True, zorder=1)

#             # Save the grid and pdp values to a .csv file
#             target_folder = f'partial_dependence_analysis/{target_name}/data'
#             os.makedirs(target_folder, exist_ok=True)
#             csv_file_path = f'{target_folder}/pdp_data_{feature_names[i]}_{fixed_feature}_{fixed_value}.csv'
#             with open(csv_file_path, 'w', newline='') as file:
#                 writer = csv.writer(file)
#                 writer.writerows(zip(grid, pdp))

#         # Remove empty subplot (if any)
#         if len(axes.flatten()) > num_features:
#             fig.delaxes(axes.flatten()[-1])

#         # Finalize the layout
#         plt.tight_layout()

#         # Save the figure in the target's folder
#         plot_folder = f'partial_dependence_analysis/{target_name}/plots'
#         os.makedirs(plot_folder, exist_ok=True)
#         plt.savefig(f'{plot_folder}/pdp_plot_{fixed_feature}_{fixed_value}.png', bbox_inches='tight')

#         # Close the figure
#         plt.close()


# def plot_partial_dependence_multi_target(model, train_x_tensor, feature_names, target, input_normalization=(0, 1), target_normalization=(0, 1), fixed_feature=None, fixed_value=400):
#     """
#     Generate Partial Dependence Plots (PDPs) for an ANN model.

#     Parameters:
#     - model: Trained ANN model.
#     - train_x_tensor: Input tensor for training data.
#     - feature_names: List of feature names.
#     - target: List of target names (single or multiple).
#     - input_normalization: Tuple (mean, std) for input normalization.
#     - target_normalization: Tuple (mean, std) for target normalization.
#     - fixed_feature: Feature to fix for PDP calculation.
#     - fixed_value: Value at which to fix the specified feature.
#     """

#     # Convert to list if single target (ensures consistent iteration)
#     if isinstance(target, str):
#         target = [target]

#     # Convert normalization tensors to NumPy arrays for consistent operations
#     input_data_mean_np = input_normalization[0].numpy()
#     input_data_std_np = input_normalization[1].numpy()
#     if isinstance(target_normalization[0], torch.Tensor):
#         target_data_mean_np = target_normalization[0].numpy()
#         target_data_std_np = target_normalization[1].numpy()
#     else:
#         target_data_mean_np = target_normalization[0]
#         target_data_std_np = target_normalization[1]

#     # Model evaluation mode
#     model.eval()

#     # Determine the index and normalized value of the fixed feature
#     if fixed_feature is not None:
#         fixed_feature_index = feature_names.index(fixed_feature)
#         fixed_value_norm = (fixed_value - input_data_mean_np[fixed_feature_index]) / input_data_std_np[fixed_feature_index]
#     else:
#         fixed_feature_index = None
#         fixed_value_norm = None

#     # Convert training data to numpy array for easier manipulation
#     train_x_np = train_x_tensor.numpy()

#     # Number of features
#     num_features = len(feature_names)

#     # Loop through each target to create a separate plot
#     for j, current_target in enumerate(target):

#         # Create subplots dynamically: One subplot for each feature
#         fig, axes = plt.subplots(num_features, 1, figsize=(6, 4 * num_features))
#         fig.suptitle(f'Partial Dependence Plots - Target: {current_target}', fontsize=16)

#         # Ensure `axes` is always an array for consistent indexing
#         if num_features == 1:
#             axes = [axes]

#         # Loop through features to compute PDPs
#         for i in range(num_features):
#             if i != fixed_feature_index:  # Skip the fixed feature

#                 # Calculate the partial dependence for the given feature
#                 grid, pdp = partial_dependence(model, train_x_np, i, fixed_feature_index=fixed_feature_index, fixed_value=fixed_value_norm)

#                 # Denormalize the grid and PDP values
#                 grid = grid * input_data_std_np[i] + input_data_mean_np[i]
#                 pdp = pdp[:, j]  # Select current target from multi-target predictions
#                 pdp = pdp * target_data_std_np[j] + target_data_mean_np[j]

#                 # Plot the partial dependence
#                 ax = axes[i]
#                 ax.plot(grid, pdp, label=f'Target: {current_target}')

#                 # Set the axes labels
#                 ax.set_ylabel(f'{current_target}')
#                 ax.set_xlabel(f'{feature_names[i]}')

#                 ax.grid(True, zorder=1)

#                 # Save the grid and pdp values to a CSV file (including target name)
#                 with open(f'partial_dependence_analysis/partial_dependence_data/pdp_data_{feature_names[i]}_{current_target}_{fixed_feature}_{fixed_value}.csv', 'w', newline='') as file:
#                     writer = csv.writer(file)
#                     writer.writerows(zip(grid, pdp))

#             else:
#                 # Write the fixed feature value in the subplot
#                 ax = axes[i]
#                 ax.text(0.5, 0.5, f'{fixed_feature} fixed at {fixed_value}', horizontalalignment='center', verticalalignment='center',
#                         transform=ax.transAxes, fontsize=12, fontweight='bold')
#                 ax.axis('off')

#         # Save the figure for the current target
#         plt.savefig(f'partial_dependence_analysis/partial_dependence_plots/pdp_plot_{fixed_feature}_{fixed_value}_{current_target}.png', bbox_inches='tight')

#         # Close the current figure
#         plt.close()

def plot_partial_dependence_multi_target(
    model, 
    train_x_tensor, 
    feature_names, 
    target, 
    input_normalization=(0, 1), 
    target_normalization=(0, 1), 
    fixed_feature=None, 
    fixed_value=400
):
    """
    Generate Partial Dependence Plots (PDPs) for an ANN model.
    Creates one figure per target with subplots for all input variables.
    """
    # Ensure the target is a list for consistent handling
    if isinstance(target, str):
        target = [target]

    # Denormalize input and target statistics
    input_data_mean_np = input_normalization[0].numpy()
    input_data_std_np = input_normalization[1].numpy()
    target_data_mean_np = np.array(target_normalization[0])
    target_data_std_np = np.array(target_normalization[1])

    # Ensure model is in evaluation mode
    model.eval()

    # Convert training data to NumPy array
    train_x_np = train_x_tensor.numpy()

    # Create main folder and subfolders
    base_folder = 'partial_dependence_analysis'
    data_folder = os.path.join(base_folder, 'partial_dependence_data')
    plots_folder = os.path.join(base_folder, 'partial_dependence_plots')
    os.makedirs(data_folder, exist_ok=True)
    os.makedirs(plots_folder, exist_ok=True)


    # Loop through each target to create separate figures
    for j, current_target in enumerate(target):
        # Determine subplot layout (e.g., 2 columns)
        n_cols = 2
        n_rows = (len(feature_names) + n_cols - 1) // n_cols  # Ceiling division

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows))
        fig.suptitle(f'{current_target} at {fixed_value} {fixed_feature}', fontsize=16)
        axes = axes.flatten()

        # Loop through each feature to create subplots
        for i, feature_name in enumerate(feature_names):
            ax = axes[i]

            # Skip the fixed feature
            if fixed_feature and feature_name == fixed_feature:
                ax.text(
                    0.5, 0.5, f'{fixed_feature} fixed at {fixed_value}',
                    horizontalalignment='center', verticalalignment='center',
                    transform=ax.transAxes, fontsize=12, fontweight='bold'
                )
                ax.axis('off')
                continue

            # Calculate partial dependence
            grid, pdp = partial_dependence(
                model, train_x_np, i,
                fixed_feature_index=feature_names.index(fixed_feature) if fixed_feature else None,
                fixed_value=(fixed_value - input_data_mean_np[feature_names.index(fixed_feature)]) / input_data_std_np[feature_names.index(fixed_feature)] if fixed_feature else None
            )

            # Denormalize grid and PDP
            grid = grid * input_data_std_np[i] + input_data_mean_np[i]
            pdp = pdp[:, j] if pdp.ndim > 1 else pdp
            if target_data_std_np.ndim ==0: # single target case
                pdp= pdp * target_data_std_np + target_data_std_np
            else: # multiple target case
                pdp = pdp * target_data_std_np[j] + target_data_mean_np[j]
            # pdp = pdp * target_data_std_np[j] + target_data_mean_np[j]

            # Plot
            ax.plot(grid, pdp, label=f'{current_target}')
            ax.set_title(feature_name)
            ax.set_xlabel(feature_name)
            ax.set_ylabel(current_target)
            ax.grid(True)

            # Save PDP data
           # csv_path = f'partial_dependence_data/pdp_{feature_name}_{current_target}_{fixed_feature}_{fixed_value}.csv'
            csv_path = os.path.join(data_folder, f'pdp_{feature_name}_{current_target}_{fixed_feature}_{fixed_value}.csv')

            with open(csv_path, 'w', newline='') as file:
                writer = csv.writer(file)
                writer.writerows(zip(grid, pdp))

        # Hide any unused subplots
        for ax in axes[len(feature_names):]:
            ax.axis('off')

        # Save figure
       # plot_path = f'partial_dependence_plots/pdp_{current_target}_{fixed_feature}_{fixed_value}.png'
        plot_path = os.path.join(plots_folder, f'pdp_{current_target}_{fixed_feature}_{fixed_value}.png')
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(plot_path)
        plt.close()