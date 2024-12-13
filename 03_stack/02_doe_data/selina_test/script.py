
import gpytorch
from matplotlib import pyplot as plt
import numpy as np
import torch
from gui.gui import App
import os, sys
import pdp.pdp


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..','05_overall', '05_fcs_dimensioning_model')))
import file_handling



target = 'voltage'

def denormalize_features(input_data_mean,input_data_std, input): 
    return input.numpy() * (input_data_mean,input_data_std)[1].numpy() + (input_data_mean,input_data_std)[0].numpy()



def calc_partial_dependence(model, input ,index, fixed_index, fixed_value, feature_range, grid_resolution=100): 
    grid = np.linspace(feature_range[0], feature_range[1], grid_resolution)
        
    # Create a tiled array to hold the variations
    X_temp = np.tile(input, (grid_resolution, 1))

    for i, value in enumerate(grid):
            X_temp[i * input.shape[0]:(i + 1) * input.shape[0], index] = value

    # Fix the specific feature value if provided
    if fixed_index is not None and fixed_value is not None:
        X_temp[:, fixed_index] = fixed_value
    
    # Convert to torch tensor
    X_temp = torch.tensor(X_temp, dtype=torch.float)
    
    # Compute the predictions
    model.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        predictions = model(X_temp).mean.numpy()
    
    # Average the predictions across the samples for each grid value
    pdp = predictions.reshape(grid_resolution, input.shape[0]).mean(axis=1)
    
    return grid, pdp

def update_default_values(data: dict) -> dict:
    return ({key: (value[0] + value[1]) / 2 for key, value in data.items()})


if __name__ == "__main__":


    # load model
    three_levels_up = os.path.abspath(os.path.join(os.getcwd(), "..", "..", ".."))
    gpr_model_cell_voltage = file_handling.load_gpr_model(os.path.join(three_levels_up,'05_overall', '05_fcs_dimensioning_model', "Trained_Models", "gpr_model_cell_voltage.pth"))


    # PDP Plotter 
    pdp_plotter = pdp.pdp.PartialDependencePlotter(target, gpr_model_cell_voltage)

    # denormalize 
    denormalized_features = denormalize_features(pdp_plotter.input_data_mean[0],pdp_plotter.input_data_std[0], pdp_plotter.train_inputs)

    # get Ranges
    pdp_plotter.feature_ranges = pdp_plotter.get_feature_ranges(pdp_plotter.feature_names, denormalized_features)

    # set default Ranges
    pdp_plotter.input = update_default_values(pdp_plotter.feature_ranges)

    grids=[]
    pdps=[]
    input_normalization =(pdp_plotter.input_data_mean[0],pdp_plotter.input_data_std[0])
    target_normalization =(pdp_plotter.target_data_mean,pdp_plotter.target_data_std)

    train_x_np = pdp_plotter.train_inputs.numpy()

    # Number of features
    num_features = len(pdp_plotter.feature_names)

    # Create subplots with 2 columns
    fig, axes = plt.subplots(int(np.ceil(num_features / 2)), 2, figsize=(12, 12))

    # Adjust the layout
    fig.subplots_adjust(hspace=2)

    plt.show() 

    for fixed_index, fixed_value in enumerate(pdp_plotter.feature_names):
        print(f"Fixierter Index: {fixed_index}, Fixierter Wert: {fixed_value}")
        
        for index, value in enumerate(pdp_plotter.feature_names):
            if index == fixed_index:
                continue  # Überspringe den fixierten Index
           
            print(f"  Anderer Index: {index}, Anderer Wert: {value}")
            grid, pdp_value = calc_partial_dependence(pdp_plotter.model, train_x_np, index, fixed_index,pdp_plotter.input[fixed_value] , pdp_plotter.feature_ranges[value])
            grid = grid * np.array(input_normalization[1][index]) + np.array(input_normalization[0][index])
            pdp_value = pdp_value * np.array(target_normalization[1]) + np.array(target_normalization[0])
            """ 
            """
        ax = axes[index // 2, index % 2]
        ax.plot(grid, pdp_value)

        # Set the axes labels
        ax.set_ylabel(f'{target}')
        ax.set_xlabel(f'{pdp_plotter.feature_names[index]}')

        ax.grid(True, zorder=1)

    
        #grids.append(grid)
        #pdps.append(pdp_value)
        plt.tight_layout()
        plt.show() 
    pass


    
    
    app = App('Partial Dependency Plot', (900, 800), gpr_model_cell_voltage, pdp_plotter)
