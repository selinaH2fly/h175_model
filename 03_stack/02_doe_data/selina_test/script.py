
import gpytorch
from matplotlib import pyplot as plt
import numpy as np
import torch
from gui.gui import App
import os, sys
import pdp.pdp


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..','05_overall', '05_fcs_dimensioning_model')))
import file_handling

default_values={  
    "current_A": 1,
    "cathode_rh_in_perc": 10, 
    'stoich_cathode':50, 
    'pressure_cathode_in_bara': 50,
    'temp_coolant_inlet_degC':50, 
    'temp_coolant_outlet_degC': 50,
    'stoich_anode': 50, 
    'pressure_anode_in_bara': 50
}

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


if __name__ == "__main__":


    # load model
    three_levels_up = os.path.abspath(os.path.join(os.getcwd(), "..", "..", ".."))
    gpr_model_cell_voltage = file_handling.load_gpr_model(os.path.join(three_levels_up,'05_overall', '05_fcs_dimensioning_model', "Trained_Models", "gpr_model_cell_voltage.pth"))


    # PDP Plotter 
    pdp_plotter = pdp.pdp.PartialDependencePlotter(target, gpr_model_cell_voltage, default_values)

    # denormalize 
    denormalized_features = denormalize_features(pdp_plotter.input_data_mean[0],pdp_plotter.input_data_std[0], pdp_plotter.train_inputs)

    # get Ranges
    pdp_plotter.feature_ranges = pdp_plotter.get_feature_ranges(pdp_plotter.feature_names, denormalized_features)
    grids=[]
    pdps=[]
    train_x_np = pdp_plotter.train_inputs.numpy()
    for fixed_index, fixed_value in enumerate(pdp_plotter.feature_names):
        print(f"Fixierter Index: {fixed_index}, Fixierter Wert: {fixed_value}")
        
        # Innere Schleife: Alle anderen Indizes außer dem fixierten
        for index, value in enumerate(pdp_plotter.feature_names):
            if index == fixed_index:
                continue  # Überspringe den fixierten Index
            print(f"  Anderer Index: {index}, Anderer Wert: {value}")
            grid, pdp_value = calc_partial_dependence(pdp_plotter.model, train_x_np, index, fixed_index,default_values[fixed_value] , pdp_plotter.feature_ranges[value])

        #grid = denormalize_features(pdp_plotter.input_data_mean[0],pdp_plotter.input_data_std[0], grid)

        #pdp_value= pdp_value * np.array(target_normalization[1]) + np.array(target_normalization[0])

        
            grids.append(grid)
            pdps.append(pdp_value)

    pass


    #input_data_tensor = torch.tensor(test, dtype=torch.float32).T

    #pdp_plotter.plot_partial_dependence(pdp_plotter.model, input_data_tensor, pdp_plotter.feature_names, fixed_feature_index, fixed_value_norm, default_values['target'], input_normalization, fixed_feature='current_A', fixed_value=fixed_value)


    
    
    #app = App('Partial Dependency Plot', (900, 800), gpr_model_cell_voltage, pdp_plotter)
