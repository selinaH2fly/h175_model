
import gpytorch
from matplotlib import pyplot as plt
import numpy as np
from sklearn.inspection import PartialDependenceDisplay
import torch
from gui.gui import App
import os, sys
import pdp.pdp


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..','05_overall', '05_fcs_dimensioning_model')))
import file_handling



target = 'voltage'
grid_resolution = 100


if __name__ == "__main__":

    # load model
    three_levels_up = os.path.abspath(os.path.join(os.getcwd(), "..", "..", ".."))
    gpr_model_cell_voltage = file_handling.load_gpr_model(os.path.join(three_levels_up,'05_overall', '05_fcs_dimensioning_model', "Trained_Models", "gpr_model_cell_voltage.pth"))

    # PDP Plotter 
    pdp_plotter = pdp.pdp.PartialDependencePlotter(target, gpr_model_cell_voltage)

    # get normalization
    input_normalization = pdp_plotter.get_normalization(pdp_plotter.input_data_mean, pdp_plotter.input_data_std)
    target_normalization = pdp_plotter.get_normalization(pdp_plotter.target_data_mean, pdp_plotter.target_data_std)

    # get input denormalized for gui slider 
    input_normalized = pdp_plotter.train_inputs
    pdp_plotter.train_inputs = pdp_plotter.denormalize_input(input_normalization)

    # get Ranges
    pdp_plotter.feature_ranges = pdp_plotter.get_feature_ranges(pdp_plotter.feature_names, pdp_plotter.train_inputs)
    feature_ranges_normalized = pdp_plotter.get_feature_ranges(pdp_plotter.feature_names, input_normalized)

    # set default values
    pdp_plotter.input = pdp_plotter.set_default_values(pdp_plotter.feature_ranges)
    input_normalized = pdp_plotter.set_default_values(feature_ranges_normalized)

    num_features = len(pdp_plotter.feature_names)

    # Create subplots with 2 columns
    fig, axes = pdp_plotter.create_subplots(num_features)
    axes = axes.flatten()

    grids, pdps = pdp_plotter.calc_pdp(pdp_plotter.input, pdp_plotter.feature_ranges, grid_resolution, input_normalization, target_normalization)
    axes = pdp_plotter.plot_pdps(grids, pdps, axes, pdp_plotter.feature_names)

    
    
    app = App('Partial Dependency Plot', (1200, 1200), gpr_model_cell_voltage, pdp_plotter,fig)
