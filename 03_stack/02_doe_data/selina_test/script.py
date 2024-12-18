
import gpytorch
from matplotlib import pyplot as plt
import numpy as np
from sklearn.inspection import PartialDependenceDisplay
import torch
from gui.gui import App
import os, sys
from pdp.pdp import  PartialDependencePlotter
from  model.model import Modelcontainer






if __name__ == "__main__":

    # load model
    model_container = Modelcontainer("05_overall/05_fcs_dimensioning_model/Trained_Models/gpr_model_cell_voltage.pth")
    # get normalizations
    model_container.input_normalization = model_container.get_normalization(model_container.model.input_data_mean, model_container.model.input_data_std)
    model_container.target_normalization = model_container.get_normalization(model_container.model.target_data_mean, model_container.model.target_data_std) 
    
    #start_pdp(gpr_model_cell_voltage, target)
    
    # PDP Plotter 
    pdp_plotter = PartialDependencePlotter('voltage', 100, None, None)



    # get input denormalized for gui slider 
    input_normalized = model_container.model.model.train_inputs
    input_denormalized = model_container.denormalize_input(model_container.input_normalization)

    # get Ranges
    pdp_plotter.feature_ranges = pdp_plotter.get_feature_ranges(model_container.model.feature_names, input_denormalized)
    feature_ranges_normalized = pdp_plotter.get_feature_ranges(model_container.model.feature_names, input_normalized)

    # set default values
    pdp_plotter.input = pdp_plotter.set_default_values(pdp_plotter.feature_ranges)
    input_normalized = pdp_plotter.set_default_values(feature_ranges_normalized)

    num_features = len(model_container.model.feature_names)

    # Create subplots with 2 columns
    fig, axes = pdp_plotter.create_subplots(num_features, model_container)

    grids, pdps = pdp_plotter.calc_pdp(model_container)
    axes = pdp_plotter.plot_pdps(grids, pdps, axes, model_container)

    
    
    app = App('Partial Dependency Plot', (1200, 1200), model_container,pdp_plotter, fig, axes)
