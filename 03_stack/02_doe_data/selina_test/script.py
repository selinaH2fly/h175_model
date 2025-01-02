
from gui.gui import App
from pdp.pdp import  PartialDependencePlotter
from  model.model import Modelcontainer

#400 (curr A), 70 (relative Feuchte), 1.6 (stoich cathode), temp in 60, temp out 69, stoich anode 1.5, pressure anode 3.0, pressure cathode 2.67 (curr A), 70 (relative Feuchte), 1.6 (stoich cathode), temp in 60, temp out 69, stoich anode 1.5, pressure anode 3.0, pressure cathode 2.67        



if __name__ == "__main__":
    print("Start Main..")

    ## set title and grid_resolution
    title = 'GPR DoE Model - Partial Dependence Plots'
    grid_resolution = 100


    print("Load Model..")

    # load model
    model_container = Modelcontainer("Trained_Models/gpr_model_cell_voltage.pth")

#    model_container = Modelcontainer("05_overall/05_fcs_dimensioning_model/Trained_Models/gpr_model_cell_voltage.pth")
    # get normalizations
    model_container.input_normalization = model_container.get_normalization(model_container.model.input_data_mean, model_container.model.input_data_std)
    model_container.target_normalization = model_container.get_normalization(model_container.model.target_data_mean, model_container.model.target_data_std) 
        
    # PDP Plotter 
    pdp_plotter = PartialDependencePlotter('voltage', grid_resolution, None, None)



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
    fig, axes = pdp_plotter.create_subplots(title, num_features, model_container)

    # calc pdp and grids
    grids, pdps = pdp_plotter.calc_pdp(model_container)
    # first plot with default values  
    pdp_plotter.plot_pdps(grids, pdps, axes, fig)

    
    print("Start GUI..")

    app = App(title, (1200, 1200), model_container,pdp_plotter, fig, axes)
