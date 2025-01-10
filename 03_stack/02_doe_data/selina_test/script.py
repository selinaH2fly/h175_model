
from gui.gui import App
from pdp.pdp import  PartialDependencePlotter
from  model.model import Modelcontainer

#400 (curr A), 70 (relative Feuchte), 1.6 (stoich cathode), temp in 60, temp out 69, stoich anode 1.5, pressure anode 3.0, pressure cathode 2.67 (curr A), 70 (relative Feuchte), 1.6 (stoich cathode), temp in 60, temp out 69, stoich anode 1.5, pressure anode 3.0, pressure cathode 2.67        


# get target from model dict!!!!


def load_model(model_path):
    model_container = Modelcontainer(model_path)
    model_container.input_normalization = model_container.get_normalization(model_container.model.input_data_mean, model_container.model.input_data_std)
    model_container.target_normalization = model_container.get_normalization(model_container.model.target_data_mean, model_container.model.target_data_std)
    return model_container


def initialize_pdp_plotter(grid_resolution):

    return PartialDependencePlotter('voltage', grid_resolution, None, None)


def update_model_and_plotter(model_path, grid_resolution):

    model_container = load_model(model_path)
    pdp_plotter = initialize_pdp_plotter(grid_resolution)

    # Get input denormalized for GUI slider
    input_normalized = model_container.model.model.train_inputs
    input_denormalized = model_container.denormalize_input(model_container.input_normalization)

    # Get feature ranges
    pdp_plotter.feature_ranges = pdp_plotter.get_feature_ranges(model_container.model.feature_names, input_denormalized)
    feature_ranges_normalized = pdp_plotter.get_feature_ranges(model_container.model.feature_names, input_normalized)

    # Set default values
    pdp_plotter.input = pdp_plotter.set_default_values(pdp_plotter.feature_ranges)
    input_normalized = pdp_plotter.set_default_values(feature_ranges_normalized)
    num_features = len(model_container.model.feature_names)

    # Create subplots with 2 columns
    fig, axes = pdp_plotter.create_subplots("BLUB", num_features, model_container)

    # calc pdp and grids
    grids, pdps = pdp_plotter.calc_pdp(model_container)
    # first plot with default values  
    pdp_plotter.plot_pdps(grids, pdps, axes, fig)
    return model_container, pdp_plotter


def main():
    print("Start Main..")


    # Set title and grid resolution
    title = 'localized partial dependence analysis'
    grid_resolution = 100

    print("Load Model..")

    # Load initial model
    model_container, pdp_plotter = update_model_and_plotter("Trained_Models/gpr_model_cell_voltage.pth", grid_resolution)


    num_features = len(model_container.model.feature_names)

    # Create subplots with 2 columns
    fig, axes = pdp_plotter.create_subplots(title, num_features, model_container)

    # calc pdp and grids
    grids, pdps = pdp_plotter.calc_pdp(model_container)
    # first plot with default values  
    pdp_plotter.plot_pdps(grids, pdps, axes, fig)

    
    print("Start GUI..")

    app = App(title, (1200, 1200), model_container,pdp_plotter, fig, axes)
    app.mainloop() 

if __name__ == "__main__":
    main()
   
