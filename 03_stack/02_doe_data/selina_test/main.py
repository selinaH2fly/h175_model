
import os
import sys

import os, sys

import gpytorch
from matplotlib import pyplot as plt
import numpy as np
import torch
from gui.gui import App
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg, NavigationToolbar2Tk)
import pdp
import pdp.pdp
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..','05_overall', '05_fcs_dimensioning_model')))
import file_handling

import tkinter
import customtkinter

from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg, NavigationToolbar2Tk)
# Implement the default Matplotlib key bindings.
from matplotlib.backend_bases import key_press_handler
from matplotlib.figure import Figure

import numpy as np



def calc():
    three_levels_up = os.path.abspath(os.path.join(os.getcwd(), "..", "..", ".."))
    gpr_model_cell_voltage = file_handling.load_gpr_model(os.path.join(three_levels_up,'05_overall', '05_fcs_dimensioning_model', "Trained_Models", "gpr_model_cell_voltage.pth"))

    model = gpr_model_cell_voltage.model
    likelihood = gpr_model_cell_voltage.likelihood
    feature_names = gpr_model_cell_voltage.feature_names 
    test_x = torch.rand(10, 8)  
     

def get_normalized_values(values, features): 
    input_data_dict = dict(zip(features, values))
    input_data_tensor = torch.tensor(list(input_data_dict.values()), dtype=torch.float32).T
    input_data_mean = input_data_tensor.mean(dim=0)
    input_data_std = input_data_tensor.std(dim=0)
    input_value = (input_data_tensor - input_data_mean) / input_data_std

    return input_value, input_data_mean, input_data_std


    

# Hauptprogramm
if __name__ == "__main__":

    # load modell
    three_levels_up = os.path.abspath(os.path.join(os.getcwd(), "..", "..", ".."))
    gpr_model_cell_voltage = file_handling.load_gpr_model(os.path.join(three_levels_up,'05_overall', '05_fcs_dimensioning_model', "Trained_Models", "gpr_model_cell_voltage.pth"))
    model = gpr_model_cell_voltage.model
    feature_names = gpr_model_cell_voltage.feature_names 

    default_values=[[60,50], [74, 75], [8, 7], [1, 1.1], [20, 21], [21.5, 21.2], [2.044, 3], [1.05, 1.1]]

    feature_ranges=[[20, 100], [70, 80], [1, 10], [1, 2], [19, 25], [21, 40], [1, 4], [0, 16]]

    input_data, input_data_mean, input_data_std = get_normalized_values(default_values, feature_names)    

    target='voltage'
    pdp_plotter = pdp.pdp.PartialDependencePlotter(model, input_data, feature_names, target='voltage', input_normalization=(input_data_mean, input_data_std), target_normalization=(0,1))
    fig, axes = pdp_plotter.plot(fixed_feature='current_A', fixed_value=200)
    app = App('Partial Dependency Plot', (800, 600), gpr_model_cell_voltage)
    """ 
    root = customtkinter.CTk()
    root.title("Embedding in Tk")

    canvas = FigureCanvasTkAgg(fig, master=root)  # A tk.DrawingArea.
    canvas.draw()
    canvas.get_tk_widget().pack(side=tkinter.TOP, fill=tkinter.BOTH, expand=1)

    toolbar = NavigationToolbar2Tk(canvas, root)
    toolbar.update()
    canvas.get_tk_widget().pack(side=tkinter.TOP, fill=tkinter.BOTH, expand=1)


    def on_key_press(event):
        print("you pressed {}".format(event.key))
        key_press_handler(event, canvas, toolbar)


    canvas.mpl_connect("key_press_event", on_key_press)


    root.mainloop()
    # If you put root.destroy() here, it will cause an error if the window is
    # closed with the window manager.




    # GUI starten
    #root = tk.Tk()
    #app = PDPApp(root, model, data, feature_names)
   # root.mainloop()






###three_levels_up = os.path.abspath(os.path.join(os.getcwd(), "..", "..", ".."))
####gpr_model_cell_voltage = file_handling.load_gpr_model(os.path.join(three_levels_up,'05_overall', '05_fcs_dimensioning_model', "Trained_Models", "gpr_model_cell_voltage.pth"))

"""

