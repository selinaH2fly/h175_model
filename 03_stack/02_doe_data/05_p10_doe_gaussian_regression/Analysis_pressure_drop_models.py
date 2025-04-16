import os
import torch
import gpytorch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import CoolProp.CoolProp as CP
from scipy.constants import physical_constants
import parameters
from file_handling import load_gpr_model

# %%
# Instantiate parameters
params_physics = parameters.Physical_Parameters()

def compute_mass_flow_cathode(stoichiometry, current_A, cellcount=455):
    """Compute mass flow rate in kg/s."""
    molar_mass = CP.PropsSI('M', 'Air')
    air_flow_mol_s = (current_A * cellcount * stoichiometry) / (4 * physical_constants['Faraday constant'][0] * params_physics.oxygen_mol_fraction)
    return air_flow_mol_s * molar_mass

def compute_mass_flow_anode(stoichiometry, current_A, H2_concentration=0.7, cellcount=455):
    """Compute mass flow rate in g/s."""
    molar_mass_H2_kg_mol = CP.PropsSI('M', 'H2')
    molar_mass_N2_kg_mol = CP.PropsSI('M', 'N2')
    
    anode_H2_flow_mol_s = (current_A * cellcount * stoichiometry) / (2 * physical_constants['Faraday constant'][0] * H2_concentration)
    
    anode_N2_flow_mol_s = anode_H2_flow_mol_s * (1 / H2_concentration - 1)
    
    anode_flow_kg_s = anode_H2_flow_mol_s * molar_mass_H2_kg_mol + anode_N2_flow_mol_s * molar_mass_N2_kg_mol
    return anode_flow_kg_s

def annotate_data(ax, x, y, system_power, color, edge_color, flip=1):
    """
    Annotates scatter points with 'System Power (kW)' values.

    Parameters:
        ax (matplotlib.axes.Axes): The plot axis to annotate.
        x (pandas.Series): X-values (current in A).
        y (pandas.Series): Y-values (pressure drop in bar).
        system_power (pandas.Series): System power values (for annotation).
        color (str): Text and arrow color.
        edge_color (str): Box edge color.
        flip (int): 1 for annotation above points, -1 for below.
    """
    for i in range(len(x)):
        power_val = f"{system_power.iloc[i]:.0f}"  # Format to 1 decimal place
        y_offset = flip * 0.1#0.0 * (y.max() - y.min())  # Dynamic vertical offset

        ax.annotate(power_val, 
                    (x.iloc[i], y.iloc[i] + y_offset),
                    textcoords="offset points", xytext=(0, flip * 10), ha='center', 
                    fontsize=10, color=color,
                    bbox=dict(facecolor='white', edgecolor=edge_color, boxstyle='round,pad=0.3'),
                    arrowprops=dict(arrowstyle='-', color=color, linewidth=0.8))
        
        ax.plot([x.iloc[i], x.iloc[i]],  # X-coordinates (staying at the same x-value)
                [y.iloc[i], y.iloc[i] + y_offset],  # Y-coordinates (from point to annotation)
                linestyle="--", color="gray")

def load_and_preprocess_data(file_path):
    """Load and filter simulation data from CSV.""" 
    data = pd.read_csv(file_path)
    return data[data["converged (t/f)"] == True]

def predict_gpr_response(gpr_model, input_data_dict_list):
    """Make GPR predictions and return mean & std deviation."""
    input_data_tensor = torch.tensor([
        [data[feature] for feature in gpr_model.feature_names]
        for data in input_data_dict_list
    ], dtype=torch.float32)
    
    x_tensor = (input_data_tensor - gpr_model.input_data_mean) / gpr_model.input_data_std
    
    gpr_model.model.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        response = gpr_model.model(x_tensor)
        mean = response.mean * gpr_model.target_data_std + gpr_model.target_data_mean
        std_dev = response.stddev * gpr_model.target_data_std
    
    return mean.numpy(), std_dev.numpy()

def plot_results(results, compute_mass_func, title, xlabel):
    """Plot GPR predictions with uncertainty."""
    
    fig, ax1 = plt.subplots(figsize=(12, 8))
    for stoich, (currents, mean_values, std_values) in results.items():
        
        mass_flow_g_s = np.array([compute_mass_func(stoich, i) for i in currents]) * 1000
        
        ax1.plot(mass_flow_g_s, mean_values, label=f"Stoich = {stoich}", marker='o')
        ax1.fill_between(mass_flow_g_s, mean_values - 1.96 * std_values, mean_values + 1.96 * std_values, alpha=0.2)
        
        mass_flow_g_s_series = pd.Series(mass_flow_g_s)
        mean_values_series = pd.Series(mean_values)
            # Loop through and annotate
        #for mass_flow, mean_val, current in zip(mass_flow_g_s_series, mean_values_series, currents):
        #    annotate_data(ax1, pd.Series([mass_flow]), pd.Series([mean_val]), pd.Series([current]), "k", "k", flip=1)
    
    # Enable minor ticks & grids
    plt.minorticks_on()
    plt.grid(visible=True, which='major', linestyle='-', linewidth=1)
    plt.grid(visible=True, which='minor', linestyle='--', linewidth=0.5)
    plt.xlabel(xlabel)
    plt.ylabel("Pressure Drop (bar)")
    plt.ylim([0.0, 0.40])
    plt.title(title)
    plt.legend(loc= "upper left")
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.show()
    
def plot_results_I(results, title, xlabel):
    """Plot GPR predictions with uncertainty."""
    
    fig, ax1 = plt.subplots(figsize=(12, 8))
    for stoich, (currents, mean_values, std_values) in results.items():
        
        #mass_flow_g_s = np.array([compute_mass_func(stoich, i) for i in currents]) * 1000
        
        ax1.plot(currents, mean_values, label=f"Stoich = {stoich}", marker='o')
        ax1.fill_between(currents, mean_values - 1.96 * std_values, mean_values + 1.96 * std_values, alpha=0.2)
        
        #mass_flow_g_s_series = pd.Series(mass_flow_g_s)
        #mean_values_series = pd.Series(mean_values)
            # Loop through and annotate
        #for mass_flow, mean_val, current in zip(mass_flow_g_s_series, mean_values_series, currents):
        #    annotate_data(ax1, pd.Series([mass_flow]), pd.Series([mean_val]), pd.Series([current]), "k", "k", flip=1)
    
    # Enable minor ticks & grids
    plt.minorticks_on()
    plt.grid(visible=True, which='major', linestyle='-', linewidth=1)
    plt.grid(visible=True, which='minor', linestyle='--', linewidth=0.5)
    plt.xlabel("current [A]")
    plt.ylabel("Pressure Drop (bar)")
    plt.ylim([0.0, 0.40])
    plt.title(title)
    plt.legend(loc= "upper left")
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.show()

def process_gpr_analysis(gpr_model_path, compute_mass_func, title, xlabel, is_anode=False):
    """Load model, prepare data, predict, and plot results."""
    gpr_model = load_gpr_model(gpr_model_path)
    feature_names = gpr_model.feature_names
    currents = [100, 200, 300, 400, 500, 600]
    stoich_values = [1.5, 1.6, 1.7, 1.8, 1.9, 2.0]
    temp_coolant_inlet = 60 #60
    temp_coolant_outlet = 68#65
    pressure_anode_inlet = 1.9#1.9
    pressure_cathode_inlet = 1.9
    
    results = {}
    for stoich in stoich_values:
        if is_anode:
            H2_concentration_values = [0.7]
            #for normal trained model
            input_data = [
                {feature_names[0]: current, feature_names[1]: H2_concentration, feature_names[2]: stoich}
                for current in currents
                for H2_concentration in H2_concentration_values
            ]
            #for model traint with t and p
            input_data = [
                {feature_names[0]: current, 
                  feature_names[1]: H2_concentration, 
                  feature_names[2]: temp_coolant_inlet,
                  feature_names[3]: temp_coolant_outlet,
                  feature_names[4]: pressure_anode_inlet,
                  feature_names[5]: stoich}
                for current in currents
                for H2_concentration in H2_concentration_values
            ]
        # else:
        #     input_data = [{feature_names[0]: current, feature_names[1]: stoich} for current in currents]
        else: 
            input_data = [{feature_names[0]: current, 
                            feature_names[1]: stoich,
                            feature_names[2]: temp_coolant_inlet,
                            feature_names[3]: temp_coolant_outlet,
                            feature_names[4]: pressure_cathode_inlet,
                           
                            } for current in currents]
        
        mean, std_dev = predict_gpr_response(gpr_model, input_data)
        results[stoich] = (currents, mean, std_dev)
    
    #plot_results(results, compute_mass_func, title, xlabel)
    plot_results_I(results,title, xlabel)
    
# Execute GPR Analysis for Cathode and Anode
path_cathode = r"C:\dev\H175\03_stack\02_doe_data\05_p10_doe_gaussian_regression\cathode_IL_3_experiment_gpr_doe_model_455_cells\gpr_model_cathode_pressure_drop.pth"
path_cathode_tandp = r"C:\dev\H175\03_stack\02_doe_data\05_p10_doe_gaussian_regression\7_experiment_gpr_doe_model_455_cells\gpr_model_cathode_pressure_drop.pth"

path_anode = r"C:\dev\H175\03_stack\02_doe_data\05_p10_doe_gaussian_regression\4_experiment_gpr_doe_model_455_cells\gpr_model_anode_pressure_drop.pth"
path_anode_tandp = r"C:\dev\H175\03_stack\02_doe_data\05_p10_doe_gaussian_regression\Anode_dp_model_features_I_stoich_cH2_Tin_Tout_pin\gpr_model_anode_pressure_drop.pth"

# process_gpr_analysis(path_cathode, lambda s, c: compute_mass_flow_cathode(s, c), 
#                       "Cathode Pressure Drop vs. Cathode Flow, without t and p", "Air Mass Flow (g/s)")

process_gpr_analysis(path_cathode_tandp, lambda s, c: compute_mass_flow_cathode(s, c), 
                      "Cathode Pressure Drop vs. Cathode Flow with p and t", "Air Mass Flow (g/s)")


# process_gpr_analysis(path_anode, lambda s, c: compute_mass_flow_anode(s, c), 
#                     "Anode Pressure Drop vs. Anode Flow, fixed ratio 70/30", "Anode Flow (g/s)", 
#                     is_anode=True)

process_gpr_analysis(path_anode_tandp, lambda s, c: compute_mass_flow_anode(s, c), 
                      "Anode Pressure Drop vs. Anode Flow, fixed H2 ratio 70/30", "Anode Flow (g/s)", 
                      is_anode=True)


