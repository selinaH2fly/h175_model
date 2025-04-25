#%%
import os
import torch
import gpytorch
import csv
import matplotlib.pyplot as plt
import numpy as np
import CoolProp.CoolProp as CP
import parameters
from file_handling import load_gpr_model
from scipy.constants import physical_constants
import numpy as np
import pandas as pd

# Instantiate the parameters
params_physics = parameters.Physical_Parameters()

def compute_air_mass_flow(stoichiometry, current_A, cellcount=455):
    """
    Compute the air mass flow rate in kg/s.
    """
    molar_mass = CP.PropsSI('M', 'Air')
    # Load the physical parameters
    params_physics = parameters.Physical_Parameters()

    # Calculate the air flow rates
    air_flow_mol_s = current_A * cellcount * stoichiometry / (4 * physical_constants['Faraday constant'][0] * params_physics.oxygen_mol_fraction)
    air_flow_kg_s = air_flow_mol_s * molar_mass

    return air_flow_kg_s

def compute_anode_mass_flow(stoichiometry, current_A, cellcount=455):
    """
    Compute the air mass flow rate in kg/s.
    """
    molar_mass_H2 = CP.PropsSI('M', 'H2')
    molar_mass_N2 = CP.PropsSI('M', 'N2')
    # Load the physical parameters
    params_physics = parameters.Physical_Parameters()

    # Calculate the air flow rates
    anode_H2_flow_mol_s = current_A * cellcount * stoichiometry / (2 * physical_constants['Faraday constant'][0] * 0.7)
    anode_N2_flow_mol_s = anode_H2_flow_mol_s * (1/0.7-1)   
    
    anode_flow_kg_s = anode_H2_flow_mol_s* molar_mass_H2 + anode_N2_flow_mol_s * molar_mass_N2
    
    return anode_flow_kg_s

#load raw data out of wxcwl file via file path 

# %% load old cathode model

air_density_kg_m3 =  CP.PropsSI("D", "T", 273.15, "P", 1.01325*1e5, "Air")

cathode_csv = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\Trained_Models\gpr_model_cathode_pressure_drop.pth"
cathode_TOS_model = load_gpr_model(cathode_csv)

# Specify the input data
feature_names = cathode_TOS_model.feature_names
currents = [100, 200, 300, 400, 500, 600]
total_cathode_stack_flow_in_nlpm = [1*1e6, 2*1e6, 3*1e6, 4*1e6, 5*1e6, 6*1e6]

# Prepare data for different stoich values
results = {}
for current in currents:
    input_data_dict_list = [
        {feature_names[0]: current, feature_names[1]: total_cathode_stack_flow_in_nlpm}
        for flow in total_cathode_stack_flow_in_nlpm
    ]
    
zzz=False# False
# %% Cathode:
if zzz == True:
    
    # load simulated data into pandas dataframe from file path
    path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_40-160kW_455-455_0-0ft__4\optimized_parameters_40-160kW_455-455_0-0ft.csv"## r"S:\01_Python\01_TOS\11_NewOP_for_SE\Accepted_noMap_consolidated_20-145kW_455-455_120-120ft__2\optimized_parameters_20-145kW_455-455_120-120ft.csv"
    simulated_data = pd.read_csv(path)
    
    #simulated_data = simulated_data[simulated_data["recuperator_(t/f)"] == True]
    simulated_data = simulated_data[simulated_data["converged (t/f)"] == True]
    simulated_data = simulated_data[["Cathode Total Airflow (g/s)", "cathode_pressure_drop_bar"]]
    
    simulated_data = simulated_data.sort_values(by=simulated_data.columns[0], ascending=True)


    # Browse to experiment folder
    experiment_folder = r"C:\dev\H175\03_stack\02_doe_data\05_p10_doe_gaussian_regression\cathode_IL_3_experiment_gpr_doe_model_455_cells\gpr_model_cathode_pressure_drop.pth"
   # os.chdir(experiment_folder)
    
    # Load the saved model
    gpr_model = load_gpr_model(experiment_folder)
    
    # Specify the input data
    feature_names = gpr_model.feature_names
    
    # Define test values for feature 1 (current) and steady values for feature 2 (stoich)
    currents = [100, 200, 300, 400, 500, 600]
    stoich_values = [1.5,1.6,1.7,1.8,1.9,2.0]  # Different steady values for feature 2
    
    # Prepare data for different stoich values
    results = {}
    for stoich in stoich_values:
        input_data_dict_list = [
            {feature_names[0]: current, feature_names[1]: stoich}
            for current in currents
        ]
        
        # Convert input data to tensor
        input_data_tensor = torch.tensor([
            [input_data_dict[feature] for feature in feature_names]
            for input_data_dict in input_data_dict_list
        ], dtype=torch.float32)
        
        # Normalize input data
        x_tensor = (input_data_tensor - gpr_model.input_data_mean) / gpr_model.input_data_std
        
        # Predict response (pressure drop)
        gpr_model.model.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            # Get predictions
            response_distribution = gpr_model.model(x_tensor)
            mean_model = response_distribution.mean
            std_dev_model = response_distribution.stddev  # Standard deviation (uncertainty)
        
        # Denormalize mean and standard deviation
        mean = mean_model * gpr_model.target_data_std + gpr_model.target_data_mean
        std_dev = std_dev_model * gpr_model.target_data_std  # Std dev scales by std only
        
        # Store results (without response_tensor, keeping mean & std_dev)
        results[stoich] = (currents, mean.numpy(), std_dev.numpy())
    
    # Plot results
    plt.figure(figsize=(12, 8))
    for stoich, (x_values, mean_values, std_values) in results.items():
        airmassflow = []
        for i in range(len(x_values)):
            airmassflow.append(compute_air_mass_flow(stoich, x_values[i]))
        airmassflow = np.array(airmassflow) * 1000  # Convert to g/s
        
        # Plot predicted mean
        plt.plot(airmassflow, mean_values, label=f"Stoich = {stoich}", marker='o')
    
        # Add shaded uncertainty region (95% confidence interval)
        #confidence interval values: 1sigma = 68%, 1.96sigma = 95%, 2.58sigma = 99.7%
        lower_bound = mean_values - 1.96 * std_values
        upper_bound = mean_values + 1.96 * std_values
        plt.fill_between(airmassflow, lower_bound, upper_bound, alpha=0.2)
    
    # Plot TOS simulated data
    #plt.plot(simulated_data["Cathode Total Airflow (g/s)"], simulated_data["cathode_pressure_drop_bar"],
    #         label="TOS Stoich = 1.6", linestyle="--")
    
    
    plt.xlabel("Air Mass Flow (g/s)")
    plt.ylabel("Pressure Drop (bar)")
    plt.ylim([0.0,0.40])
    plt.title("Cathode Pressure Drop vs. Air Mass Flow for Different Stoich Values")
    plt.legend(loc= "upper left")
    
    # Enable minor ticks & grids
    plt.minorticks_on()
    plt.grid(visible=True, which='major', linestyle='-', linewidth=1)
    plt.grid(visible=True, which='minor', linestyle='--', linewidth=0.5)
    
    plt.show()

else:
    print("")

    # %% Anode
    
    # Browse to experiment folder
    #experiment_folder = os.path.join(os.getcwd(), "amode_IL_5_experiment_gpr_doe_model_455_cells")
    #os.chdir(experiment_folder)
    
    # Load the saved model
    #gpr_model = load_gpr_model("gpr_model_anode_pressure_drop.pth")
        #newly trained anode model:
    gpr_model = load_gpr_model(r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\Trained_Models\gpr_model_anode_pressure_drop_455cell_DOE_pin_Tin_Tout.pth")
    #"C:\dev\H175\03_stack\02_doe_data\05_p10_doe_gaussian_regression\4_experiment_gpr_doe_model_455_cells\gpr_model_anode_pressure_drop.pth")
        #traint with more features
    #gpr_model = load_gpr_model(r"C:\dev\H175\03_stack\02_doe_data\05_p10_doe_gaussian_regression\6_experiment_gpr_doe_model_455_cells\gpr_model_anode_pressure_drop.pth")
    
    # Specify the input data
    feature_names = gpr_model.feature_names
    
    #path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_40-160kW_455-455_0-0ft__4\optimized_parameters_40-160kW_455-455_0-0ft.csv"
    #simulated_data = pd.read_csv(path)
    #simulated_data = simulated_data[simulated_data["converged (t/f)"] == True]
    
    # Define test values for feature 1 (current) and steady values for feature 2 (stoich)
    currents = [100, 200, 300, 400, 500, 600]
    H2_concentration_values = [0.7]  # Fixed H2 concentration
    stoich_values = [1.5,1.6,1.7,1.8,1.9,2.0]  # Different steady values for feature 3
    
    # Prepare data for different stoich values
    results = {}
    for stoich in stoich_values:
        input_data_dict_list = [
            {feature_names[0]: current, feature_names[1]: H2_concentration, feature_names[2]: stoich}
            for current in currents
            for H2_concentration in H2_concentration_values
        ]
    
        # Convert input data to tensor
        input_data_tensor = torch.tensor([
            [input_data_dict[feature] for feature in feature_names]
            for input_data_dict in input_data_dict_list
        ], dtype=torch.float32)
    
        # Normalize input data
        x_tensor = (input_data_tensor - gpr_model.input_data_mean) / gpr_model.input_data_std
    
        # Predict response (pressure drop) & uncertainty
        gpr_model.model.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            response_distribution = gpr_model.model(x_tensor)
            mean_model = response_distribution.mean  # Mean prediction
            std_dev_model = response_distribution.stddev  # Standard deviation (uncertainty)
    
        # Denormalize mean and standard deviation
        mean = mean_model * gpr_model.target_data_std + gpr_model.target_data_mean
        std_dev = std_dev_model * gpr_model.target_data_std  # Std dev scales by std only
    
        # Store results (without response_tensor, keeping mean & std_dev)
        results[stoich] = (currents, mean.numpy(), std_dev.numpy())
    
    # Plot results with uncertainty visualization
    plt.figure(figsize=(12, 8))
    for stoich, (x_values, mean_values, std_values) in results.items():
        anodemassflow = []
        for i in range(len(x_values)):
            anodemassflow.append(compute_anode_mass_flow(stoich, x_values[i]))
        anodemassflow = np.array(anodemassflow) * 1000  # Convert to g/s
    
        # Plot predicted mean
        plt.plot(anodemassflow, mean_values, label=f"Stoich = {stoich}", marker='o')
    
        # Add shaded uncertainty region (95% confidence interval)
        lower_bound = mean_values - 1.96 * std_values
        upper_bound = mean_values + 1.96 * std_values
        plt.fill_between(anodemassflow, lower_bound, upper_bound, alpha=0.2)
    
    # Plot TOS simulated data
    #plt.plot(simulated_data["anode_flow_g_s"], simulated_data["anode_pressure_drop_bar"],
    #         label="TOS Stoich = 1.5", linestyle="--")
    
    plt.ylim([0.0,0.40])
    plt.xlabel("Anode flow (g/s)")
    plt.ylabel("Pressure Drop (bar)")
    plt.title("Anode Pressure Drop vs. Anode Flow for Different Stoich Values")
    plt.legend()
    
    # Enable minor ticks & grids
    plt.minorticks_on()
    plt.grid(visible=True, which='major', linestyle='-', linewidth=1)
    plt.grid(visible=True, which='minor', linestyle='--', linewidth=0.5)
    
    plt.show()
    
    
    
    
    # %% Anode With new features
    
    # Browse to experiment folder
    #experiment_folder = os.path.join(os.getcwd(), "amode_IL_5_experiment_gpr_doe_model_455_cells")
    #os.chdir(experiment_folder)
    
    # Load the saved model
    #gpr_model = load_gpr_model("gpr_model_anode_pressure_drop.pth")
        #newly trained anode model:
    #gpr_model = load_gpr_model(r"C:\dev\H175\03_stack\02_doe_data\05_p10_doe_gaussian_regression\4_experiment_gpr_doe_model_455_cells\gpr_model_anode_pressure_drop.pth")
        #traint with more features
    gpr_model = load_gpr_model(r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\Trained_Models\gpr_model_anode_pressure_drop_455cell_DOE_pin_Tin_Tout.pth")
                               #"C:\dev\H175\03_stack\02_doe_data\05_p10_doe_gaussian_regression\6_experiment_gpr_doe_model_455_cells\gpr_model_anode_pressure_drop.pth")
    
    # Specify the input data
    feature_names = gpr_model.feature_names
    
    #path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_40-160kW_455-455_0-0ft__4\optimized_parameters_40-160kW_455-455_0-0ft.csv"
    #simulated_data = pd.read_csv(path)
    #simulated_data = simulated_data[simulated_data["converged (t/f)"] == True]
    
    # Define test values for feature 1 (current) and steady values for feature 2 (stoich)
    currents = [100, 200, 300, 400, 500, 600]
    H2_concentration_values = [.7]  # Fixed H2 concentration
    stoich_values = [1.5,1.6,1.7,1.8,1.9,2.0]  # Different steady values for feature 3
    temp_coolant_inlet = 60
    temp_coolant_outlet = 65
    pressure_anode_inlet = 2.0
    
    # Prepare data for different stoich values
    results = {}
    for stoich in stoich_values:
        input_data_dict_list = [
            {feature_names[0]: current, 
             feature_names[1]: H2_concentration, 
             feature_names[2]: temp_coolant_inlet,
             feature_names[3]: temp_coolant_outlet,
             feature_names[4]: pressure_anode_inlet,
             feature_names[5]: stoich}
            for current in currents
            for H2_concentration in H2_concentration_values
        ]
    
        # Convert input data to tensor
        input_data_tensor = torch.tensor([
            [input_data_dict[feature] for feature in feature_names]
            for input_data_dict in input_data_dict_list
        ], dtype=torch.float32)
    
        # Normalize input data
        x_tensor = (input_data_tensor - gpr_model.input_data_mean) / gpr_model.input_data_std
    
        # Predict response (pressure drop) & uncertainty
        gpr_model.model.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            response_distribution = gpr_model.model(x_tensor)
            mean_model = response_distribution.mean  # Mean prediction
            std_dev_model = response_distribution.stddev  # Standard deviation (uncertainty)
    
        # Denormalize mean and standard deviation
        mean = mean_model * gpr_model.target_data_std + gpr_model.target_data_mean
        std_dev = std_dev_model * gpr_model.target_data_std  # Std dev scales by std only
    
        # Store results (without response_tensor, keeping mean & std_dev)
        results[stoich] = (currents, mean.numpy(), std_dev.numpy())
    
    # Plot results with uncertainty visualization
    plt.figure(figsize=(12, 8))
    for stoich, (x_values, mean_values, std_values) in results.items():
        anodemassflow = []
        for i in range(len(x_values)):
            anodemassflow.append(compute_anode_mass_flow(stoich, x_values[i]))
        anodemassflow = np.array(anodemassflow) * 1000  # Convert to g/s
    
        # Plot predicted mean
        plt.plot(anodemassflow, mean_values, label=f"Stoich = {stoich}", marker='o')
    
        # Add shaded uncertainty region (95% confidence interval)
        lower_bound = mean_values - 1.96 * std_values
        upper_bound = mean_values + 1.96 * std_values
        plt.fill_between(anodemassflow, lower_bound, upper_bound, alpha=0.2)
    
    # Plot TOS simulated data
    #plt.plot(simulated_data["anode_flow_g_s"], simulated_data["anode_pressure_drop_bar"],
    #         label="TOS Stoich = 1.5", linestyle="--")
    
    plt.hlines(0.0, 0, 30,'k')
    plt.ylim([-0.1,0.40])
    plt.xlabel("Anode flow (g/s)")
    plt.ylabel("Pressure Drop (bar)")
    plt.title("Anode Pressure Drop vs. Anode Flow for Different Stoich Values")
    plt.legend()
    
    # Enable minor ticks & grids
    plt.minorticks_on()
    plt.grid(visible=True, which='major', linestyle='-', linewidth=1)
    plt.grid(visible=True, which='minor', linestyle='--', linewidth=0.5)
    
    plt.show()
import pandas as pd

# Load the first sheet of the Excel file
file_path = r"C:\dev\H175\03_stack\02_doe_data\01_p10_doe_basic_files\01_TV500837_550A\vendor_provision\raw_data\DOE data_TV500873.xlsx"  # Change this to your file path
df = pd.read_excel(file_path, sheet_name=0)  # Load first sheet
df = df.sort_values(by="current", ascending=True)

# Extract list of column names
column_names = df.columns.tolist()

# Define column to filter (change 'target_column' to the actual column name)
target_column = "anode_stoich"  # Change this to your column
filtered_df = df[(df[target_column] >= 0) & (df[target_column] <= 5)]
filtered_df = filtered_df[["pressure_anode_inlet", "pressure_anode_outlet", "total_anode_stack_flow","flow_anode_h2_mfc_total","flow_anode_n2_mfc_total"]]
filtered_df["anode_pressure_drop"] = filtered_df["pressure_anode_inlet"] - filtered_df["pressure_anode_outlet"]
filtered_df['H2_concentration'] = filtered_df["flow_anode_h2_mfc_total"] / (filtered_df["flow_anode_h2_mfc_total"] + filtered_df["flow_anode_n2_mfc_total"])

plt.figure(figsize=(12, 8))
plt.scatter(filtered_df["total_anode_stack_flow"], filtered_df["anode_pressure_drop"], label=f"Data", marker='o')
#scatter where column 'H2_concentration' is between 0.69-0.71
clustered_data = filtered_df[(filtered_df['H2_concentration'] >= 0.695) & (filtered_df['H2_concentration'] <= 0.705)]

# Plot the scatter plot for the filtered data
plt.scatter(clustered_data["total_anode_stack_flow"], clustered_data["anode_pressure_drop"], label="Concentration H2 =  0.7 +/- 0.1", marker='x')

plt.ylim([0.0,0.40])
plt.xlabel("Anode flow NLPM")
plt.ylabel("Pressure Drop (bar)")
plt.title("Anode Pressure Drop vs. Anode Flow Raw data")
plt.legend()

# Enable minor ticks & grids
plt.minorticks_on()
plt.grid(visible=True, which='major', linestyle='-', linewidth=1)
plt.grid(visible=True, which='minor', linestyle='--', linewidth=0.5)


    