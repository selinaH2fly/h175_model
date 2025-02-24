import numpy as np

 # Define the objective function for optimization
def objective_function(x):

    # Evaluate the models with the normalized input
    result_models, _ = evaluate_models(x)
    hydrogen_supply_rate_g_s =result_models.hydrogen_supply_rate_g_s  
    system_mass_kg = result_models.system_mass_kg

    # Scale the system mass such that 2 g/s hydrogen supply rate is equivalent to 100 kg system mass
    system_mass_equivalent = system_mass_kg / 100 * 2

    # Compute the objective function
    objective = hydrogen_supply_rate_g_s * (1 - multiobjective_weighting) + system_mass_equivalent * multiobjective_weighting

    return objective

# %% Constraint to ensure that the specified system net power is met
def nonlinear_constraint_Power(x):
    #optimal_input, cell_voltage, compressor_power_W, turbine_shaft_power_W, reci_pump_power_W, coolant_pump_power_W, _, _ = evaluate_models(x)
    # Access only the required results by name
    result_models, _ = evaluate_models(x)
    optimal_input = result_models.optimized_input
    cell_voltage = result_models.optimized_cell_voltage_V
    compressor_total_assemblies_electrical_power_W = result_models.compressor_total_assemblies_electrical_power_W
    #turbine_shaft_power_W = result_models.turbine_shaft_power_W
    reci_pump_power_W = result_models.reci_pump_power_W
    coolant_pump_power_W = result_models.coolant_pump_power_W
    #+ turbine_shaft_power_W 
    power_balance_offset = cell_voltage * cellcount * optimal_input[0] \
        - compressor_total_assemblies_electrical_power_W - reci_pump_power_W  - coolant_pump_power_W \
            - power_constraint_kW * 1000

    return power_balance_offset        

# %% Constraint to ensure that the coolant outlet temperature is higher than the inlet temperature
def nonlinear_constraint_Temp(x):

    return (x[5]*np.array(cell_voltage_model.input_data_std[5]) + np.array(cell_voltage_model.input_data_mean[5])) \
        - (x[4]*np.array(cell_voltage_model.input_data_std[4]) + np.array(cell_voltage_model.input_data_mean[4]))
        
# %% Constraint to ensure that the coolant delta T over the stack is below 15 K
def nonlinear_constraint_Temp_delta(x):

    return 15 - ((x[5]*np.array(cell_voltage_model.input_data_std[5]) + np.array(cell_voltage_model.input_data_mean[5])) \
        - (x[4]*np.array(cell_voltage_model.input_data_std[4]) + np.array(cell_voltage_model.input_data_mean[4])))

# %% Constraint to ensure that the pressure delta over the stack is between 50 and 450 mbar
def nonlinear_constraint_Anode_Pressure(x):
    result_models, _ = evaluate_models(x)
    pressure_delta_stack_in = (x[7]*np.array(cell_voltage_model.input_data_std[7]) + np.array(cell_voltage_model.input_data_mean[7])) \
    - (x[3]*np.array(cell_voltage_model.input_data_std[3]) + np.array(cell_voltage_model.input_data_mean[3]))
    pressure_delta_stack_out = ((x[7]*np.array(cell_voltage_model.input_data_std[7]) + np.array(cell_voltage_model.input_data_mean[7]))+result_models.anode_pressure_drop_bar) \
    - ((x[3]*np.array(cell_voltage_model.input_data_std[3]) + np.array(cell_voltage_model.input_data_mean[3])+result_models.cathode_pressure_drop_bar))
    return 1 if 0.45 >= pressure_delta_stack_in >= 0.05 and 0.45 >= pressure_delta_stack_out >= 0.05 else -1

# %% DOE Constraints

def nlc_DoE_cathode_rh(x):
    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    is_inside = alphashape_cathode_rh.contains(Point(x_scaled[[0,1]]))

    return 1 if is_inside else -1

def nlc_DoE_cathode_stoich(x):
    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    is_inside = alphashape_stoich_cathode.contains(Point(x_scaled[[0,2]]))

    return 1 if is_inside else -1

def nlc_DoE_pressure_stack(x):
    result_models, _ = evaluate_models(x)
    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    is_inside_cathode = alphashape_pressure_cathode.contains(Point(x_scaled[[0,3]]))
    is_inside_anode = alphashape_pressure_anode.contains(Point(x_scaled[[0,7]]))
    pressure_delta_stack_in = (x[7]*np.array(cell_voltage_model.input_data_std[7]) + np.array(cell_voltage_model.input_data_mean[7])) \
    - (x[3]*np.array(cell_voltage_model.input_data_std[3]) + np.array(cell_voltage_model.input_data_mean[3]))
    pressure_delta_stack_out = ((x[7]*np.array(cell_voltage_model.input_data_std[7]) + np.array(cell_voltage_model.input_data_mean[7]))+result_models.anode_pressure_drop_bar) \
    - ((x[3]*np.array(cell_voltage_model.input_data_std[3]) + np.array(cell_voltage_model.input_data_mean[3])+result_models.cathode_pressure_drop_bar))
    return 1 if is_inside_cathode and is_inside_anode and 0.45 >= pressure_delta_stack_in >= 0.05 and 0.45 >= pressure_delta_stack_out >= 0.05 else -1

def nlc_DoE_coolant(x):
    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    is_inside_coolant_in = alphashape_temp_coolant_in.contains(Point(x_scaled[[0,4]]))
    is_inside_coolant_out = alphashape_temp_coolant_out.contains(Point(x_scaled[[0,5]]))
    coolant_delta = (x[5]*np.array(cell_voltage_model.input_data_std[5]) + np.array(cell_voltage_model.input_data_mean[5])) \
        - (x[4]*np.array(cell_voltage_model.input_data_std[4]) + np.array(cell_voltage_model.input_data_mean[4]))
    return 1 if is_inside_coolant_in and is_inside_coolant_out and coolant_delta > 1e-3 else -1

def nlc_DoE_anode_stoich(x):
    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    is_inside = alphashape_stoich_anode.contains(Point(x_scaled[[0,6]]))

    return 1 if is_inside else -1