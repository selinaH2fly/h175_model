import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from basic_physics import convert
from Components.stack import calculate_pressure_drop_cathode, calculate_pressure_drop_anode
from parameters import Stack_Parameters, Assumptions
params_Assumptions = Assumptions()
params_physics = Stack_Parameters()

########################## Constraints ####################################### 
  
# %% Net Power Constraint:
def nonlinear_constraint_Power(x, evaluate_models, equivalent_power_constraint_kW, fuel_cell_module_count):
    """
    Calculates the difference between the stack power and the auxiliary power.
    """

    result_models, components = evaluate_models(x)
    stack = components["stack"]
    
    # Check if the cell_voltage_V_std is below a specified value
    if stack.cell_voltage_V_std <= params_Assumptions.stack_voltage_deviation_V:
        P_stack_W = stack.cell_voltage_V * stack.cellcount * stack.current_A
    else:
        #print(f"Stack Gross Power set to 1e-3 V, due to high STD in GRM with {int(stack.cell_voltage_V_std*1e3)} mV")
        P_stack_W = 1e-3
    
    # Calculate the BoP power demand
    compressor_total_assemblies_electrical_power_W = result_models.compressor_total_assemblies_electrical_power_W
    reci_pump_power_W = result_models.reci_pump_power_W
    coolant_pump_power_W = result_models.coolant_pump_power_W
    module_bop_power_demand_W = compressor_total_assemblies_electrical_power_W + reci_pump_power_W + coolant_pump_power_W

    # Calculate the FCM net power
    module_net_power_W = P_stack_W - module_bop_power_demand_W

    # Evaluate the power balance on system level
    power_balance_offset_W = module_net_power_W * fuel_cell_module_count - result_models.radiator_drag_power_W - equivalent_power_constraint_kW * 1000        

    return power_balance_offset_W        

# %% Constraint to ensure that the coolant outlet temperature is higher than the inlet temperature
def nonlinear_constraint_Temperature(x, cell_voltage_model):
    """
    Calculates the difference between the coolant outlet temperature and the coolant inlet temperature.
    """

    return (x[4]*np.array(cell_voltage_model.input_data_std[4]) + np.array(cell_voltage_model.input_data_mean[4])) \
        - (x[3]*np.array(cell_voltage_model.input_data_std[3]) + np.array(cell_voltage_model.input_data_mean[3]))
        
# %% Constraint to ensure that the pressure delta over the stack is between 50 and 450 mbar
def nlc_pressure_delta_anodeIn_cathodeOut(x, cathode_pressure_drop_model, cell_voltage_model):
    """
    Constraint to ensure that the pressure delta over the stack is between a min and a max pressure in mbar.
    This function calculates the pressure drop across the cathode (dp-GPR model look up)
    and returns the difference between the cathode outlet pressure and the anode inlet pressure.
    """
    x_denormalized = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    cathode_pressure_drop_features = [x_denormalized[0],                            # current_A,
                                      x_denormalized[1],                            # stoich_cathode
                                      x_denormalized[3],                            # temp_coolant_inlet_degC
                                      x_denormalized[4],                            # temp_coolant_outlet_degC
                                      convert(x_denormalized[2], "bara", "barg")]   # pressure_cathode_in_bara
    
    cathode_pressure_drop_bar = calculate_pressure_drop_cathode(cathode_pressure_drop_features, cathode_pressure_drop_model)
    
    pressure_anode_in_bara = (x[6]*np.array(cell_voltage_model.input_data_std[6]) + np.array(cell_voltage_model.input_data_mean[6]))
    pressure_cathode_in_bara = (x[2]*np.array(cell_voltage_model.input_data_std[2]) + np.array(cell_voltage_model.input_data_mean[2]))
    pressure_cathode_out_bara = pressure_cathode_in_bara - cathode_pressure_drop_bar
    
    pressure_delta_anodeIN_cathodeOUT_bara = pressure_anode_in_bara - pressure_cathode_out_bara

    return pressure_delta_anodeIN_cathodeOUT_bara

def nlc_pressure_delta_anodeOut_cathodeIn(x, anode_pressure_drop_model, cell_voltage_model):
    """
    Constraint to ensure that the pressure delta over the stack is between a min and a max pressure in mbar.
    This function calculates the pressure drop across the anode (dp-GPR model look up)
    and returns the difference between the anode outlet pressure and the cathode inlet pressure.
    """
    x_denormalized = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    anode_pressure_drop_features = [x_denormalized[0],                              # current_A
                                    params_physics.H2_concentration_fix*1e-2,       # H2_concentration
                                    x_denormalized[3],                              # temp_coolant_inlet_degC           
                                    x_denormalized[4],                              # temp_coolant_outlet_degC
                                    convert(x_denormalized[6], "bara", "barg"),     # pressure_anode_in_bara
                                    x_denormalized[5]]                              # stoich_anode        
    
    anode_pressure_drop_bar = calculate_pressure_drop_anode(anode_pressure_drop_features, anode_pressure_drop_model)
    
    pressure_anode_in_bara = (x[6]*np.array(cell_voltage_model.input_data_std[6]) + np.array(cell_voltage_model.input_data_mean[6]))
    pressure_anode_out_bara = pressure_anode_in_bara - anode_pressure_drop_bar
    pressure_cathode_in_bara = (x[2]*np.array(cell_voltage_model.input_data_std[2]) + np.array(cell_voltage_model.input_data_mean[2]))
    
    pressure_delta_anodeOUT_cathodeIN_bara = pressure_anode_out_bara - pressure_cathode_in_bara
    
    return pressure_delta_anodeOUT_cathodeIN_bara  

def callback_fn(xk, convergence):
    """
    Callback function to monitor the optimization process.
    This function is called at each iteration of the optimization algorithm.
    It can be used to log information of the optimization.
    """
    global current_iteration, last_time
    
    # Calculate time taken for the last iteration
    current_time = time.time()
    iteration_time = current_time - last_time
    last_time = current_time  # Update last_time for the next iteration
    
    #print(f"Iteration: {current_iteration}, Time Taken: {iteration_time:.4f} sec, Convergence: {convergence}")
    
    current_iteration += 1