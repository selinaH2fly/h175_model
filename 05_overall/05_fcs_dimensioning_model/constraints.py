import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from basic_physics import convert
from Components.stack import calculate_pressure_drop_cathode, calculate_pressure_drop_anode
from parameters import Stack_Parameters, Assumptions, GPR_Parameters
params_Assumptions = Assumptions()
params_physics = Stack_Parameters()
GPR = GPR_Parameters()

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
        
# %% Constraint to ensure that the pressure delta over the stack is between 50 and 450 mbar
def nlc_pressure_delta_anodeIn_cathodeOut(x, cathode_pressure_drop_model, cell_voltage_model):
    """
    Constraint to ensure that the pressure delta over the stack is between a min and a max pressure in mbar.
    This function calculates the pressure drop across the cathode (dp-GPR model look up)
    and returns the difference between the cathode outlet pressure and the anode inlet pressure.
    """

    # Features: current_A, stoich_cathode, temp_coolant_inlet_degC, temp_coolant_outlet_degC, pressure_cathode_in_bara
    extracted_model_features = GPR.extract_model_features(x, model="CellVoltage")
    x_denormed = GPR.denormalize_features(extracted_model_features, cell_voltage_model)
    cathode_pressure_drop_features = GPR.extract_model_features(x_denormed, model="PressureDropCathode")
    
    cathode_pressure_drop_bar = calculate_pressure_drop_cathode(cathode_pressure_drop_features, cathode_pressure_drop_model)
    
    # Assigning the features to variables for clarity
    pressure_anode_in_bara = x_denormed[4]
    pressure_cathode_in_bara = x_denormed[5]
    pressure_cathode_out_bara = pressure_cathode_in_bara - cathode_pressure_drop_bar
    
    pressure_delta_anodeIN_cathodeOUT_bara = pressure_anode_in_bara - pressure_cathode_out_bara

    return pressure_delta_anodeIN_cathodeOUT_bara

def nlc_pressure_delta_anodeOut_cathodeIn(x, anode_pressure_drop_model, cell_voltage_model):
    """
    Constraint to ensure that the pressure delta over the stack is between a min and a max pressure in mbar.
    This function calculates the pressure drop across the anode (dp-GPR model look up)
    and returns the difference between the anode outlet pressure and the cathode inlet pressure.
    """
    extracted_model_features = GPR.extract_model_features(x, model="CellVoltage")
    x_denormed = GPR.denormalize_features(extracted_model_features, cell_voltage_model)
    anode_pressure_drop_features = GPR.extract_model_features(x_denormed, model="PressureDropAnode")
    
    anode_pressure_drop_bar = calculate_pressure_drop_anode(anode_pressure_drop_features, anode_pressure_drop_model)
    
    pressure_anode_in_bara = x_denormed[4]
    pressure_anode_out_bara = pressure_anode_in_bara - anode_pressure_drop_bar
    pressure_cathode_in_bara = x_denormed[5]
    
    pressure_delta_anodeOUT_cathodeIN_bara = pressure_anode_out_bara - pressure_cathode_in_bara
    
    return pressure_delta_anodeOUT_cathodeIN_bara

def nonlinear_constraint_Temperature(x, cell_voltage_model):
    """
    Calculates the difference between the coolant outlet temperature and the coolant inlet temperature.
    """

    return (x[9]*np.array(cell_voltage_model.input_data_std[9]) + np.array(cell_voltage_model.input_data_mean[9])) \
        - (x[8]*np.array(cell_voltage_model.input_data_std[8]) + np.array(cell_voltage_model.input_data_mean[8]))
