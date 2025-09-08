

from Components.stack import Stack#calculate_cathode_pressure_drop, calculate_anode_pressure_drop
from parameters import Stack_Parameters, Assumptions
from data_driven_models import predict_gpr, extract_model_features, normalize_features
from file_handling import load_model_wrapper
params_Assumptions = Assumptions()
#params_physics = Stack_Parameters()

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
        P_stack_W = stack.cell_voltage_V * stack.cell_count * stack.current_A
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
def nlc_pressure_delta_anodeIn_cathodeOut(x, stack):
    """
    Constraint to ensure that the pressure delta over the stack is between a min and a max pressure in mbar.
    This function calculates the pressure drop across the cathode (dp-GPR model look up)
    and returns the difference between the cathode outlet pressure and the anode inlet pressure.
    """

    # Features: current_A, stoich_cathode, temp_coolant_inlet_degC, temp_coolant_outlet_degC, pressure_cathode_in_bara
#    cathode_pressure_drop_features = GPR.extract_model_features(x, model_name="PressureDropCathode")
    # Call GPR to predict cathode pressure drop
    
    cathode_pressure_drop_dict = stack.calculate_cathode_pressure_drop(x)
    cathode_pressure_drop_bar = cathode_pressure_drop_dict["mean"]
    
    # Assigning the features to variables for clarity
    pressure_anode_in_bara   = x[4]
    pressure_cathode_in_bara = x[5]
    pressure_cathode_out_bara = pressure_cathode_in_bara - cathode_pressure_drop_bar
    
    pressure_delta_anodeIN_cathodeOUT_bara = pressure_anode_in_bara - pressure_cathode_out_bara

    return pressure_delta_anodeIN_cathodeOUT_bara

def nlc_pressure_delta_anodeOut_cathodeIn(x, stack):
    """
    Constraint to ensure that the pressure delta over the stack is between a min and a max pressure in mbar.
    This function calculates the pressure drop across the anode (dp-GPR model look up)
    and returns the difference between the anode outlet pressure and the cathode inlet pressure.
    """
    # Call GPR to predict anode pressure drop
    anode_pressure_drop_dict = stack.calculate_anode_pressure_drop(x)
    anode_pressure_drop_bar = anode_pressure_drop_dict["mean"]
    
    pressure_anode_in_bara = x[4]
    pressure_cathode_in_bara = x[5]
    pressure_anode_out_bara = pressure_anode_in_bara - anode_pressure_drop_bar
    
    pressure_delta_anodeOUT_cathodeIN_bara = pressure_anode_out_bara - pressure_cathode_in_bara
    
    return pressure_delta_anodeOUT_cathodeIN_bara

def nonlinear_constraint_Temperature(x):# TODO THIS IS LINEAR
    """
    Calculates the difference between the coolant outlet temperature and the coolant inlet temperature.
    """

    return x[9] - x[8]

def nonlinear_constraint_pressure_Anode(x, stack):
    """
    Constraint to ensure that the pressure at the anode is above a certain threshold.
    """

    return x[4] - stack.calculate_anode_pressure_drop(x)["mean"]

def nonlinear_constraint_pressure_Cathode(x, stack):
    """
    Constraint to ensure that the pressure at the cathode is above a certain threshold.
    """
    
    return x[5] - stack.calculate_cathode_pressure_drop(x)["mean"]


