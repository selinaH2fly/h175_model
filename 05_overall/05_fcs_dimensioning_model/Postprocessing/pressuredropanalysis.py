import os
import numpy as np
import matplotlib.pyplot as plt


from Components.stack import Stack
import parameters
from file_handling import create_experiment_folder, load_gpr_model
from basic_physics import compute_air_mass_flow, convert, convert2NLPM
import CoolProp.CoolProp as CP

def parabolic_pressure_drop(x,List):
    return List[0]*x**2 + List[1]*x + List[2]

_params_stack = parameters.Stack_Parameters()
_params_physics = parameters.Physical_Parameters()

stack           =   Stack(cellcount=455, #anode_pressure_drop_coefficients=_params_stack.anode_pressure_drop_coefficients,
                              cooling_pressure_drop_coefficients=_params_stack.cooling_pressure_drop_coefficients)

stack.stoich_cathode_ = 1.6
stack.pressure_cathode_in_bara = 2.9
stack.temp_coolant_in_K = 60

# Load the trained cathode pressure drop model from the "Trained_Models" folder
cathode_pressure_drop_model = load_gpr_model(os.path.join(os.getcwd(), "Trained_Models", "gpr_model_cathode_pressure_drop.pth"))

# Load the trained anode pressure drop model from the "Trained_Models" folder
#anode_pressure_drop_model = load_gpr_model(os.path.join(os.getcwd(), "Trained_Models", "gpr_model_anode_pressure_drop.pth"))

number_of_points = 10 

# Cathode:
cathode_dp_list = []
current_A_list = np.linspace(0, 600, number_of_points) 

for current in current_A_list:
    cathode_airflow_g_s = compute_air_mass_flow(stoichiometry=stack.stoich_cathode_, current_A=current, cell_count=stack.cellcount)
        
    # Calculate air density at the cathode inlet
    air_density_kg_m3 = CP.PropsSI("D", "T", stack.temp_coolant_in_K, "P", convert(stack.pressure_cathode_in_bara,"bar","Pa"), "Air")

    # Calculate volumetric flow rate in cathode
    cathode_stack_flow_in_lpm = cathode_airflow_g_s/air_density_kg_m3*60*1000
    cathode_stack_flow_in_NLPM = convert2NLPM(cathode_stack_flow_in_lpm, 60+273.15,_params_physics.sea_level_ambient_pressure_bar)
    
    cathode_pressure_drop_bar = stack.calculate_pressure_drop_cathode(cathode_pressure_drop_model, stack.current_A, cathode_stack_flow_in_NLPM)#*275/stack.cellcount
    cathode_dp_list.append(cathode_pressure_drop_bar)

dp_parabula = parabolic_pressure_drop(current_A_list,[0.0003,0.2,28.6])

# for idx, _ in enumerate(current_A_list):
#     stack.current_A = current_A_list[idx]
#     total_anode_stack_flow_in_NLPM = cathode_stack_flow_in_NLPM_list[idx]
#     cathode_pressure_drop_bar = stack.calculate_pressure_drop_cathode(cathode_pressure_drop_model, stack.current_A, total_anode_stack_flow_in_NLPM*275/stack.cellcount)
#     cathode_dp.append(cathode_pressure_drop_bar)
    
fig1, ax1 = plt.subplots(figsize=(12, 8))
ax1.plot(current_A_list, np.array(cathode_dp_list), label='calculate_pressure_drop_cathode')
ax1.plot(current_A_list, np.array(dp_parabula), label='cathode parabula')
plt.grid()
ax1.set_xlabel('current [A]')
ax1.set_ylabel('pressure drop')
plt.legend()
plt.show()

# Anode: 
#stack.anode_pressure_drop_Pa = stack.calculate_pressure_drop_anode(anode_pressure_drop_model, stack.current_A, total_anode_stack_flow_in_NLPM*275/stack.cellcount)
#H2_density = CP.PropsSI("D", "T", stack.temp_coolant_in_K, "P", stack.pressure_anode_in_bara, "Hydrogen")#273.15, 101325
        
        # Calculate volume flow from tank in liter per minute at anode inlet for H2 
        #tank_anode_volume_flow_in_lpm = hydrogen_supply_rate_g_s/(H2_density*1000)*60000 