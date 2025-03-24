import numpy as np
import pandas as pd
from shapely.geometry import Point
import matplotlib.pyplot as plt
import alphashape
import parameters
import data_processing
from pathlib import Path

_params_assumptions = parameters.Assumptions()

# It didn't work to refactor the opt function so this will be an open TODO for later
    # was using this in obj_func.py, got:
    # TypeError: optimize_inputs_evolutionary.<locals>.objective_function() got an unexpected keyword argument 'evaluate_models' 
    # # Set up objective function
    # wrapper_objective_function = partial(objective_function, 
    #                                             evaluate_models=evaluate_models,
    #                                             multiobjective_weighting=multiobjective_weighting)

# Define the objective function for optimization
# def objective_function(x, evaluate_models, multiobjective_weighting):
#     print(f"Received x: {x}, extra args: {args}")  # Debugging print
#     # Evaluate the models with the normalized input
#     result_models, _ = evaluate_models(x)
#     hydrogen_supply_rate_g_s = result_models.hydrogen_supply_rate_g_s  
#     system_mass_kg = result_models.system_mass_kg

#     # Scale the system mass such that 2 g/s hydrogen supply rate is equivalent to 100 kg system mass
#     system_mass_equivalent = system_mass_kg / 100 * 2

#     # Compute the objective function
#     objective = hydrogen_supply_rate_g_s * (1 - multiobjective_weighting) + system_mass_equivalent * multiobjective_weighting

#     return objective

########################## Constraints ####################################### 
  
# %% Constraint to ensure that the specified system net power is met
def nonlinear_constraint_Power(x, evaluate_models, power_constraint_kW):
    result_models, components = evaluate_models(x)
    stack = components["stack"]
    compressor_total_assemblies_electrical_power_W = result_models.compressor_total_assemblies_electrical_power_W
    #turbine_shaft_power_W = result_models.turbine_shaft_power_W
    reci_pump_power_W = result_models.reci_pump_power_W
    coolant_pump_power_W = result_models.coolant_pump_power_W
    #+ turbine_shaft_power_W 
    power_balance_offset_W = stack.cell_voltage_V * stack.cellcount * stack.current_A \
        - compressor_total_assemblies_electrical_power_W - reci_pump_power_W  - coolant_pump_power_W \
            - power_constraint_kW * 1000

    return power_balance_offset_W        

# %% Constraint to ensure that the coolant outlet temperature is higher than the inlet temperature
def nonlinear_constraint_Temperature(x, cell_voltage_model):

    return (x[5]*np.array(cell_voltage_model.input_data_std[5]) + np.array(cell_voltage_model.input_data_mean[5])) \
        - (x[4]*np.array(cell_voltage_model.input_data_std[4]) + np.array(cell_voltage_model.input_data_mean[4]))
        
# %% Constraint to ensure that the coolant delta T over the stack is below 15 K
def nonlinear_constraint_Temperature_delta(x,cell_voltage_model):

    return 15 - ((x[5]*np.array(cell_voltage_model.input_data_std[5]) + np.array(cell_voltage_model.input_data_mean[5])) \
        - (x[4]*np.array(cell_voltage_model.input_data_std[4]) + np.array(cell_voltage_model.input_data_mean[4])))

# %% Constraint to ensure that the pressure delta over the stack is between 50 and 450 mbar
def nlc_pressure_delta_anodeIn_cathodeOut(x, evaluate_models, cell_voltage_model):
    result_models, _ = evaluate_models(x)
    pressure_anode_in_bara = (x[7]*np.array(cell_voltage_model.input_data_std[7]) + np.array(cell_voltage_model.input_data_mean[7]))
    # pressure_anode_out_bara = pressure_anode_in_bara - result_models.anode_pressure_drop_bar
    pressure_cathode_in_bara = (x[3]*np.array(cell_voltage_model.input_data_std[3]) + np.array(cell_voltage_model.input_data_mean[3]))
    pressure_cathode_out_bara = pressure_cathode_in_bara - result_models.cathode_pressure_drop_bar
    pressure_delta_anodeIN_cathodeOUT_bara = pressure_anode_in_bara - pressure_cathode_out_bara
    # pressure_delta_anodeOUT_ = pressure_anode_out_bara - pressure_cathode_in_bara

    # return 1 if _params_assumptions.max_stack_pressure_delta_bar >= pressure_delta_anodeIN_cathodeOUT_bara >= _params_assumptions.min_stack_pressure_delta_bar and\
    #             _params_assumptions.max_stack_pressure_delta_bar >= pressure_delta_anodeOUT_cathodeIN_bara >= _params_assumptions.min_stack_pressure_delta_bar else -1

    return pressure_delta_anodeIN_cathodeOUT_bara

def nlc_pressure_delta_anodeOut_cathodeIn(x, evaluate_models, cell_voltage_model):
    result_models, _ = evaluate_models(x)
    pressure_anode_in_bara = (x[7]*np.array(cell_voltage_model.input_data_std[7]) + np.array(cell_voltage_model.input_data_mean[7]))
    pressure_anode_out_bara = pressure_anode_in_bara - result_models.anode_pressure_drop_bar
    pressure_cathode_in_bara = (x[3]*np.array(cell_voltage_model.input_data_std[3]) + np.array(cell_voltage_model.input_data_mean[3]))
    # pressure_cathode_out_bara = pressure_cathode_in_bara - result_models.cathode_pressure_drop_bar
    pressure_delta_anodeOUT_cathodeIN_bara = pressure_anode_out_bara - pressure_cathode_in_bara
    # pressure_delta_anodeOUT_ = pressure_anode_out_bara - pressure_cathode_in_bara

    # return 1 if _params_assumptions.max_stack_pressure_delta_bar >= pressure_delta_anodeIN_cathodeOUT_bara >= _params_assumptions.min_stack_pressure_delta_bar and\
    #             _params_assumptions.max_stack_pressure_delta_bar >= pressure_delta_anodeOUT_cathodeIN_bara >= _params_assumptions.min_stack_pressure_delta_bar else -1

    return pressure_delta_anodeOUT_cathodeIN_bara

def nlc_Stack_Pressure(x, evaluate_models, cell_voltage_model,alphashape_pressure_cathode, alphashape_pressure_anode):
    result_models, _ = evaluate_models(x)
    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    is_inside_cathode = alphashape_pressure_cathode.contains(Point(x_scaled[[0,3]]))
    is_inside_anode = alphashape_pressure_anode.contains(Point(x_scaled[[0,7]]))   
    pressure_anode_in_bara = (x[7]*np.array(cell_voltage_model.input_data_std[7]) + np.array(cell_voltage_model.input_data_mean[7]))
    pressure_anode_out_bara = pressure_anode_in_bara - result_models.anode_pressure_drop_bar
    pressure_cathode_in_bara = (x[3]*np.array(cell_voltage_model.input_data_std[3]) + np.array(cell_voltage_model.input_data_mean[3]))
    pressure_cathode_out_bara = pressure_cathode_in_bara - result_models.cathode_pressure_drop_bar
    pressure_delta_anodeIN_cathodeOUT_bara = pressure_anode_in_bara - pressure_cathode_out_bara
    pressure_delta_anodeOUT_cathodeIN_bara = pressure_anode_out_bara - pressure_cathode_in_bara

    return 1 if is_inside_anode and is_inside_cathode and _params_assumptions.min_stack_pressure_delta_bar <= pressure_delta_anodeIN_cathodeOUT_bara <= _params_assumptions.max_stack_pressure_delta_bar and _params_assumptions.min_stack_pressure_delta_bar <= pressure_delta_anodeOUT_cathodeIN_bara <= _params_assumptions.max_stack_pressure_delta_bar else -1

# %% DOE Constraints

def nlc_DoE_cathode_rh(x, cell_voltage_model, alphashape_cathode_rh):
    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    is_inside = alphashape_cathode_rh.contains(Point(x_scaled[[0,1]]))

    return 1 if is_inside else -1

def nlc_DoE_cathode_stoich(x, cell_voltage_model, alphashape_stoich_cathode):
    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    is_inside = alphashape_stoich_cathode.contains(Point(x_scaled[[0,2]]))

    return 1 if is_inside else -1

def nlc_DoE_pressure_stack(x, cell_voltage_model, alphashape_pressure_cathode, alphashape_pressure_anode):
    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    is_inside_cathode = alphashape_pressure_cathode.contains(Point(x_scaled[[0,3]]))
    is_inside_anode = alphashape_pressure_anode.contains(Point(x_scaled[[0,7]]))
    
    return 1 if is_inside_cathode and is_inside_anode else -1

def nlc_DoE_coolant(x, cell_voltage_model, alphashape_temp_coolant_in, alphashape_temp_coolant_out):
    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    is_inside_coolant_in = alphashape_temp_coolant_in.contains(Point(x_scaled[[0,4]]))
    is_inside_coolant_out = alphashape_temp_coolant_out.contains(Point(x_scaled[[0,5]]))
    
    return 1 if is_inside_coolant_in and is_inside_coolant_out else -1

def nlc_DoE_anode_stoich(x, cell_voltage_model, alphashape_stoich_anode):
    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    is_inside = alphashape_stoich_anode.contains(Point(x_scaled[[0,6]]))
    return 1 if is_inside else -1

def nlc_Compressor_Map(x, alphashape_compressor, evaluate_models):#):
    _, components = evaluate_models(x)
    compressor = components["compressor"]
    corrected_massflow_g_s = compressor.corrected_mass_flow_g_s
    compressor_pressure_ratio=compressor.pressure_out_Pa/compressor.pressure_in_Pa
    is_inside = alphashape_compressor.contains(Point(corrected_massflow_g_s,compressor_pressure_ratio))
    return 1 if is_inside else -1

######################### Helper functions for optimization #########################

def alphashape_function(DoE_data, alpha, plot):
    """
    Function which returns an alpha shape around points. 
    Applied to the DOE data of PC and ultimately used to ensure interpolation of the GPR Model
    """
    points = np.array(DoE_data, dtype=float)
    alpha_shape = alphashape.alphashape(points, alpha)
    
    #is_inside = alpha_shape.contains(optimized_point)
    # Separate points that are inside the alpha shape
    inside_points = [point for point in points if alpha_shape.contains(Point(point))]  # Unpack each point
    outside_points = [point for point in points if not alpha_shape.contains(Point(point))]  # Unpack each point
    # Convert lists to numpy arrays for easy plotting
    inside_points = np.array(inside_points)
    outside_points = np.array(outside_points)
    
    # Plot the alpha shape boundary and points if needed
    if plot == True:
        # Plot points inside the alpha shape in blue
        plt.scatter(inside_points[:, 0], inside_points[:, 1], color='blue', label='Inside Points')

        # Plot points outside the alpha shape in red
        plt.scatter(outside_points[:, 0], outside_points[:, 1], color='red', label='Outside Points')

        # Plot the alpha shape boundary
        if alpha_shape.geom_type == 'Polygon':
            x, y = alpha_shape.exterior.xy
            plt.plot(x, y, color='green', linewidth=2, label='Alpha Shape Boundary')
            #plt.plot(random_point[0],random_point[1], "ko")
        elif alpha_shape.geom_type == 'MultiPolygon':
            for polygon in alpha_shape:
                x, y = polygon.exterior.xy
                plt.plot(x, y, color='green', linewidth=2)
        #plt.xlim(0, 750)
        plt.ylim(0,max(outside_points[:, 1]))
        plt.xlabel("X-coordinate")
        plt.ylabel("Y-coordinate")

        plt.title("Alpha Shape with Inside and Outside Points")
        plt.legend()
        plt.grid(True)
        plt.show()
    
    return alpha_shape



def pop_init_by_ToS_result_file(_params_optimization,consider_recup,end_of_life,power_constraint_kW,flight_level_100ft,cell_voltage_model):
    """
    Function to generate a initialization population to accelerate convergence

    Returns:
    - population that is defined between the bounds and the DoE envelope
    """
    #use result file for solution init
    path = "../Trained_Models/optimized_parameters_20-145kW_455-455_120-120ft.csv"
    init_data= pd.read_csv(path)
    init_data= init_data[["current_A (Value)","cathode_rh_in_perc (Value)","stoich_cathode (Value)","pressure_cathode_in_bara (Value)","temp_coolant_inlet_degC (Value)","temp_coolant_outlet_degC (Value)","stoich_anode (Value)","pressure_anode_in_bara (Value)","Power Constraint (kW)","Flight Level (100x ft)","recuperator_(t/f)","eol (t/f)"]]
    # filter for some model run settings
    if consider_recup:
        init_data=init_data[init_data["recuperator_(t/f)"] == True]
    else:
        init_data=init_data[init_data["recuperator_(t/f)"] == False]
    if end_of_life:
        init_data=init_data[init_data["eol (t/f)"] == True]
    else:
        init_data=init_data[init_data["eol (t/f)"] == False]

    if flight_level_100ft in init_data["Flight Level (100x ft)"]:
        init_data=init_data[init_data["Flight Level (100x ft)"] == flight_level_100ft]
    else:
        closest_value = init_data["Flight Level (100x ft)"].iloc[(init_data["Flight Level (100x ft)"] - flight_level_100ft).abs().argmin()]
        init_data=init_data[init_data["Flight Level (100x ft)"] == closest_value]

    if power_constraint_kW in init_data["Power Constraint (kW)"]:
        init_data=init_data[init_data["Power Constraint (kW)"] == power_constraint_kW]
    else:
        closest_value = init_data["Power Constraint (kW)"].iloc[(init_data["Power Constraint (kW)"] - power_constraint_kW).abs().argmin()]
        init_data=init_data[init_data["Power Constraint (kW)"] == closest_value]

    n_bounds = len(_params_optimization.bounds)
    bounds_pop = np.zeros((n_bounds,2))
    init_pop = np.zeros((_params_optimization.popsize, n_bounds))
    lower_bounds = [x[0] for x in _params_optimization.bounds]
    upper_bounds = [x[1] for x in _params_optimization.bounds]

    #define population bounds. Bound equals +- 10% of initial point
    bounds_pop[:,0] = np.where(init_data.iloc[0,:n_bounds].values*0.8 <= lower_bounds, lower_bounds,init_data.iloc[0,:n_bounds].values*0.8)
    bounds_pop[:,1] = np.where(init_data.iloc[0,:n_bounds].values*1.25 >= upper_bounds, upper_bounds,init_data.iloc[0,:n_bounds].values*1.25)

    #print(_params_optimization.bounds([:,0]))
    #bounds_pop[:,0] = np.where(bounds_pop[:,0] >= _params_optimization.bounds[:,0], _params_optimization.bounds[:,0, ],bounds_pop[:,0] )
    # build init population        
    for i in range(n_bounds):
        lower_bound, upper_bound = bounds_pop[i]
        init_pop[:,i] = np.random.uniform(lower_bound,upper_bound,_params_optimization.popsize)
    #normalize population
    adjusted_pop_init = []
    for point in init_pop:
        generated_point = (point-cell_voltage_model.input_data_mean.numpy())/cell_voltage_model.input_data_std.numpy()
        adjusted_pop_init.append(generated_point)
    return adjusted_pop_init

def pop_init_by_DoE_data(_params_physics, _params_optimization, power_constraint_kW,cellcount,cell_voltage_model):
    path = Path("../../../03_stack/02_doe_data/01_p10_doe_basic_files/02_TV500106_750A/FC-P10-275C-H0C-SN0014 - H2Fly DOE averaged.xlsx")
    DoE_data, _ = data_processing.load_high_amp_doe_data(path)

    # Reduce DoE-Data to optimized parameters
    Optimized_DoE_data_variables = data_processing.voltage_input_data_dict(DoE_data,_params_physics)
    Optimized_DoE_data_variables = pd.DataFrame(Optimized_DoE_data_variables)
    Optimized_DoE_data_variables = Optimized_DoE_data_variables.sort_values(by=["current_A"])
    columns_list = Optimized_DoE_data_variables.columns.tolist()
    estimated_current_Net = power_constraint_kW*1000/(_params_optimization.init_cell_voltage*cellcount)
    estimated_current_Gross = estimated_current_Net*_params_optimization.brutto_deviation
    filtered_Data = Optimized_DoE_data_variables[Optimized_DoE_data_variables["current_A"].between(estimated_current_Net,estimated_current_Gross)]
    
    filtered_Data = pd.DataFrame([filtered_Data.min(), filtered_Data.max()], index=["Min","Max"])
    n_bounds = len(_params_optimization.bounds)
    bounds_pop = np.zeros((n_bounds,2))
    init_pop = np.zeros((_params_optimization.popsize, n_bounds))

    lower_bounds = [x[0] for x in _params_optimization.bounds]
    upper_bounds = [x[1] for x in _params_optimization.bounds]

    bounds_pop[:,0] = np.where(filtered_Data.iloc[0,:n_bounds].values <= lower_bounds, lower_bounds,filtered_Data.iloc[0,:n_bounds].values)
    bounds_pop[:,1] = np.where(filtered_Data.iloc[1,:n_bounds].values >= upper_bounds, upper_bounds,filtered_Data.iloc[1,:n_bounds].values)
    for i in range(n_bounds):
        lower_bound, upper_bound = bounds_pop[i]
        init_pop[:,i] = np.random.uniform(lower_bound,upper_bound,_params_optimization.popsize)
    #normalize population
    adjusted_pop_init = []
    for point in init_pop:
        generated_point = (point-cell_voltage_model.input_data_mean.numpy())/cell_voltage_model.input_data_std.numpy()
        adjusted_pop_init.append(generated_point)
    return adjusted_pop_init

# class ConvergenceTracker:
#     """
#     Class to get detailed optimization information and set manual convergence criteria

#     Returns:
#     - callback[True, False]: return of "True" stops optimizer
#     """
#     def __init__(self, tolerance=1e-4, window_size=30):
#         self.best_objective_values = []  # Stores the best objective values at each iteration
#         self.tolerance = tolerance       # Convergence tolerance (10e-4)
#         self.window_size = window_size   # The window size (e.g., 30 iterations)

#     def __call__(self, xk, convergence):
#         # Store the best objective value
#         xk_rh = xk[:2]
#         current_best_value = objective_function(xk)
#         self.best_objective_values.append(current_best_value)
#         nlc_Temp_xk = nonlinear_constraint_Temp(xk)
#         nlc_Power_xk = nonlinear_constraint_Power(xk)
#         nlc_DoE_cathode_rh_xk = nlc_DoE_cathode_rh(xk)
#         nlc_DoE_cathode_stoich_xk = nlc_DoE_cathode_stoich(xk)
#         nlc_DoE_stack_pressure_xk = nlc_DoE_pressure_stack(xk)
#         nlc_DoE_coolantPump_xk = nlc_DoE_coolant(xk)
#         nlc_DoE_an_stoich_xk = nlc_DoE_anode_stoich(xk)
#         DoE_constraint_xk = np.array([nlc_DoE_cathode_rh(xk), nlc_DoE_cathode_stoich(xk),nlc_DoE_pressure_stack(xk),nlc_DoE_coolant(xk),nlc_DoE_anode_stoich(xk)])

#         if len(self.best_objective_values)<self.window_size:
#             print(f"Iteration {len(self.best_objective_values)}: Best Objective = {current_best_value:.6f}, nlc_CP = {nlc_Temp_xk.item():.6f}, nlc_Power = {nlc_Power_xk.item():.6f}, nlc_DoE_rh = {nlc_DoE_cathode_rh_xk:.6f}, nlc_DoE_cath_stoich = {nlc_DoE_cathode_stoich_xk:.6f}, nlc_DoE_stack_pressure = {nlc_DoE_stack_pressure_xk:.6f}, nlc_DoE_coolantPump = {nlc_DoE_coolantPump_xk:.6f}, nlc_DoE_an_stoich = {nlc_DoE_an_stoich_xk:.6f}")
#             return False

#         else:
#             # Calculate the average of the last 30 objective values
#             recent_values = self.best_objective_values[-self.window_size:]
#             average_recent_values = np.mean(recent_values)
            
#             # Calculate the difference between the current value and the moving average
#             difference_to_avg = np.abs(current_best_value - average_recent_values)
#             difference_to_last = np.abs(current_best_value-recent_values[-2])
            

#             # Print iteration details
#             #print(f"Iteration {len(self.best_objective_values)}: Current Objective = {current_best_value:.6f}, Avg of Last {self.window_size:.6f} = {average_recent_values:.6f}, Difference to avg = {difference_to_avg:.6f}, Difference to last ={difference_to_last:.6f} , nlc_CP = {nlc_CP_xk.item():.6f}, nlc_Power = {nlc_Power_xk.item():.6f}, nlc_DoE = {nlc_DoE_xk.item():.6f}")

#             # Check if the difference is less than the tolerance (i.e., convergence criterion)
#             if difference_to_avg < self.tolerance and difference_to_last < self.tolerance and 0 <= nlc_Power_xk < 1000 and nlc_Temp_xk>0 and all(x > 0 for x in DoE_constraint_xk):
#                 print(f"Iteration {len(self.best_objective_values)}: Best Objective = {current_best_value:.6f}, nlc_Temp = {nlc_Temp_xk.item():.6f}, nlc_Power = {nlc_Power_xk.item():.6f}, nlc_DoE_rh = {nlc_DoE_cathode_rh_xk:.6f}, nlc_DoE_cath_stoich = {nlc_DoE_cathode_stoich_xk:.6f}, nlc_DoE_stack_pressure = {nlc_DoE_stack_pressure_xk:.6f}, nlc_DoE_coolantPump = {nlc_DoE_coolantPump_xk:.6f}, nlc_DoE_an_stoich = {nlc_DoE_an_stoich_xk:.6f}")
#                 print("Convergence criterion met! Stopping optimization.")
#                 return True  # Return True to stop the optimization early

#             else:
#                 print(f"Iteration {len(self.best_objective_values)}: Best Objective = {current_best_value:.6f}, nlc_CP = {nlc_Temp_xk.item():.6f}, nlc_Power = {nlc_Power_xk.item():.6f}, nlc_DoE_rh = {nlc_DoE_cathode_rh_xk:.6f}, nlc_DoE_cath_stoich = {nlc_DoE_cathode_stoich_xk:.6f}, nlc_DoE_stack_pressure = {nlc_DoE_stack_pressure_xk:.6f}, nlc_DoE_coolantPump = {nlc_DoE_coolantPump_xk:.6f}, nlc_DoE_an_stoich = {nlc_DoE_an_stoich_xk:.6f}")
#                 return False               
