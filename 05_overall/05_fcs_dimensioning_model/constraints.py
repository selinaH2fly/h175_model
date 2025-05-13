import numpy as np
import pandas as pd
from shapely.geometry import Point
import matplotlib.pyplot as plt
import alphashape
import parameters
import time
from basic_physics import convert
from Components.stack import calculate_pressure_drop_cathode, calculate_pressure_drop_anode
from parameters import Stack_Parameters
params_physics = Stack_Parameters()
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
        
# %% Constraint to ensure that the pressure delta over the stack is between 50 and 450 mbar
def nlc_pressure_delta_anodeIn_cathodeOut(x, cathode_pressure_drop_model, cell_voltage_model):

    # denormalize x
    x_denormalized = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    # extract needed features of x_denormalized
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
    # denormalize x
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

# def nlc_pressure_delta_anodeIn_cathodeIn(x, evaluate_models, cell_voltage_model):
#     result_models, _ = evaluate_models(x)
#     pressure_anode_in_bara = (x[6]*np.array(cell_voltage_model.input_data_std[6]) + np.array(cell_voltage_model.input_data_mean[6]))
#     pressure_cathode_in_bara = (x[2]*np.array(cell_voltage_model.input_data_std[2]) + np.array(cell_voltage_model.input_data_mean[2]))
#     pressure_delta_anodeIn_cathodeIN_bara = pressure_anode_in_bara - pressure_cathode_in_bara
    
#     return pressure_delta_anodeIn_cathodeIN_bara
    
# def nlc_pressure_delta_anodeOut_cathodeOut(x, evaluate_models, cell_voltage_model):
#     result_models, _ = evaluate_models(x)
#     #Anode:
#     pressure_anode_in_bara = (x[6]*np.array(cell_voltage_model.input_data_std[6]) + np.array(cell_voltage_model.input_data_mean[6]))
#     pressure_anode_out_bara = pressure_anode_in_bara - result_models.anode_pressure_drop_bar
#     #Cathode:
#     pressure_cathode_in_bara = (x[2]*np.array(cell_voltage_model.input_data_std[2]) + np.array(cell_voltage_model.input_data_mean[2]))
#     pressure_cathode_out_bara = pressure_cathode_in_bara - result_models.cathode_pressure_drop_bar
    
#     pressure_delta_anodeIn_cathodeIN_bara = pressure_anode_out_bara - pressure_cathode_out_bara
    
#     return pressure_delta_anodeIn_cathodeIN_bara    
    
# %% DOE Constraints

#def nlc_DoE_cathode_rh(x, cell_voltage_model, alphashape_cathode_rh):
#    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
#    is_inside = alphashape_cathode_rh.contains(Point(x_scaled[[0,1]]))

#    return 1 if is_inside else -1

def nlc_DoE_cathode_stoich(x, cell_voltage_model, alphashape_stoich_cathode):
    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    is_inside = alphashape_stoich_cathode.contains(Point(x_scaled[[0,1]]))

    return 1 if is_inside else -1

def nlc_DoE_pressure_stack(x, cell_voltage_model, alphashape_pressure_cathode, alphashape_pressure_anode):
    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    is_inside_cathode = alphashape_pressure_cathode.contains(Point(x_scaled[[0,2]]))
    is_inside_anode = alphashape_pressure_anode.contains(Point(x_scaled[[0,6]]))
    
    return 1 if is_inside_cathode and is_inside_anode else -1

def nlc_DoE_coolant(x, cell_voltage_model, alphashape_temp_coolant_in, alphashape_temp_coolant_out):
    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    is_inside_coolant_in = alphashape_temp_coolant_in.contains(Point(x_scaled[[0,3]]))
    is_inside_coolant_out = alphashape_temp_coolant_out.contains(Point(x_scaled[[0,4]]))
    
    return 1 if is_inside_coolant_in and is_inside_coolant_out else -1

def nlc_DoE_anode_stoich(x, cell_voltage_model, alphashape_stoich_anode):
    x_scaled = np.array([x[index]*np.array(cell_voltage_model.input_data_std[index]) + np.array(cell_voltage_model.input_data_mean[index]) for index in range(len(x))])
    is_inside = alphashape_stoich_anode.contains(Point(x_scaled[[0,5]]))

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



def pop_init(Optimized_DoE_data_variables, 
             DoE_envelope_Delaunay,
             cell_voltage_model, 
             _params_optimization, 
             power_constraint_kW,
             cellcount):
    """
    Function to generate a initialization population to accelerate convergence

    Returns:
    - population that is defined between the bounds and the DoE envelope
    """
    def is_inside_convex_hull(point,delaunay):
        return delaunay.find_simplex(point)>=0
    
    def generate_point_in_doe_envelope(delaunay, bounds):
        while True:
            DoE_point = np.random.uniform(low=bounds[:, 0], high=bounds[:, 1])
            if delaunay.find_simplex(DoE_point) >=0:
                return DoE_point
            
    # function not used, TODO ask Malte                        
    # def evaluate_pop_in_DoE(points, delaunay):
    #     points_scaled = points*cell_voltage_model.input_data_std.numpy()+cell_voltage_model.input_data_mean.numpy()
    #     simplex = delaunay.find_simplex(points_scaled)
    #     num_simplex = np.sum(simplex)
    #     outside_simplex = np.sum(simplex== -1)
    #     return num_simplex, outside_simplex

    #define current bounds by initial voltage and brutto deviation
    current_lower = power_constraint_kW*1000/_params_optimization.init_cell_voltage/cellcount
    current_upper = power_constraint_kW*1000*_params_optimization.brutto_deviation/_params_optimization.init_cell_voltage/cellcount
    adjusted_lower = Optimized_DoE_data_variables[Optimized_DoE_data_variables['current_A'] < current_lower]['current_A'].max()
    adjusted_upper = Optimized_DoE_data_variables[Optimized_DoE_data_variables['current_A'] > current_upper]['current_A'].min()
    if pd.isna(adjusted_lower):
        adjusted_lower = Optimized_DoE_data_variables['current_A'].min()
    if pd.isna(adjusted_upper):
        adjusted_upper = Optimized_DoE_data_variables['current_A'].max()
    filtered_DoE = Optimized_DoE_data_variables[(Optimized_DoE_data_variables['current_A'] >= adjusted_lower) & (Optimized_DoE_data_variables['current_A'] <= adjusted_upper)]

    #filter DoE data by min,max bounds of estimated current
    n_bounds = len(_params_optimization.bounds)
    bounds_pop = np.zeros((n_bounds,2))
    init_pop = np.zeros((_params_optimization.popsize, n_bounds))
    for i, column in enumerate(filtered_DoE.columns):
        bounds_pop[i,0] = filtered_DoE[column].min()
        bounds_pop[i,1] = filtered_DoE[column].max()
    # build init population        
    for i in range(n_bounds):
        lower_bound, upper_bound = bounds_pop[i]
        init_pop[:,i] = np.random.uniform(lower_bound,upper_bound,_params_optimization.popsize)
    
    #fit init population into DoE envelope
    adjusted_pop_init = []
    for point in init_pop:
        if is_inside_convex_hull(point, DoE_envelope_Delaunay):
            point = (point-cell_voltage_model.input_data_mean.numpy())/cell_voltage_model.input_data_std.numpy()
            adjusted_pop_init.append(point)
            
        else:
            generated_point = (generate_point_in_doe_envelope(DoE_envelope_Delaunay, bounds_pop)-cell_voltage_model.input_data_mean.numpy())/cell_voltage_model.input_data_std.numpy()
            adjusted_pop_init.append(generated_point)
    adjusted_pop_init = np.array(adjusted_pop_init)
    # pop_init_bounds = np.zeros((2, adjusted_pop_init.shape[1]))
    # pop_init_bounds[0,:] = np.min(adjusted_pop_init, axis=0)
    # pop_init_bounds[1,:] = np.max(adjusted_pop_init, axis=0)
    #all_points, outside_points = evaluate_pop_in_DoE(adjusted_pop_init, DoE_envelope_Delaunay)
    return adjusted_pop_init

def callback_fn(xk, convergence):
    global current_iteration, last_time
    
    # Calculate time taken for the last iteration
    current_time = time.time()
    iteration_time = current_time - last_time
    last_time = current_time  # Update last_time for the next iteration
    
    #print(f"Iteration: {current_iteration}, Time Taken: {iteration_time:.4f} sec, Convergence: {convergence}")
    
    current_iteration += 1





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
