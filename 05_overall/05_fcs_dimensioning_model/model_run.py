# Import libraries
import os
import numpy as np
import torch
import argparse
import random
import time
import cProfile
import pstats
import parameters
from file_handling import create_experiment_folder, load_gpr_model
from optimization_functions import optimize_inputs_evolutionary
from data_export_csv import export_to_csv, export_objects_to_csv, plot_components
from basic_physics import convert, icao_atmosphere

def optimize_input_variables(power_constraint_kW=75.0, specified_cell_count=275, flight_level_100ft=50, consider_turbine=True, consider_recup=True,
                             compressor_map=None, end_of_life=True, multiobjective_weighting=0.0):
    
    # Start the clock
    runtime_start = time.time()

    # Load parameters
    _params_optimization = parameters.Optimization_Parameters()  
    _params_stack        = parameters.Stack_Parameters()
    _params_physics      = parameters.Physical_Parameters()  
    
    # Set the random seed for reproducibility
    if _params_optimization.seed is not None:
        random.seed(_params_optimization.seed)
        np.random.seed(_params_optimization.seed)
        torch.manual_seed(_params_optimization.seed)

    # Print specified high-level input variables
    print(f"\nOptimization System (Net) Power Constraint: {power_constraint_kW:.0f} kW")
    print(f"Specified Flight Level: {flight_level_100ft} (100x ft)")
    print(f"Specified Cell Count: {specified_cell_count}\n")

    # Convert pressure bounds from barg to bara based on the specified flight level
    _, ambient_pressure_Pa = icao_atmosphere(flight_level_100ft)
    ambient_pressure_bar = convert(ambient_pressure_Pa, 'Pa', 'bar')
        
    # Convert pressure bounds from barg (gauge) to bara (absolute) by adding ambient pressure
    for var_name in _params_optimization.optimization_variables:
        if var_name.endswith("_bara"):
            min_p, max_p = _params_optimization.optimization_variables[var_name]
            _params_optimization.optimization_variables[var_name] = (min_p + ambient_pressure_bar, max_p + ambient_pressure_bar)
    
    # Update optimization bounds after pressure conversion
    _params_optimization.optimization_bounds = list(_params_optimization.optimization_variables.values())
    _params_optimization.optimization_bounds_names = list(_params_optimization.optimization_variables.keys())
    print()  # Add blank line for readability
    
    # Load the trained cell voltage model from the "Trained_Models" folder
    if _params_stack.stack_model == 'LT':
        gpr_model_cell_voltage = load_gpr_model(os.path.join(os.getcwd(), "Trained_Models", "gpr_model_cell_voltage_without_RH.pth"))
        print("----------Using LT Stack Model----------")
    elif _params_stack.stack_model == 'HT':
        gpr_model_cell_voltage = load_gpr_model(os.path.join(os.getcwd(), "Trained_Models", "gpr_model_cell_voltage_without_RH_HT.pth"))
        print("----------Using HT Stack Model----------")
    elif _params_stack.stack_model == 'testing':
        gpr_model_cell_voltage = load_gpr_model(os.path.join(os.getcwd(), "Trained_Models", "gpr_model_cell_voltage_high_temp_fully_informed.pth"))
        print("----------Using Fully Informed Stack Model----------\n")
        feature_names = list(gpr_model_cell_voltage.feature_names)
        print("Cell-Votlage Model Features:")
        for i, feature in enumerate(feature_names):
            print(f"  Feature {i}: {feature}")
        print("\nOptimization Variables:")
        for i, optimized_var in enumerate(zip(_params_optimization.optimization_bounds_names, _params_optimization.optimization_bounds)):
            print(f"  Variable {i}: {optimized_var}")
    else:
        raise ValueError('Invalid stack model selection! Check parameters.py!')
    
    # Load the trained cathode pressure drop model from the "Trained_Models" folder
    gpr_model_cathode_pressure_drop = load_gpr_model(os.path.join(os.getcwd(), "Trained_Models", "gpr_model_cathode_pressure_drop_455cell_DOE_pin_Tin_Tout.pth"))

    # Load the trained anode pressure drop model from the "Trained_Models" folder
    gpr_model_anode_pressure_drop = load_gpr_model(os.path.join(os.getcwd(), "Trained_Models", "gpr_model_anode_pressure_drop_455cell_DOE_pin_Tin_Tout.pth"))

    # Create a folder to store the training results
    create_experiment_folder(_params_optimization=_params_optimization, type='optimization')
    
    # Optimize the input variables
    results, components = optimize_inputs_evolutionary(gpr_model_cell_voltage, gpr_model_cathode_pressure_drop, gpr_model_anode_pressure_drop,
                                            flight_level_100ft, cellcount=specified_cell_count,
                                            power_constraint_kW=power_constraint_kW,
                                            consider_turbine=consider_turbine, consider_recup=consider_recup,
                                            compressor_map=compressor_map,
                                            end_of_life=end_of_life, multiobjective_weighting=multiobjective_weighting,
                                            )
    
    # Stop the clock
    runtime_stop = time.time()
    elapsed_time = runtime_stop - runtime_start

    # Convert to minutes and seconds
    minutes = int(elapsed_time // 60)
    seconds = elapsed_time % 60

    # Compute system net power
    system_power_W = results.stack_power_W          \
                        - results.compressor_total_assemblies_electrical_power_W \
                        - results.reci_pump_power_W    \
                        - results.coolant_pump_power_W                        
    specific_power_kW_kg = system_power_W * 1e-3/results.module_mass_kg
                                 
    system_efficiency = round((system_power_W * 1e-3) / (results.hydrogen_supply_rate_g_s * _params_physics.hydrogen_lhv_MJ_kg * 3600) * 1000, 4)

    results = results._replace(system_power_W = system_power_W, system_efficiency=system_efficiency, specific_power_kW_kg=specific_power_kW_kg, runtime_s=elapsed_time)

    # Print the optimal input, target variables, and bounds including feature names and target variable
    print("Optimized Input Variables:")
    
    # Display bounds and names in bara (absolute pressure) for user-friendly display
    display_bounds = _params_optimization.optimization_bounds.copy()
    display_names = _params_optimization.optimization_bounds_names.copy()
    
    # Note: pressure bounds are already converted to bara during optimization,
    # and variable names already use *_bara, so no conversion needed
    
    for name, value, bound in zip(display_names, results.optimized_input, display_bounds):
        lower_bound_formatted = f"{bound[0]:.2f}" if abs(bound[0]) < 1e3 else f"{bound[0]:.1e}"
        upper_bound_formatted = f"{bound[1]:.2f}" if abs(bound[1]) < 1e3 else f"{bound[1]:.1e}"
        print(f"  {name}: {value:.4f} (Bounds: [{lower_bound_formatted}, {upper_bound_formatted}])")

    print(f"\nOptimized Targets (s.t. Optimized Input Variables, System Power Constraint, Flighlevel & Cell Count):")
    print(f"  Hydrogen Supply Rate: {results.hydrogen_supply_rate_g_s:.4f} g/s (Weighting: {multiobjective_weighting})")
    print(f"  Specific Module Power: {specific_power_kW_kg:.4f} kW/kg (Weighting: {multiobjective_weighting})")
    print(f"\nCell Voltage (s.t. Optimized Input Variables, System Power Constraint, Flightlevel & Cell Count):\n  {results.cell_voltage_V:.4f} V\n")

    # Print the resultant power numbers
    label_width = 45
    value_width = 10
    total_width = label_width + value_width + 7
    runtime_str = f"Execution Time: {minutes} min {seconds:.1f} sec"
    print(f"Resultant Power Numbers (at FL{str(flight_level_100ft)}):")
    print(f"  {'Stack (Gross) Power Estimate:':<{label_width}}  {results.stack_power_W/1000:>{value_width}.2f} kW")
    print(f"  {'Compressor Assembly Power Estimate:':<{label_width}} -{results.compressor_total_assemblies_electrical_power_W/1000:>{value_width}.2f} kW")
    print(f"  {'Recirculation Pump Power Estimate:':<{label_width}} -{results.reci_pump_power_W/1000:>{value_width}.2f} kW")
    print(f"  {'Coolant Pump Power Estimate:':<{label_width}} -{results.coolant_pump_power_W/1000:>{value_width}.2f} kW")
    print("-" * (total_width))
    print(f"  {'System (Net) Power (s.t. Optimization):':<{label_width}} ={results.system_power_W/1000:>{value_width}.2f} kW")
    print("-" * (total_width))
    print(f"{runtime_str:^{total_width}}")
    print("=" * total_width)
    
    # Save results to a .csv file 
    export_to_csv(
        results=results,  # Pass the fully populated named tuple
        feature_names=['current_(A)','h2_concentration_(%)','stoich_anode_(-)','stoich_cathode_(-)','pressure_anode_in_(bara)','pressure_cathode_in_(bara)','dew_point_anode_(C)','dew_point_cathode_(C)','temp_coolant_inlet_(C)','temp_coolant_outlet_(C)',], 
        power_constraint_kW=power_constraint_kW, 
        specified_cell_count=specified_cell_count, 
        flight_level_100ft=flight_level_100ft, 
        consider_turbine=consider_turbine,
        consider_recup=consider_recup,
        end_of_life=end_of_life, 
        multiobjective_weighting=multiobjective_weighting, 
        filename='optimized_input_data.csv'
    )
    
    # Export components data
    export_objects_to_csv(components)
    
    # Plot component data:
    plot_components(consider_recup)
    
# Entry point of the script
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Optimize input variables using a trained Gaussian process regression model")
    parser.add_argument("-p", "--power", type=float, default=140, help="Power constraint for input variable optimization")
    parser.add_argument("-n", "--cellcount", type=int, default=455, help="Stack cell number for optimizing subject to power constraint")
    parser.add_argument("-f", "--flightlevel", type=int, default=0, help="Flight level in 100x feets")
    parser.add_argument("-t", "--turbine", type=str, choices=["True", "False"], default="True", help="Specifies whether recuperation shall be taken into account (default: True).")
    parser.add_argument("-r", "--recup", type=str, choices=["True", "False"], default="True", help="Specifies whether recuperation via Air-Air IC shall be taken into account (default: True).")
    parser.add_argument("--map", type=str, choices=["None", "VSEC15","Iris","Scalable", "MPC"], default="Iris", help="Specifies the compressor map to be used (default: None).")
    parser.add_argument("--eol", type=str, choices=["True", "False"], default="False", help="Specifies whether cell voltage is derated by a factor of 0.85 to account for end of life (default: False).")
    #parser.add_argument("--constraint", type=str, choices=["True","False"], default="True", help="Activates the DoE envelope constraint condition for the optimizer. (default: True)")
    parser.add_argument("-w", "--weighting", type=float, default=0.0, help="Weighting factor for multiobjective-optimization; 0 -> optimization for efficiency (default), 1 -> optimization for (power-specific) mass.")
    args = parser.parse_args()

    # Convert string inputs
    consider_turbine = args.turbine == "True"
    consider_recup = args.recup == "True"
    end_of_life = args.eol == "True"
    compressor_map = args.map if args.map != "None" else None

    profiler = cProfile.Profile()
    profiler.enable()
    
    # Call the optimize_with_trained_model function
    optimize_input_variables(power_constraint_kW=args.power, specified_cell_count=args.cellcount, flight_level_100ft=args.flightlevel, consider_turbine=consider_turbine, consider_recup=consider_recup,
                             compressor_map=compressor_map, end_of_life=end_of_life, multiobjective_weighting=args.weighting)
    
    profiler.disable()
    stats = pstats.Stats(profiler).sort_stats("cumulative")
    stats.dump_stats("profile_output.prof") # snakeviz .\profile_output.prof to get analysis in browser