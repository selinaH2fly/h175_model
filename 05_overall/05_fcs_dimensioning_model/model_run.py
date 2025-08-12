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
from Postprocessing.nearest_neighbors_search import nearest_neighbors_search

def optimize_input_variables(equivalent_power_kW=75.0, fuel_cell_module_count=1, specified_cell_count=275, flight_level_100ft=50, true_airspeed_kn=80, radiator_variant='Med dp - Med Size',
                             consider_turbine=True, consider_recup=True, compressor_map=None, end_of_life=True, multiobjective_weighting=0.0):
    
    # Start the clock
    runtime_start = time.time()

    #%% Terminal output for checking the setup
    
    # Define the label and value widths for formatting
    label_width = 45
    value_width = 10
    total_width = label_width + value_width + 3

    # Print the header for input variables
    print("=" * total_width)
    print(f"{'Design Analysis and Optimization Setup':^{total_width}}")
    print("=" * total_width)

    # Print specified high-level input variables
    print(f"\nSpecified Parameters:")
    print(f"  {'Equivalent System Net Power Demand (kW):':<{label_width}}{f'{equivalent_power_kW:.0f}':>{value_width}}")
    print(f"  {'Flight Level (100x ft):':<{label_width}}{f'{flight_level_100ft}':>{value_width}}")
    print(f"  {'A/C True Airspeed (kn):':<{label_width}}{f'{true_airspeed_kn}':>{value_width}}")
    print(f"  {'No. of FCMs in FCS:':<{label_width}}{f'{fuel_cell_module_count}':>{value_width}}")
    print(f"  {'FCM Cell Count:':<{label_width}}{f'{specified_cell_count}':>{value_width}}")
    print(f"  {'Radiator Variant:':<{label_width}}{radiator_variant if radiator_variant is not None else 'None':>{value_width}}")
    print(f"  {'Operation Mode:':<{label_width}}{'End of Life' if end_of_life else 'Nominal':>{value_width}}")

    #%% Actual optimization program

    # Load parameters
    _params_optimization = parameters.Optimization_Parameters()  
    _params_stack        = parameters.Stack_Parameters()
    _params_physics      = parameters.Physical_Parameters()  
    
    # Set the random seed for reproducibility
    if _params_optimization.seed is not None:
        random.seed(_params_optimization.seed)
        np.random.seed(_params_optimization.seed)
        torch.manual_seed(_params_optimization.seed)

    # Compute the ambient pressure at the specified flight level
    _, ambient_pressure_Pa, _ = icao_atmosphere(flight_level_100ft)
    
    # Update the bounds for pressure variables to convert from barg to bara
    _params_optimization.bounds[4] = (np.array(_params_optimization.bounds[4]) + round(convert(ambient_pressure_Pa, 'Pa','bar'), 2)).tolist()
    _params_optimization.bounds[5] = (np.array(_params_optimization.bounds[5]) + round(convert(ambient_pressure_Pa, 'Pa','bar'), 2)).tolist()

    # Load the trained cell voltage model from the "Trained_Models" folder
    # if _params_stack.stack_model == 'LT':
    #     gpr_model_cell_voltage = load_gpr_model(os.path.join(os.getcwd(), "Trained_Models", "gpr_model_cell_voltage_without_RH.pth"))
    #     model = "high_amp" 
    #     print("\n----------Using LT Stack Model----------")
    # elif _params_stack.stack_model == 'HT':
    #     gpr_model_cell_voltage = load_gpr_model(os.path.join(os.getcwd(), "Trained_Models", "gpr_model_cell_voltage_without_RH_HT.pth"))
    #     model = "high_temp"
    #     print("----------Using HT Stack Model----------")
    # elif _params_stack.stack_model == 'PC_Fully_Informed':
    #     gpr_model_cell_voltage = load_gpr_model(os.path.join(os.getcwd(), "Trained_Models", "gpr_model_cell_voltage_high_temp_fully_informed.pth"))
    #     print("----------Using Fully Informed Stack Model----------")
    #     feature_names = list(gpr_model_cell_voltage.feature_names)
    #     model = "high_temp"
    #     print("\nFeature Names:")
    #     for i, feature in enumerate(feature_names):
    #         print(f"  Feature {i}: {feature}")
    #     print("\nOptimization Variables:")
    #     for i, optimized_var in enumerate(zip(_params_optimization.optimization_variables_names,_params_optimization.bounds)):
    #         print(f"  Variable {i}: {optimized_var}")
    # elif _params_stack.stack_model == 'EKPO':
    #     # Load EKPO ANN model using relative path
    #     gpr_model_cell_voltage = load_gpr_model(os.path.join("..", "..", "03_stack", "04_EKPO_Stack_SimModel", "02_transform_ANN_to_GPR", "2_experiment_gpr_doe_model_EKPO_ANN_kernal_multiscale", "gpr_model_cell_voltage_EKPO_ANN.pth"))
    #     model = "high_temp"
    #     print("\n----------Using EKPO Stack Model----------")       
    # else:
    #     raise ValueError('Invalid stack model selection! Check parameters.py!')
    
    # Load the trained cathode pressure drop model from the "Trained_Models" folder
    #gpr_model_cathode_pressure_drop = load_gpr_model(os.path.join(os.getcwd(), "Trained_Models", "gpr_model_cathode_pressure_drop_455cell_DOE_pin_Tin_Tout.pth"))

    # Load the trained anode pressure drop model from the "Trained_Models" folder
    #gpr_model_anode_pressure_drop = load_gpr_model(os.path.join(os.getcwd(), "Trained_Models", "gpr_model_anode_pressure_drop_455cell_DOE_pin_Tin_Tout.pth"))

    # Load all models using the new Stack_Parameters methods
    try:
        gpr_model_cell_voltage, gpr_model_cathode_pressure_drop, gpr_model_anode_pressure_drop = _params_stack.load_all_models()
    except (FileNotFoundError) as e:
        print(f"Error loading models: {e}")
    
    # Create a folder to store the training results
    create_experiment_folder(_params_optimization=_params_optimization, type='optimization')
    
    # Optimize the input variables
    results, components = optimize_inputs_evolutionary(gpr_model_cell_voltage, gpr_model_cathode_pressure_drop, gpr_model_anode_pressure_drop,
                                            flight_level_100ft, cellcount=specified_cell_count, true_airspeed_kn=true_airspeed_kn, fuel_cell_module_count=fuel_cell_module_count,
                                            equivalent_power_kW=equivalent_power_kW, radiator_variant=radiator_variant, consider_turbine=consider_turbine, consider_recup=consider_recup,
                                            compressor_map=compressor_map, end_of_life=end_of_life
                                            )
    
    # Stop the clock
    runtime_stop = time.time()
    elapsed_time = runtime_stop - runtime_start

    # Convert to minutes and seconds
    minutes = int(elapsed_time // 60)
    seconds = elapsed_time % 60

    # Compute module net power and efficiency
    module_net_power_W = results.stack_power_W          \
                        - results.compressor_total_assemblies_electrical_power_W \
                        - results.reci_pump_power_W    \
                        - results.coolant_pump_power_W                        
    module_specific_power_kW_kg = module_net_power_W * 1e-3/results.module_mass_kg

    # Compute system net power and efficiency
    system_net_power_W = module_net_power_W * fuel_cell_module_count
    system_specific_power_kW_kg = module_specific_power_kW_kg # TODO: This is merely a placeholder
                                 
    system_efficiency = round((system_net_power_W * 1e-3) / (results.system_hydrogen_supply_rate_g_s * _params_physics.hydrogen_lhv_MJ_kg * 3600) * 1000, 4)

    results = results._replace(module_net_power_W=module_net_power_W, module_specific_power_kW_kg=module_specific_power_kW_kg,
                               system_net_power_W=system_net_power_W, system_efficiency=system_efficiency, system_specific_power_kW_kg=system_specific_power_kW_kg, runtime_s=elapsed_time)


    # %% Terminal output for checking the optimization results

    # Print a header for results
    print("\n" + "=" * total_width)
    print(f"{'Design Analysis and Optimization Results':^{total_width}}")
    print("=" * total_width)
    
    # Print the optimized input variables
    print(f"\nOptimized Inputs:")
    for name, value in zip(gpr_model_cell_voltage.feature_names, results.optimized_input):
        print(f"  {name:<{label_width}} {value:>{value_width}.4g}")
    print("=" * total_width)

    # Print the optimized target variables
    print(f"\nOptimized Targets:")
    print(f"  {'FCS Hydrogen Supply Rate (g/s):':<{label_width}} {f'{results.system_hydrogen_supply_rate_g_s:.2f}':>{value_width}}")
    print(f"  {'FCS Efficiency (-):':<{label_width}} {f'{100*results.system_efficiency:.2f}':>{value_width}}")
    print(f"  {'Cell Voltage (V):':<{label_width}} {f'{results.cell_voltage_V:.2f}':>{value_width}}")
    # print(f"  {'Specific FCS Power (kW/kg):':<{label_width}} {f'{results.system_specific_power_kW_kg:.2f}':>{value_width}}")
    # print(f"  {'FCS Mass (kg):':<{label_width}} {f'{results.system_mass_kg:.2f}':>{value_width}}")
    print("=" * total_width)

    # Print the resultant power numbers on FCS level
    print(f"\n{'Resultant Power Numbers on FCS Level:'}")
    print(f"  {'System Net Power (kW):':<{label_width}} {results.system_net_power_W/1000:>{value_width}.2f}")
    print(f"  {'Flight Radiator Drag Power (kW):':<{label_width}}-{results.radiator_drag_power_W/1000:>{value_width}.2f}")
    print("-" * (total_width))
    print(f"  {'Equivalent System Power Demand (kW):':<{label_width}}={equivalent_power_kW:>{value_width}.2f}")
    print("=" * (total_width))

    # Print the resultant power numbers on FCM level
    print(f"\n{'Resultant Power Numbers on FCM Level:'}")
    print(f"  {'Stack (Gross) Power (kW):':<{label_width}} {results.stack_power_W/1000:>{value_width}.2f}")
    print(f"  {'Compressor Assembly Power (kW):':<{label_width}}-{results.compressor_total_assemblies_electrical_power_W/1000:>{value_width}.2f}")
    print(f"  {'Recirculation Pump Power (kW):':<{label_width}}-{results.reci_pump_power_W/1000:>{value_width}.2f}")
    print(f"  {'Coolant Pump Power (kW):':<{label_width}}-{results.coolant_pump_power_W/1000:>{value_width}.2f}")
    print("-" * (total_width))
    print(f"  {'Module Net Power (kW):':<{label_width}}={results.module_net_power_W/1000:>{value_width}.2f}")
    print("=" * (total_width))

    # Print the runtime
    runtime_str = f"Execution Time: {minutes} min {seconds:.1f} sec"
    print(f"\n{runtime_str:^{total_width}}")

    # %% Data export  

    # Save results to a .csv file 
    export_to_csv(
        results=results,  # Pass the fully populated named tuple
        feature_names=_params_optimization.optimization_variables_names, 
        power_constraint_kW=equivalent_power_kW, 
        specified_module_count = fuel_cell_module_count,
        specified_cell_count=specified_cell_count, 
        flight_level_100ft=flight_level_100ft,
        true_airspeed_kn=true_airspeed_kn, 
        consider_turbine=consider_turbine,
        consider_recup=consider_recup,
        radiator_variant=radiator_variant if radiator_variant != None else 'None',
        end_of_life=end_of_life, 
        multiobjective_weighting=multiobjective_weighting, 
        filename='optimized_input_data.csv'
    )
    
    # Export components data
    export_objects_to_csv(components)
    
    # Plot component data:
    plot_components(consider_recup)
    
    # Find nearest neighbors in the dataset
    input_dict = {
    "model": "high_temp",  # or "high_amp"
    "converged": results.optimization_converged,  
    "features": {
        "current_A": results.optimized_input[0],
        "h2_concentration_perc": results.optimized_input[1],
        "stoich_anode_": results.optimized_input[2],
        "stoich_cathode_": results.optimized_input[3],
        "pressure_anode_in_bara": results.optimized_input[4],
        "pressure_cathode_in_bara": results.optimized_input[5],
        "dew_point_anode_degC": results.optimized_input[6],
        "dew_point_cathode_degC": results.optimized_input[7],
        "temp_coolant_inlet_degC": results.optimized_input[8],
        "temp_coolant_outlet_degC": results.optimized_input[9]
    }
}
    nearest_neighbors_search(input_dict, 1, saving=True, silent=True)
    
# Entry point of the script
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Optimize input variables using a trained Gaussian process regression model")
    parser.add_argument("-p", "--power", type=float, default=140, help="Equivalent FCS power demand -> constraint for input variable optimization") # TODO: specify for FCS (concisting of multiple FCMs)
    parser.add_argument("-m", "--modulecount", type=int, default=1, help="Number of parallel FCM modules in the FCS (default: 2).")
    parser.add_argument("-n", "--cellcount", type=int, default=455, help="FCM stack cell number for optimizing subject to power constraint")
    parser.add_argument("-f", "--flightlevel", type=int, default=0, help="A/C flight level in 100x feets")
    parser.add_argument("-v", "--ktas", type=float, default=100, help="A/C true airspeed in knots (default: 80 ktas)")
    parser.add_argument("-t", "--turbine", type=str, choices=["True", "False"], default="True", help="Specifies whether recuperation shall be taken into account (default: True).") # TODO: Discard option as it is always True in the current model
    parser.add_argument("-r", "--recup", type=str, choices=["True", "False"], default="True", help="Specifies whether recuperation via air-air IC shall be taken into account (default: True).") # TODO: Discard option as it is always True in the current model
    parser.add_argument("--rad", type=str, choices=["None", "Low dp - Large Size", "Med dp - Med Size", "High dp - Small Size"], default="None", help="Specifies the Hervé radiator model parameterization to be used (default: Med dp - Med Size).")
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
    radiator_variant = args.rad if args.rad != "None" else None

    profiler = cProfile.Profile()
    profiler.enable()
    
    # Call the optimize_with_trained_model function
    optimize_input_variables(equivalent_power_kW=args.power, fuel_cell_module_count=args.modulecount, specified_cell_count=args.cellcount,
                             flight_level_100ft=args.flightlevel, true_airspeed_kn=args.ktas,
                             consider_turbine=consider_turbine, consider_recup=consider_recup, radiator_variant=radiator_variant,
                             compressor_map=compressor_map, end_of_life=end_of_life, multiobjective_weighting=args.weighting)
    
    profiler.disable()
    stats = pstats.Stats(profiler).sort_stats("cumulative")
    stats.dump_stats("profile_output.prof") # snakeviz .\profile_output.prof to get analysis in browser