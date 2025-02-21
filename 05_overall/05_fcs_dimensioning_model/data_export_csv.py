import csv
import os

def export_to_csv(results, feature_names, power_constraint_kW, specified_cell_count, 
                  flight_level_100ft, consider_turbine,consider_recup, end_of_life, 
                  multiobjective_weighting, filename='optimized_input_data.csv'):
    """
    Export optimization results to a CSV file.
    
    Parameters:
    - results: Instance of ResultModels containing optimization results.
    - feature_names: List of feature names for the optimized input variables.
    - power_constraint_kW: Power constraint in kW.
    - specified_cell_count: Specified cell count.
    - flight_level_100ft: Flight level in 100 ft units.
    - consider_turbine: Boolean indicating if the turbine is considered.
    - consider_recup: Boolean indicating if the turbine is considered.
    - end_of_life: Boolean indicating end-of-life condition.
    - multiobjective_weighting: Weighting value for multi-objective optimization.
    - filename: CSV file name for saving the data.
    """
    
    # Get the current directory
    current_dir = os.getcwd()
    
    # Extract the number from the directory name to use it as index in the csv
    dir_name = os.path.basename(current_dir)
    idx = dir_name.split('_')[0]
    
    # Check if the file already exists to determine if we need to write the header
    file_exists = os.path.isfile(filename)
    
    with open(filename, 'a', newline='') as file:
        writer = csv.writer(file)
        
        # Write the header if the file does not exist
        if not file_exists:
            header = ['idx','Power Constraint (kW)', 'Specified Cell Count', 'Flight Level (100x ft)']
            header.extend([f'{name} (Value)' for name in feature_names])
            header.extend(['Hydrogen Supply Rate (g/s)', 'hydrogen_supply_by_lambda', 'Cell Voltage (V)', 
                           'System Power (kW)', 
                           'compressor_shaft_power_kW',
                           #'compressor_electrical_power_kW',
                           'turbine_shaft_power_kW',
                           #'turbine_electrical_power_kW',
                           'compressor_single_assembly_shaft_power_kW',
                           'compressor_single_assembly_electrical_power_kW',
                           'compressor_total_assemblies_electrical_power_kW',
                           "Recirculation Pump Power (kW)",
                           'Coolant Pump Power (kW)', "Stack Power (kW)", "Compressor Corrected Air Flow (g/s)", "Compressor Pressure Ratio (-)",
                           'Compressor Pressure Out (bara)', 'Cathode Total Airflow (g/s)','compressor_torque_Nm','compressor_rpm',
                           'Stack_out_pressure_bara',
                           "Stack Heat Flux (kW)", "Intercooler Heat Flux (kW)", "recuperator_heat_flux_kW","Evaporator Heat Flux (kW)","Radiator Heat Flux (kW)", "System Mass (kg)",
                           "module_mass_kg", "fixed Mass (kg)", "power dependent Mass (kg)", "Cell dependent Mass (kg)", "H2 dependent Mass (kg)", "system_efficiency",
                           "cathode_pressure_drop_bar", "anode_pressure_drop_bar", "thermal_pressure_drop_bar", "specific_power_kW_kg",
                           "turbine (t/f)","recuperator_(t/f)","eol (t/f)", "weighting ([0,1])", "converged (t/f)"])
            writer.writerow(header)
            
        # Prepare data for export, converting relevant fields to the desired units
        data = [idx, power_constraint_kW, specified_cell_count, flight_level_100ft]
        data.extend([f'{value:.4f}' for value in results.optimized_input])  # Optimized input values
        data.extend([
            f'{results.hydrogen_supply_rate_g_s:.4f}', f'{results.hydrogen_supply_by_lambda:.4f}', f'{results.cell_voltage_V:.4f}', 
            f'{results.system_power_W / 1000:.2f}', 
            f'{results.compressor_shaft_power_W / 1000:.2f}',
            #f'{results.compressor_electrical_power_W / 1000:.2f}',
            f'{results.turbine_shaft_power_W / 1000:.2f}',
            #f'{results.turbine_electrical_power_W / 1000:.2f}', 
            f'{results.compressor_single_assembly_shaft_power_W / 1000:.2f}', 
            f'{results.compressor_single_assembly_electrical_power_W / 1000:.2f}', 
            f'{results.compressor_total_assemblies_electrical_power_W / 1000:.2f}', 
            f'{results.reci_pump_power_W / 1000:.2f}',
            f'{results.coolant_pump_power_W / 1000:.2f}', f'{results.stack_power_W / 1000:.2f}',
            f'{results.compressor_cor_mass_flow_g_s:.2f}', f'{results.compressor_pressure_ratio:.2f}',
            f'{results.compressor_pressure_out_bara:.2f}', f'{results.cathode_airflow_g_s:.2f}',
            f'{results.compressor_torque_Nm:.4f}',
            f'{results.compressor_RPM:.2f}',
            f'{results.stack_out_pressure_bara:.2f}',
            f'{results.stack_heat_flux_W / 1000:.2f}', f'{results.intercooler_heat_flux_W / 1000:.2f}',
            f'{results.recuperator_heat_flux_W / 1000:.2f}',
            f'{results.evaporator_heat_flux_W / 1000:.2f}', f'{results.radiator_heat_flux_W / 1000:.2f}', 
            f'{results.system_mass_kg:.2f}',  f'{results.module_mass_kg:.2f}',
            f'{results.fixed_mass:.2f}', f'{results.power_dependent_mass:.2f}',
            f'{results.cellcount_dependent_mass:.2f}',f'{results.H2_dependend_mass:.2f}', f'{results.system_efficiency}',
            f"{results.cathode_pressure_drop_bar:.4f}",f"{results.anode_pressure_drop_bar:.4f}", f"{results.thermal_pressure_drop_bar:.4f}", f'{results.specific_power_kW_kg:.2f}',
            f'{consider_turbine}',f'{consider_recup}', f'{end_of_life}', 
            f'{multiobjective_weighting}', f'{results.optimization_converged}'  
        ])
        
        # Write the data row to the CSV
        writer.writerow(data)
        #print("data written to csv.")
        
        
        # A function which will write alle attributes of component objects to dedicated csv files.

def export_objects_to_csv(components, output_dir="components_csv"):
    """Exports a list of objects to CSV files, one per object type."""
    grouped_objects = {}
    import csv
    import os
    # Group objects by their class name
    for obj in components:
        if not hasattr(obj, "__class__") or isinstance(obj, dict):
            continue  # Skip non-object types like dicts
        
        class_name = obj.__class__.__name__
        if class_name not in grouped_objects:
            grouped_objects[class_name] = []
        grouped_objects[class_name].append(obj)
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Process each group
    for class_name, obj_list in grouped_objects.items():
        if not obj_list:
            continue
        
        # Extract public attributes (ignore methods and private vars)
        attributes = [attr for attr in dir(obj_list[0]) if not attr.startswith("_") and not callable(getattr(obj_list[0], attr)) and not isinstance(getattr(obj_list[0], attr), dict)]
        
        # Define CSV file path
        file_path = os.path.join(output_dir, f"{class_name}.csv")
        
        # Write CSV file
        with open(file_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["Component"] + attributes)  # Header row
            
            for obj in obj_list:
                row = [class_name]
                for attr in attributes:
                    value = getattr(obj, attr)
                    if isinstance(value, float):
                        value = round(value, 4)  # Limit floats to 4 decimal places
                    row.append(value)
                writer.writerow(row)
        
        #print(f"Exported {len(obj_list)} {class_name}(s) to {file_path}")