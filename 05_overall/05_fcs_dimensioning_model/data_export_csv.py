import csv
import os
<<<<<<< HEAD
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt      
import matplotlib.image as mpimg
=======

from Components.heat_exchanger import Evaporator
>>>>>>> SB-120-NMI-Stack-model-in-TOS
from basic_physics import convert

def export_to_csv(results, feature_names, power_constraint_kW, specified_module_count, specified_cell_count, 
                  flight_level_100ft, true_airspeed_kn, radiator_variant, end_of_life, 
                  multiobjective_weighting, filename='optimized_input_data.csv'):
    """
    Export optimization results to a CSV file.
    
    Parameters:
    - results: Instance of ResultModels containing optimization results.
    - feature_names: List of feature names for the optimized input variables.
    - power_constraint_kW: Power constraint in kW.
    - specified_cell_count: Specified cell count.
    - flight_level_100ft: Flight level in 100 ft units.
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

    # Convert feature names to meet the convention used for post-processing
    converted_feature_names = convert_feature_names(feature_names)
    
    # Write the data to the CSV file
    with open(filename, 'a', newline='') as file:
        writer = csv.writer(file)
        
        # Write the header if the file does not exist
        if not file_exists:
            header = ['idx', 'converged_(bool)', 'iteration_(-)', 'power_constraint_(kW)', 'module_count_(-)', 'cell_count_(-)', 'flight_level_(100ft)', 'tas_(kn)']
            header.extend(converted_feature_names)
            
            # header.extend(['Hydrogen Supply Rate (g/s)', 'hydrogen_supply_by_lambda', 'Cell Voltage (V)', 
            #                'System Power (kW)', 
            #                'compressor_shaft_power_kW',
            #                #'compressor_electrical_power_kW',
            #                'turbine_shaft_power_kW',
            #                #'turbine_electrical_power_kW',
            #                'compressor_single_assembly_shaft_power_kW',
            #                'compressor_single_assembly_electrical_power_kW',
            #                'compressor_total_assemblies_electrical_power_kW',
            #                "Recirculation Pump Power (kW)",
            #                'Coolant Pump Power (kW)', "Stack Power (kW)", "Compressor Corrected Air Flow (g/s)", "Compressor Pressure Ratio (-)",
            #                'Compressor Pressure Out (bara)', 'Cathode Total Airflow (g/s)','anode_flow_g_s','compressor_torque_Nm','compressor_rpm',
            #                'Stack_out_pressure_bara',
            #                "Stack Heat Flux (kW)", "Intercooler Heat Flux (kW)", "recuperator_heat_flux_kW","Evaporator Heat Flux (kW)","Radiator Heat Flux (kW)", "System Mass (kg)",
            #                "module_mass_kg", "fixed Mass (kg)",# "power dependent Mass (kg)",
            #                "Cell dependent Mass (kg)", "H2 dependent Mass (kg)", "system_efficiency",
            #                "cathode_pressure_drop_bar", "anode_pressure_drop_bar", "thermal_pressure_drop_bar", "specific_power_kW_kg", "ambient_pressure_(Pa)", "ambient_temperature_(K)",
            #                "turbine (t/f)","recuperator_(t/f)","eol (t/f)", "weighting ([0,1])","runtime_s","iteration", "converged (t/f)"])
            
            header.extend([
            'system_hydrogen_supply_rate_(g_s)',
            'hydrogen_supply_by_lambda_(-)',
            'cell_voltage_(V)',
            'system_net_power_(kW)',
            'module_net_power_(kW)',
            'radiator_drag_power_(kW)',

            'compressor_shaft_power_(kW)',
            'turbine_shaft_power_(kW)',
            'compressor_single_assembly_shaft_power_(kW)',
            'compressor_single_assembly_electrical_power_(kW)',
            'compressor_total_electrical_power_(kW)',

            'recirculation_pump_power_(kW)',
            'coolant_pump_power_(kW)',
            'stack_power_(kW)',
            'dew_point_anode_degC',
            'dew_point_cathode_degC',
            
            'compressor_corrected_airflow_(g_s)',
            'compressor_pressure_ratio_(-)',
            'compressor_pressure_out_(bara)',
            'cathode_total_airflow_(g_s)',

            'anode_flow_(g_s)',
            'compressor_torque_(Nm)',
            'compressor_rotational_speed_(RPM)',
            'stack_out_pressure_(bara)',

            'stack_heat_flux_(kW)',
            'intercooler_heat_flux_(kW)',
            'recuperator_heat_flux_(kW)',
            'evaporator_heat_flux_(kW)',
            'radiator_heat_flux_(kW)',

            'system_mass_(kg)',
            'module_mass_(kg)',
            'fixed_mass_(kg)',
            'cell_dependent_mass_(kg)',
            'h2_dependent_mass_(kg)',

            'system_efficiency_(-)',

            'cathode_pressure_drop_(bar)',
            'anode_pressure_drop_(bar)',
            'thermal_pressure_drop_(bar)',
            'system_specific_power_(kW_kg)',

            'ambient_pressure_(Pa)',
            'ambient_temperature_(K)',
<<<<<<< HEAD
            
=======

            #'turbine_(bool)',
            #'recuperator_(bool)',
>>>>>>> SB-120-NMI-Stack-model-in-TOS
            'radiator_variant_(str)',
            'eol_(bool)',

            'weighting_(-)',
            'runtime_(s)',
            ])
    
        writer.writerow(header)
            
            
        # Prepare data for export, converting relevant fields to the desired units
        data = [idx, f'{results.optimization_converged}', f'{results.iteration:.0f}', power_constraint_kW, specified_module_count, specified_cell_count, flight_level_100ft, true_airspeed_kn]
        data.extend([f'{value:.4f}' for value in results.optimized_input])  # Optimized input values
        data.extend([
            f'{results.system_hydrogen_supply_rate_g_s:.4f}',
            f'{results.hydrogen_supply_by_lambda:.4f}',
            f'{results.cell_voltage_V:.4f}', 
            f'{results.system_net_power_W / 1000:.2f}',
            f'{results.module_net_power_W / 1000:.2f}',
            f'{results.radiator_drag_power_W / 1000:.2f}',
            
            f'{results.compressor_shaft_power_W / 1000:.2f}',
            #f'{results.compressor_electrical_power_W / 1000:.2f}',
            f'{results.turbine_shaft_power_W / 1000:.2f}',
            #f'{results.turbine_electrical_power_W / 1000:.2f}', 
            f'{results.compressor_single_assembly_shaft_power_W / 1000:.2f}', 
            f'{results.compressor_single_assembly_electrical_power_W / 1000:.2f}', 
            f'{results.compressor_total_assemblies_electrical_power_W / 1000:.2f}',
            
            f'{results.reci_pump_power_W / 1000:.2f}',
            f'{results.coolant_pump_power_W / 1000:.2f}', 
            f'{results.stack_power_W / 1000:.2f}',
            f'{results.dew_point_anode_degC:.2f}',
            f'{results.dew_point_cathode_degC:.2f}',
            
            f'{results.compressor_cor_mass_flow_g_s:.2f}', 
            f'{results.compressor_pressure_ratio:.2f}',
            f'{results.compressor_pressure_out_bara:.2f}', 
            f'{results.cathode_airflow_g_s:.2f}',
            
            f'{results.anode_flow_g_s:.2f}',
            f'{results.compressor_torque_Nm:.4f}',
            f'{results.compressor_RPM:.2f}',
            f'{results.stack_out_pressure_bara:.2f}',
            
            f'{results.stack_heat_flux_W / 1000:.2f}', 
            f'{results.intercooler_heat_flux_W / 1000:.2f}',
            f'{results.recuperator_heat_flux_W / 1000:.2f}',
            f'{results.evaporator_heat_flux_W / 1000:.2f}', 
            f'{results.radiator_heat_flux_W / 1000:.2f}', 
            
            f'{results.system_mass_kg:.2f}',  
            f'{results.module_mass_kg:.2f}',
            f'{results.fixed_mass:.2f}', #f'{results.power_dependent_mass:.2f}',
            f'{results.cellcount_dependent_mass:.2f}',
            f'{results.H2_dependend_mass:.2f}', 
            
            f'{results.system_efficiency}',
            
            f"{results.cathode_pressure_drop_bar:.4f}",
            f"{results.anode_pressure_drop_bar:.4f}", 
            f"{results.thermal_pressure_drop_bar:.4f}",
            f'{results.system_specific_power_kW_kg:.2f}',
            
            f'{results.ambient_pressure_Pa:.2f}', 
            f'{results.ambient_temperature_K:.2f}',
            
<<<<<<< HEAD
=======
            #f'{consider_turbine}',
            #f'{consider_recup}', 
>>>>>>> SB-120-NMI-Stack-model-in-TOS
            f'{radiator_variant}', 
            f'{end_of_life}', 
            
            f'{multiobjective_weighting}', 
            f'{results.runtime_s:.0f}'  
        ])
        
        # Write the data row to the CSV
        writer.writerow(data)
        #print("data written to csv.")
        
        
        # A function which will write alle attributes of component objects to dedicated csv files.

def export_objects_to_csv(components, output_dir="components_csv"):
    """Exports a dictionary of objects to CSV files, one per object type."""
    grouped_objects = {}

    # Group objects by their class name
    for obj in components.values():  # Iterate over dictionary values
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
        attributes = [
            attr for attr in dir(obj_list[0])
            if not attr.startswith("_") and not callable(getattr(obj_list[0], attr)) and not isinstance(getattr(obj_list[0], attr), dict)
        ]
        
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

    # %% plot PnID and system variables
<<<<<<< HEAD
    
def plot_components():
    print("not implemented yet")
    pass
=======
           
def plot_components(equivalent_power_kW,flight_level_100ft,true_airspeed_kn,radiator_variant,compressor_map,end_of_life):
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt      
    import matplotlib.image as mpimg
    
    # Define function to add a text box
    fontsize = 10
    def add_text_box_T_p(ax, x, y, Temp, prs):
        ax.text(x, y, f"$T = {Temp}$°C\n$p = {prs}$ bar", fontsize=fontsize, ha='left', va='top', color='k',
        bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3'))
        
    def add_text_box_mdot(ax, x, y, mdot):
        ax.text(x, y, f"$\\dot{{m}} = {mdot}$ L/min", fontsize=fontsize, ha='left', va='center_baseline', color='k',
                bbox=dict(facecolor='None', edgecolor='black', boxstyle='round,pad=0.3'))

    def add_text_box_P(ax, x, y, P):
        ax.text(x, y, f"$P = {P}$ kW", fontsize=fontsize, ha='left', va='center_baseline', color='k',
                bbox=dict(facecolor='None', edgecolor='black', boxstyle='round,pad=0.3'))
        
    def add_text_box_Q(ax, x, y, Q):
        ax.text(x, y, f"$\\dot{{Q}} = {Q}$ kW", fontsize=fontsize, ha='left', va='center_baseline', color='k',
                bbox=dict(facecolor='None', edgecolor='black', boxstyle='round,pad=0.3'))
        
    def add_text_box_flex(ax,x,y,name,val):
        ax.text(x, y, f"{name}{val}", fontsize=fontsize, ha='left', va='center_baseline', color='k',
                bbox=dict(facecolor='None', edgecolor='black', boxstyle='round,pad=0.3'))

    def add_text_box_dp(ax, x, y, pressure_drop_mbar):
        ax.text(x, y, f"$\\Delta p = {pressure_drop_mbar}$ mbar", fontsize=fontsize, ha='left', va='center_baseline', color='k',
                bbox=dict(facecolor='None', edgecolor='black', boxstyle='round,pad=0.3'))

    def add_text_simulation_parameters(ax, x, y, equivalent_power_kW,flight_level_100ft,true_airspeed_kn,radiator_variant,compressor_map,end_of_life):
        # Create clean formatted text using proper padding
        title = "Simulation Parameters:"
        
        # Format each line with proper padding for alignment
        lines = [
            f"{'System Net Power':<18} = {equivalent_power_kW} kW",
            f"{'Flight Level':<18} = {flight_level_100ft} ft", 
            f"{'True Air Speed':<18} = {true_airspeed_kn} kn",
            f"{'Radiator Variant':<18} = {radiator_variant}",
            f"{'Compressor Map':<18} = {compressor_map}",
            f"{'End of Life':<18} = {end_of_life}"
        ]
        
        # Combine all text into one block
        full_text = title + "\n" + "\n".join(lines)
        
        # Add the text with monospace font for perfect alignment
        ax.text(x, y, full_text, fontsize=fontsize, ha='left', va='top', color='k', 
                fontfamily='monospace', weight='normal',
                bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5'))

    def add_text_simulation_results(ax, x, y):
        # Create clean formatted text using proper padding  
        title = "Simulation Results:"
        
        # Format each line with proper padding for alignment
        lines = [
            f"{'Current':<21} = {extracted_data['Stack.csv']['current_A'].iloc[0]:.0f} A",
            f"{'Cell Voltage':<21} = {extracted_data['Stack.csv']['cell_voltage_V'].iloc[0]:.2f} V",
            f"{'Anode Stoichiometry':<21} = {extracted_data['Stack.csv']['anode_stoich_stack_'].iloc[0]:.2f}",
            f"{'Cathode Stoichiometry':<21} = {extracted_data['Stack.csv']['stoich_cathode_'].iloc[0]:.2f}",
            f"{'Dew Point Anode':<21} = {extracted_data['Stack.csv']['dew_point_anode_degC'].iloc[0]:.2f} °C",
            f"{'Dew Point Cathode':<21} = {extracted_data['Stack.csv']['dew_point_cathode_degC'].iloc[0]:.2f} °C",
            f"{'H2 Concentration':<21} = {extracted_data['Stack.csv']['h2_concentration_perc'].iloc[0]:.1f} %",
            f"{'Hydrogen Supply Rate':<21} = {extracted_data['Stack.csv']['hydrogen_supply_rate_g_s'].iloc[0]:.2f} g/s",
            f"{'Gross Power':<21} = {extracted_data['Stack.csv']['power_W'].iloc[0] / 1000:.1f} kW"
        ]
        
        # Combine all text into one block
        full_text = title + "\n" + "\n".join(lines)
        
        # Add the text with monospace font for perfect alignment
        ax.text(x, y, full_text, fontsize=fontsize, ha='left', va='top', color='k',
                fontfamily='monospace', weight='normal',
                bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5'))

    def load_and_filter_csvs():
        directory = "components_csv"
        filenames = ["Stack.csv", "Compressor.csv", "Turbine.csv", 
                     "Intercooler.csv", "Recuperator.csv", "Recirculation_Pump.csv", "Evaporator.csv",
                     "Radiator.csv", "Coolant_Pump.csv"]
        data = {}
        
        for filename in filenames:
            file_path = os.path.join(directory, filename)
            
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                
                # Function to check if a column contains only floats or NaNs
                def is_float_column(series):
                    return series.dropna().apply(lambda x: isinstance(x, (int, float, np.number))).all()
                
                # Keep only float or empty columns
                float_cols = [col for col in df.columns if is_float_column(df[col])]
                filtered_df = df[float_cols]
                
                data[filename] = filtered_df
        
        return data#, True if "Recuperator.csv" in filenames else False
    
    def extract_specific_data(data):
        required_columns = {
            "Compressor.csv": [
                "air_mass_flow_kg_s", "compressor_map", "pressure_in_Pa", "pressure_out_Pa", 
                "temperature_in_K", "temperature_out_K", "compressor_shaft_power_W", "factor_parallel_compressor", "totalassemblies_electrical_power_W"
            ],
            "Turbine.csv": [
                "air_mass_flow_kg_s", "compressor_map", "pressure_in_Pa", "pressure_out_Pa", 
                "temperature_in_K", "temperature_out_K", "turbine_shaft_power_W"
            ],
            "Stack.csv": [
                "cell_voltage_V","current_A","heat_flux_per_stack_W","power_W",
                "pressure_anode_in_bara", "pressure_anode_out_bara", 
                "pressure_cathode_in_bara", "pressure_cathode_out_bara",
                "anode_stoich_stack_","stoich_cathode_",
                "temp_coolant_in_K","temp_coolant_out_K",
                "dew_point_anode_degC", "dew_point_cathode_degC","h2_concentration_perc",
                "hydrogen_supply_rate_g_s", 
                "anode_pressure_drop_bar","cathode_pressure_drop_bar", "coolant_pressure_drop_Pa",
                "coolant_flow_per_stack_m3_s"
                ],
            "Intercooler.csv": [
                "coolant_T_in_K","coolant_T_out_K", "coolant_mdot_in_kg_s", 
                "coolant_p_in_Pa","coolant_p_out_Pa", "effectiveness",
                "primary_T_in_K","primary_T_out_K","primary_mdot_in_kg_s",
                "primary_p_in_Pa","primary_p_out_Pa","heat_flux_W",
                ],
            "Recuperator.csv": [
                "coolant_T_in_K","coolant_T_out_K","coolant_mdot_in_kg_s",
                "coolant_p_in_Pa","coolant_p_out_Pa",
                "effectiveness","heat_flux_W",
                "primary_T_in_K","primary_T_out_K","primary_mdot_in_kg_s",
                "primary_p_in_Pa","primary_p_out_Pa",
                ],
            "Recirculation_Pump.csv": [
                "temperature_in_K", "pressure_in_Pa", "mass_flow_rate_kg_s", "power_W", "pressure_out_Pa"
                ],
            "Evaporator.csv": [
                "coolant_p_in_Pa", "coolant_p_out_Pa", "primary_p_in_Pa", "primary_p_out_Pa",
                "heat_flux_W", 
                "coolant_T_in_K", "coolant_T_out_K", "primary_T_in_K", "primary_T_out_K"
                ],
            "Radiator.csv": ["thermal_power_W", "coolant_temperature_in_K", "nominal_coolant_flow_m3_s" 
            ],
            "Coolant_Pump.csv": ["coolant_flow_m3_s", "coolant_pump_power_W","pressure_out_Pa"]
        }
        
        extracted_data = {}
        
        for filename, cols in required_columns.items():
            if filename in data:
                df = data[filename]
                extracted_data[filename] = df[[col for col in cols if col in df.columns]]
        
        return extracted_data


    data = load_and_filter_csvs()
    extracted_data = extract_specific_data(data)
    
    import CoolProp.CoolProp as CP
    # 50/50 Glysantine-water mixture (mass fraction)
    # Glysantine is typically represented as 'MEG' (monoethylene glycol) in CoolProp
    # For a 50/50 mass mixture: mass fraction of MEG = 0.5
    def cool_density(coolant_temperature_in_K):
        coolant_density_kg_m3 = CP.PropsSI('D', 'T', coolant_temperature_in_K, 'P', 101325, 'INCOMP::MEG-50%')
        return coolant_density_kg_m3

    # Create figure and axis
    fig, ax = plt.subplots(figsize=(20, 8))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)  # Hide frame
    
    # Call function with coordinates
    y = 0.58
    y2 = 0.11
    
    # Load background image
    img = mpimg.imread(r"..\Components\PNID_new.jpg")
    ax.imshow(img, extent=[0, 2.3, 0, 1])  # This sets the coordinate system
    
    # Include compressor map as overlay using inset axes to avoid coordinate conflicts
    try:
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes
        img_comp_map = plt.imread('compressor_map_operating_point.png')
        
        # Easy-to-adjust scaling factors
        x_pos = 0.65  # X position (0-1, where 0=left, 1=right)
        y_pos = 0.6     # Y position (0-1, where 0=bottom, 1=top) 
        w = 0.15        # Width scaling factor (0-1)
        h = 0.2         # Height scaling factor (0-1)
        
        axins = inset_axes(ax, width="250%", height="250%", 
                          bbox_to_anchor=(x_pos, y_pos, w, h),
                          bbox_transform=ax.transAxes, loc='lower left')
        axins.imshow(img_comp_map, alpha=0.9)
        axins.set_xticks([])
        axins.set_yticks([])
        axins.set_frame_on(False)
        
    except (FileNotFoundError, ImportError) as e:
        print(f"Compressor map overlay skipped: {e}")



    # Add simulation parameters box
    add_text_simulation_parameters(ax, 0.2, 1.1, equivalent_power_kW,flight_level_100ft,true_airspeed_kn,radiator_variant,compressor_map,end_of_life)
    
    add_text_simulation_results(ax, 1.15, 1.1)
                            
    
    
    #========================= CATHODE========================
    # Compressor IN
    temperature_degC = convert(extracted_data['Compressor.csv']['temperature_in_K'].iloc[0], input_unit="K", target_unit="degC")
    add_text_box_T_p(ax, 2.14, y, 
                     f"{temperature_degC:.0f}",
                     f"{extracted_data['Compressor.csv']['pressure_in_Pa'].iloc[0] / 100000:.2f}")
    # Compressor P
    add_text_box_P(ax,  1.94, y-0.24, 
                   f"{extracted_data['Compressor.csv']['compressor_shaft_power_W'].iloc[0] / 1000:.1f}")
    
    # Compressor OUT
    temperature_degC = convert(extracted_data['Compressor.csv']['temperature_out_K'].iloc[0], input_unit="K", target_unit="degC")
    add_text_box_T_p(ax, 1.75, y,
                     f"{temperature_degC:.0f}", 
                     f"{extracted_data['Compressor.csv']['pressure_out_Pa'].iloc[0] / 100000:.2f}")
    add_text_box_flex(ax, 1.91, y+0.013, "Total: ", f"{extracted_data['Compressor.csv']['totalassemblies_electrical_power_W'].iloc[0] / 1000:.2f} kW")
    
    # Recuperator primary
    temperature_degC = convert(extracted_data['Recuperator.csv']['primary_T_out_K'].iloc[0], input_unit="K", target_unit="degC")
    add_text_box_T_p(ax, 1.415, y-0.15,
                    f"{temperature_degC:.0f}", 
                    f"{extracted_data['Recuperator.csv']['primary_p_out_Pa'].iloc[0] / 100000:.2f}")
    add_text_box_Q(ax, 1.60, 0.27, 
                f"{extracted_data['Recuperator.csv']['heat_flux_W'].iloc[0] / 1000:.0f}")
    
    add_text_box_flex(ax, 1.57, y-0.11,
                      f"$\\dot{{m}} =$",
                      f"{extracted_data['Recuperator.csv']['primary_mdot_in_kg_s'].iloc[0]:.2f} kg/s")
    
    # Recuperator coolant OUT
    add_text_box_flex(ax, 1.57, y-0.11-0.31,
                      f"$\\dot{{m}} =$",
                      f"{extracted_data['Recuperator.csv']['coolant_mdot_in_kg_s'].iloc[0]:.2f} kg/s")

    # Intercooler Qdot
    add_text_box_Q(ax, 1.285, y-0.13,
                    f"{extracted_data['Intercooler.csv']['heat_flux_W'].iloc[0] / 1000:.0f}")
    
    # Turbine IN
    temperature_degC = convert(extracted_data['Turbine.csv']['temperature_in_K'].iloc[0], input_unit="K", target_unit="degC")
    add_text_box_T_p(ax, 1.76, y2,
                     f"{temperature_degC:.0f}", 
                     f"{extracted_data['Turbine.csv']['pressure_in_Pa'].iloc[0] / 100000:.2f}")
    
    # Turbine OUT
    temperature_degC = convert(extracted_data['Turbine.csv']['temperature_out_K'].iloc[0], input_unit="K", target_unit="degC")
    add_text_box_T_p(ax, 2.14, y2,
                     f"{temperature_degC:.0f}", 
                     f"{extracted_data['Turbine.csv']['pressure_out_Pa'].iloc[0] / 100000:.2f}")
    
    # Turbine Power
    add_text_box_P(ax, 1.94, y-0.3,  
                   f"{extracted_data['Turbine.csv']['turbine_shaft_power_W'].iloc[0] / 1000:.1f}")

    add_text_box_flex(ax, 1.94, y-0.57, "In Parallel: ", f"{extracted_data['Compressor.csv']['factor_parallel_compressor'].iloc[0]}")
    
    # ======================= STACK=====================
    # Stack in (Cathode)
    temperature_degC = convert(extracted_data['Stack.csv']['temp_coolant_in_K'].iloc[0], input_unit="K", target_unit="degC")
    add_text_box_T_p(ax, 1.115, y-0.15,
                     f"{temperature_degC:.0f}", 
                     f"{extracted_data['Stack.csv']['pressure_cathode_in_bara'].iloc[0]:.2f}")  # Assuming already in bar
    
    # Stack Out (Cathode)
    temperature_degC = convert(extracted_data['Recuperator.csv']['coolant_T_in_K'].iloc[0], input_unit="K", target_unit="degC")
    add_text_box_T_p(ax, 1.115, y2,
                        f"{temperature_degC:.0f}", 
                        f"{extracted_data['Recuperator.csv']['coolant_p_in_Pa'].iloc[0] / 100000:.2f}")
    
    # Stack In (Anode)
    temperature_degC = convert(extracted_data['Stack.csv']['temp_coolant_in_K'].iloc[0], input_unit="K", target_unit="degC")
    add_text_box_T_p(ax, 0.615, y-0.15,
                        f"{temperature_degC:.0f}", 
                        f"{extracted_data['Stack.csv']['pressure_anode_in_bara'].iloc[0]:.2f}")
    
    # Stack Out (Anode)
    temperature_degC = convert(extracted_data['Recirculation_Pump.csv']['temperature_in_K'].iloc[0], input_unit="K", target_unit="degC")
    add_text_box_T_p(ax, 0.615, y2,
                        f"{temperature_degC:.0f}", 
                        f"{extracted_data['Recirculation_Pump.csv']['pressure_in_Pa'].iloc[0] / 100000:.2f}")
    
    # Stack Qdot
    add_text_box_Q(ax, 0.9, y+0.05, 
                   f"{extracted_data['Stack.csv']['heat_flux_per_stack_W'].iloc[0] / 1000:.0f}")
    
    # Stack Power
    add_text_box_P(ax, 0.88, 0.01, 
                   f"{extracted_data['Stack.csv']['power_W'].iloc[0] / 1000:.1f}")
    
    # Stack dp's
    add_text_box_dp(ax, 0.58, 0.31,
                    f"{extracted_data['Stack.csv']['anode_pressure_drop_bar'].iloc[0] * 1000:.1f}")
    add_text_box_dp(ax, 1.115, 0.31,
                    f"{extracted_data['Stack.csv']['cathode_pressure_drop_bar'].iloc[0] * 1000:.1f}")
    add_text_box_dp(ax, 0.84, y-0.01,
                    f"{extracted_data['Stack.csv']['coolant_pressure_drop_Pa'].iloc[0] / 100:.1f}")

    # ================================ANODE============================
    # Recirculation Pump (Anode)
    add_text_box_P(ax, 0.48, 0.01,
                   f"{extracted_data['Recirculation_Pump.csv']['power_W'].iloc[0] / 1000:.2f}")

    #temperature_degC = convert(extracted_data['Recirculation_Pump.csv']['primary_T_out_K'].iloc[0], input_unit="K", target_unit="degC")
    add_text_box_T_p(ax, 0.3, y-0.23,
                        f"nan", 
                        f"{extracted_data['Recirculation_Pump.csv']['pressure_out_Pa'].iloc[0] / 100000:.2f}")
    # Evaporator In
    temperature_degC = convert(extracted_data['Evaporator.csv']['primary_T_in_K'].iloc[0], input_unit="K", target_unit="degC")
    add_text_box_T_p(ax, 0.04, y-0.23,
                        f"{temperature_degC:.0f}", 
                        f"{extracted_data['Evaporator.csv']['primary_p_in_Pa'].iloc[0] / 100000:.2f}")

    add_text_box_Q(ax, 0.15, y-0.13,
                f"{extracted_data['Evaporator.csv']['heat_flux_W'].iloc[0] / 1000:.0f}")

    #================= THERMAL==============================
    
    # Evaporator Out (Thermal)
    #temperature_degC = convert(extracted_data['Evaporator.csv']['coolant_T_out_K'].iloc[0], input_unit="K", target_unit="degC")
    #add_text_box_T_p(ax, 0.04, y+0.02,
    #                    f"{temperature_degC:.0f}", 
    #                    f"nan")
    
    # Radiator (Thermal)
    add_text_box_Q(ax, 0.9, y+0.223, 
                f"{extracted_data['Radiator.csv']['thermal_power_W'].iloc[0] / 1000:.0f}")

    # add_text_box_mdot(ax, 0.60, 0.84,
    #                  f"{extracted_data['Radiator.csv']['nominal_coolant_flow_m3_s'].iloc[0] * 1000 * 60:.0f}")

    add_text_box_mdot(ax, 0.59, 0.64,
                     f"{extracted_data['Stack.csv']['coolant_flow_per_stack_m3_s'].iloc[0] * 1000 * 60:.0f}")
    
    temperature_degC = convert(extracted_data['Compressor.csv']['temperature_in_K'].iloc[0], input_unit="K", target_unit="degC")
    add_text_box_T_p(ax,0.865, y+0.46, 
                     f"{temperature_degC:.0f}",
                     f"{extracted_data['Compressor.csv']['pressure_in_Pa'].iloc[0] / 100000:.2f}")
    
    temperature_degC = convert(extracted_data['Stack.csv']['temp_coolant_out_K'].iloc[0], input_unit="K", target_unit="degC")
    add_text_box_flex(ax, 0.59, 0.57, "$T =$", f"{temperature_degC:.0f} °C")
    
    temperature_degC = convert(extracted_data['Stack.csv']['temp_coolant_in_K'].iloc[0], input_unit="K", target_unit="degC")
    add_text_box_flex(ax, 1.11, 0.57, "$T =$", f"{temperature_degC:.0f} °C")
        
    # Coolant Pump (Thermal)
    add_text_box_P(ax, 0.45, 0.73,
                   f"{extracted_data['Coolant_Pump.csv']['coolant_pump_power_W'].iloc[0] / 1000:.2f}")

    #plt.show()
    plt.savefig('TOS_PnID_Overview.png', bbox_inches='tight')


>>>>>>> SB-120-NMI-Stack-model-in-TOS

def convert_feature_names(feature_names):
    """
    Convert feature names to meet the convention used for post-processing.
    Moves units from after the last underscore to brackets.
    
    Parameters:
    - feature_names: List of feature names to convert
    
    Returns:
    - List of converted feature names
    
    Examples:
    - "pressure_anode_in_bara" -> "pressure_anode_in_(bara)"
    - "some_feature_123" -> "some_feature_123_(-)"
    """
    converted_feature_names = []
    for name in feature_names:
        parts = name.split('_')
        if len(parts) > 1:
            # Check if the last part looks like a unit (contains letters)
            last_part = parts[-1]
            if last_part and any(c.isalpha() for c in last_part):
                # Has a unit - convert it to brackets
                base_name = '_'.join(parts[:-1])
                converted_name = f"{base_name}_({last_part})"
            else:
                # No unit - add (-)
                converted_name = f"{name}(-)"
        else:
            # Single word, no underscore - add (-)
            converted_name = f"{name}_(-)"
        converted_feature_names.append(converted_name)
    
    return converted_feature_names







