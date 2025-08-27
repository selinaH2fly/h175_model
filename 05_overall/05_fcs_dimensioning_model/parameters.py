''' This file contains the parameter definitions for the input variable optimization.'''
import numpy as np
import pandas as pd
import os
from collections import namedtuple # Used to create a datacontainer for evaluate_models(x) return
from file_handling import load_gpr_model

class Optimization_Parameters:
    def __init__(self):

        self.bounds = [ (20, 810),          # 0: current_A
                        (50,  70),          # 1: h2_concentration_perc TODO: as long as this is a fixed value, it should be excluded from the optimization
                        (1.5, 5),           # 2: stoich_anode_
                        (1.55, 5),           # 3: stoich_cathode_
                        (0.0, 2),           # 4: pressure_anode_in_barg
                        (0.0, 1.8),         # 5: pressure_cathode_in_barg
                        (50,  60),          # 6: dew_point_anode_degC
                        (30,  60),          # 7: dew_point_cathode_degC
                        (60,  90),          # 8: temp_coolant_inlet_degC
                        (60,  90),          # 9: temp_coolant_outlet_degC
                        ]
        
        self.optimization_variables_names = [
                             "current_A",
                             "h2_concentration_perc",
                             "stoich_anode_",
                             "stoich_cathode_",
                             "pressure_anode_in_bara",      # bounds are given in barg but converted to bara during runtime
                             "pressure_cathode_in_bara",    # bounds are given in barg but converted to bara during runtime
                             "dew_point_anode_degC",
                             "dew_point_cathode_degC",
                             "temp_coolant_inlet_degC",
                             "temp_coolant_outlet_degC"
                             ]
        
        # Evolutionary algorithm settings: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html
        self.tol = 0.01                 # tolerance for the optimization: np.std(pop) <= atol + tol * np.abs(np.mean(population_energies)); default: 0.01
        self.maxiter = int(1e3)         # maximum number of iterations; default: 1000
        self.popsize = 5                # With "sobol" initiation population size will be calculated by next base2{popsize*(N-N_eq)}; N =num(bounds), N_eq=num(bounds with eq values); default: 15
        self.recombination = 0.8        # recombination rate \in [0, 1]; default: 0.7
        self.strategy = 'best1bin'      # default:'best1bin'; default: 'best1bin'
        
        self.seed = None                # set random seed for reproducibility
        self.init_cell_voltage = 0.7    # cell voltage for init population
        self.brutto_deviation = 1.3     # estimated deviation brutto/netto power

        # set maxiter to one for pipeline
        maxiter_env = os.getenv("PIPELINE_MAXITER")
        if maxiter_env is not None:
            self.maxiter = int(maxiter_env)

class GPR_Parameters:
    def __init__(self):
        self.gpr_model = "None"  # Placeholder for the GPR model, can be set to a specific model later
        self.gpr_model_path = "../GPR_Models/"  # Path to the GPR models directory
        self.gpr_model_name = "GPR_Model"  # Name of the GPR model file
        self.gpr_model_file = os.path.join(self.gpr_model_path, self.gpr_model_name + ".pkl")  # Full path to the GPR model file
        
    def extract_model_features(self, x, model="P10_fully_informed"):
        """
        Extracts the model features from the vector x based on the specified model.
        Parameters:
            x (list or np.array): Input vector containing the parameters.
            model (str): The model type for which features are to be extracted. Default is "CellVoltage".
        
        """
        if model == "P10_fully_informed":
            # Extract features for CellVoltage model from x as a list 
            # Refere to bounds in Optimization_Parameters for order of features
            
            return [x[0],                       # Feature 0: current_A
                    x[1],                       # Feature 1: h2_concentration_perc
                    x[2],                       # Feature 2: stoich_anode_
                    x[3],                       # Feature 3: stoich_cathode_
                    x[4],                       # Feature 4: pressure_anode_in_bara
                    x[5],                       # Feature 5: pressure_cathode_in_bara
                    x[6],                       # Feature 6: dew_point_anode_degC
                    x[7],                       # Feature 7: dew_point_cathode_degC
                    x[8],                       # Feature 8: temp_coolant_inlet_degC
                    x[9]                        # Feature 9: temp_coolant_outlet_degC
                    ] 
              
        elif model == "NMI":
            # Extract features for EKPO Cell Voltage model from x as a list, matching the order of the model's input features
            from basic_physics import convert_DPT_to_RH  # Import only when needed
            
            return [
                x[0],                           # Feature 0: current_A
                x[1],                           # Feature 1: h2_concentration_perc
                x[3],                           # Feature 2: stoich_cathode_
                x[5],                           # Feature 3: pressure_cathode_in_bara
                x[6],                           # Feature 4: dew_point_anode_degC
                #convert_DPT_to_RH(x[7], x[8]),  # Feature 5: cathode_rh_in_perc
                x[7],                           # Feature 5: dew_point_cathode_degC
                x[8],                           # Feature 6: temp_coolant_inlet_degC
                x[9]                            # Feature 7: temp_coolant_outlet_degC
            ]
                
        elif model == "PressureDropCathode":
            return [x[0],                       # Feature 0: current_A
                    x[3],                       # Feature 1: stoich_cathode_
                    x[8],                       # Feature 2: temp_coolant_inlet_degC
                    x[9],                       # Feature 3: temp_coolant_outlet_degC
                    x[5]                        # Feature 4: pressure_cathode_in_bara
                    ]
        
        elif model == "PressureDropAnode":

            return [x[0],                       # Feature 0: current_A
                    x[1]*1e-2,                  # Feature 1: h2_concentration_
                    x[8],                       # Feature 2: temp_coolant_inlet_degC
                    x[9],                       # Feature 3: temp_coolant_outlet_degC
                    x[4],                       # Feature 4: pressure_anode_in_bara
                    x[2]                        # Feature 5: stoich_anode_
                    ]
            
        else:
            raise ValueError(f"Unknown model type: {model}. Supported models are 'P10_fully_informed', 'NMI', 'PressureDropCathode', and 'PressureDropAnode'.")
            
    def denormalize_features(self, x_features, gpr_model):
        """
        Denormalizes the features from the vector x_features based on the input data mean and standard deviation
        Parameters:
            x_features (list or np.array): Input vector containing the normalized features.
            mode (object): An object containing input_data_mean and input_data_std attributes.
        
        """

        x_denormalized = np.array([x_features[index]*np.array(gpr_model.input_data_std[index]) + np.array(gpr_model.input_data_mean[index]) for index in range(len(x_features))])
        return x_denormalized
    
    def normalize_features(self, x_features, gpr_model):
        """
        Normalizes the features from the vector x_features based on the input data mean and standard deviation
        Parameters:
            x_features (list or np.array): Input vector containing the features to be normalized.
            mode (object): An object containing input_data_mean and input_data_std attributes.
        
        """
        x_normalized = np.array([(x_features[index] - gpr_model.input_data_mean[index]) / gpr_model.input_data_std[index] for index in range(len(x_features))])
        return x_normalized

class Stack_Parameters:
    def __init__(self, stack_model="NMI"):
        # Define all stack configurations
        self.stack_configurations = {
            "P10_fully_informed": {
                "cell_count": 455,
                "cell_area_m2": 300 / (100 * 100),
                # Constraint Bounds
                "AinCout_min_stack_pressure_delta_bar": 0.05,   # Stack pressure deltas for constraint: from PC manual and https://h2flygmbh.sharepoint.com/:x:/r/sites/H175Sub-Program/_layouts/15/Doc.aspx?sourcedoc=%7B948D824E-6E0B-4115-A0D2-F1E6DEB195AE%7D&file=Controls%20Requirements%20MI-BB%20old.xlsx&action=default&mobileredirect=true
                "AinCout_max_stack_pressure_delta_bar": 0.45,   # Regular:   0.05 to 0.45 bar (g), Accepted: -0.55 to 0.55 bar (g), Soft:/Hard:     -1    to 1    bar (g) 
                "AoutCin_min_stack_pressure_delta_bar": 0.05,   # Crossflow bounds are symmetric in P10
                "AoutCin_max_stack_pressure_delta_bar": 0.45,
                "deltaT_coolant_max_degC": 15, 
                
                "H2_concentration_fix_perc": 85,
                "voltage_model_path": os.path.join("Trained_Models", "gpr_model_cell_voltage_high_temp_fully_informed.pth"),
                "cooling_pressure_drop_coefficients": [6.5e-3, 0.477, 0],
                "description": "P10 Cell Voltage Model (Fully Informed),\n based on P10 high temperature DOE data set.\n"
            },
            "NMI": {
                "cell_count": 298,
                "cell_area_m2": 307 / (100 * 100),
                "AinCout_min_stack_pressure_delta_bar": 0.15,   # Parameters derived from NMI data, discussion Jira: SB-120, 13.08.2025 (WG)
                "AinCout_max_stack_pressure_delta_bar": 0.9,    # Parameters derived from NMI data, discussion Jira: SB-120, 13.08.2025 (WG)
                "AoutCin_min_stack_pressure_delta_bar": -0.356, # Parameters derived from NMI data, discussion Jira: SB-120, 13.08.2025 (WG)
                "AoutCin_max_stack_pressure_delta_bar": 0.82,   # Parameters derived from NMI data, discussion Jira: SB-120, 13.08.2025 (WG)
                "deltaT_coolant_max_degC": 18,                  # Parameters derived from NMI data, discussion Jira: SB-120, 13.08.2025 (WG)
                "H2_concentration_fix_perc": 85,
                #"voltage_model_path": os.path.join("..", "..", "03_stack", "04_EKPO_Stack_SimModel", "02_transform_ANN_to_GPR", "2_experiment_gpr_doe_model_EKPO_ANN_kernal_multiscale", "gpr_model_cell_voltage_EKPO_ANN.pth"), # with cathode RH
                "voltage_model_path": os.path.join("..", "..", "03_stack", "04_EKPO_Stack_SimModel", "01_model_analysis", "2_experiment_gpr_doe_model_EKPO_ANN_multiscale_cathode_dpt", "gpr_model_cell_voltage_EKPO_ANN.pth"), # with cathode DPT
                "cooling_pressure_drop_coefficients": [0.0205519, 0.87729, 0], # Parameters derived from NMi data, discussion Jira: SB-120, 14.08.2025 (WG)
                "description": "NMI Cell Voltage Model,\n based on EKPO NMI ANN Stack Model\n evaluated via DOE approach and used to train a GPR model.\n"
            },
            "LT": {
                "cell_count": 455,
                "cell_area_m2": 300 / (100 * 100),
                "H2_concentration_fix_perc": 85,
                "AinCout_min_stack_pressure_delta_bar": 0.05,   # Stack pressure deltas for constraint: from PC manual and https://h2flygmbh.sharepoint.com/:x:/r/sites/H175Sub-Program/_layouts/15/Doc.aspx?sourcedoc=%7B948D824E-6E0B-4115-A0D2-F1E6DEB195AE%7D&file=Controls%20Requirements%20MI-BB%20old.xlsx&action=default&mobileredirect=true
                "AinCout_max_stack_pressure_delta_bar": 0.45,   # Regular:   0.05 to 0.45 bar (g), Accepted: -0.55 to 0.55 bar (g), Soft:/Hard:     -1    to 1    bar (g) 
                "AoutCin_min_stack_pressure_delta_bar": 0.05,   # Crossflow bounds are symmetric in P10
                "AoutCin_max_stack_pressure_delta_bar": 0.45,
                "deltaT_coolant_max_degC": 15, 
                "voltage_model_path": os.path.join(os.getcwd(), "Trained_Models", "gpr_model_cell_voltage_without_RH.pth"),
                "cooling_pressure_drop_coefficients": [6.5e-3, 0.477, 0],
                "description": "P10 Cell Voltage Model,\n based on P10 high amp DOE data set. \n (Legacy model without RH.)"
            },
            "HT": {
                "cell_count": 455,
                "cell_area_m2": 300 / (100 * 100),
                "H2_concentration_fix_perc": 85,
                "AinCout_min_stack_pressure_delta_bar": 0.05,   # Stack pressure deltas for constraint: from PC manual and https://h2flygmbh.sharepoint.com/:x:/r/sites/H175Sub-Program/_layouts/15/Doc.aspx?sourcedoc=%7B948D824E-6E0B-4115-A0D2-F1E6DEB195AE%7D&file=Controls%20Requirements%20MI-BB%20old.xlsx&action=default&mobileredirect=true
                "AinCout_max_stack_pressure_delta_bar": 0.45,   # Regular:   0.05 to 0.45 bar (g), Accepted: -0.55 to 0.55 bar (g), Soft:/Hard:     -1    to 1    bar (g) 
                "AoutCin_min_stack_pressure_delta_bar": 0.05,   # Crossflow bounds are symmetric in P10
                "AoutCin_max_stack_pressure_delta_bar": 0.45,
                "deltaT_coolant_max_degC": 15, 
                "voltage_model_path": os.path.join(os.getcwd(), "Trained_Models", "gpr_model_cell_voltage_without_RH_HT.pth"),
                "cooling_pressure_drop_coefficients": [6.5e-3, 0.477, 0],
                "description": "P10 Cell Voltage Model,\n based on P10 high temp DOE data set. \n (Legacy model without RH.)"
            },
        }
        
        # Common pressure drop model paths (same for all stacks)
        self.cathode_pressure_drop_model_path = os.path.join("Trained_Models", "gpr_model_cathode_pressure_drop_455cell_DOE_pin_Tin_Tout.pth")
        self.anode_pressure_drop_model_path = os.path.join("Trained_Models", "gpr_model_anode_pressure_drop_455cell_DOE_pin_Tin_Tout.pth")
        
        # Set the active configuration
        self.set_stack_model(stack_model)
    
    def set_stack_model(self, stack_model):
        """Set the active stack model and load its configuration"""
        if stack_model not in self.stack_configurations:
            raise ValueError(f"Unknown stack model: {stack_model}. Available: {list(self.stack_configurations.keys())}")
        
        self.stack_model = stack_model
        config = self.stack_configurations[stack_model]
        
        # Load configuration into instance attributes
        for key, value in config.items():
            setattr(self, key, value)
    
    def load_voltage_model(self):
        """Load the GPR voltage model for the current stack configuration"""
        try:
            model = load_gpr_model(self.voltage_model_path)
            print(f"\n----------Using {self.description}----------")
            
            # Print feature information if available
            if hasattr(model, 'feature_names'):
                feature_names = list(model.feature_names)
                print("\nFeature Names:")
                for i, feature in enumerate(feature_names):
                    print(f"  Feature {i}: {feature}")
            
            return model
        except FileNotFoundError:
            raise FileNotFoundError(f"Voltage model file not found: {self.voltage_model_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load voltage model for {self.stack_model}: {str(e)}")
    
    def load_pressure_drop_models(self):
        """Load both cathode and anode pressure drop models (common for all stacks)"""
        try:
            cathode_pressure_drop_model = load_gpr_model(self.cathode_pressure_drop_model_path)
            anode_pressure_drop_model = load_gpr_model(self.anode_pressure_drop_model_path)
            return cathode_pressure_drop_model, anode_pressure_drop_model
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Pressure drop model file not found: {str(e)}")
        except Exception as e:
            raise RuntimeError(f"Failed to load pressure drop models: {str(e)}")
    
    def load_all_models(self):
        """Load all three models (voltage, cathode pressure drop, anode pressure drop)"""
        voltage_model = self.load_voltage_model()
        cathode_model, anode_model = self.load_pressure_drop_models()
        return voltage_model, cathode_model, anode_model
    
    def get_available_models(self):
        """Return list of available stack models"""
        return list(self.stack_configurations.keys())
    
    def get_current_config(self):
        """Return current configuration as dictionary"""
        return self.stack_configurations[self.stack_model].copy()
    
    def switch_to(self, stack_model):
        """Switch to a different stack configuration"""
        self.set_stack_model(stack_model)
        print(f"Switched to {self.description}")

class VariableContainer:
    # Define the named tuple as a class attribute
    ResultModels = namedtuple('ResultModels', [
        'optimized_input', 
        'dew_point_anode_degC',
        'dew_point_cathode_degC',
        'optimized_cell_voltage_V', 
        'compressor_shaft_power_W',
        #'compressor_electrical_power_W',
        'turbine_shaft_power_W', 
        #'turbine_electrical_power_W',
        'compressor_single_assembly_shaft_power_W',
        'compressor_single_assembly_electrical_power_W',
        'compressor_total_assemblies_electrical_power_W',
        'reci_pump_power_W', 
        'coolant_pump_power_W',
        'radiator_drag_power_W',
        'stack_heat_flux_W', 
        'intercooler_heat_flux_W', 
        'recuperator_heat_flux_W',
        'evaporator_heat_flux_W', 
        'radiator_heat_flux_W', 
        'system_hydrogen_supply_rate_g_s',
        'hydrogen_supply_by_lambda',
        'system_mass_kg',
        'module_mass_kg', 
        'fixed_mass', 
        'power_dependent_mass', 
        'compressor_mass_kg', 
        'rezi_pump_mass_kg', 
        'coolant_pump_mass_kg', 
        'radiator_mass_kg', 
        'cellcount_dependent_mass', 
        'H2_dependend_mass', 
        'stack_power_W', 
        'optimization_converged',
        'cathode_airflow_g_s',
        'anode_flow_g_s', 
        'stack_out_pressure_bara',
        'compressor_cor_mass_flow_g_s',
        'compressor_pressure_ratio',
        'compressor_pressure_out_bara',
        'compressor_efficiency',
        'compressor_torque_Nm',
        "compressor_RPM",
        'system_net_power_W',
        'module_net_power_W',
        "system_specific_power_kW_kg",
        "module_specific_power_kW_kg",
        "cell_voltage_V",
        "cell_voltage_V_std", 
        "system_efficiency",
        "module_efficiency",
        "cathode_pressure_drop_bar",
        "anode_pressure_drop_bar",
        "thermal_pressure_drop_bar",
        "ambient_pressure_Pa",
        "ambient_temperature_K",
        "runtime_s",
        "iteration"
    ])

    def __init__(self):
        "Initialize with all fields set to None"
        self.result = self.ResultModels(**{field: None for field in self.ResultModels._fields})

    def update(self, **kwargs):
        "Update the result named tuple with provided keyword arguments."
        self.result = self.result._replace(**kwargs)
                
class Physical_Parameters:
     
    def __init__(self):

        self.hydrogen_lhv_voltage_equivalent_V = 1.253
        self.hydrogen_lhv_MJ_kg =  33.33
        self.sea_level_ambient_pressure_bar = 1.01325
        self.sea_level_ambient_temperature_K = 288.15
        self.norm_temperature_K = 273.15
        self.temperature_lapse_rate_K_m = 0.0065
        self.oxygen_mol_fraction = 0.2095

        #self.air_molar_mass = 28.97 * 1e-3              # kg/mol
        
        #enthalpy of evaporation of H2
        self.evaporation_enthalpy_J_kg = 446000                               # J/kg 
        
        #this is a "magic number" from Tank team, cp_H2 from 20K till 300K will change, this is a linear estimation.
        #TODO: we would need to integrate for each T and p along the heating process to get cp
        #Docu: https://h2fly.atlassian.net/browse/HWI-428?focusedCommentId=13070
        self.mean_cp_H2 = 14500 #J/kg.K for 20K --> 300K
        
        # norm volume in m^3/mol
        self.norm_volume = 22.41396954e-3
        
class Assumptions:
        
    def __init__(self):
        self.stack_voltage_deviation_V = 0.013 # Maximal standard deviation of the cell voltage. 0.01 V
        self.hydrogen_loss_factor = 0.05     # fraction of hydrogen lost by purging; note: for \lambda_A > 1, it's inevitable to lose some hydrogen      
        self.flightduration_h = 1.5 # X hours of flightduration (needed for Tank mass calculation)
        self.include_tank_and_radiator_mass = False # If Radiator and Tank mass is considered in the system mass
        # self.electric_efficiency = 0.95

class Compressor_Parameters:

    def __init__(self):
        self.compressor_map = "None"
        self.factor_parallel_compressor = 1
        path = os.getcwd()
        print(path)
        compressor_map_Iris = pd.read_csv('../Components/20211113_Verdichterkennfeld_Iris.csv')
        compressor_map_VSEC15 = pd.read_csv('../Components/20211115_Verdichterkennfeld_VSEC15.csv')
        compressor_map_Scalable = pd.read_csv('../Components/20211121_Verdichterkennfeld_Scalable.csv')
        compressor_map_MPC = pd.read_csv('../Components/20250122_Verdichterkennfeld_MPC_rpm.csv')
        self.isentropic_efficiency = 0.75
        self.electric_efficiency = 0.92
        self.mass_by_power_kg_kW = {"mean": 1.0, "sd": 0.1}

        # Reference variables for airflow correction
        self.reference_pressure_Pa = 1.01325 * 1e5
        self.reference_temperature_K = 15 + 273.15
        
        # Compressor map parameters
        self.compressor_map_VSEC15 = {
            "corrected_massflow_g_s":np.array(compressor_map_VSEC15["corrected_massflow_g_s"]) ,
            "pressure_ratio":np.array( compressor_map_VSEC15["pressure_ratio"]),
            "efficiency": np.array(compressor_map_VSEC15["efficiency"]),
            "rpm": np.array(compressor_map_VSEC15["rpm"]),
            "reference_pressure_Pa":  1.01325 * 1e5,
            "reference_temperature_K": 25 + 273.15
        }
        self.compressor_map_Iris = {
            "corrected_massflow_g_s":np.array(compressor_map_Iris["corrected_massflow_g_s"]) ,
            "pressure_ratio":np.array( compressor_map_Iris["pressure_ratio"]),
            "efficiency": np.array(compressor_map_Iris["efficiency"]), 
            "rpm": np.array(compressor_map_Iris["rpm"]),
            "reference_pressure_Pa": 1.01325 * 1e5,
            "reference_temperature_K": 15 + 273.15
        }
        self.compressor_map_Scalable = {
            "corrected_massflow_g_s":np.array(compressor_map_Scalable["corrected_massflow_g_s"]) ,
            "pressure_ratio":np.array( compressor_map_Scalable["pressure_ratio"]),
            "efficiency": np.array(compressor_map_Scalable["efficiency"]),
            "rpm": np.array(compressor_map_Scalable["rpm"]),
            "reference_pressure_Pa":  1.01325 * 1e5,
            "reference_temperature_K": 25 + 273.15
        }
        self.compressor_map_MPC = {
            "corrected_massflow_g_s":np.array(compressor_map_MPC["corrected_massflow_g_s"]) ,
            "pressure_ratio":np.array(compressor_map_MPC["pressure_ratio"]),
            "efficiency": np.array(compressor_map_MPC["efficiency"]),
            "rpm": np.array(compressor_map_MPC["rpm"]),
            "reference_pressure_Pa":  1.0 * 1e5,
            "reference_temperature_K": 25 + 273.15
        }

    def set_factor_parallel_compressor(self):
        """Automatically sets the parallel compressor factor based on compressor_map"""
        self.factor_parallel_compressor = 2 if self.compressor_map == "Iris" else 1

    # Getter and setter for compressor_map: automatically updates factor_parallel_compressor when compressor_map changes
    @property
    def compressor_map(self):
        return self._compressor_map

    @compressor_map.setter
    def compressor_map(self, value):
        """Automatically updates factor_parallel_compressor when compressor_map changes"""
        self._compressor_map = value
        self.set_factor_parallel_compressor()
        
class Turbine_Parameters:

    def __init__(self):

        self.isentropic_efficiency = 0.75
        self.mass_by_power_kg_kW = {"mean": 1.0, "sd": 0.1}

class Recirculation_Pump_Parameters:
    
    def __init__(self):

        self.isentropic_efficiency = 0.75
        self.electric_efficiency = 0.92
        self.mass_by_power_kg_kW = {"mean": 1.0, "sd": 0.1}

        self.fixed_recirculation_ratio = 70/30

        # Assumption: ~0.1 bar constant pressure drop in the recirculation loop
        self.nominal_BoP_pressure_drop_Pa = 0.1*1e5

class Coolant_Pump_Parameters:

    def __init__(self):

        self.isentropic_efficiency = 0.75
        self.electric_efficiency = 0.92
        self.mass_by_power_kg_kW = {"mean": 1.0, "sd": 0.1}

        # Assumption: ~0.5 bar pressure drop at 10 l/min coolant in LT cooling circuit
        self.nominal_pressure_drop_lt_Pa = 0.5*1e5
        self.nominal_coolant_flow_lt_m3_s = 10/(1000*60)

class Radiator_Parameters:

    def __init__(self):
        self.mass_by_power_kg_kW = {"mean": 1.0, "sd": 0.1}

        # Assumption: ~0.4 bar pressure drop at 250 l/min coolant in HT cooling circuit (including hoses and valves)
        # TODO: apply values from Herve's radiator model!
        self.nominal_pressure_drop_Pa = 0.4*1e5
        self.nominal_coolant_flow_m3_s = 250/(1000*60)

        # Mass estimate given radiator cooling demand and coolant temperature
        # TODO: Update to latest version of Herve's radiator model
        # self.mass_by_power_kg_kW = {"Herve_Radiator_Model": {"T_stack_out": [60.0,65.0,70.0,75.0,80.0,85.0,90.0,95.0,100.0],
        #                                                      "mass_by_power": [0.1483,0.0854,0.0625,0.0501,0.0420,0.0358,0.0316,0.0279,0.0253]},
        #                             #"mean": 1.0, 
        #                             #"sd": 0.1
        #                             }

        # Sizing parameter for radiator mass estimation (cf. Herve's SHy4 radiator model)
        self.channel_thickness_m = 32e-3  # B26
        self.density_dry_kg_m3 = 412  # B28
        self.density_wet_kg_m3 = 625  # B29

        # Aero parameters for radiator drag power calculation (cf. Hervé SHy4 radiator model)
        self.inclination_pressure_loss_factor_ = 1.02  # B32
        self.inlet_losses_ = 0.05 # B18

        self.low_dp_large_size = {
            "cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK": 0.637e3, # B35
            "core_air_massflow_rate_per_area_kg_m2_s": 5.950, # B36
            "core_air_pressure_drop_coefficient_": 18.12, # B37
            "coolant_pressure_drop_coefficient_": 5.172, # B38
        }

        self.med_dp_med_size = {
            "cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK": 0.493e3, # C35
            "core_air_massflow_rate_per_area_kg_m2_s": 11.900, # C36
            "core_air_pressure_drop_coefficient_": 13.72, # C37
            "coolant_pressure_drop_coefficient_": 5.368, # C38
        }

        self.high_dp_small_size = {
            "cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK": 0.382e3, # D35
            "core_air_massflow_rate_per_area_kg_m2_s": 23.800, # D36
            "core_air_pressure_drop_coefficient_": 10.39, # D37
            "coolant_pressure_drop_coefficient_": 5.671, # D38
        }
   
class Intercooler_Parameters:

    def __init__(self):

        self.effectiveness = 1.0
        
        self.primary_fluid = "Air" 
        self.coolant_fluid = "INCOMP::MEG-50%"# 50% Ethylene Glycol (MEG) and 50% Water, i.e., Glysantin
        self.ALLOWED_FLUIDS = ['Water', 'Air', 'MEG', 'H2','INCOMP::MEG-50%']

class Recuperator_Parameters:

    def __init__(self):
        self.effectiveness = 0.75 # value should be investigated..
        self.primary_fluid = "Air" # after Compressor out 
        self.coolant_fluid = "MoistAir" # before Turbine in
        self.coolant_rh = 1 # rel. humidity is derated in case of water mole fraction exceeding max. value of 0.94
        self.primary_nominal_pressure_drop_Pa = 0.04*1e5
        self.primary_nominal_flow_rate_kg_s = 0.130
        self.coolant_nominal_pressure_drop_Pa = 0.04*1e5
        self.coolant_nominal_flow_rate_kg_s = 0.130
        
class Evaporator_Parameters:
    
    def __init__(self):
        
        self.effectiveness = 1.0
        self.primary_fluid = "H2"
        self.primary_T_in_K = 20.0
        self.primary_T_out_K = 300.0
        self.primary_p_in_Pa = 3.5*1e5 #5->3.5 TODO: this is equal to the tank pressure, use it directly
        
        self.coolant_fluid = "INCOMP::MEG-50%"# 50% Ethylene Glycol (MEG) and 50% Water, i.e., Glysantin
        self.ALLOWED_FLUIDS = ['H2','INCOMP::MEG-50%']

class BoP_Surrogate_Parameters:

    def __init__(self):
        
        # Assumption: ~0.3 bar BoP pressure drop downstream the compressor at 130 g/s air flow rate
        self.nominal_cathode_in_bop_pressure_drop_Pa = 0.3*1e5
        self.nominal_cathode_in_bop_airflow_kg_s = 0.130

        # Assumption: ~0.15 bar BoP pressure drop upstream the turbine at 130 g/s air flow rate
        self.nominal_cathode_out_bop_pressure_drop_Pa = 0.15*1e5
        self.nominal_cathode_out_bop_airflow_kg_s = 0.130
    
class EoL_Parameters:

    def __init__(self):

        self.reference_derating_factor = 0.85
        self.reference_current_density_A_m2 = 2.0 * (100 * 100)             # 2.0 A/cm2 at 300 cm2 cell area results in 600 A

class Tank_Parameters:

     def __init__(self):
             
        self.massfraction = 1   #eigentlich 0.5 dry to wet aber 1:1 einfacher
        self.fixed_mass_kg = 10 #TODO: move this to the massestimator later, Number provided by Chris B.
        self.pressure_bar = 3.5*1e5
             
class Mass_Parameters:
    
    def __init__(self):
        # Mass estimates for fixed mass components
        # Components with 0 will be scaled masses, resembled by the first line of each component.
        self.masses_FCM_constants = {       # C.T.: assumption stack weight optimization = 10%
            'Stack': {'Stack': 0, 
                      'CVM': 0.5, 'SMI': 1.5, 'Hose clamps': 0.18, 'Screws': 0.09, 'HV+LV Cable': 1.20},
       
            'Cathode': {'Compressor': 10.0, 'Compressor Inverter': 4.4, 'Turbine': 0.0,
                        'Filter': 0.2, 'HFM': 0.1,  'Compressor inverter': 4.4, 'Intercooler': 1.0,'Humidifier': 1.0,
                        'Valves': 1.5, 'Drain valve': 0.05, 'Water separator': 0.2,'Cathode pressure control valve': 0.0,
                        'Sensors': 0.3, 'Silicon hoses': 0.5, 'Hose clamps': 0.12, 'Connectors': 0.8,
                        'Screws': 0.18, 'HV+LV Cable': 0.67}, 
      
      # C.T.: Each IRIS compressor weighs 3.5 kg w/o coolant manifold and burst containment --> assumption: 5 kg each
      # Each compressor inverter weighs 2.2 kg w/o enclosure (ok, because integrated in the HPDU 3.0)
      # Recuperator and Intercooler incl. housing approx 1 kg according to calc from Christina V1.0 (24.03.2025)
            
            'Anode': {'Recirculation pump': 2.0, 'Recirculation pump inverter': 1.0,
                      'Shut-Off valve': 0.2, 'Pressure control valve': 0.2, 'Water separator': 0,
                      'Particle filter': 0.2, 'Drain valve': 0.2, 'Purge valve': 0.1, 'Sensors': 0.2,
                      'Anode piping': 0.5, 'Swagelok connector': 0.28, 'Screws': 0.09, 'HV+LV Cable': 0.34},
            
            'Thermal': {'Coolant pump': 2, 'Coolant pump inverter': 1, 'Stack coolant': 0, 
                        'TCV': 0.5, 'Particle filter': 0.1, 'Ionic exchanger': 1.0,'Sensors': 0.2 + 0.20,
                        'Silicone hoses': 0.5 + 0.5, 'Hose clamps': 0.12 + 0.12, 'Connectors': 0.80 + 0.80,
                        'Screws': 0.09 + 0.09, 'HV+LV Cable': 0.34 + 0, 'Expansion tank': 0.20, 'Volume flow control valve': 0.5,
                        'Other coolant': 5.0},#other coolant = Coolant other than in stack
            
            'Other': {'FCCU': 0.3, 'Electrical connectors': 0.4, 'HDPU': 5.0, 'Frame': 2.0, 'Connectors': 1.0,
                      'Screws': 0.27,
                      'HV+LV Cable': 0.0,
                      #'HV DCDC': 12.5,
                      "LV DCDC": 0.6}
        
        }
        # Mass estimates for dependent mass components, change the values as needed
        self.masses_FCM_power_depended = {
            # 'Turbine': {"mean": 0.63, "sd": 0.0}, #TODO: Turbine weight is already captured by the compressor, still massestimator needs this to initiate the class in optimisation_function.py...  
            # 'Recirculation_Pump': {"mean": 4.0, "sd": 0}, # Chris Burger suggested 28.10.24
            # 'Coolant pump': {"mean": 1.66, "sd": 0}#,
            #'Turbine': {"mean": 0.0, "sd": 0.0},
   #TODO: think about that when doing Herves task. 
   #'Tank mass fraction': 40%,  
   #'Flight radiator': ???
   # Assumption: Mass fraction lh2 = lh2_mass/(lh2_mass+tank_empty) = 40%
   # Anode System Inlet Pressure = 5 bara
        }