''' 
This file contains the parameter definitions for the input variable optimization.

Key Classes:
- Optimization_Parameters: Defines optimization variables and bounds (decoupled from model features)
- GPR_Parameters: Handles mapping between optimization variables and model features
- Physical_Parameters, Stack_Parameters, etc.: Component-specific parameters

The optimization system is fully decoupled - optimization variables can include:
- Variables that are model features (e.g., current_A, pressures, temperatures)
- Variables that are NOT model features (e.g., compressor_efficiency, radiator_size_factor)
- Any subset of the above

Example usage:
    # Create optimization parameters
    params = Optimization_Parameters()
    
    # Optimization variables (can include non-model variables)
    opt_vars = [400, 2.0, 2.5, 1.0, 1.5, 70, 75, 80, 90]
    
    # Convert to model features for cell voltage model
    gpr_params = GPR_Parameters()
    model_features = gpr_params.optimization_vars_to_model_features(opt_vars, "CellVoltage")
'''
import numpy as np
import pandas as pd
import os
from collections import namedtuple # Used to create a datacontainer for evaluate_models(x) return

class Optimization_Parameters:
    """
    Defines optimization variables, bounds, and evolutionary algorithm settings.
    
    This class completely decouples optimization variables from model features:
    - optimization_variables: Dict of variables to optimize with their bounds
    - fixed_model_features: Dict of fixed values for model features not optimized
    
    The optimization variables can include:
    - Variables that are model input features
    - Variables that are NOT model input features (for other system calculations)
    - Any combination of the above
    
    PRESSURE CONVENTION:
    - Input pressure bounds are ALWAYS specified in barg (gauge pressure)
    - The optimization functions automatically convert them to bara (absolute pressure)
    - All internal model calculations use bara
    - Display functions show bara to users (no conversion back to barg)
    """
    def __init__(self):
        # Define optimization variables (can include variables that are NOT model features)
        # NOTE: Pressure bounds are specified in barg and will be converted to bara during optimization
        self.optimization_variables = {
            "current_A": (400, 1e3),
            # "stoich_anode_": (1.5, 10),                # Moved to fixed_model_features
            # "stoich_cathode_": (1.6, 5.0),             # Moved to fixed_model_features
            "pressure_anode_in_barg": (0.0, 2.3),      # Will become pressure_anode_in_bara during optimization
            "pressure_cathode_in_barg": (0.0, 2.3),   # Will become pressure_cathode_in_bara during optimization
            "dew_point_anode_degC": (30, 95),
            "dew_point_cathode_degC": (30, 95),
            "temp_coolant_inlet_degC": (60, 95),
            "temp_coolant_outlet_degC": (60, 105),
            # Example non-model variables:
            # "compressor_efficiency": (0.7, 0.9),
            # "radiator_size_factor": (0.8, 1.2),
        }
        
        # Fixed values for model features that are not optimization variables
        self.fixed_model_features = {
            "h2_concentration_perc": 85,    # Fixed H2 concentration in percent
            "stoich_anode_": 1.5,          # Fixed anode stoichiometry
            "stoich_cathode_": 1.6,        # Fixed cathode stoichiometry
        }
        
        # Get optimization bounds and names from the optimization_variables dict
        self.optimization_bounds = list(self.optimization_variables.values())
        self.optimization_bounds_names = list(self.optimization_variables.keys())
        
        # Evolutionary algorithm settings
        self.tol = 1e-3
        self.maxiter = 5
        self.popsize = 5
        self.recombination = 0.8
        self.strategy = 'best1bin'
        self.seed = None
        self.init_cell_voltage = 0.7
        self.brutto_deviation = 1.3

        # Set maxiter to one for pipeline
        maxiter_env = os.getenv("PIPELINE_MAXITER")
        if maxiter_env is not None:
            self.maxiter = int(maxiter_env)

    def get_model_relevant_variables(self, optimization_vars, model="CellVoltage"):
        """
        Extract only the optimization variables that are relevant for the specified model.
        
        Parameters:
            optimization_vars (list or dict): All optimization variables
            model (str): The model type
            
        Returns:
            dict: Dictionary with only the variables relevant to the model
        """
        # Convert to dict if needed
        if isinstance(optimization_vars, list) or hasattr(optimization_vars, '__array__'):
            # Handle both regular lists and numpy arrays
            opt_vars_dict = dict(zip(self.optimization_bounds_names, optimization_vars))
        else:
            # Handle dictionary input
            opt_vars_dict = dict(optimization_vars)  # Ensure it's a proper dict
        
        # Define model-relevant variables
        model_vars = {
            "CellVoltage": [
                "current_A", 
                "pressure_anode_in_barg", "pressure_cathode_in_barg",
                "dew_point_anode_degC", "dew_point_cathode_degC",
                "temp_coolant_inlet_degC", "temp_coolant_outlet_degC"
            ],
            "PressureDropCathode": [
                "current_A", "temp_coolant_inlet_degC",
                "temp_coolant_outlet_degC", "pressure_cathode_in_barg"
            ],
            "PressureDropAnode": [
                "current_A", "temp_coolant_inlet_degC", "temp_coolant_outlet_degC",
                "pressure_anode_in_barg"
            ]
        }
        
        relevant_vars = model_vars.get(model, list(opt_vars_dict.keys()))
        return {var: opt_vars_dict.get(var) for var in relevant_vars if var in opt_vars_dict}
    
    def get_non_model_variables(self, optimization_vars, model="CellVoltage"):
        """
        Extract optimization variables that are NOT used by the specified model.
        These can be used for other calculations in the system.
        
        Parameters:
            optimization_vars (list or dict): All optimization variables
            model (str): The model type
            
        Returns:
            dict: Dictionary with variables not used by the model
        """
        # Convert to dict if needed
        if isinstance(optimization_vars, list) or hasattr(optimization_vars, '__array__'):
            # Handle both regular lists and numpy arrays
            opt_vars_dict = dict(zip(self.optimization_bounds_names, optimization_vars))
        else:
            # Handle dictionary input
            opt_vars_dict = dict(optimization_vars)  # Ensure it's a proper dict
        
        # Get model-relevant variables and return the complement
        model_relevant = self.get_model_relevant_variables(opt_vars_dict, model)
        return {var: value for var, value in opt_vars_dict.items() if var not in model_relevant}
    
class GPR_Parameters:
    """
    Handles mapping between optimization variables and GPR model features.
    
    Key methods:
    - optimization_vars_to_model_features(): Convert optimization vars to model input features
    - get_optimization_bounds_for_normalization(): Get bounds for normalization
    - normalize_features() / denormalize_features(): Handle feature scaling
    """
    def __init__(self):
        self.gpr_model = "None"
        self.gpr_model_path = "../GPR_Models/"
        self.gpr_model_name = "GPR_Model"
        self.gpr_model_file = os.path.join(self.gpr_model_path, self.gpr_model_name + ".pkl")
        
    def optimization_vars_to_model_features(self, optimization_vars, model="CellVoltage"):
        """
        Converts optimization variables to model features for the specified model.
        
        Parameters:
            optimization_vars (list or dict): Optimization variables
            model (str): The model type for which features are to be constructed
            
        Returns:
            list: Model features for the specified model
        """
        # Get optimization parameters to access fixed features
        _params_opt = Optimization_Parameters()
        
        # Convert list to dict if needed
        if isinstance(optimization_vars, list) or hasattr(optimization_vars, '__array__'):
            # Handle both regular lists and numpy arrays
            opt_vars_dict = dict(zip(_params_opt.optimization_bounds_names, optimization_vars))
        else:
            # Handle dictionary input
            opt_vars_dict = dict(optimization_vars)  # Ensure it's a proper dict
        
        # Helper function to get value from opt_vars_dict or fixed features
        # Handle both barg and bara pressure variable names
        def get_value(var_name, default=None):
            # Try the original variable name first
            value = opt_vars_dict.get(var_name, None)
            if value is not None:
                return value
            
            # For pressure variables, try the bara version if barg is not found
            if "_barg" in var_name:
                bara_name = var_name.replace("_barg", "_bara")
                value = opt_vars_dict.get(bara_name, None)
                if value is not None:
                    return value
            
            # Fall back to fixed features or default
            return _params_opt.fixed_model_features.get(var_name, default)
        
        if model == "CellVoltage":
            return [
                get_value("current_A", 0),
                _params_opt.fixed_model_features.get("h2_concentration_perc", 99.0),  # Always fixed
                _params_opt.fixed_model_features.get("stoich_anode_", 1.5),  # Fixed value
                _params_opt.fixed_model_features.get("stoich_cathode_", 1.6),  # Fixed value
                get_value("pressure_anode_in_barg", 1.0),
                get_value("pressure_cathode_in_barg", 1.0),
                get_value("dew_point_anode_degC", 70.0),
                get_value("dew_point_cathode_degC", 70.0),
                get_value("temp_coolant_inlet_degC", 80.0),
                get_value("temp_coolant_outlet_degC", 90.0),
            ]
            
        elif model == "PressureDropCathode":
            return [
                get_value("current_A", 0),
                _params_opt.fixed_model_features.get("stoich_cathode_", 1.6),  # Fixed value
                get_value("temp_coolant_inlet_degC", 80.0),
                get_value("temp_coolant_outlet_degC", 90.0),
                get_value("pressure_cathode_in_barg", 1.0),
            ]
        
        elif model == "PressureDropAnode":
            # Convert H2 concentration from percentage to fraction
            h2_concentration = _params_opt.fixed_model_features.get("h2_concentration_perc", 85) * 1e-2
            
            return [
                get_value("current_A", 0),
                h2_concentration,  # Fixed value from fixed_model_features
                get_value("temp_coolant_inlet_degC", 80.0),
                get_value("temp_coolant_outlet_degC", 90.0),
                get_value("pressure_anode_in_barg", 1.0),
                _params_opt.fixed_model_features.get("stoich_anode_", 1.5),  # Fixed value
            ]
        
        else:
            raise ValueError(f"Unknown model type: {model}")
    
    def get_optimization_bounds_for_normalization(self, model="CellVoltage"):
        """
        Get bounds for optimization variables that are relevant to the specified model.
        
        Parameters:
            model (str): The model type
            
        Returns:
            tuple: (bounds_list, variable_names, opt_var_indices)
        """
        _params_opt = Optimization_Parameters()
        
        # Get only the optimization variables that are model features (exclude fixed features)
        model_relevant_vars = _params_opt.get_model_relevant_variables(
            _params_opt.optimization_variables, model
        )
        
        bounds_list = []
        variable_names = []
        opt_var_indices = []
        
        for var_name in model_relevant_vars.keys():
            bounds_list.append(_params_opt.optimization_variables[var_name])
            variable_names.append(var_name)
            opt_var_indices.append(_params_opt.optimization_bounds_names.index(var_name))
        
        return bounds_list, variable_names, opt_var_indices

    def denormalize_features(self, x_features, gpr_model):
        """
        Denormalizes features based on GPR model statistics.
        
        Parameters:
            x_features (list or np.array): Normalized features
            gpr_model: GPR model with input_data_mean and input_data_std attributes
        
        Returns:
            np.array: Denormalized features
        """
        return np.array([
            x_features[i] * gpr_model.input_data_std[i] + gpr_model.input_data_mean[i] 
            for i in range(len(x_features))
        ])
    
    def normalize_features(self, x_features, gpr_model):
        """
        Normalizes features based on GPR model statistics.
        
        Parameters:
            x_features (list or np.array): Features to normalize
            gpr_model: GPR model with input_data_mean and input_data_std attributes
        
        Returns:
            np.array: Normalized features
        """
        return np.array([
            (x_features[i] - gpr_model.input_data_mean[i]) / gpr_model.input_data_std[i] 
            for i in range(len(x_features))
        ])


class VariableContainer:
    """Container for optimization results using a named tuple structure."""
    
    # Define the named tuple as a class attribute
    ResultModels = namedtuple('ResultModels', [
        'optimized_input', 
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
        'stack_heat_flux_W', 
        'intercooler_heat_flux_W', 
        'recuperator_heat_flux_W',
        'evaporator_heat_flux_W', 
        'radiator_heat_flux_W', 
        'hydrogen_supply_rate_g_s',
        'hydrogen_supply_by_lambda',
        'system_mass_kg', 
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
        'system_power_W',
        "specific_power_kW_kg",
        "cell_voltage_V", 
        "system_efficiency",
        "cathode_pressure_drop_bar",
        "anode_pressure_drop_bar",
        "thermal_pressure_drop_bar",
        "module_mass_kg",
        "ambient_pressure_Pa",
        "ambient_temperature_K",
        "runtime_s",
        "iteration"
    ])

    def __init__(self):
        """Initialize with all fields set to None"""
        self.result = self.ResultModels(**{field: None for field in self.ResultModels._fields})

    def update(self, **kwargs):
        """Update the result named tuple with provided keyword arguments."""
        self.result = self.result._replace(**kwargs)
                
class Physical_Parameters:
    """Physical constants and properties for the fuel cell system."""
     
    def __init__(self):
        self.hydrogen_lhv_voltage_equivalent_V = 1.253
        self.hydrogen_lhv_MJ_kg = 33.33
        self.sea_level_ambient_pressure_bar = 1.01325
        self.sea_level_ambient_temperature_K = 288.15
        self.norm_temperature_K = 273.15
        self.temperature_lapse_rate_K_m = 0.0065
        self.oxygen_mol_fraction = 0.2095
        
        # Enthalpy of evaporation of H2
        self.evaporation_enthalpy_J_kg = 446000  # J/kg 
        
        # Mean cp_H2 from 20K to 300K (linear estimation from Tank team)
        # TODO: Integrate for each T and p along the heating process to get cp
        self.mean_cp_H2 = 14500  # J/kg.K for 20K --> 300K
        
        # Norm volume in m^3/mol
        self.norm_volume = 22.41396954e-3
        

class Assumptions:
    """Operating assumptions and constraints for the fuel cell system."""
        
    def __init__(self):
        self.hydrogen_loss_factor = 0.05  # Fraction of hydrogen lost by purging
        self.flightduration_h = 1.5  # Hours of flight duration (for tank mass calculation)
        self.incluce_tank_and_radiator_mass = False  # Include radiator and tank mass in system mass
        self.stack_voltage_deviation_V = 0.01  # Maximum standard deviation of cell voltage
        
        # Stack pressure deltas for constraints (from PC manual)
        # Regular: 0.05 to 0.45 bar (g), Accepted: -0.55 to 0.55 bar (g)
        self.min_stack_pressure_delta_bar = 0.05
        self.max_stack_pressure_delta_bar = 0.45

# TODO: move component parameters to component class definitions!?!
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
        self.nominal_pressure_drop_Pa = 0.4*1e5
        self.nominal_coolant_flow_m3_s = 250/(1000*60)
        self.mass_by_power_kg_kW = {"Herve_Radiator_Model": {"T_stack_out": [60.0,65.0,70.0,75.0,80.0,85.0,90.0,95.0,100.0],
                                                             "mass_by_power": [0.1483,0.0854,0.0625,0.0501,0.0420,0.0358,0.0316,0.0279,0.0253]},
                                    #"mean": 1.0, 
                                    #"sd": 0.1
                                    }
        
class Stack_Parameters:
    """Stack-specific parameters and coefficients."""

    def __init__(self):
        self.stack_model = "testing"
        self.cell_area_m2 = 300 / (100 * 100)  # 300 cm2 converted to m2
        
        # Pressure drop coefficients (cf. PowerLayout, DoE Evaluation)
        self.cooling_pressure_drop_coefficients = [6.5e-3, 0.477, 0]
        self.H2_concentration_fix_perc = 85  # Fixed H2 concentration in percent 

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
    """Hydrogen tank parameters."""

    def __init__(self):
        self.massfraction = 1  # Mass fraction ratio (simplification: 1:1)
        self.fixed_mass_kg = 10  # Fixed mass in kg (provided by Chris B.)
        self.pressure_bar = 3.5 * 1e5  # Tank pressure in Pa
        
        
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
      # Each compressor inverter weighs 2.2 kg w/o enclosure (ok, because integrated in the HDPU 3.0)
      # Recuperator and Intercooler incl. housing approx 1 kg according to calc from Christina V1.0 (24.03.2025)
            
            'Anode': {'Recirculation pump': 2.0, 'Recirculation pump inverter': 1.0,
                      'Shut-Off valve': 0.2, 'Pressure control valve': 0.2, 'Water separator': 0,
                      'Particle filter': 0.2, 'Drain valve': 0.2, 'Purge valve': 0.1, 'Sensors': 0.2,
                      'Anode piping': 0.5, 'Swagelok connector': 0.28, 'Screws': 0.09, 'HV+LV Cable': 0.34},
            
            'Thermal': {'Coolant pump': 2, 'Coolant pump inverter': 1, 'Stack coolant': 0, 
                        'TCV': 0.5, 'Particle filter': 0.1, 'Ionic exchanger': 1.0,'Sensors': 0.2 + 0.20,
                        'Silicone hoses': 0.5 + 0.5, 'Hose clamps': 0.12 + 0.12, 'Connectors': 0.80 + 0.80,
                        'Screws': 0.09 + 0.09, 'HV+LV Cable': 0.34 + 0, 'Expansion tank': 0.20, 'Volume flow control valve': 0.5,
                        'Other coolant': 5.0},#other coolant = Coolantother than in stack
            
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
        }