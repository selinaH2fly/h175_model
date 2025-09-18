import CoolProp.CoolProp as CP
import torch
import gpytorch
from parameters import Physical_Parameters, Stack_Parameters
from basic_physics import convert
from data_processing import normalize_GRM_features

from file_handling import load_gpr_model
from data_driven_models import calc_U_cell, extract_model_features, predict_gpr, calculate_anode_pressure_drop_EKPO_NMI, calculate_cathode_pressure_drop_EKPO_NMI, calculate_coolant_pressure_drop_EKPO_NMI


class Stack:
    """
    A class to model a fuel cell stack
    """
    _model_suffix_map = {
            "p10_fully_informed": "p10_fully_informed",
            "NMI": "NMI",
            "LT": "LT",
            "HT": "HT",
            "generic": "generic"
            }
    
    def __init__(self, cell_count=455, current_A=400, cell_voltage_V = 0.7, 
                 coolant_flow_m3_s=0.0,# anode_pressure_drop_coefficients=[0, 0, 0],
                 cooling_pressure_drop_coefficients=[0, 0, 0],stack_model_name='p10_fully_informed'):
        """
        Initialize the radiator with a given pressure drop and coolant flow rate.

        :param current_A: Current in Amperes (default is 400)
        """
        self.stack_model_name = stack_model_name
        self.cell_count = cell_count
        self.current_A = current_A
        self.cell_voltage_V = cell_voltage_V
        self.cell_voltage_V_std             = None
        self.coolant_flow_m3_s        = coolant_flow_m3_s
        #self.anode_pressure_drop_coefficients = anode_pressure_drop_coefficients
        self.cooling_pressure_drop_coefficients = cooling_pressure_drop_coefficients
        self.heat_flux_W                    = None
        self.power_W                        = None
        self.hydrogen_supply_rate_g_s       = None
        self.hydrogen_consumption_rate_g_s  = None
        # optimized stack parameters: 
        self.stoich_cathode             = None
        self.stoich_anode               = None 
        self.pressure_cathode_in_bara   = None  
        self.pressure_anode_in_bara     = None 
        self.temp_coolant_in_K          = None
        self.temp_coolant_out_K         = None
        self.temp_coolant_inlet_degC    = None
        self.temp_coolant_outlet_degC   = None
        self.dew_point_anode_degC       = None
        self.dew_point_cathode_degC     = None
        self.h2_concentration_perc      = None
        # further variables:
        self.pressure_cathode_out_bara  = None #pressure in - pressuredrop
        self.pressure_anode_out_bara    = None #pressure in - pressuredrop
        self.anode_pressure_drop_bar    = None
        self.cathode_pressure_drop_bar  = None
        self.anode_flow_NLPM            = None
        self.anode_flow_g_s             = None
        self.cathode_flow_NLPM          = None
        self.cathode_flow_g_s           = None
        self.module_hydrogen_supply_rate_g_s = None
        # GPR Model
        self.voltage_model_path               = None
        self.cell_voltage_model               = None
        self.anode_pressure_drop_model_path   = None
        self.anode_pressure_drop_model        = None
        self.cathode_pressure_drop_model_path = None
        self.cathode_pressure_drop_model      = None

        self.set_stack_parameters()
        
        # Load models based on the selected stack configuration
        self.load_models()
        
        # bind the methods to match the selected stack model.
        suffix = self._model_suffix_map.get(self.stack_model_name).lower()
        if suffix is None:
            raise ValueError(f"Unknown stack model: {self.stack_model_name}")

        # trafo to public methods
        self._CELL_VOLT_FN    = getattr(self, f"_cell_voltage_{suffix}")
        self._ANODE_DP_FN     = getattr(self, f"_anode_dp_{suffix}")
        self._CATHODE_DP_FN   = getattr(self, f"_cathode_dp_{suffix}")
        self._COOLANT_DP_FN   = getattr(self, f"_coolant_dp_{suffix}")
          
 # ==== Cell voltage calculation ====
    def calculate_cell_voltage(self, x):
        """Public API—calls the bound private implementation."""
        return self._CELL_VOLT_FN(x)
    
    def _cell_voltage_p10_fully_informed(self, x) -> dict:
        """Use pre-loaded cell voltage model for p10_fully_informed."""
        if self.cell_voltage_model is None:
            raise RuntimeError(f"Cell voltage model not loaded for {self.stack_model_name}")
        prediction = predict_gpr(x, self.cell_voltage_model, self.stack_model_name)
        return prediction
    
    def _cell_voltage_nmi(self, x) -> dict:
        """Use pre-loaded cell voltage model for NMI."""
        features = extract_model_features(x, model_name="NMI")
        prediction = calc_U_cell(features)
        prediction = {"mean": prediction, "std": 0}
        return prediction
    
    def _cell_voltage_generic(self, x) -> dict:
        """Use pre-loaded cell voltage model for generic."""
        features = extract_model_features(x, model_name="generic")
        prediction = self.calc_U_cell_generic()
        prediction = {"mean": prediction, "std": 0}
        return prediction
    
    # ==== Pressure drop ANODE ====
    def calculate_anode_pressure_drop(self, x):
        """Public API—calls the bound private implementation."""
        return self._ANODE_DP_FN(x)

    def _anode_dp_p10_fully_informed(self, x) -> dict:
        """Use pre-loaded anode pressure drop model for p10_fully_informed."""
        if self.anode_pressure_drop_model is None:
            raise RuntimeError(f"Anode pressure drop model not loaded for {self.stack_model_name}")
        prediction = predict_gpr(x, self.anode_pressure_drop_model, self.anode_pressure_drop_model_name)
        self.anode_pressure_drop_bar = prediction["mean"]
        return prediction

    def _anode_dp_nmi(self, x) -> dict:
        features = extract_model_features(x, model_name="NMi_dp_anode")
        self.anode_pressure_drop_bar = calculate_anode_pressure_drop_EKPO_NMI(features)
        prediction = {"mean": self.anode_pressure_drop_bar, "std": 0}
        return prediction

    def _anode_dp_generic(self, x) -> dict:
        pass  
    
    # ==== Pressure drop CATHODE ====
    def calculate_cathode_pressure_drop(self, x):
        return self._CATHODE_DP_FN(x)

    def _cathode_dp_p10_fully_informed(self, x) -> dict:
        """
        Use cathode pressure drop model for p10_fully_informed.
        GPR Model, trained on Dataset X of P10 Stack.
        Confluence Model Documentation: [TODO]
        """
        
        if self.cathode_pressure_drop_model is None:
            raise RuntimeError(f"Cathode pressure drop model not loaded for {self.stack_model_name}")
        prediction = predict_gpr(x, self.cathode_pressure_drop_model, self.cathode_pressure_drop_model_name)
        self.cathode_pressure_drop_bar = prediction["mean"]
        return prediction

    def _cathode_dp_nmi(self, x) -> dict:
        features = extract_model_features(x, model_name="NMi_dp_cathode")
        self.cathode_pressure_drop_bar = calculate_cathode_pressure_drop_EKPO_NMI(features)
        prediction = {"mean": self.cathode_pressure_drop_bar, "std": 0}
        return prediction
   
    def _cathode_dp_generic(self, x) -> dict:
        pass
    
   # ==== Pressure drop COOLANT ====
    def calculate_coolant_pressure_drop(self):
        return self._COOLANT_DP_FN()

    def _coolant_dp_p10_fully_informed(self)->dict:
        """
        Use pressure drop across the cooling channels for a given coolant flow.
        The "model" is a simple quadratic relationship between pressure drop and coolant flow fitted by 3 factors.
        Factors are found in parameters.py Stack_Parameters: p10_fully_informed
        """

        coolant_flow_l_min = self.coolant_flow_m3_s * 1000 * 60
        self.coolant_pressure_drop_Pa =    (self.cooling_pressure_drop_coefficients[0]*coolant_flow_l_min**2 + 
                                            self.cooling_pressure_drop_coefficients[1]*coolant_flow_l_min + 
                                            self.cooling_pressure_drop_coefficients[2])*100
        
        prediction = {"mean": self.coolant_pressure_drop_Pa, "std": 0}
        return prediction
    
    def _coolant_dp_nmi(self)->dict:
        coolant_flow_l_min = self.coolant_flow_m3_s * 1000 * 60 / self.cell_count
        self.coolant_pressure_drop_Pa = convert(calculate_coolant_pressure_drop_EKPO_NMI(coolant_flow_l_min),"mbar", "Pa")
        prediction = {"mean": self.coolant_pressure_drop_Pa, "std": 0}
        return prediction
            
    def _coolant_dp_generic(self)->dict:
        pass        
            
    # Other methods:             
    def calculate_stack_mass(self) -> float:
        """
        Calculate the stack mass as a function of the number of cells.
        The relationship is linear with a base value.
        """
        stack_mass = 0.0766 * self.cell_count + 9.2813
        return stack_mass

    def calculate_coolant_mass(self) -> float:
        """
        Calculate the coolant mass based on the number of cells.
        The relationship is linear, with mass scaling based on the cell count.
        """
        coolant_mass = self.cell_count * 7 / 455
        return coolant_mass

    def calculate_mass(self)->float:
        """
        Estimate the total mass of the stack, including both stack mass and coolant mass.
        """
        stack_mass = self.calculate_stack_mass()
        coolant_mass = self.calculate_coolant_mass()

        total_mass = stack_mass + coolant_mass
        return total_mass
    
    def calculate_heat_flux(self) -> float:
        """
        Calculates the heat flux created by the H2 reaction


        """
        # Load the physical parameters TODO: params rather as a class property?!
        params_physics = Physical_Parameters()
        
        # Calculate the heat generated in the stack TODO: account for stack radiation
        heat_flux_W = self.current_A * self.cell_count * (params_physics.hydrogen_lhv_voltage_equivalent_V - self.cell_voltage_V)
        self.heat_flux_W = heat_flux_W
        return heat_flux_W 
        
    def calculate_coolant_flow(self, pressure_ambient_Pa):
        """
        Compute the coolant flow rate in kg/s.
        
        
        """

        heat_generated_W = self.calculate_heat_flux()

        # Calculate the heat capacity of the coolant
        #TODO: maybe move this to a component coolant in the future and use it in all cooled components...?
        coolant = "INCOMP::MEG-50%" # 50% Ethylene Glycol (MEG) and 50% Water, i.e., Glysantin
        # The temperatur is clipped to a minimum of 173.15 K (0 °C) and maximum of 373.15 (100 °C) to avoid issues with CoolProp at very low temperatures
        coolant_cp_J_kgK = CP.PropsSI('C', 'T', min(max((self.temp_coolant_in_K + self.temp_coolant_out_K) / 2, 173.15), 373.15), 'P', pressure_ambient_Pa, coolant)

        # Calculate the coolant flow rate
        coolant_flow_kg_s = heat_generated_W / (coolant_cp_J_kgK * max((self.temp_coolant_out_K - self.temp_coolant_in_K), 1e-3))
        coolant_flow_m3_s = coolant_flow_kg_s / CP.PropsSI('D', 'T', min(max((self.temp_coolant_in_K + self.temp_coolant_out_K) / 2, 173.15), 373.15), 'P', pressure_ambient_Pa, coolant)

     
        return coolant_flow_m3_s
   
    def calculate_power(self)->float:
        stack_power_W = self.current_A * self.cell_voltage_V * self.cell_count
        self.power_W = stack_power_W
        
        return stack_power_W
  
    # === OTHER HELPERS ===
    def set_stack_parameters(self):
        """Set the active stack model and load its configuration"""
        _params_stack = Stack_Parameters(self.stack_model_name)
        if self.stack_model_name not in _params_stack.stack_configurations:
            
            raise ValueError(f"Unknown stack model: {self.stack_model_name}. Available: {list(_params_stack.stack_configurations.keys())}")
        
        self.stack_model_name = self.stack_model_name
        config = _params_stack.stack_configurations[self.stack_model_name]
        
        # Load configuration into instance attributes
        for key, value in config.items():
            setattr(self, key, value)
            
    def load_models(self):
        """Load models specific to the current stack configuration"""
        try:
            # Load cell voltage model if path exists
            if hasattr(self, 'voltage_model_path') and self.voltage_model_path:
                print(f"Loading cell voltage model for {self.stack_model_name}...")
                self.cell_voltage_model = load_gpr_model(self.voltage_model_path)
            
            # Load anode pressure drop model if path exists
            if hasattr(self, 'anode_pressure_drop_model_path') and self.anode_pressure_drop_model_path:
                print(f"Loading anode pressure drop model for {self.stack_model_name}...")
                self.anode_pressure_drop_model = load_gpr_model(self.anode_pressure_drop_model_path)
            
            # Load cathode pressure drop model if path exists
            if hasattr(self, 'cathode_pressure_drop_model_path') and self.cathode_pressure_drop_model_path:
                print(f"Loading cathode pressure drop model for {self.stack_model_name}...")
                self.cathode_pressure_drop_model = load_gpr_model(self.cathode_pressure_drop_model_path)
                
        except Exception as e:
            print(f"Warning: Could not load some models for {self.stack_model_name}: {e}")

# === generic stack function, TODO refactor later? ===
    
    def calc_U_cell_generic(self)->float:
        """
        Calculate cell voltage for generic stack using interpolated polarization curve data.
        Uses linear interpolation between U_ocv and U_jmax based on current density.
        """
        
        # Calculate current density in A/cm²
        j_A_cm2 = self.current_A / self.cell_area_m2 * 1e-4 # A/cm2
        
        # Get interpolated polarization data for current pressure and temperature
        pol_data = self.interpolate_generic_pol_curve(
            cathode_inlet_pressure_barg=self.pressure_cathode_in_barg, 
            coolant_inlet_temp_C=self.temp_coolant_inlet_degC
        )
        
        j_max_A_cm2 = pol_data['j_max_A_cm2']
        U_jmax_V    = pol_data['U_jmax_V']
        U_ocv_V     = pol_data['U_ocv_V']
        
        # Linear interpolation between U_ocv (at j=0) and U_jmax (at j=j_max)
        if j_A_cm2 <= j_max_A_cm2:
            # Normal operating range: linear interpolation
            U_cell_V = U_ocv_V - (U_ocv_V - U_jmax_V) * (j_A_cm2 / j_max_A_cm2)
        else:
            U_cell_V = 0
            # Beyond j_max: extrapolate linearly (with warning)
            # slope = (U_ocv_V - U_jmax_V) / j_max_A_cm2
            # U_cell_V = U_jmax_V - slope * (j_A_cm2 - j_max_A_cm2)
            # print(f"Warning: Current density {j_A_cm2:.2f} A/cm² exceeds j_max {j_max_A_cm2:.2f} A/cm²")
        
        return U_cell_V
    
    def interpolate_generic_pol_curve(self, cathode_inlet_pressure_barg, coolant_inlet_temp_C)->dict:
        import numpy as np
        from scipy.interpolate import griddata
    
        # Polarization curve data (pressure, temperature, j_max, U_jmax, U_ocv)
        # Format: each row is [pressure_bara, temperature_C, j_max_A_cm2, U_jmax_V, U_ocv_V]
        pol_data = self.reference_pol_curve_data
        
        # Extract known data points
        pressure_points     = pol_data[:, 0]
        temperature_points  = pol_data[:, 1]
        jmax_points         = pol_data[:, 2]
        ujmax_points        = pol_data[:, 3]
        uocv_points         = pol_data[:, 4]

        # Create coordinate arrays for interpolation
        points = np.column_stack((pressure_points, temperature_points))
        
        # Query point (pressure, temperature)
        query_point = np.array([[cathode_inlet_pressure_barg, coolant_inlet_temp_C]])
        
        # Perform 2D interpolation for all three values
        jmax_A_cm2 = griddata(points, jmax_points, query_point, method='linear')[0]
        ujmax_V    = griddata(points, ujmax_points, query_point, method='linear')[0]
        uocv_V     = griddata(points, uocv_points, query_point, method='linear')[0]
        
        # Handle extrapolation (use nearest neighbor if outside bounds)
        extrapolation_warning = False
        if np.isnan(jmax_A_cm2):
            jmax_A_cm2 = griddata(points, jmax_points, query_point, method='nearest')[0]
            extrapolation_warning = True
        if np.isnan(ujmax_V):
            ujmax_V = griddata(points, ujmax_points, query_point, method='nearest')[0]
            extrapolation_warning = True
        if np.isnan(uocv_V):
            uocv_V = griddata(points, uocv_points, query_point, method='nearest')[0]
            extrapolation_warning = True
            
        if extrapolation_warning:
            print(f"Warning: Extrapolating polarization data for P={cathode_inlet_pressure_barg:.1f} bar, T={coolant_inlet_temp_C:.1f}°C")
        
        return {
            'j_max_A_cm2': jmax_A_cm2,
            'U_jmax_V': ujmax_V,
            'U_ocv_V': uocv_V
        }          

