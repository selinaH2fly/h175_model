import CoolProp.CoolProp as CP
import torch
import gpytorch
from parameters import Physical_Parameters, Stack_Parameters
from basic_physics import convert
from parameters import Physical_Parameters, Stack_Parameters, Assumptions
from file_handling import load_model_wrapper
from scipy.constants import physical_constants
import math

from file_handling import load_gpr_model
from data_driven_models import calc_U_cell, extract_model_features, predict_gpr

class Stack:
    """
    A class to model a fuel cell stack
    """
    _model_suffix_map = {
            "p10_fully_informed": "p10_fully_informed",
            "NMI": "NMI",
            "LT": "LT",
            "HT": "HT",
            # ...
            }
    
    def __init__(self, cell_count=0, current_A=400, cell_voltage_V = 0.7, 
                 coolant_flow_m3_s=0.0, stack_model_name='PC_Fully_Informed'):
        """
        Initialize the radiator with a given pressure drop and coolant flow rate.

        :param current_A: Current in Amperes (default is 400)
        """
        
        self.stack_model_name = stack_model_name
        _params_stack = Stack_Parameters(self.stack_model_name)
        self.current_A                          = current_A
        self.cell_voltage_V                     = cell_voltage_V
        self.cell_voltage_V_std                 = None
        self.coolant_flow_per_stack_m3_s        = coolant_flow_m3_s
        self.coolant_flow_per_cell_m3_s         = coolant_flow_m3_s / cell_count if cell_count > 0 else 0
        self.cooling_pressure_drop_coefficients = None
        self.coolant_pressure_drop_Pa           = None
        self.heat_flux_per_cell_W               = None
        self.heat_flux_per_stack_W              = None    
        self.power_W                            = None
        self.hydrogen_supply_rate_g_s           = None
        self.hydrogen_consumption_rate_g_s      = None
        # optimized stack parameters: 
        self.stoich_cathode_            = None
        self.anode_stoich_stack_        = None 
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
    
    # def _cell_voltage_nmi(self, x) -> dict:
    #     """Use pre-loaded cell voltage model for NMI."""
    #     features = extract_model_features(x, model_name="NMI")
    #     prediction = calc_U_cell(features)
    #     prediction = {"mean": prediction, "std": 0}
    #     return prediction
    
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

    # def _anode_dp_nmi(self, x) -> dict:
    #     features = extract_model_features(x, model_name="NMi_dp_anode")
    #     self.anode_pressure_drop_bar = data_driven_models.calculate_anode_pressure_drop_EKPO_NMI(features)
    #     prediction = {"mean": self.anode_pressure_drop_bar, "std": 0}
    #     return prediction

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

    # def _cathode_dp_nmi(self, x) -> dict:
    #     features = extract_model_features(x, model_name="NMi_dp_cathode")
    #     self.cathode_pressure_drop_bar = data_driven_models.calculate_cathode_pressure_drop_EKPO_NMI(features)
    #     prediction = {"mean": self.cathode_pressure_drop_bar, "std": 0}
    #     return prediction
   
   # ==== Pressure drop COOLANT ====
    def calculate_coolant_pressure_drop(self):
        return self._COOLANT_DP_FN()

    def _coolant_dp_p10_fully_informed(self)->dict:
        """
        Use pressure drop across the cooling channels for a given coolant flow.
        The "model" is a simple quadratic relationship between pressure drop and coolant flow fitted by 3 factors.
        Factors are found in parameters.py Stack_Parameters: p10_fully_informed
        """

        coolant_flow_l_min = self.coolant_flow_per_stack_m3_s * 1000 * 60
        self.coolant_pressure_drop_Pa =    (self.cooling_pressure_drop_coefficients[0]*coolant_flow_l_min**2 + 
                                            self.cooling_pressure_drop_coefficients[1]*coolant_flow_l_min + 
                                            self.cooling_pressure_drop_coefficients[2])*100
        
        prediction = {"mean": self.coolant_pressure_drop_Pa, "std": 0}
        return prediction
    
    # def _coolant_dp_nmi(self)->dict:
    #     coolant_flow_l_min = self.coolant_flow_per_cell_m3_s * 1000 * 60
    #     self.coolant_pressure_drop_Pa = convert( data_driven_models.calculate_coolant_pressure_drop_EKPO_NMI(coolant_flow_l_min),"mbar", "Pa")
    #     prediction = {"mean": self.coolant_pressure_drop_Pa, "std": 0}
    #     return prediction            
            
            
    
             
    def calculate_pressure_drop_cooling(self)->float:
        """
        Calculate the pressure drop across the cooling channels for a given coolant flow.
        The "model" is a simple quadratic relationship between pressure drop and coolant flow.
        """

        # trafo to public methods
        self._CELL_VOLT_FN    = getattr(self, f"_cell_voltage_{suffix}")
        self._ANODE_DP_FN     = getattr(self, f"_anode_dp_{suffix}")
        self._CATHODE_DP_FN   = getattr(self, f"_cathode_dp_{suffix}")
        self._COOLANT_DP_FN   = getattr(self, f"_coolant_dp_{suffix}")

        if not cell_count == 0:
            self.cell_count = cell_count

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
        self.heat_flux_per_cell_W = self.current_A * (params_physics.hydrogen_lhv_voltage_equivalent_V - self.cell_voltage_V)
        self.heat_flux_per_stack_W = self.heat_flux_per_cell_W * self.cell_count
        
        return self.heat_flux_per_cell_W, self.heat_flux_per_stack_W 
        
    def calculate_coolant_flow(self, pressure_ambient_Pa):
        """
        Compute the coolant flow rate in kg/s and m3/s for the stack and cells.
        
        """
        if self.heat_flux_per_cell_W is None:
            heat_flux_per_cell_W, _ = self.calculate_heat_flux()

        # Calculate the heat capacity of the coolant
        #TODO: maybe move this to a component coolant in the future and use it in all cooled components...?
        coolant = "INCOMP::MEG-50%" # 50% Ethylene Glycol (MEG) and 50% Water, i.e., Glysantin
        # The temperatur is clipped to a minimum of 173.15 K (0 °C) and maximum of 373.15 (100 °C) to avoid issues with CoolProp at very low temperatures
        coolant_cp_J_kgK = CP.PropsSI('C', 'T', min(max((self.temp_coolant_in_K + self.temp_coolant_out_K) / 2, 173.15), 373.15), 'P', pressure_ambient_Pa, coolant)

        # Calculate the coolant flow rate, per cell
        self.coolant_flow_per_cell_kg_s = self.heat_flux_per_cell_W / (coolant_cp_J_kgK * max((self.temp_coolant_out_K - self.temp_coolant_in_K), 1e-3))
        self.coolant_flow_per_cell_m3_s = self.coolant_flow_per_cell_kg_s / CP.PropsSI('D', 'T', min(max((self.temp_coolant_in_K + self.temp_coolant_out_K) / 2, 173.15), 373.15), 'P', pressure_ambient_Pa, coolant)

        # Calculate the coolant flow rate, per cell
        self.coolant_flow_per_stack_kg_s = self.coolant_flow_per_cell_kg_s * self.cell_count 
        self.coolant_flow_per_stack_m3_s = self.coolant_flow_per_cell_m3_s * self.cell_count

        return self.coolant_flow_per_cell_m3_s, self.coolant_flow_per_stack_m3_s

    # def calculate_anode_flow(self):
    #     """
    #     Calculate the mass flows of hydrogen and nitrogen in the recirculation pump based on nitrogen and hydrogen flow balances.
    #     """
        
    #     hydrogen_consumption_mol_s = self.current_A*self.cell_count/(2*(physical_constants['Faraday constant'][0]))         # consumed hydrogen in stack; mol/s
    #     hydrogen_recirculated_mol_s = (self.anode_stoich_stack_ - 1)*hydrogen_consumption_mol_s*Assumptions().recirculation_efficiency_   # recirculated hydrogen; mol/s

    #     # Nitrogen diffusion flow in stack; TODO: check the formula as it gives very low values
    #     nitrogen_diffusion_mol_s = (1.2578 * math.log(self.current_A) - 2.6091)* \
    #         self.cell_area_m2*1e4*self.cell_count*(10**(-9))                                                # Stephan Voss' magic formulat for diffusion flow of nitrogen in stack; mol/s

    #     stack_flow_ratio = nitrogen_diffusion_mol_s/hydrogen_consumption_mol_s                          # ratio of stack flows (helper variable)

    #     # Concentrations (established by StRudolph; double checked by SteNo)
    #     hydrogen_concentration_in = (self.hydrogen_concentration_supply*self.anode_stoich_stack_*(self.anode_stoich_system_ - 1))/ \
    #         (self.anode_stoich_system_*(self.anode_stoich_stack_ - 1) + self.hydrogen_concentration_supply*(self.anode_stoich_stack_ - self.anode_stoich_system_)*(stack_flow_ratio - 1))
    #     hydrogen_concentration_out = hydrogen_concentration_in*(self.anode_stoich_stack_ - 1)/ \
    #         (self.anode_stoich_stack_ + hydrogen_concentration_in*(stack_flow_ratio - 1))
        
    #     # Recirculated nitrogen flow (established by StRudolph; double checked by SteNo)
    #     nitrogen_recirculated_mol_s = hydrogen_recirculated_mol_s*(1 - hydrogen_concentration_out)/hydrogen_concentration_out

    #     return hydrogen_recircula

    def calculate_anode_flows_fixed_recirculation_ratio(self):
        """
        Calculate the mass flows of hydrogen and nitrogen in the recirculation pump for a fixed recirculation ratio.
        
        Args:
        - recirculation_ratio: Fixed volumetric ratio of recirculated hydrogen/nitrogen."""

        hydrogen_consumption_mol_s = self.current_A*self.cell_count/(2*(physical_constants['Faraday constant'][0]))         # consumed hydrogen in stack; mol/s
        hydrogen_recirculated_mol_s = (self.anode_stoich_stack_ - 1.0)*hydrogen_consumption_mol_s * Assumptions().recirculation_efficiency_    # recirculated hydrogen; mol/s
        nitrogen_recirculated_mol_s = hydrogen_recirculated_mol_s/Assumptions().fixed_recirculation_ratio_

        return hydrogen_recirculated_mol_s, nitrogen_recirculated_mol_s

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
                   
# def calculate_pressure_drop_cathode(cathode_pressure_drop_features, cathode_pressure_drop_model)->float:
#         """
#         Calculate the pressure drop across the cathode for a given:
#         current (A), stoich (-), Tcoolant_in (°C), Tcoolant_out (°C),
#         pressure_anode_in (barg) 
#         """
        
#         pressure_drop_model_input = normalize_GRM_features(cathode_pressure_drop_model, cathode_pressure_drop_features)
    
#         # Evaluate the cathode pressure drop model
#         cathode_pressure_drop_model.model.eval()
#         with torch.no_grad(), gpytorch.settings.fast_pred_var():
#             cathode_pressure_drop = cathode_pressure_drop_model.model(pressure_drop_model_input).mean.item()

    def load_models(self):
        """Load models specific to the current stack configuration"""
        try:
            # Load cell voltage model if path exists
            if hasattr(self, 'voltage_model_path') and self.voltage_model_path:
                print(f"Loading cell voltage model for {self.stack_model_name}...")
                self.cell_voltage_model = load_model_wrapper(self.voltage_model_path, self)
            
            # Load anode pressure drop model if path exists
            if hasattr(self, 'anode_pressure_drop_model_path') and self.anode_pressure_drop_model_path:
                print(f"Loading anode pressure drop model for {self.stack_model_name}...")
                self.anode_pressure_drop_model = load_model_wrapper(self.anode_pressure_drop_model_path, self)
            
            # Load cathode pressure drop model if path exists
            if hasattr(self, 'cathode_pressure_drop_model_path') and self.cathode_pressure_drop_model_path:
                print(f"Loading cathode pressure drop model for {self.stack_model_name}...")
                self.cathode_pressure_drop_model = load_model_wrapper(self.cathode_pressure_drop_model_path, self)
                
        except Exception as e:
            print(f"Warning: Could not load some models for {self.stack_model_name}: {e}")
            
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
    
    # ==== Pressure drop ANODE ====
    def calculate_anode_pressure_drop(self, x):
        """Public API—calls the bound private implementation."""
        return self._ANODE_DP_FN(x)

        return anode_pressure_drop_bar        
        
        
        
