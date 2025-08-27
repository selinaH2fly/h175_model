import CoolProp.CoolProp as CP
import torch
import pandas as pd
import numpy as np
import gpytorch
from parameters import Physical_Parameters, Stack_Parameters
from basic_physics import convert
from data_processing import normalize_GRM_features

class Stack:
    """
    A class to model a fuel cell stack
    """

    def __init__(self, cellcount=0, current_A=400, cell_voltage_V = 0.7, 
                 coolant_flow_m3_s=0.0, stack_model_name='PC_Fully_Informed'):
        """
        Initialize the radiator with a given pressure drop and coolant flow rate.

        :param current_A: Current in Amperes (default is 400)
        """
        self.stack_model_name = stack_model_name
        
        self.current_A                          = current_A
        self.cell_voltage_V                     = cell_voltage_V
        self.cell_voltage_V_std                 = None
        self.coolant_flow_m3_s                  = coolant_flow_m3_s
        self.cooling_pressure_drop_coefficients = None
        self.coolant_pressure_drop_Pa           = None
        self.heat_flux_W                        = None
        self.power_W                            = None
        self.hydrogen_supply_rate_g_s           = None
        self.hydrogen_consumption_rate_g_s      = None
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

        # set all attributes mentioned in stack parameter file
        self.set_stack_parameters(self)
        
        # Check if a custom cell count is specified
        # when cellcount =! 0 we use cellcount for self.cellcount, else we keep what set_stack_parameters set.
        
        if not cellcount == 0:
            self.cellcount = cellcount
            
    def calculate_pressure_drop_cooling(self)->float:
        """
        Calculate the pressure drop across the cooling channels for a given coolant flow.
        The "model" is a simple quadratic relationship between pressure drop and coolant flow.
        """

        coolant_flow_l_min = self.coolant_flow_m3_s * 1000 * 60

        pressure_drop_Pa = (self.cooling_pressure_drop_coefficients[0]*coolant_flow_l_min**2 + 
                            self.cooling_pressure_drop_coefficients[1]*coolant_flow_l_min + 
                            self.cooling_pressure_drop_coefficients[2])*100
        self.coolant_pressure_drop_Pa = pressure_drop_Pa
        return abs(pressure_drop_Pa)

    def calculate_stack_mass(self) -> float:
        """
        Calculate the stack mass as a function of the number of cells.
        The relationship is linear with a base value.
        """
        stack_mass = 0.0766 * self.cellcount + 9.2813
        return stack_mass

    def calculate_coolant_mass(self) -> float:
        """
        Calculate the coolant mass based on the number of cells.
        The relationship is linear, with mass scaling based on the cell count.
        """
        coolant_mass = self.cellcount * 7 / 455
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
        heat_flux_W = self.current_A * self.cellcount * (params_physics.hydrogen_lhv_voltage_equivalent_V - self.cell_voltage_V)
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
        stack_power_W = self.current_A * self.cell_voltage_V * self.cellcount
        self.power_W = stack_power_W
        
        return stack_power_W

    def calculate_cell_voltage(self)->float:
        # depending on the used stack model different cell valtage calculations are possible:

        if self.stack_model_name == 'PC_Fully_Informed':
            # use the fully informed model
            pass
        elif self.stack_model_name == 'P10_fully_informed':
            # use the P10 fully informed model
            pass
        elif self.stack_model_name == 'NMI':
            # use the NMI model
            pass
        elif self.stack_model_name == 'LT':
            # use the LT model
            pass
        elif self.stack_model_name == 'HT':
            # use the HT model
            pass
        
        return self.cell_voltage_V

    def set_stack_parameters(self):
        """Set the active stack model and load its configuration"""
        if self.stack_model_name not in Stack_Parameters.stack_configurations:
            raise ValueError(f"Unknown stack model: {self.stack_model_name}. Available: {list(Stack_Parameters.stack_configurations.keys())}")
        
        self.stack_model_name = self.stack_model_name
        config = Stack_Parameters.stack_configurations[self.stack_model_name]
        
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
            raise RuntimeError(f"Failed to load voltage model for {self.stack_model_name}: {str(e)}")
    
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
        return self.stack_configurations[self.stack_model_name].copy()
    
    def switch_to(self, stack_model):
        """Switch to a different stack configuration"""
        self.set_stack_model(stack_model)
        print(f"Switched to {self.description}")



# ===========================
def calculate_pressure_drop_cathode(cathode_pressure_drop_features, cathode_pressure_drop_model)->float:
        """
        Calculate the pressure drop across the cathode for a given:
        current (A), stoich (-), Tcoolant_in (°C), Tcoolant_out (°C),
        pressure_anode_in (barg) 
        """
        
        pressure_drop_model_input = normalize_GRM_features(cathode_pressure_drop_model, cathode_pressure_drop_features)
    
        # Evaluate the cathode pressure drop model
        cathode_pressure_drop_model.model.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            cathode_pressure_drop = cathode_pressure_drop_model.model(pressure_drop_model_input).mean.item()

        # Denormalize
        cathode_pressure_drop_bar = cathode_pressure_drop * cathode_pressure_drop_model.target_data_std \
            + cathode_pressure_drop_model.target_data_mean
        
        # Limit the cathode pressure drop to be non-negative
        cathode_pressure_drop_bar = max(cathode_pressure_drop_bar.item(), 1e-9)
        
        return cathode_pressure_drop_bar    
        
def calculate_pressure_drop_anode(anode_pressure_drop_features, anode_pressure_drop_model)->float:
        """
        Calculate the pressure drop across the anode for a given:
        current (A), H2 concentration (-), Tcoolant_in (°C), Tcoolant_out (°C)
        pressure_anode_in (barg), stoich_anode (-)
        """
        
        #Normalize input variables and generate tensor:
        anode_pressure_drop_model_input = normalize_GRM_features(anode_pressure_drop_model, anode_pressure_drop_features)
        
        # Evaluate the anode pressure drop model
        anode_pressure_drop_model.model.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            anode_pressure_drop = anode_pressure_drop_model.model(anode_pressure_drop_model_input).mean.item()
        
        # Denormalize
        anode_pressure_drop_bar = anode_pressure_drop * anode_pressure_drop_model.target_data_std + anode_pressure_drop_model.target_data_mean
            
        # Limit the anode pressure drop to be non-negative
        anode_pressure_drop_bar = max(anode_pressure_drop_bar.item(), 1e-9)
        #pressure_drop_Pa = convert(anode_pressure_drop_bar, "bar", "Pa")

        return anode_pressure_drop_bar        
    
def interpolate_dp_cathode_bar(I_A: float) -> float:
	"""
	Interpolate cathode pressure drop Δp in [bar] for a single current I_A [A].
	Keeps the original data in a pandas DataFrame within the function.
	Values outside the data range are clipped to endpoints.
	"""
	# Original data from EKPO Excel 15.08.25
	df = pd.DataFrame({
		"current_A": [0,30,60,90,120,150,180,240,300,360,420,480,560,620,650,680,710,740,770,800,810],
		"dp_mbar":   [71,71,97,122,145,170,202,265,326,375,405,429,447,458,460,463,456,441,447,456,456],
	})
	I_A_val = float(I_A)
	dp_mbar_val = float(np.interp(I_A_val, df["current_A"].to_numpy(), df["dp_mbar"].to_numpy()))
	dp_bar_val = dp_mbar_val * 1e-3
	return dp_bar_val

def interpolate_dp_anode_bar(I_A: float) -> float:
	"""
	Interpolate anode pressure drop Δp in [bar] for a single current I_A [A].
	Keeps the original data in a pandas DataFrame within the function.
	Values outside the data range are clipped to endpoints.
	"""
	# Original data from EKPO Excel 15.08.25
	df = pd.DataFrame({
		"current_A": [0,30,60,90,120,150,180,240,300,360,420,480,560,620,650,680,710,740,770,800,810],
		"dp_mbar":   [44,44,56,74,86,105,107,111,108,110,113,118,121,126,132,133,147,188,194,200,200],
	})
	I_A_val = float(I_A)
	dp_mbar_val = float(np.interp(I_A_val, df["current_A"].to_numpy(), df["dp_mbar"].to_numpy()))
	dp_bar_val = dp_mbar_val * 1e-3
	return dp_bar_val