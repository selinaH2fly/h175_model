import CoolProp.CoolProp as CP
import torch
import gpytorch
from parameters import Physical_Parameters, Stack_Parameters
from basic_physics import convert
from data_processing import normalize_GRM_features

class Stack:
    """
    A class to model a fuel cell stack
    """

    def __init__(self, cellcount=455, current_A=400, cell_voltage_V = 0.7, 
                 coolant_flow_m3_s=0.0,# anode_pressure_drop_coefficients=[0, 0, 0],
                 cooling_pressure_drop_coefficients=[0, 0, 0], 
                 temp_coolant_in_K=338.15, temp_coolant_out_K= 343.15):
        """
        Initialize the radiator with a given pressure drop and coolant flow rate.

        :param current_A: Current in Amperes (default is 400)
        """

        self.cellcount = cellcount
        self.current_A = current_A
        self.cell_voltage_V = cell_voltage_V
        self.coolant_flow_m3_s = coolant_flow_m3_s
        #self.anode_pressure_drop_coefficients = anode_pressure_drop_coefficients
        self.cooling_pressure_drop_coefficients = cooling_pressure_drop_coefficients
        self.heat_flux_W                = None
        self.power_W                    = None
        # optimized stack parameters: 
        self.cathode_rh_in_perc         = None
        self.stoich_cathode             = None
        self.stoich_anode               = None 
        self.pressure_cathode_in_bara   = None  
        self.pressure_anode_in_bara     = None 
        self.temp_coolant_in_K          = None
        self.temp_coolant_out_K         = None
        self.temp_coolant_inlet_degC    = None
        self.temp_coolant_outlet_degC   = None
        # further variables:
        self.pressure_cathode_out_bara  = None #pressure in - pressuredrop
        self.pressure_anode_out_bara    = None #pressure in - pressuredrop
        self.anode_pressure_drop_Pa     = None
        self.anode_flow_NLPM            = None
        self.anode_flow_g_s             = None
        self.cathode_flow_NLPM          = None
        self.cathode_flow_g_s           = None

    def calculate_pressure_drop_anode(self, anode_pressure_drop_model)->float:
        """
        Calculate the pressure drop across the anode for a given:
        current (A), stoich (-), H2 concentration (-), 
        pressure_anode_in (barg), Tcoolant_in (°C), Tcoolant_out (°C)
        """

        params_physics = Stack_Parameters()
        
        # Assign input features, sequence is important:
        anode_pressure_drop_features = [self.current_A, 
                                        params_physics.H2_concentration_fix, 
                                        convert(self.pressure_anode_in_bara, "bara", "barg"), # TODO Conversion is done with FL0 pressure... adjust?  
                                        self.temp_coolant_inlet_degC, 
                                        self.temp_coolant_outlet_degC, 
                                        self.stoich_anode]
        
        #Normalize input variables and generate tensor:
        anode_pressure_drop_model_input = normalize_GRM_features(anode_pressure_drop_model, anode_pressure_drop_features)
        
        # Evaluate the anode pressure drop model
        anode_pressure_drop_model.model.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            anode_pressure_drop = anode_pressure_drop_model.model(anode_pressure_drop_model_input).mean.item()
        
        # Denormalize
        anode_pressure_drop_bar = anode_pressure_drop * anode_pressure_drop_model.target_data_std \
            + anode_pressure_drop_model.target_data_mean
            
        # Limit the anode pressure drop to be non-negative
        anode_pressure_drop_bar = max(anode_pressure_drop_bar.item(), 1e-9)
        pressure_drop_Pa = convert(anode_pressure_drop_bar, "bar", "Pa")

        return pressure_drop_Pa
    
    def calculate_pressure_drop_cathode(self, cathode_pressure_drop_model)->float:
        """
        Calculate the pressure drop across the cathode for a given:
        current (A), stoich (-), Tcoolant_in (°C), Tcoolant_out (°C),
        pressure_anode_in (barg) 
        """
        
        # Assign input features, sequence is important:
        cathode_pressure_drop_features = [self.current_A,
                                          self.stoich_cathode,
                                          self.temp_coolant_inlet_degC, 
                                          self.temp_coolant_outlet_degC, 
                                          convert(self.pressure_cathode_in_bara, "bara", "barg")] # TODO Conversion is done with FL0 pressure... adjust?  ]
        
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
    
    def calculate_pressure_drop_cooling(self)->float:
        """
        Calculate the pressure drop across the cooling channels for a given coolant flow.
        The "model" is a simple quadratic relationship between pressure drop and coolant flow.
        """

        coolant_flow_l_min = self.coolant_flow_m3_s * 1000 * 60

        pressure_drop_Pa = (self.cooling_pressure_drop_coefficients[0]*coolant_flow_l_min**2 + 
                            self.cooling_pressure_drop_coefficients[1]*coolant_flow_l_min + 
                            self.cooling_pressure_drop_coefficients[2])*100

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
        # Load the physical parameters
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
        coolant_cp_J_kgK = CP.PropsSI('C', 'T', (self.temp_coolant_in_K + self.temp_coolant_out_K) / 2, 'P', pressure_ambient_Pa, coolant)

        # Calculate the coolant flow rate
        coolant_flow_kg_s = heat_generated_W / (coolant_cp_J_kgK * max((self.temp_coolant_out_K - self.temp_coolant_in_K), 1e-3))
        coolant_flow_m3_s = coolant_flow_kg_s / CP.PropsSI('D', 'T', (self.temp_coolant_in_K + self.temp_coolant_out_K) / 2, 'P', pressure_ambient_Pa, coolant)

     
        return coolant_flow_m3_s
   
    def calculate_power(self)->float:
        stack_power_W = self.current_A * self.cell_voltage_V * self.cellcount
        self.power_W = stack_power_W
        
        return stack_power_W
        
        
        
        
        