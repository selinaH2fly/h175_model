import CoolProp.CoolProp as CP
from CoolProp.HumidAirProp import HAPropsSI

class HeatExchanger_NTU:
    """
    A class to model the basic physics of a heat exchanger accoroding to: https://en.wikipedia.org/wiki/NTU_method#Defining_and_using_heat_exchanger_effectiveness
    """
    
    def __init__(self, effectiveness = 1.0, 
                 primary_fluid = "Air", primary_mdot_in_kg_s = 0, primary_T_in_K = 293.15, primary_p_in_Pa = 101325,
                 primary_nominal_pressure_drop_Pa = 0.04*1e5, primary_nominal_flow_rate_kg_s = 0.130, primary_rh = 1,
                 coolant_fluid = "Water", coolant_mdot_in_kg_s = 0, coolant_T_in_K = 0, coolant_p_in_Pa = 101325,
                 coolant_nominal_pressure_drop_Pa = 0.04*1e5, coolant_nominal_flow_rate_kg_s = 0.130, coolant_rh = 1,
                 ALLOWED_FLUIDS = ['Water', 'Air', 'MEG', 'H2', 'MoistAir']):
        
        self.effectiveness = effectiveness

        # primary fluid or working fluid
        self.primary_fluid = primary_fluid
        self.primary_mdot_in_kg_s = primary_mdot_in_kg_s
        self.primary_T_in_K = primary_T_in_K
        self.primary_T_out_K = None
        self.primary_p_in_Pa = primary_p_in_Pa  
        self.primary_p_out_Pa = None
        self.primary_nominal_pressure_drop_Pa = primary_nominal_pressure_drop_Pa
        self.primary_nominal_flow_rate_kg_s = primary_nominal_flow_rate_kg_s
        self.primary_rh = primary_rh
        
        # coolant fluid
        self.coolant_fluid  = coolant_fluid 
        self.coolant_mdot_in_kg_s = coolant_mdot_in_kg_s
        self.coolant_T_in_K = coolant_T_in_K
        self.coolant_T_out_K = None
        self.coolant_p_in_Pa = coolant_p_in_Pa
        self.coolant_p_out_Pa = None
        self.coolant_nominal_pressure_drop_Pa = coolant_nominal_pressure_drop_Pa
        self.coolant_nominal_flow_rate_kg_s = coolant_nominal_flow_rate_kg_s
        self.coolant_rh = coolant_rh
        
                
        self.heat_flux_W = None
        self.primary_specific_heat_capacity_J_kgK = None
        self.coolant_specific_heat_capacity_J_kgK = None
        
        # Check the entered *_fluid strings to match the predefined Fluids for Heat Exchangers
        self.ALLOWED_FLUIDS = ALLOWED_FLUIDS
        for fluid in [primary_fluid, coolant_fluid]:
            if fluid not in ALLOWED_FLUIDS:
                raise ValueError(f"Fluid '{fluid}' is not allowed. Choose from: {', '.join(ALLOWED_FLUIDS)}.")

        # Check if relative humidity value is specified when specifying moist air as either primary fluid or coolant
        if (primary_fluid == "MoistAir" and primary_rh == None) or (coolant_fluid == "MoistAir" and coolant_rh == None):
            raise ValueError(f"Specify a relative humidity value when specifying moist air as a fluid.")
    
    def calculate_specific_heat(self, fluid_type="primary") -> float:
        """
        Calculate the specific heat capacity of a fluid at a given temperature using CoolProp.
        
        """

        if fluid_type == "primary":
            if self.primary_fluid == "MoistAir":
                try:
                    specific_heat_capacity_J_kgK = HAPropsSI("Cha", "T", self.primary_T_in_K, "P", self.primary_p_in_Pa, "RH", self.primary_rh)
                except ValueError as e:
                    print(f"HX-specific heat> Invalid conditions for PRIMARY (T={self.primary_T_in_K:.1f}K, P={self.primary_p_in_Pa/1e5:.2f}bar, RH={self.primary_rh:.2f}). Using fallback...")
                    #print(f"  Using dry air properties as final fallback")
                    try:
                        specific_heat_capacity_J_kgK = CP.PropsSI('C', 'T', self.primary_T_in_K, 'P', self.primary_p_in_Pa, 'Air')  
                    except ValueError as e:
                        specific_heat_capacity_J_kgK = 1e-9                
            else:
                specific_heat_capacity_J_kgK = CP.PropsSI('C', 'T', self.primary_T_in_K, 'P', self.primary_p_in_Pa, self.primary_fluid)
            self.primary_specific_heat_capacity_J_kgK = specific_heat_capacity_J_kgK
        elif fluid_type == "coolant":
            if self.coolant_fluid == "MoistAir":
                try:
                    specific_heat_capacity_J_kgK = HAPropsSI("Cha", "T", self.coolant_T_in_K, "P", self.coolant_p_in_Pa, "RH", self.coolant_rh)
                except ValueError as e:
                    print(f"HX-specific heat> Invalid conditions for COOLANT (T={self.coolant_T_in_K:.1f}K, P={self.coolant_p_in_Pa/1e5:.2f}bar, RH={self.coolant_rh:.2f}). Using fallback...")
                    #print(f"  Using dry air properties as final fallback")
                    try:
                        specific_heat_capacity_J_kgK = CP.PropsSI('C', 'T', self.coolant_T_in_K, 'P', self.coolant_p_in_Pa, 'Air')  
                    except ValueError as e:
                        specific_heat_capacity_J_kgK = 1e-9
            else:
                specific_heat_capacity_J_kgK = CP.PropsSI('C', 'T', self.coolant_T_in_K, 'P', self.coolant_p_in_Pa, self.coolant_fluid)

            self.coolant_specific_heat_capacity_J_kgK = specific_heat_capacity_J_kgK
        else:
            raise ValueError("Invalid fluid_type. Choose either 'primary' or 'coolant'.")
        
        return specific_heat_capacity_J_kgK
    
    def calculate_heat_flux(self) -> float:

        minimum_heat_capacity_rate_W_K = min(self.primary_mdot_in_kg_s*self.calculate_specific_heat(fluid_type="primary"), \
                                             self.coolant_mdot_in_kg_s*self.calculate_specific_heat(fluid_type="coolant"))

        maximum_heat_flux_W =  minimum_heat_capacity_rate_W_K * (self.primary_T_in_K - self.coolant_T_in_K)

        heat_flux_W = maximum_heat_flux_W * self.effectiveness
        
        self.heat_flux_W = heat_flux_W

        return heat_flux_W
        
    def calculate_outlet_temperature(self, fluid_type="primary") -> float:
        """
        TBD
        """

        heat_flux_W = self.calculate_heat_flux()

        if fluid_type == "primary":
            temperature_out_K = self.primary_T_in_K - heat_flux_W/(self.calculate_specific_heat(fluid_type="primary")*self.primary_mdot_in_kg_s)
            self.primary_T_out_K = temperature_out_K
        elif fluid_type == "coolant":
            temperature_out_K = self.coolant_T_in_K + heat_flux_W/(self.calculate_specific_heat(fluid_type="coolant")*self.coolant_mdot_in_kg_s)
            self.coolant_T_out_K = temperature_out_K
        else:
            raise ValueError("Invalid fluid_type. Choose either 'primary' or 'coolant'.")
        

        return temperature_out_K                  
  
class Recuperator(HeatExchanger_NTU):
    def __init__(self, **kwargs):
        super().__init__(**kwargs) 
        
    def calculate_pressure_drop(self, fluid_type="primary")->float:
        """
        Calculate the pressure drop across the component.
        The "model" is a simple quadratic relationship between pressure drop and air mass flow rate.

        :param air_flow_kg_s: Air mass flow rate in [kg/s]
        :return: Pressure drop across the components in [Pa]
        """
        if fluid_type == "primary":
            pressure_drop_coefficient = self.primary_nominal_pressure_drop_Pa / (self.primary_nominal_flow_rate_kg_s**2)
            pressure_drop_Pa = pressure_drop_coefficient * self.primary_mdot_in_kg_s**2
        elif fluid_type == "coolant":
            pressure_drop_coefficient = self.coolant_nominal_pressure_drop_Pa / (self.coolant_nominal_flow_rate_kg_s**2)
            pressure_drop_Pa = pressure_drop_coefficient * self.coolant_mdot_in_kg_s**2 
        else:
            raise ValueError("Invalid fluid_type. Choose either 'primary' or 'coolant'.")
        return pressure_drop_Pa
    
    def calculate_pressure_out(self, fluid_type="primary")->float: #For air2air the pressure drop is the same for primary and coolant!
        if fluid_type == "primary":
            self.primary_p_out_Pa = self.primary_p_in_Pa - self.calculate_pressure_drop("primary")
            pressure_out_Pa = self.primary_p_out_Pa
        elif fluid_type == "coolant":
            self.coolant_p_out_Pa = self.coolant_p_in_Pa - self.calculate_pressure_drop("coolant")
            pressure_out_Pa = self.primary_p_out_Pa
        else:
            raise ValueError("Invalid fluid_type. Choose either 'primary' or 'coolant'.")
        return pressure_out_Pa
    
#%% Example usage of the code:

# Create an instance of Intercooler
# recuperator_ntu = Recuperator(
#     effectiveness=0.75,
#     primary_fluid="Air",
#     # primary_fluid="MoistAir",
#     primary_mdot_in_kg_s=0.13,
#     primary_T_in_K=472.0,
#     primary_p_in_Pa=3.2e5,
#     primary_rh=1,
#     # coolant_fluid="Air",
#     coolant_fluid="MoistAir",
#     coolant_mdot_in_kg_s=0.13,
#     coolant_T_in_K=360,
#     coolant_p_in_Pa=0.64e5,
#     coolant_rh=1
# )

# # Calculate specific heat primary fluid
# specific_heat_primary = recuperator_ntu.calculate_specific_heat(fluid_type="primary")
# print(f"Primary Fluid Specific Heat Capacity: {specific_heat_primary:.2f} J/kgK")

# # Calculate specific heat coolant
# specific_heat_coolant = recuperator_ntu.calculate_specific_heat(fluid_type="coolant")
# print(f"Coolant Specific Heat Capacity: {specific_heat_coolant:.2f} J/kgK")

# # Calculate heatflux
# Q_dot = recuperator_ntu.calculate_heat_flux()
# print(f"Heat Transfer Rate: {Q_dot:.2f} kW")

# # Calculate primary fluid outlet temperature
# primary_T_out_K = recuperator_ntu.calculate_outlet_temperature(fluid_type="primary")
# print(f"Primary Fluid Outlet Temperature: {primary_T_out_K:.2f} K")

# # Calculate coolant outlet temperature
# coolant_T_out_K = recuperator_ntu.calculate_outlet_temperature(fluid_type="coolant")
# print(f"Coolant Outlet Temperature: {coolant_T_out_K:.2f} K")
