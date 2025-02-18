import CoolProp.CoolProp as CP
from CoolProp.HumidAirProp import HAPropsSI

class HeatExchanger:
    """
    A class to model the basic physics of a heat exchanger. 
    This class will later be used as a superclass for multiple heat exchanger types.
    """
    
    def __init__(self, efficiency = 1.0, 
                 primary_fluid = "Air", primary_mdot_in_kg_s = 0, primary_T_in_K = 293.15, primary_T_out_K = 293.15, primary_p_in_Pa = 101325,
                 primary_nominal_pressure_drop_Pa = 0.04*1e5, primary_nominal_flow_rate_kg_s = 0.130, primary_rh = 0.5,
                 coolant_fluid = "Water", coolant_mdot_in_kg_s = 0, coolant_T_in_K = 0, coolant_p_in_Pa = 101325,
                 coolant_nominal_pressure_drop_Pa = 0.04*1e5, coolant_nominal_flow_rate_kg_s = 0.130, coolant_rh = 0.5,
                 ALLOWED_FLUIDS = ['Water', 'Air', 'MEG', 'H2', 'MoistAir']):
        
        self.efficiency = efficiency #TODO use it or kill it

        # primary fluid or working fluid
        self.primary_fluid = primary_fluid
        self.primary_mdot_in_kg_s = primary_mdot_in_kg_s
        self.primary_T_in_K = primary_T_in_K
        self.primary_T_out_K = primary_T_out_K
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

        # Check the entered *_fluid strings to match the predefined Fluids for Heat Exchangers
        self.ALLOWED_FLUIDS = ALLOWED_FLUIDS
        for fluid in [primary_fluid, coolant_fluid]:
            if fluid not in ALLOWED_FLUIDS:
                raise ValueError(f"Fluid '{fluid}' is not allowed. Choose from: {', '.join(ALLOWED_FLUIDS)}.")

        # Check if relative humidity value is specified when specifying moist air as either primary fluid or coolant
        if (primary_fluid == "MoistAir" and primary_rh == None) or (coolant_fluid == "MoistAir" and coolant_rh == None):
            raise ValueError(f"Specify a relative humidity value when specifying moist air as a fluid.")
    
    def calculate_specific_heat(self, T_in_K, p_in_Pa, fluid, relative_humidity=None) -> float:
        """
        Calculate the specific heat capacity of a fluid at a given temperature using CoolProp.
        
        Args:
            T_in_K: float of Temperature in Kelvin.
            p_in_Pa: float of Pressure in Pascals.
            relative_humidity: float of Relative Humidity
            fluid: String of a CP fluid type.
            
        Returns:
            Specific heat capacity (J/kg.K)
        """

        specific_heat_capacity_J_kgK = CP.PropsSI('C', 'T', T_in_K, 'P', p_in_Pa, fluid) if fluid != 'MoistAir' \
            else HAPropsSI("Cha", "T", T_in_K, "P", p_in_Pa, "RH", relative_humidity)
        
        return specific_heat_capacity_J_kgK

    def calculate_heat_flux(self, fluid_type="primary") -> float:
        """
        Calculate the heat flux (Qdot) for the specified fluid (primary or coolant).
        
        Args:
            fluid_type: Either "primary" or "coolant" to specify which fluid to calculate for.
            
        Returns:
            Qdot in W.
        """
        if fluid_type == "primary":
            c_p = self.calculate_specific_heat(self.primary_T_in_K, self.primary_p_in_Pa, self.primary_fluid, relative_humidity=self.primary_rh)
            Qdot_W = c_p * self.primary_mdot_in_kg_s * (self.primary_T_in_K - self.primary_T_out_K)
        elif fluid_type == "coolant":
            c_p = self.calculate_specific_heat(self.coolant_T_in_K, self.coolant_p_in_Pa, self.coolant_fluid, relative_humidity=self.coolant_rh)
            Qdot_W = c_p * self.coolant_mdot_in_kg_s * (self.coolant_T_out_K - self.coolant_T_in_K)
        else:
            raise ValueError("Invalid fluid_type. Choose either 'primary' or 'coolant'.")
        
        return Qdot_W


    def calculate_primary_T_out(self) -> float:
        """
        Calculate the increase in primary fuid temperature depending on the primary/coolant input temperatures.
        This equation was provided by Chris Burger.
        """
        
        primary_T_out_K = self.primary_T_in_K - self.efficiency * (self.primary_T_in_K - self.coolant_T_in_K)
        self.primary_T_out_K = primary_T_out_K
        return primary_T_out_K
        
    def calculate_coolant_T_out(self) -> float:
        """
        Calculate the increase in coolant temperature depending on the heat flux from the primary fluid.
        This is only valid if we assume that all of the heat is transferred perfectly into the coolant.
        """
        c_p_coolant = self.calculate_specific_heat(self.coolant_T_in_K, self.coolant_p_in_Pa, self.coolant_fluid, relative_humidity=self.coolant_rh)
        Q_dot_primary = self.calculate_heat_flux("primary")
        coolant_T_out_K = self.coolant_T_in_K + (Q_dot_primary / (c_p_coolant * self.coolant_mdot_in_kg_s))
        self.coolant_T_out_K = coolant_T_out_K
        return coolant_T_out_K
                   
class Intercooler(HeatExchanger):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    #We know: T_in , T_out, mdot, primary
 
class Radiatior(HeatExchanger):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        #For the moment the Radiator is not needed as a component its Qdot will be calculated 
  
class Recuperator(HeatExchanger):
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
            self.primary_p_out_Pa = self.primary_p_in_Pa + self.calculate_pressure_drop("primary")
            pressure_out_Pa = self.primary_p_out_Pa
        elif fluid_type == "coolant":
            self.coolant_p_out_Pa = self.coolant_p_in_Pa + self.calculate_pressure_drop("coolant")
            pressure_out_Pa = self.primary_p_out_Pa
        else:
            raise ValueError("Invalid fluid_type. Choose either 'primary' or 'coolant'.")
        return pressure_out_Pa

class Evaporator(HeatExchanger):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    #OVERWRITE: due to mean cp value we need to overwrite this function
    def calculate_specific_heat(self, fluid: str, T1: float = None, T2: float = None, P: float = None, step: float = 1) -> float:
        """
        Calculates the mean specific heat capacity (Cp) of a fluid over a temperature range 
        using Euler's forward integration.

        Parameters:
        - fluid: str : Name of the fluid (e.g., 'H2')
        - T1: float : Starting temperature in Kelvin
        - T2: float : Ending temperature in Kelvin
        - P: float : Pressure in Pa
        - step: float : Temperature step size in Kelvin (default: 0.1 K)
        
        Returns:
        - mean_cp: float : Mean specific heat capacity in J/kg·K over the temperature range
        """
        
        # Use instance attributes if parameters are not provided
        if T1 is None:
            T1 = self.primary_T_in_K
        if T2 is None:
            T2 = self.primary_T_out_K
        if P is None:
            P = self.primary_p_in_Pa
    
        # Ensure T1 is less than T2
        if T1 >= T2:
            raise ValueError("calculate_cp_of_T_range(): Starting temperature T1 must be less than ending temperature T2.")
        
        # Initialize variables
        total_cp = 0.0
        temp = T1
        count = 0
        # Perform Euler's forward integration over the temperature range
        while temp + step < T2:
            
            # Calculate Cp at the current temperature and pressure using CoolProp
            cp = CP.PropsSI('C', 'T', temp, 'P', P, fluid)
            
            # Add current cp to the total sum
            total_cp += cp
            
            # Increment the temperature by the step size
            temp += step
            count += 1
        # Final step: ensure we reach exactly T2
        # Calculate Cp at T2
        cp = CP.PropsSI('C', 'T', T2, 'P', P, fluid)
        total_cp += cp
        count += 1
        
        # Calculate the mean Cp by dividing the total Cp by the number of steps
        mean_cp = total_cp / count
        
        return mean_cp

    #OVERWRITE: due to mean cp value we need to overwrite this function
    def calculate_heat_flux(self, fluid_type="primary", mean_cp_H2 = None, evaporation_enthalpy_J_kg=446000) -> float:
        """
        Calculate the heat flux (Qdot) for the specified fluid (primary or coolant).
        
        Args:
            fluid_type: Either "primary" or "coolant" to specify which fluid to calculate for.
            
        Returns:
            Qdot in W.
        """
        
        if fluid_type == "primary":
            c_p = mean_cp_H2
            #Due to Phase change from liquid to gass the Qdot has a additional term (Verdapfungsenthalpie)
            Qdot_W = c_p * self.primary_mdot_in_kg_s * (self.primary_T_in_K - self.primary_T_out_K) + self.primary_mdot_in_kg_s * evaporation_enthalpy_J_kg
        elif fluid_type == "coolant":
            c_p = self.calculate_specific_heat(self.coolant_T_in_K, self.coolant_p_in_Pa, self.coolant_fluid)
            Qdot_W = c_p * self.coolant_mdot_in_kg_s * (self.coolant_T_out_K - self.coolant_T_in_K)
        else:
            raise ValueError("Invalid fluid_type. Choose either 'primary' or 'coolant'.")
        
        return Qdot_W
    #We know: T_Tank, T_out, massflow , primary
    
# %% Example usage of the code:

# # Create an instance of Intercooler
# intercooler = Intercooler(
#     efficiency=0.3,
#     primary_fluid="Air",
#     coolant_fluid="Air",
#     # coolant_fluid="MoistAir",
#     primary_mdot_in_kg_s=0.13,
#     primary_T_in_K=472.0,
#     primary_T_out_K=429.0,
#     primary_p_in_Pa=3e5,
#     coolant_mdot_in_kg_s=0.13,
#     coolant_T_in_K=341.0,
#     # coolant_rh=0.5
# )

# # Calculate specific heats
# specific_heat_primary = intercooler.calculate_specific_heat(intercooler.primary_T_in_K,intercooler.primary_p_in_Pa,intercooler.primary_fluid)
# print(f"Primary Fluid Specific Heat Capacity: {specific_heat_primary:.2f} J/kgK")
# # specific_heat_coolant = intercooler.calculate_specific_heat(intercooler.coolant_T_in_K,intercooler.coolant_p_in_Pa,intercooler.coolant_fluid, relative_humidity=intercooler.coolant_rh)
# specific_heat_coolant = intercooler.calculate_specific_heat(intercooler.coolant_T_in_K,intercooler.coolant_p_in_Pa,intercooler.coolant_fluid)

# print(f"Coolant Specific Heat Capacity: {specific_heat_coolant:.2f} J/kgK")

# # Calculate heatflux from primary
# Q_dot_primary = intercooler.calculate_heat_flux("primary")
# print(f"Heat Transfer Rate (Qdot) from Primary Fluid: {Q_dot_primary:.2f} kW")

# # Calculate  coolant outlet temperature
# intercooler.coolant_T_out_K = intercooler.calculate_coolant_T_out()
# print(f"Coolant Outlet Temperature: {intercooler.coolant_T_out_K:.2f} K")

# # Calculate heatflux to coolant (check)
# Q_dot_coolant = intercooler.calculate_heat_flux("coolant")
# print(f"Heat Transfer Rate (Qdot) to Coolant: {Q_dot_coolant:.2f} kW")


