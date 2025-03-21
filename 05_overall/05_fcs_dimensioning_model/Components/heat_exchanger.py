import CoolProp.CoolProp as CP
from scipy.interpolate import interp1d
import cathode_model_run as cmr
from CoolProp.HumidAirProp import HAPropsSI
from cathode_model_run import PhysicalParameters  # Import the PhysicalParameters class
import basic_physics

# Create an instance of PhysicalParameters
physical_params = PhysicalParameters()

class HeatExchanger:
    """
    A class to model the basic physics of a heat exchanger.
    This class will later be used as a superclass for multiple heat exchanger types.
    """

    def __init__(self, efficiency=1.0, effectiveness=1.0,
                 primary_fluid="Air", primary_mdot_in_kg_s=0, primary_T_in_K=293.15, primary_T_out_K=293.15,
                 primary_p_in_Pa=101325, primary_p_out_Pa=101325,
                 primary_nominal_pressure_drop_Pa=0.04 * 1e5, primary_nominal_flow_rate_kg_s=0.130, primary_rh=0.5,
                 coolant_fluid="Water", coolant_mdot_in_kg_s=140/1000, coolant_T_in_K=290, coolant_p_in_Pa=101325,
                 coolant_nominal_pressure_drop_Pa=0.04 * 1e5, coolant_nominal_flow_rate_kg_s=0.130, coolant_rh=0.99,water_mass_flow_kg_s=0,
                 ALLOWED_FLUIDS=['Water', 'Air', 'MEG', 'H2', 'INCOMP::MEG-50%', 'MoistAir']):

        self.effectiveness = effectiveness
        self.efficiency = efficiency  # Fixed duplicate assignment

        # Primary fluid or working fluid
        self.primary_fluid = primary_fluid
        self.primary_mdot_in_kg_s = primary_mdot_in_kg_s
        self.primary_Temperature_in_K = primary_T_in_K
        self.primary_Temperature_out_K = primary_T_out_K
        self.primary_pressure_in_Pa = primary_p_in_Pa
        self.primary_pressure_out_Pa = primary_p_out_Pa
        self.primary_nominal_pressure_drop_Pa = primary_nominal_pressure_drop_Pa
        self.primary_nominal_flow_rate_kg_s = primary_nominal_flow_rate_kg_s
        self.primary_rh = primary_rh

        # Coolant fluid
        self.coolant_fluid = coolant_fluid
        self.coolant_mdot_in_kg_s = coolant_mdot_in_kg_s
        self.water_mass_flow_kg_s = water_mass_flow_kg_s
        self.coolant_T_in_K = coolant_T_in_K
        self.coolant_T_out_K = None  # To be calculated
        self.coolant_p_in_Pa = coolant_p_in_Pa
        self.coolant_p_out_Pa = None  # To be calculated
        self.coolant_nominal_pressure_drop_Pa = coolant_nominal_pressure_drop_Pa
        self.coolant_nominal_flow_rate_kg_s = coolant_nominal_flow_rate_kg_s
        self.coolant_rh = coolant_rh

        self.heat_flux_W = None
        self.primary_specific_heat_capacity_J_kgK = None
        self.coolant_specific_heat_capacity_J_kgK = None

        # Check the entered *_fluid strings to match the predefined fluids for heat exchangers
        self.ALLOWED_FLUIDS = ALLOWED_FLUIDS
        for fluid in [primary_fluid, coolant_fluid]:
            if fluid not in ALLOWED_FLUIDS:
                raise ValueError(f"Fluid '{fluid}' is not allowed. Choose from: {', '.join(ALLOWED_FLUIDS)}.")

        # Check if relative humidity value is specified when using moist air
        if (primary_fluid == "MoistAir" and primary_rh is None) or (coolant_fluid == "MoistAir" and coolant_rh is None):
            raise ValueError("Relative humidity must be specified when using 'MoistAir' as a fluid.")

    def calculate_specific_heat(self, fluid_type="primary") -> float:
        """
        Calculate the specific heat capacity of a fluid at a given temperature using CoolProp.

        Args:
            fluid_type: Either "primary" or "coolant" to specify which fluid to calculate for.

        Returns:
            Specific heat capacity in J/(kg·K).
        """
        if fluid_type == "primary":
            if self.primary_fluid != 'MoistAir':
                specific_heat_capacity_J_kgK = CP.PropsSI('C', 'T', self.primary_Temperature_in_K, 'P', self.primary_pressure_in_Pa,
                                                          self.primary_fluid)
            else:
                specific_heat_capacity_J_kgK = HAPropsSI("Cha", "T", self.primary_Temperature_in_K, "P", self.primary_pressure_in_Pa,
                                                         "RH", self.primary_rh)
            self.primary_specific_heat_capacity_J_kgK = specific_heat_capacity_J_kgK
        elif fluid_type == "coolant":
            if self.coolant_fluid != 'MoistAir':
                specific_heat_capacity_J_kgK = CP.PropsSI('C', 'T', self.coolant_T_in_K, 'P', self.coolant_p_in_Pa,
                                                          self.coolant_fluid)
            else:
                specific_heat_capacity_J_kgK = HAPropsSI("Cha", "T", self.coolant_T_in_K, "P", self.coolant_p_in_Pa,
                                                         "RH", self.coolant_rh)
            self.coolant_specific_heat_capacity_J_kgK = specific_heat_capacity_J_kgK
        else:
            raise ValueError("Invalid fluid_type. Choose either 'primary' or 'coolant'.")

        return specific_heat_capacity_J_kgK

    def cp_water_coolprop(self):
        """
        Calculate the specific heat capacity (Cp) of liquid water using CoolProp.
        T_K: Temperature in Kelvin (K)
        P_Pa: Pressure in Pascals (Pa)
        Returns: Cp in kJ/kg·K
        """
        # Get Cp using CoolProp
        Cp = CP.PropsSI('C', 'T', self.coolant_T_in_K, 'P',self.coolant_p_in_Pa, 'Water')
        return Cp

    def calculate_heat_flux_NTU(self) -> float:

        minimum_heat_capacity_rate_W_K = min(
            self.primary_mdot_in_kg_s * self.calculate_specific_heat(fluid_type="primary"),
            self.coolant_mdot_in_kg_s * self.calculate_specific_heat(fluid_type="coolant"))


        maximum_heat_flux_W = minimum_heat_capacity_rate_W_K * (self.primary_Temperature_in_K  - self.coolant_T_in_K)

        heat_flux_W = maximum_heat_flux_W * self.effectiveness
        self.heat_flux_W = heat_flux_W

        return heat_flux_W

    def calculate_heat_flux(self, fluid_type="primary") -> float:
        """
        Calculate the heat flux (Qdot) for the specified fluid (primary or coolant).

        Args:
            fluid_type: Either "primary" or "coolant" to specify which fluid to calculate for.

        Returns:
            Qdot in W.
        """
        if fluid_type == "primary":
            c_p = self.calculate_specific_heat("primary")
            Qdot_W = c_p * self.primary_mdot_in_kg_s * (self.primary_Temperature_in_K - self.primary_Temperature_out_K)
            self.heat_flux_W = Qdot_W
        elif fluid_type == "coolant":
            c_p = self.calculate_specific_heat("coolant")
            # Calculate coolant outlet temperature based on heat balance
            if self.heat_flux_W is not None:
                self.coolant_T_out_K = self.coolant_T_in_K + (self.heat_flux_W / (c_p * self.coolant_mdot_in_kg_s))
            Qdot_W = c_p * self.coolant_mdot_in_kg_s * (self.coolant_T_out_K - self.coolant_T_in_K)
        else:
            raise ValueError("Invalid fluid_type. Choose either 'primary' or 'coolant'.")

        return Qdot_W

    def calculate_recuperator_water_evaporation(self):
        """
        Simulate the water evaporation process in the recuperator, accounting for:
        - Sensible heat to raise liquid water temperature to boiling point.
        - Latent heat of vaporization to convert liquid water to vapor.
        Updates the outlet temperature and mass flow rate of the coolant.
        Includes debug prints for heat-related calculations.
        """
        # Access the constants
        h_fg = physical_params.h_fg  # Latent heat of vaporization of water (J/kg)
        T_evap = physical_params.T_evap  # Evaporation temperature of water at 1 atm (K)
        R_vapor = physical_params.R_water_vapor  # Specific gas constant for water vapor (J/kg·K)

        # Get specific heat capacities using existing methods
        Cp_water = self.cp_water_coolprop()  # Specific heat capacity of liquid water (J/kg·K)
        Cp_air = self.calculate_specific_heat(fluid_type="coolant")  # Specific heat capacity of moist air (J/kg·K)

        # Total heat to be transferred
        Q_primary = 27000#self.calculate_heat_flux_NTU()
        print(f"Total heat to be transferred (Q_primary): {Q_primary:.2f} W")

        # Initialize variables
        T_current = self.coolant_T_in_K  # Current temperature (K)
        water_mass_current = self.water_mass_flow_kg_s  # Current liquid water mass flow rate (kg/s)
        coolant_mdot_current = self.coolant_mdot_in_kg_s  # Current coolant mass flow rate (kg/s)
        delta_Q = 100  # Heat increment per step (W)
        Q_transferred_total = 0  # Track total heat transferred (W)

        # Step-by-step heat transfer loop
        while Q_primary > 1e-3:  # Continue until all heat is applied
            # Transfer a small amount of heat to the air first
            Q_transferred = min(delta_Q, Q_primary)
            Q_primary -= Q_transferred
            Q_transferred_total += Q_transferred  # Accumulate total heat transferred
            print(f"\nStep: Transferred {Q_transferred:.2f} W (Remaining Q_primary: {Q_primary:.2f} W)")

            # Update air temperature
            delta_T_air = Q_transferred / (coolant_mdot_current * Cp_air)
            T_current += delta_T_air
            print(f"Air temperature updated to {T_current:.2f} K (ΔT: {delta_T_air:.2f} K)")

            # Calculate new saturation pressure
            P_sat = basic_physics.calculate_saturation_pressure_antoine(T_current)
            print(f"Saturation pressure (P_sat): {P_sat:.2f} Pa")
            print(f"RH (fraction): {self.coolant_rh:.2f}")

            # Calculate current water vapor pressure in the air
            if self.coolant_rh < 0 or self.coolant_rh > 1:
                raise ValueError(
                    f"Invalid relative humidity: {self.coolant_rh * 100:.2f}%. RH must be between 0% and 100%.")

            # Calculate partial vapor pressure using RH as a fraction
            P_vapor = basic_physics.calculate_partial_vapor_pressure(self.coolant_rh, T_current)
            print(f"Water vapor pressure (P_vapor): {P_vapor:.2f} Pa")

            # Check if liquid water exists
            if water_mass_current > 0:
                print(f"Liquid water available: {water_mass_current:.6f} kg/s")

                # Calculate sensible heat required to raise liquid water to boiling point
                Q_sensible = water_mass_current * Cp_water * (T_evap - T_current)
                print(f"Sensible heat required to reach boiling point: {Q_sensible:.2f} W")

                if Q_transferred >= Q_sensible:
                    # Deduct sensible heat from transferred heat
                    Q_transferred -= Q_sensible
                    T_current = T_evap  # Liquid water reaches boiling point
                    print(
                        f"Sensible heat applied. Liquid water now at boiling point ({T_evap:.2f} K). Remaining Q_transferred: {Q_transferred:.2f} W")

                    # Calculate latent heat required for evaporation
                    Q_latent = water_mass_current * h_fg
                    print(f"Latent heat required for evaporation: {Q_latent:.2f} W")

                    if Q_transferred >= Q_latent:
                        # Deduct latent heat from transferred heat
                        Q_transferred -= Q_latent

                        # Evaporate all liquid water
                        evaporated_mass = water_mass_current
                        water_mass_current = 0  # No liquid water remaining
                        coolant_mdot_current += evaporated_mass  # Add vapor to coolant

                        # Update water vapor pressure
                        P_vapor += evaporated_mass * R_vapor * T_current
                        print(
                            f"Latent heat applied. All liquid water evaporated. Remaining Q_transferred: {Q_transferred:.2f} W")
                    else:
                        # Partial evaporation
                        evaporated_mass = Q_transferred / h_fg
                        water_mass_current -= evaporated_mass
                        coolant_mdot_current += evaporated_mass

                        # Update water vapor pressure
                        P_vapor += evaporated_mass * R_vapor * T_current
                        Q_transferred = 0  # All heat used for evaporation
                        print(
                            f"Partial evaporation. Evaporated mass: {evaporated_mass:.6f} kg/s. Remaining liquid water: {water_mass_current:.6f} kg/s")
                else:
                    # Heat is insufficient to reach boiling point
                    delta_T_water = Q_transferred / (water_mass_current * Cp_water)
                    T_current += delta_T_water
                    Q_transferred = 0  # All heat used for sensible heating
                    print(
                        f"Insufficient heat to reach boiling point. Liquid water temperature increased to {T_current:.2f} K (ΔT: {delta_T_water:.2f} K)")

            # Recalculate relative humidity
            if P_sat == 0:
                raise ValueError("Saturation pressure (P_sat) is zero. Check temperature input.")
            self.coolant_rh = (P_vapor / P_sat)  # Update RH as a fraction
            print(f"Relative humidity updated to {self.coolant_rh * 100:.2f}%")  # Display RH as a percentage

        # Calculate coolant mass flow difference
        coolant_mass_flow_difference = coolant_mdot_current - self.coolant_mdot_in_kg_s

        # Print final results
        print("\nFinal Results:")
        print(f"Liquid water remaining: {water_mass_current:.6f} kg/s")
        print(f"Coolant mass flow difference: {coolant_mass_flow_difference:.6f} kg/s")
        print(f"Coolant Outlet Temperature: {T_current - 273.15:.2f} °C")  # Convert K to °C
        print(f"Coolant Outlet Mass Flow Rate: {coolant_mdot_current * 1000:.4f} g/s")  # Convert kg/s to g/s

        # Final state
        return {
            "coolant_T_out_K": T_current,  # Outlet temperature of coolant (K)
            "coolant_out_mdot_kg_s": coolant_mdot_current  # Outlet mass flow rate of coolant (kg/s)
        }

    def calculate_coolant_T_in(self):
        """
        Calculate the coolant temperature (Tcool) based on the inlet temperature (Tin),
        outlet temperature (Tout), and heat exchanger effectiveness.

        Returns:
            float: Calculated coolant temperature (Tcool) in K.
        """
        coolant_T_in_K = self.primary_Temperature_in_K - (self.primary_Temperature_in_K - self.primary_Temperature_out_K) / self.effectiveness
        return coolant_T_in_K

    def calculate_primary_T_out(self) -> float:
        """
        Calculate the increase in primary fluid temperature depending on the primary/coolant input temperatures.
        This equation was provided by Chris Burger.
        """
        primary_T_out_K = self.primary_Temperature_in_K - self.effectiveness * (self.primary_Temperature_in_K - self.coolant_T_in_K)
        self.primary_Temperature_out_K = primary_T_out_K
        return primary_T_out_K

    def calculate_coolant_T_out(self) -> float:
        """
        Calculate the increase in coolant temperature depending on the heat flux from the primary fluid.
        This is only valid if we assume that all of the heat is transferred perfectly into the coolant.
        """
        c_p_coolant = self.calculate_specific_heat("coolant")
        Q_dot_primary = self.heat_flux_W  # Use the already calculated heat flux
        coolant_T_out_K = self.coolant_T_in_K + (Q_dot_primary / (c_p_coolant * self.coolant_mdot_in_kg_s))
        self.coolant_T_out_K = coolant_T_out_K
        return coolant_T_out_K

    def calculate_coolant_T_out_with_efficiency(self) -> float:

        coolant_T_out_K = self.coolant_T_in_K + (
                self.efficiency * self.primary_mdot_in_kg_s * (
                self.primary_Temperature_in_K - self.primary_Temperature_out_K) / self.coolant_mdot_in_kg_s
        )


        return coolant_T_out_K

class Intercooler(HeatExchanger):
    def __init__(self, intercooler_type="air_liquid", **kwargs):
        super().__init__(**kwargs)

        self.intercooler_type = intercooler_type
        intercooler_params = cmr.IntercoolerParameters()

        # Only load the required pressure drop map based on intercooler_type
        if self.intercooler_type == "air_liquid":
            self.pressure_drop_map = intercooler_params.pressure_drop_map_air_liquid
        elif self.intercooler_type == "air_air":
            self.pressure_drop_map_hot = intercooler_params.pressure_drop_map_air_air_hot
            self.pressure_drop_map_cold = intercooler_params.pressure_drop_map_air_air_cold
        else:
            raise ValueError("Invalid intercooler type. Choose 'air_liquid' or 'air_air'.")


    def calculate_density(self, temperature_K, pressure_Pa):
        """
        Calculate the density of air based on the ideal gas law.
        Args:
            temperature_K (float): Temperature in Kelvin
            pressure_Pa (float): Pressure in Pascal
        Returns:
            float: Density in kg/m³
        """
        R_specific_air = 287.06  # Specific gas constant for dry air in J/(kg·K)
        density = pressure_Pa / (R_specific_air * temperature_K)
        return density

    def calculate_mechanical_power(self, temperature_K, pressure_Pa, side="hot"):
        """
        Calculate the mechanical power required to overcome the pressure drop in the intercooler.

        Args:
            temperature_K (float): Temperature in Kelvin
            pressure_Pa (float): Pressure in Pascal
            side (str): "hot" or "cold" for air-air intercooler; ignored for air-liquid intercooler.

        Returns:
            float: Mechanical power required in Watts
        """
        # Get the pressure drop in Pa
        if self.intercooler_type == "air_liquid":
            pressure_drop_pa = self.get_interpolated_pressure_drop(temperature_K, pressure_Pa)
        elif self.intercooler_type == "air_air":
            pressure_drop_pa = self.get_interpolated_pressure_drop(temperature_K, pressure_Pa, side)
        else:
            raise ValueError("Invalid intercooler type. Choose 'air_liquid' or 'air_air'.")

        # Calculate the density of the fluid
        density = self.calculate_density(temperature_K, pressure_Pa)

        # Calculate the mechanical power required
        mechanical_power = self.primary_mdot_in_kg_s * (pressure_drop_pa / density)

        return mechanical_power

    def get_interpolated_pressure_drop(self, temperature_K, pressure_Pa, side="hot"):
        """
        Interpolate the pressure drop based on primary mass flow rate (kg/s) using the pressure drop map.
        Converts the interpolated pressure drop from bar to Pa.

        Args:
            temperature_K (float): Temperature in Kelvin
            pressure_Pa (float): Pressure in Pascal
            side (str): "hot" or "cold" for air-air intercooler; ignored for air-liquid intercooler.

        Returns:
            float: Interpolated pressure drop in Pa
        """
        # Calculate density using temperature and pressure
        density = self.calculate_density(temperature_K, pressure_Pa)

        # Convert mass flow rate (kg/s) to volume flow rate (m³/s)
        primary_volume_flow_m3_s = self.primary_mdot_in_kg_s / density

        # Initialize volume flows and pressure drops
        volume_flows = []
        pressure_drops_bar = []

        # Determine the appropriate pressure drop map
        if self.intercooler_type == "air_liquid":
            volume_flows = list(self.pressure_drop_map.keys())
            pressure_drops_bar = list(self.pressure_drop_map.values())
        elif self.intercooler_type == "air_air":
            if side == "hot":
                volume_flows = list(self.pressure_drop_map_hot.keys())
                pressure_drops_bar = list(self.pressure_drop_map_hot.values())
            elif side == "cold":
                volume_flows = list(self.pressure_drop_map_cold.keys())
                pressure_drops_bar = list(self.pressure_drop_map_cold.values())
            else:
                raise ValueError("For air-air intercooler, specify 'side' as 'hot' or 'cold'.")

        # Create an interpolation function for volume flow rate (m³/s) to pressure drop (bar)
        interpolator = interp1d(volume_flows, pressure_drops_bar, fill_value="extrapolate")

        # Calculate the interpolated pressure drop in bar
        pressure_drop_bar = interpolator(primary_volume_flow_m3_s)

        # Convert pressure drop from bar to Pa
        pressure_drop_pa = pressure_drop_bar * 100000  # 1 bar = 100,000 Pa

        return pressure_drop_pa


class Radiatior(HeatExchanger):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        #For the moment the Radiator is not needed as a component its Qdot will be calculated 
        
class Evaporator(HeatExchanger):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    #OVERWRITE: due to mean cp value we need to overwrite this function
    def calculate_specific_heat(self, fluid: str, T1: float = None, T2: float = None, P: float = None, step: float = 0.1) -> float:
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
            T1 = self.primary_Temperature_in_K
        if T2 is None:
            T2 = self.primary_Temperature_out_K
        if P is None:
            P = self.primary_pressure_in_Pa
    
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
            Qdot_W = c_p * self.primary_mdot_in_kg_s * (self.primary_Temperature_in_K - self.primary_Temperature_out_K) + self.primary_mdot_in_kg_s * evaporation_enthalpy_J_kg
        elif fluid_type == "coolant":
            c_p = self.calculate_specific_heat(self.coolant_T_in_K, self.coolant_p_in_Pa, self.coolant_fluid)
            Qdot_W = c_p * self.coolant_mdot_in_kg_s * (self.coolant_T_out_K - self.coolant_T_in_K)
        else:
            raise ValueError("Invalid fluid_type. Choose either 'primary' or 'coolant'.")
        
        return Qdot_W
    #We know: T_Tank, T_out, massflow , primary
#
# # Create an instance of Intercooler for air-liquid
# intercooler_air_liquid = Intercooler(
#     intercooler_type="air_liquid",
#     effectiveness=0.75,
#     primary_fluid="Air",
#     coolant_fluid="Air",
#     primary_mdot_in_kg_s=156.48/1000,
#     primary_T_in_K=250+273,
#     primary_T_out_K = 75+273,
#     primary_pressure_in_Pa=305000,
#     primary_pressure_out_Pa=301000
# )
#
# # Calculate specific heat capacities
# primary_cp = intercooler_air_liquid.calculate_specific_heat("primary")
# coolant_cp = intercooler_air_liquid.calculate_specific_heat("coolant")
#
# # Calculate heat flux
# primary_heat_flux = intercooler_air_liquid.calculate_heat_flux("primary")
# coolant_heat_flux = intercooler_air_liquid.calculate_heat_flux("coolant")
#
# print(f"Primary Heat Flux: {primary_heat_flux} W")
# print(f"Coolant Heat Flux: {coolant_heat_flux} W")
#
#
#
