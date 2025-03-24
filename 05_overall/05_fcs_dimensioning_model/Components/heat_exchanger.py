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



    def calculate_recuperator_water_evaporation_new(self):
        # Physical constants
        latent_heat_vaporization_j_per_kg = physical_params.h_fg  # latent heat of vaporization (J/kg)

        # Initial conditions from the system
        initial_temperature_k = self.coolant_T_in_K  # starting temperature of the mixture (K)
        initial_liquid_water_mass_flow_rate_kg_per_s = self.water_mass_flow_kg_s  # liquid water mass flow rate (kg/s)
        air_mass_flow_rate_kg_per_s = self.coolant_mdot_in_kg_s  # air mass flow rate (kg/s)
        total_pressure_pa = self.coolant_p_in_Pa  # total pressure (Pa)
        relative_humidity_fraction = self.coolant_rh  # relative humidity (fraction, e.g., 0.99)

        ##ToDO add water vapor to CP calculation method then remove these code snippet
        # Heat capacity functions (simplified)
        def cp_air(T):
            return 1005 + (T - 300) * 0.1  # J/(kg·K)

        def cp_water_vapor(T):
            return 1865 + (T - 300) * 0.3  # J/(kg·K)

        def cp_liquid_water():
            return 4186  # J/(kg·K)

        # Validate relative humidity
        if relative_humidity_fraction < 0 or relative_humidity_fraction > 1:
            raise ValueError(
                f"Invalid relative humidity: {relative_humidity_fraction * 100:.2f}%. RH must be between 0% and 100%.")

        # Calculate initial saturation and partial vapor pressure (Pa)
        current_saturation_pressure_pa = basic_physics.calculate_saturation_pressure_antoine(initial_temperature_k)
        current_partial_vapor_pressure_pa = basic_physics.calculate_partial_vapor_pressure(
            relative_humidity_fraction, initial_temperature_k)

        # Calculate initial humidity ratio
        initial_humidity_ratio_kg_vapor_per_kg_dry_air = basic_physics.calculate_humidity_ratio(total_pressure_pa,
                                                                                                relative_humidity_fraction,
                                                                                                initial_temperature_k)

        # Initial mass flow rate of water vapor
        initial_water_vapor_mass_flow_rate_kg_per_s = air_mass_flow_rate_kg_per_s * initial_humidity_ratio_kg_vapor_per_kg_dry_air

        # Total heat available to be added (W)
        total_heat_added_w = self.calculate_heat_flux_NTU()
        print(f"total heat transferred from primary: {total_heat_added_w:.2f} W")

        # Heat addition and energy balance
        final_temperature_k = initial_temperature_k
        temperature_increment_k = 0.1  # Small temperature increment for iterative calculation
        remaining_heat_w = total_heat_added_w

        # Track total sensible and latent heat used
        total_sensible_heat_used_w = 0
        total_latent_heat_used_w = 0

        # Calculate boiling temperature at current pressure
        boiling_temperature_k = basic_physics.boiling_temperature(total_pressure_pa)

        # First phase: heat the mixture to boiling temperature (if not already there)
        if final_temperature_k < boiling_temperature_k and remaining_heat_w > 0:
            # Calculate heat capacity of the mixture (air + liquid water + water vapor)
            heat_capacity_mixture = (air_mass_flow_rate_kg_per_s * cp_air(final_temperature_k) +
                                     initial_liquid_water_mass_flow_rate_kg_per_s * cp_liquid_water() +
                                     initial_water_vapor_mass_flow_rate_kg_per_s * cp_water_vapor(final_temperature_k))

            # Heat required to reach boiling temperature
            heat_to_boiling_w = heat_capacity_mixture * (boiling_temperature_k - final_temperature_k)
            print(f"Heat required to reach boiling: {heat_to_boiling_w:.2f} W")

            if heat_to_boiling_w <= remaining_heat_w:
                # We have enough heat to reach boiling temperature
                total_sensible_heat_used_w += heat_to_boiling_w
                remaining_heat_w -= heat_to_boiling_w
                print(f"remaining heat after reaching boiling point: {remaining_heat_w:.2f} W")

                final_temperature_k = boiling_temperature_k
                # Update saturation pressure at new temperature
                current_saturation_pressure_pa = basic_physics.calculate_saturation_pressure_antoine(
                    final_temperature_k)
            else:
                # Not enough heat to reach boiling - use all remaining heat
                temperature_increase = remaining_heat_w / heat_capacity_mixture
                final_temperature_k += temperature_increase
                total_sensible_heat_used_w += remaining_heat_w
                remaining_heat_w = 0
                # Update saturation pressure at new temperature
                current_saturation_pressure_pa = basic_physics.calculate_saturation_pressure_antoine(
                    final_temperature_k)

        # Second phase: evaporation at constant boiling temperature (only if Pvapor < Psat)
        if (final_temperature_k >= boiling_temperature_k and
                remaining_heat_w > 0 and
                initial_liquid_water_mass_flow_rate_kg_per_s > 0):

            # Update current partial vapor pressure based on current humidity ratio
            current_partial_vapor_pressure_pa = (initial_humidity_ratio_kg_vapor_per_kg_dry_air * total_pressure_pa) / (
                    0.622 + initial_humidity_ratio_kg_vapor_per_kg_dry_air)

            # Only evaporate if there's room for more vapor (Pvapor < Psat)
            if current_partial_vapor_pressure_pa < current_saturation_pressure_pa:
                # Calculate maximum possible evaporation based on pressure difference
                max_evaporation_pressure_based = ((current_saturation_pressure_pa - current_partial_vapor_pressure_pa) /
                                                  total_pressure_pa * air_mass_flow_rate_kg_per_s)

                # Calculate maximum possible evaporation based on available heat
                max_evaporation_heat_based = remaining_heat_w / latent_heat_vaporization_j_per_kg

                # Calculate maximum possible evaporation based on available liquid water
                max_evaporation_water_based = initial_liquid_water_mass_flow_rate_kg_per_s

                # Actual evaporation is the minimum of these three limits
                actual_evaporation_kg_per_s = min(max_evaporation_pressure_based,
                                                  max_evaporation_heat_based,
                                                  max_evaporation_water_based)

                # Update values
                latent_heat_w = actual_evaporation_kg_per_s * latent_heat_vaporization_j_per_kg
                remaining_heat_w -= latent_heat_w
                total_latent_heat_used_w += latent_heat_w

                initial_liquid_water_mass_flow_rate_kg_per_s -= actual_evaporation_kg_per_s
                initial_water_vapor_mass_flow_rate_kg_per_s += actual_evaporation_kg_per_s
                initial_humidity_ratio_kg_vapor_per_kg_dry_air = initial_water_vapor_mass_flow_rate_kg_per_s / air_mass_flow_rate_kg_per_s

                # Update partial vapor pressure after evaporation
                current_partial_vapor_pressure_pa = (
                                                                initial_humidity_ratio_kg_vapor_per_kg_dry_air * total_pressure_pa) / (
                                                            0.622 + initial_humidity_ratio_kg_vapor_per_kg_dry_air)

        # Third phase: if all water is evaporated or air is saturated, heat the air/vapor mixture
        if remaining_heat_w > 0:
            # Ensure we have current pressure values
            if 'current_partial_vapor_pressure_pa' not in locals():
                current_partial_vapor_pressure_pa = (
                                                                initial_humidity_ratio_kg_vapor_per_kg_dry_air * total_pressure_pa) / (
                                                            0.622 + initial_humidity_ratio_kg_vapor_per_kg_dry_air)
            if 'current_saturation_pressure_pa' not in locals():
                current_saturation_pressure_pa = basic_physics.calculate_saturation_pressure_antoine(
                    final_temperature_k)

            # Check if we should heat the mixture (no liquid left or saturated)
            if (initial_liquid_water_mass_flow_rate_kg_per_s <= 0 or
                    current_partial_vapor_pressure_pa >= current_saturation_pressure_pa):
                # Calculate heat capacity of the remaining air/vapor mixture
                heat_capacity_mixture = (
                            air_mass_flow_rate_kg_per_s * self.calculate_specific_heat(fluid_type="primary") +
                            initial_water_vapor_mass_flow_rate_kg_per_s * self.calculate_specific_heat(
                        fluid_type="coolant"))

                # Calculate temperature increase possible with remaining heat
                temperature_increase = remaining_heat_w / heat_capacity_mixture
                final_temperature_k += temperature_increase
                total_sensible_heat_used_w += remaining_heat_w
                remaining_heat_w = 0

        # Calculate final mass flow rate of moist air
        final_moist_air_mass_flow_rate_kg_per_s = air_mass_flow_rate_kg_per_s + initial_water_vapor_mass_flow_rate_kg_per_s

        # Check if all Q_primary is spent
        total_heat_used_w = total_sensible_heat_used_w + total_latent_heat_used_w
        heat_discrepancy_w = total_heat_added_w - total_heat_used_w

        if abs(heat_discrepancy_w) > 1e-6:  # Allow for small numerical errors
            raise ValueError(
                f"Heat balance discrepancy: {heat_discrepancy_w:.6f} W. Total heat added: {total_heat_added_w:.6f} W, Total heat used: {total_heat_used_w:.6f} W.")

        # Return results as a dictionary
        return {
            "coolant_T_out_K": final_temperature_k,
            "Final Humidity Ratio (kg_vapor/kg_dry_air)": initial_humidity_ratio_kg_vapor_per_kg_dry_air,
            "liquid_water_remaining_kg_s": initial_liquid_water_mass_flow_rate_kg_per_s,
            "water_vapor_mdot_kg_s": initial_water_vapor_mass_flow_rate_kg_per_s,
            "coolant_out_mdot_kg_s": final_moist_air_mass_flow_rate_kg_per_s,
            "total_sensible_heat_used_w": total_sensible_heat_used_w,
            "total_latent_heat_used_w": total_latent_heat_used_w,
            "total_heat_added_w": total_heat_added_w,
            "boiling_temperature_reached_K": boiling_temperature_k if final_temperature_k >= boiling_temperature_k else None,
            "is_saturated": current_partial_vapor_pressure_pa >= current_saturation_pressure_pa,
            "final_partial_vapor_pressure_Pa": current_partial_vapor_pressure_pa,
            "final_saturation_pressure_Pa": current_saturation_pressure_pa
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
