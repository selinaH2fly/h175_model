import numpy as np
import CoolProp.HumidAirProp as HAP
import CoolProp as CP
from scipy.interpolate import interp1d

from cathode_model_run import PhysicalParameters, AirFilterParameters


class FuelCellAirFilter:
    def __init__(self, air_mass_flow_kg_s, temperature_in_K, temperature_out_K,
                 pressure_in_Pa, pressure_out_Pa, relative_humidity, filter_type):
        """
        Initialize the air filter with input air flow conditions.

        :param air_mass_flow_kg_s: Total air mass flow rate in kg/s
        :param temperature_in_K: Temperature in Kelvin
        :param pressure_in_Pa: Pressure in Pascals
        :param relative_humidity: Relative humidity (0 to 1 scale)
        :param filter_type: Type of air filter ('airfilter_small' or 'airfilter_large') - required
        """
        self.air_mass_flow_kg_s = air_mass_flow_kg_s
        self.temperature_in_K = temperature_in_K
        self.temperature_out_K = temperature_out_K
        self.pressure_in_Pa = pressure_in_Pa
        self.pressure_out_Pa = pressure_out_Pa
        self.relative_humidity = relative_humidity
        self.parameters = AirFilterParameters(filter_type)  # Initialize with specified filter type

        # Physical constants
        params_physics = PhysicalParameters()
        self.R_Air = params_physics.R_air
        self.R_Vap = params_physics.R_water_vapor
        self.P_std = params_physics.P_std
        self.T_std = params_physics.T_std
        self.M_air = params_physics.M_air
        self.R = params_physics.R

    def calculate_density(self, pressure, temperature):
        """
        Calculate the density of humid air given temperature, pressure, and relative humidity.

        :param pressure: Mean pressure in Pascals
        :param temperature: Mean temperature in Kelvin
        :return: Density of humid air in kg/m³
        """
        # Constants
        R_air = 287.06  # J/(kg·K), specific gas constant for dry air
        R_vapor = 461.52  # J/(kg·K), specific gas constant for water vapor

        # Calculate saturation vapor pressure (using Antoine equation approximation for water vapor)
        A, B, C = 8.07131, 1730.63, 233.426  # Antoine constants for water (temperature in Celsius)
        temperature_C = temperature - 273.15  # Convert temperature to Celsius
        P_sat_Pa = 10 ** (A - (B / (temperature_C + C))) * 133.322  # Convert mmHg to Pa

        # Partial pressures of dry air and water vapor
        P_v = self.relative_humidity * P_sat_Pa  # Partial pressure of water vapor
        P_d = pressure - P_v  # Partial pressure of dry air

        # Calculate density of humid air
        density_humid_air = (P_d / (R_air * temperature)) + (P_v / (R_vapor * temperature))

        return density_humid_air

    from scipy.interpolate import interp1d

    def get_pressure_drop(self):
        """
        Convert mass flow to volumetric flow rate in thousands of liters per minute,
        and interpolate the pressure drop from the provided map (in Pascals), using mean pressure.

        :return: Pressure drop in Pa
        """
        # Calculate the mean pressure and mean temperature
        mean_pressure = (self.pressure_in_Pa + self.pressure_out_Pa) / 2
        mean_temperature = (self.temperature_in_K + self.temperature_out_K) / 2

        # Calculate the density based on the mean pressure and mean temperature
        air_density_kg_m3 = self.calculate_density(mean_pressure, mean_temperature)

        # Convert mass flow from kg/s to m³/min using updated density, then to thousand l/min
        volume_flow_thousand_l_min = (self.air_mass_flow_kg_s / air_density_kg_m3) * 60

        # Create an interpolator with extrapolation
        interpolator = interp1d(
            self.parameters.mass_flow_map_lpm,
            self.parameters.pressure_loss_map_pa,
            fill_value="extrapolate",
            bounds_error=False
        )

        # Interpolate or extrapolate pressure drop in Pa
        pressure_drop_Pa = interpolator(volume_flow_thousand_l_min)

        return pressure_drop_Pa


# #
# # Example usage of FuelCellAirFilter class
#
# # Define example input parameters
# example_air_mass_flow_kg_s = 156.48/1000     # Air mass flow in kg/s
# example_temperature_in_K = 273+59.61        # Air temperature in Kelvin
# example_pressure_in_Pa = 134000          # Air pressure in Pascals
# example_relative_humidity = 3/100        # Relative humidity (0.9 represents 90%)
#
# # Initialize the FuelCellAirFilter instance
# air_filter = FuelCellAirFilter(
#     air_mass_flow_kg_s=example_air_mass_flow_kg_s,
#     temperature_in_K=example_temperature_in_K,
#     temperature_out_K=273+75,
#     pressure_in_Pa=example_pressure_in_Pa,
#     pressure_out_Pa=110000+534,
#     relative_humidity=example_relative_humidity
# )
#
# # Calculate the pressure drop across the air filter
# primary_pressure_drop = air_filter.get_pressure_drop()
# print(f"Calculated Pressure Drop: {primary_pressure_drop:.2f} Pa")
#
# # # Calculate the density of humid air using two methods
# # density = air_filter.calculate_density()
# # check_density = air_filter.calculate_density()
# #
# # # # Display the results
# # print(f"Density of humid air (calculated): {density:.3f} kg/m³")
