import numpy as np
from scipy.interpolate import UnivariateSpline

class Radiator:
    """
    A class to model a liquid/air radiator
    """

    def __init__(self, params, variant=None, mass_by_power_kg_kW="Herve_Radiator_Model"):
        """
        Initialize the radiator with a given pressure drop and coolant flow rate.

        :param coolant_flow_m3_s: Coolant flow rate in [m3/s]
        :param nominal_pressure_drop_Pa: Nominal pressure drop across the radiator in [Pa]
        :param nominal_coolant_flow_m3_s: Coolant flow rate in [m3/s]
        """

        # Parameter assignment
        self.nominal_pressure_drop_Pa = params.nominal_pressure_drop_Pa
        self.nominal_coolant_flow_m3_s = params.nominal_coolant_flow_m3_s
        self.inclination_pressure_loss_factor_ = params.inclination_pressure_loss_factor_ 
        self.inclination_angle_rad = params.inclination_angle_rad
        self.inlet_area_duct_ratio_ = params.inlet_area_duct_ratio_
        self.inlet_losses_ = params.inlet_losses_
        self.variant = variant

        if self.variant == "Low dp - Large Size":
            self.cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK  = params.low_dp_large_size["cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK"]
            self.cooling_air_massflow_rate_per_area_kg_m2_s = params.low_dp_large_size["cooling_air_massflow_rate_per_area_kg_m2_s"]
            self.cooling_air_pressure_drop_coefficient_ = params.low_dp_large_size["cooling_air_pressure_drop_coefficient_"]
        elif self.variant == "Med dp - Med Size":
            self.cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK  = params.med_dp_med_size["cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK"]
            self.cooling_air_massflow_rate_per_area_kg_m2_s = params.med_dp_med_size["cooling_air_massflow_rate_per_area_kg_m2_s"]
            self.cooling_air_pressure_drop_coefficient_ = params.med_dp_med_size["cooling_air_pressure_drop_coefficient_"]
        elif self.variant == "High dp - Small Size":
            self.cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK  = params.high_dp_small_size["cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK"]
            self.cooling_air_massflow_rate_per_area_kg_m2_s = params.high_dp_small_size["cooling_air_massflow_rate_per_area_kg_m2_s"]
            self.cooling_air_pressure_drop_coefficient_ = params.high_dp_small_size["cooling_air_pressure_drop_coefficient_"]
        elif self.variant is None:
            # Do not consider radiator drag power in this case
            self.cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK  = None
            self.cooling_air_massflow_rate_per_area_kg_m2_s = None
            self.cooling_air_pressure_drop_coefficient_ = None
        else:
            raise ValueError("Invalid variant specified. Choose from 'Low dp - Large Size', 'Med dp - Med Size', 'High dp - Small Size', or None (for not considering radiator drag).")
        
        # Attribute Initialization
        self.coolant_flow_m3_s = None
        self.coolant_temperature_in_K = None
        self.thermal_power_W = None
        self.radiator_pressure_drop_Pa = None
        self.mass_kg = None
        self.drag_power_W = None

        # Set default for mass_by_power_kg_kW using Herve_Radiator_Model
        if mass_by_power_kg_kW == "Herve_Radiator_Model":
            mass_by_power_kg_kW = params.mass_by_power_kg_kW #["Herve_Radiator_Model"]
            self.mass_by_power_kg_kW = mass_by_power_kg_kW
        
        # Create an interpolation function using scipy's interp1d
        self.interpolation_function = UnivariateSpline(
            self.mass_by_power_kg_kW["Herve_Radiator_Model"]["T_stack_out"],
            self.mass_by_power_kg_kW["Herve_Radiator_Model"]["mass_by_power"],
            s=0,  # Smooth factor; adjust to prevent overfitting
            ext=0  # Set external values to 0 for extrapolated values
            )
        
    def calculate_coolant_pressure_drop(self)->float:
        """
        Calculate the pressure drop across the radiator for a given coolant flow rate.
        The "model" is a simple quadratic relationship between pressure drop and coolant flow rate.

        :return: Pressure drop across the radiator in [Pa]
        """

        pressure_drop_coefficient = self.nominal_pressure_drop_Pa / (self.nominal_coolant_flow_m3_s**2)
        pressure_drop_Pa = pressure_drop_coefficient * self.coolant_flow_m3_s**2

        return pressure_drop_Pa
    
    def get_mass_by_power(self):
            
            # Use the interpolation function to return the corresponding mass_by_power value
            mass_by_power_kg_kW = self.interpolation_function(self.coolant_temperature_in_K - 273.15)
            self.mass_by_power_kg_kW = mass_by_power_kg_kW
            
            return mass_by_power_kg_kW
        
    def calculate_mass(self)->dict:
        """
        Calculate predicted mass of the radiator by utilizing the mass_by_power_kg_kW dict of the class and the thermal_power_W attribute.
        
        Returns:
        - result: A dictionary containing:
            - "mean": Radiator mass in kg based on the mean value of mass_by_power_kg_kW.
            
        """

        self.mass_by_power_kg_kW = self.get_mass_by_power()
        self.mass_kg = self.mass_by_power_kg_kW * (self.thermal_power_W / 1000)

        return self.mass_kg
    
    def calculate_drag_power(self, true_airspeed_m_s, ambient_temperature_K, air_density_kg_m3)->float:
        """
        Calculate the drag power of the flight radiator.
        Equations adapted from Herve's model: https://docs.google.com/spreadsheets/d/17LJNZH__YQKzQ3_33APjawxiFPR8DJ__S5yiMaK66-Q/edit?usp=sharing, retrived May 2025

        :param params_mission: Mission parameters
        :return: Drag power in [W]
        """
        
        # %% Drag Power Calculation
        ''' comments refer to cells in the original spreadsheet'''

        if self.variant is None:
            # Do not consider radiator drag power in this case
            self.drag_power_W = 0.0
            return self.drag_power_W

        cooling_air_massflow_rate_kg_s = self.thermal_power_W\
            /(self.cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK * (self.coolant_temperature_in_K - ambient_temperature_K)) # H27
        cooling_air_face_area_m2 = cooling_air_massflow_rate_kg_s / self.cooling_air_massflow_rate_per_area_kg_m2_s # H28
        cooling_air_velocity_m_s = cooling_air_massflow_rate_kg_s / (cooling_air_face_area_m2 * air_density_kg_m3) # H32

        inlet_velocity_m_s = cooling_air_velocity_m_s / np.cos(self.inclination_angle_rad) / self.inlet_area_duct_ratio_ # M44
        duct_velocity_m_s = cooling_air_velocity_m_s / np.cos(self.inclination_angle_rad) # M43

        radiator_duct_area_m2 = cooling_air_face_area_m2 * np.cos(self.inclination_angle_rad) # H43
        radiator_inlet_area_m2 = radiator_duct_area_m2 * self.inlet_area_duct_ratio_ #M39

        cooling_air_pressure_drop_Pa = self.cooling_air_pressure_drop_coefficient_ * self.inclination_pressure_loss_factor_\
            * air_density_kg_m3/2 * cooling_air_velocity_m_s**2 # H33
        cooling_air_volume_flow_rate_m3_s = cooling_air_velocity_m_s * cooling_air_face_area_m2 # H42

        cooling_air_pressure_drop_power_W = cooling_air_pressure_drop_Pa * cooling_air_volume_flow_rate_m3_s # H48

        radiator_drag_force_N = (cooling_air_pressure_drop_power_W + 0.5*(self.inlet_losses_/2*air_density_kg_m3*true_airspeed_m_s**2)\
                                 *(radiator_inlet_area_m2*inlet_velocity_m_s + radiator_duct_area_m2*duct_velocity_m_s))/true_airspeed_m_s # H45

        self.drag_power_W = radiator_drag_force_N * true_airspeed_m_s
        # self.drag_coefficient_delta_ = radiator_drag_force_N /(0.5*params_mission.air_density_kg_m3*params_aircraft.reference_area_m2*params_mission.true_airspeed_m_s**2)

        return self.drag_power_W
    

# %% Example Usage:
# import sys
# import os
# sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/..")
# import matplotlib.pyplot as plt
# import parameters
# from basic_physics import convert, icao_atmosphere

# true_airspeed_kn = 80  # Example true airspeed in knots
# flight_level_100ft = 120  # Example flight level in 100 feet increments
# thermal_power_W = 240e3 # 240 kW radiator heat flux relates to 2x 140 kW FCM net power under optimized conditions

# ambient_temperature_K, ambient_pressure_Pa, ambient_density_kg_m3 = icao_atmosphere(flight_level_100ft=flight_level_100ft)

# _params_radiator = parameters.Radiator_Parameters()

# # Evaluation for different coolant temperatures and variants
# temp_coolant_stack_out_list_degC = [60, 70, 80, 90, 100, 110, 120]
# variants = ["Low dp - Large Size", "Med dp - Med Size", "High dp - Small Size"]

# # Initialize plot
# plt.figure(figsize=(10, 6))
# plt.title('Radiator Drag Power vs. Coolant Temperature\n'
#           '(Scenario: {} kW heat flux, {} ktas, ISA at FL{})'.format(
#               thermal_power_W/1e3, true_airspeed_kn, flight_level_100ft))
# plt.xlabel('Coolant Temperature (°C)')
# plt.ylabel('Radiator Drag Power (kW)')
# plt.grid()
# plt.xticks(temp_coolant_stack_out_list_degC)
# plt.xlim(min(temp_coolant_stack_out_list_degC)-10, max(temp_coolant_stack_out_list_degC)+10)

# for variant in variants:
#     radiator = Radiator(params=_params_radiator, variant=variant)  # Reinitialize the radiator for each variant
#     radiator.thermal_power_W = thermal_power_W  # Set the thermal power for the radiator

#     radiator_drag_power_list_kW = []
#     for temp_coolant_stack_out_degC in temp_coolant_stack_out_list_degC:
#         radiator.coolant_temperature_in_K = convert(temp_coolant_stack_out_degC, "degC", "K")
#         radiator_drag_power_W = radiator.calculate_drag_power(true_airspeed_m_s=convert(true_airspeed_kn, 'kn', 'm_s'), ambient_temperature_K=ambient_temperature_K, air_density_kg_m3=ambient_density_kg_m3)
#         radiator_drag_power_list_kW.append(radiator_drag_power_W/1e3)

#     # Plot radiator drag power against coolant temperature
#     plt.plot(temp_coolant_stack_out_list_degC, radiator_drag_power_list_kW, marker='o', label=variant)

# legend = plt.legend(title='Radiator Variant (by Hervé)')
# plt.show()