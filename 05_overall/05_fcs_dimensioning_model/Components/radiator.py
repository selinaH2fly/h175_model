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
        self.channel_thickness_m = params.channel_thickness_m
        self.density_dry_kg_m3 = params.density_dry_kg_m3
        self.density_wet_kg_m3 = params.density_wet_kg_m3
        self.inclination_pressure_loss_factor_ = params.inclination_pressure_loss_factor_ 
        self.inlet_losses_ = params.inlet_losses_
        self.variant = variant

        if self.variant == "Low dp - Large Size":
            self.cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK  = params.low_dp_large_size["cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK"]
            self.core_air_massflow_rate_per_area_kg_m2_s = params.low_dp_large_size["core_air_massflow_rate_per_area_kg_m2_s"]
            self.core_air_pressure_drop_coefficient_ = params.low_dp_large_size["core_air_pressure_drop_coefficient_"]
        elif self.variant == "Med dp - Med Size":
            self.cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK  = params.med_dp_med_size["cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK"]
            self.core_air_massflow_rate_per_area_kg_m2_s = params.med_dp_med_size["core_air_massflow_rate_per_area_kg_m2_s"]
            self.core_air_pressure_drop_coefficient_ = params.med_dp_med_size["core_air_pressure_drop_coefficient_"]
        elif self.variant == "High dp - Small Size":
            self.cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK  = params.high_dp_small_size["cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK"]
            self.core_air_massflow_rate_per_area_kg_m2_s = params.high_dp_small_size["core_air_massflow_rate_per_area_kg_m2_s"]
            self.core_air_pressure_drop_coefficient_ = params.high_dp_small_size["core_air_pressure_drop_coefficient_"]
        elif self.variant is None:
            # Do not consider radiator drag power in this case
            self.cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK  = None
            self.core_air_massflow_rate_per_area_kg_m2_s = None
            self.core_air_pressure_drop_coefficient_ = None
        else:
            raise ValueError("Invalid variant specified. Choose from 'Low dp - Large Size', 'Med dp - Med Size', 'High dp - Small Size', or None (for not considering radiator drag).")
        
        # Attribute Initialization
        self.coolant_flow_m3_s = None
        self.coolant_temperature_in_K = None
        self.thermal_power_W = None
        self.radiator_pressure_drop_Pa = None
        self.dry_mass_kg = None
        self.wet_mass_kg = None
        self.drag_power_W = None

        # # Set default for mass_by_power_kg_kW using Herve_Radiator_Model
        # if mass_by_power_kg_kW == "Herve_Radiator_Model":
        #     mass_by_power_kg_kW = params.mass_by_power_kg_kW #["Herve_Radiator_Model"]
        #     self.mass_by_power_kg_kW = mass_by_power_kg_kW
        
        # # Create an interpolation function using scipy's interp1d
        # self.interpolation_function = UnivariateSpline(
        #     self.mass_by_power_kg_kW["Herve_Radiator_Model"]["T_stack_out"],
        #     self.mass_by_power_kg_kW["Herve_Radiator_Model"]["mass_by_power"],
        #     s=0,  # Smooth factor; adjust to prevent overfitting
        #     ext=0  # Set external values to 0 for extrapolated values
        #     )
        
    def calculate_coolant_pressure_drop(self)->float:
        """
        Calculate the pressure drop across the radiator for a given coolant flow rate.
        The "model" is a simple quadratic relationship between pressure drop and coolant flow rate.

        :return: Pressure drop across the radiator in [Pa]
        """

        pressure_drop_coefficient = self.nominal_pressure_drop_Pa / (self.nominal_coolant_flow_m3_s**2)
        pressure_drop_Pa = pressure_drop_coefficient * self.coolant_flow_m3_s**2

        return pressure_drop_Pa
    
    # def get_mass_by_power(self):
            
    #         # Use the interpolation function to return the corresponding mass_by_power value
    #         mass_by_power_kg_kW = self.interpolation_function(self.coolant_temperature_in_K - 273.15)
    #         self.mass_by_power_kg_kW = mass_by_power_kg_kW
            
    #         return mass_by_power_kg_kW
        
    def calculate_mass(self, ambient_temperature_K)->dict:
        """
        Calculate the dry and wet mass of the flight radiator.
        Equations adapted from Herve's model: https://docs.google.com/spreadsheets/d/17LJNZH__YQKzQ3_33APjawxiFPR8DJ__S5yiMaK66-Q/edit?usp=sharing, retrived May 2025
        Comments after each equation refer to the corresponding cell in the original spreadsheet.

        :param ambient_temperature_K: Ambient temperature in [K]
        :return: A dictionary containing the dry and wet mass of the radiator in [kg]

        """

        core_massflow_rate_kg_s = self.calculate_core_massflow_rate(ambient_temperature_K) # H27
        core_face_area_m2 = self.calculate_core_face_area(core_massflow_rate_kg_s) # H28
        core_volume_m3 = self.channel_thickness_m * core_face_area_m2 # H37
        core_dry_mass_kg = core_volume_m3 * self.density_dry_kg_m3  # H39
        core_wet_mass_kg = core_volume_m3 * self.density_wet_kg_m3  # H40

        # Create a dictionary to hold the mass values
        mass_dict = {
            "core_dry_mass_kg": core_dry_mass_kg,
            "core_wet_mass_kg": core_wet_mass_kg
        }

        return mass_dict
    
    def calculate_drag_power(self, true_airspeed_m_s, ambient_temperature_K, air_density_kg_m3)->float:
        """
        Calculate the drag power of the flight radiator.
        Equations adapted from Herve's model: https://docs.google.com/spreadsheets/d/17LJNZH__YQKzQ3_33APjawxiFPR8DJ__S5yiMaK66-Q/edit?usp=sharing, retrived May 2025
        Comments after each equation refer to the corresponding cell in the original spreadsheet.

        :param true_airspeed_m_s: True airspeed in [m/s]
        :param ambient_temperature_K: Ambient temperature in [K]
        :param air_density_kg_m3: Ambient air density in [kg/m^3]
        :return: Drag power in [W]
        """
        
        # Do not consider radiator drag power in this case
        if self.variant is None:
            self.drag_power_W = 0.0
            return self.drag_power_W

        # Compute the cooling air core pressure drop
        core_massflow_rate_kg_s = self.calculate_core_massflow_rate(ambient_temperature_K) # H27
        core_face_area_m2 = self.calculate_core_face_area(core_massflow_rate_kg_s) # H28
        core_velocity_m_s = core_massflow_rate_kg_s / (core_face_area_m2 * air_density_kg_m3) # H32
        core_pressure_drop_Pa = self.core_air_pressure_drop_coefficient_ * self.inclination_pressure_loss_factor_\
            * air_density_kg_m3/2 * core_velocity_m_s**2 # H33
        
        # Compute the duct pressure drop (including inlet losses)
        duct_pressure_drop_Pa = self.inlet_losses_ * (0.5 * air_density_kg_m3 * true_airspeed_m_s**2)

        # Compute the total drag power
        self.drag_power_W  = (core_pressure_drop_Pa + duct_pressure_drop_Pa) * (core_face_area_m2 * core_velocity_m_s)

        return self.drag_power_W
    
    def calculate_core_face_area(self, core_massflow_rate_kg_s):
         
        # Calculate the core face area
        core_face_area_m2 = core_massflow_rate_kg_s / self.core_air_massflow_rate_per_area_kg_m2_s # H28

        return core_face_area_m2
    
    def calculate_core_massflow_rate(self, ambient_temperature_K):
        
        # Calculate the core mass flow rate
        core_massflow_rate_kg_s = self.thermal_power_W\
            /(self.cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK * (self.coolant_temperature_in_K - ambient_temperature_K))
        
        return core_massflow_rate_kg_s
    

# %% Example Usage:
# import sys
# import os
# sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/..")
# import matplotlib.pyplot as plt
# import parameters
# from basic_physics import convert, icao_atmosphere

# true_airspeed_kn = 80  # Example true airspeed in knots
# flight_level_100ft = 120  # Example flight level in 100 feet increments
# thermal_power_W = 280e3 # 240 kW radiator heat flux relates to 2x 140 kW FCM net power under optimized conditions

# ambient_temperature_K, ambient_pressure_Pa, ambient_density_kg_m3 = icao_atmosphere(flight_level_100ft=flight_level_100ft)

# _params_radiator = parameters.Radiator_Parameters()

# # Evaluation for different coolant temperatures and variants
# temp_coolant_stack_out_list_degC = [60, 70, 80, 90, 100, 110, 120]
# variants = ["Low dp - Large Size", "Med dp - Med Size", "High dp - Small Size"]

# # Initialize drag power plot
# plt.figure(figsize=(10, 6))
# plt.title('Radiator Drag Power vs. Coolant Temperature\n'
#           '(Scenario: {} kW heat flux, {} ktas, ISA at FL{})'.format(
#               thermal_power_W/1e3, true_airspeed_kn, flight_level_100ft))
# plt.xlabel('Coolant Temperature (°C)')
# plt.ylabel('Radiator Drag Power (kW)')
# plt.grid()
# plt.xticks(temp_coolant_stack_out_list_degC)
# plt.xlim(min(temp_coolant_stack_out_list_degC)-10, max(temp_coolant_stack_out_list_degC)+10)
# plt.ylim(0, 50)

# # Store the drag power figure reference
# drag_power_fig = plt.gcf()

# # Initialize mass plot
# plt.figure(figsize=(10, 6))
# plt.title('Radiator Mass vs. Coolant Temperature\n'
#           '(Scenario: {} kW heat flux, {} ktas, ISA at FL{})'.format(
#               thermal_power_W/1e3, true_airspeed_kn, flight_level_100ft))
# plt.xlabel('Coolant Temperature (°C)')
# plt.ylabel('Radiator Mass (kg)')
# plt.grid()
# plt.xticks(temp_coolant_stack_out_list_degC)
# plt.xlim(min(temp_coolant_stack_out_list_degC)-10, max(temp_coolant_stack_out_list_degC)+10)
# plt.ylim(0, 25)

# # Store the mass figure reference
# mass_fig = plt.gcf()


# # Define consistent colors for each variant
# variant_colors = {
#     "Low dp - Large Size": 'blue',
#     "Med dp - Med Size": 'green', 
#     "High dp - Small Size": 'red'
# }

# for variant in variants:
#     radiator = Radiator(params=_params_radiator, variant=variant)  # Reinitialize the radiator for each variant
#     radiator.thermal_power_W = thermal_power_W  # Set the thermal power for the radiator

#     radiator_drag_power_list_kW = []
#     radiator_dry_mass_list_kg = []
#     radiator_wet_mass_list_kg = []

#     for temp_coolant_stack_out_degC in temp_coolant_stack_out_list_degC:

#         # Set the coolant temperature in Kelvin
#         radiator.coolant_temperature_in_K = convert(temp_coolant_stack_out_degC, "degC", "K")

#         # Calculate radiator drag power and mass
#         radiator_drag_power_W = radiator.calculate_drag_power(true_airspeed_m_s=convert(true_airspeed_kn, 'kn', 'm_s'), ambient_temperature_K=ambient_temperature_K, air_density_kg_m3=ambient_density_kg_m3)
#         radiator_mass_dict = radiator.calculate_mass(ambient_temperature_K=ambient_temperature_K)

#         # Append the results to the respective lists
#         radiator_drag_power_list_kW.append(radiator_drag_power_W/1e3)
#         radiator_dry_mass_list_kg.append(radiator_mass_dict["core_dry_mass_kg"])
#         radiator_wet_mass_list_kg.append(radiator_mass_dict["core_wet_mass_kg"])

#     # Plot radiator drag power against coolant temperature with consistent colors
#     drag_power_fig.gca().plot(temp_coolant_stack_out_list_degC, radiator_drag_power_list_kW, 
#                               marker='o', color=variant_colors[variant], label=variant)
    
#     # Plot mass data with consistent colors - dry mass as solid line, wet mass as dashed
#     mass_fig.gca().plot(temp_coolant_stack_out_list_degC, radiator_dry_mass_list_kg, 
#                         marker='o', color=variant_colors[variant], linestyle='-', 
#                         label=f"{variant} (Dry)")
#     mass_fig.gca().plot(temp_coolant_stack_out_list_degC, radiator_wet_mass_list_kg, 
#                         marker='x', color=variant_colors[variant], linestyle='--', 
#                         label=f"{variant} (Wet)")

# # Add legends to both figures
# drag_power_fig.gca().legend(title='Radiator Variant (by Hervé)')
# mass_fig.gca().legend(title='Radiator Variant (by Hervé)')
# plt.show()