#import numpy as np
from scipy.interpolate import UnivariateSpline
import numpy as np

class Radiator:
    """
    A class to model a liquid/air radiator
    """

    def __init__(self, params, mass_by_power_kg_kW="Herve_Radiator_Model"):
        """
        Initialize the radiator with a given pressure drop and coolant flow rate.

        :param coolant_flow_m3_s: Coolant flow rate in [m3/s]
        :param nominal_pressure_drop_Pa: Nominal pressure drop across the radiator in [Pa]
        :param nominal_coolant_flow_m3_s: Coolant flow rate in [m3/s]
        """

        self.nominal_pressure_drop_Pa = params.nominal_pressure_drop_Pa
        self.nominal_coolant_flow_m3_s = params.nominal_coolant_flow_m3_s
        
        self.coolant_flow_m3_s = None
        self.coolant_temperature_in_K = None
        self.thermal_power_W = None
        self.radiator_pressure_drop_Pa = None
        self.mass_kg = None
        self.drag_power_W = None

        # Set default for mass_by_power_kg_kW using Herve_Radiator_Model
        if mass_by_power_kg_kW == "Herve_Radiator_Model":
            mass_by_power_kg_kW = params.mass_by_power_kg_kW#["Herve_Radiator_Model"]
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
    
    def get_mass_by_power(self, T_stack_out_degC):
            # Use the interpolation function to return the corresponding mass_by_power value
            mass_by_power_kg_kW = self.interpolation_function(T_stack_out_degC)
            self.mass_by_power_kg_kW = mass_by_power_kg_kW
            
            return mass_by_power_kg_kW
        
    def calculate_mass(self,T_stack_out_degC)->dict:
        """
        Calculate predicted mass of the radiator by utilizing the mass_by_power_kg_kW dict of the class and the thermal_power_W attribute.
        
        Returns:
        - result: A dictionary containing:
            - "mean": Radiator mass in kg based on the mean value of mass_by_power_kg_kW.
            

        """
        self.mass_by_power_kg_kW = self.get_mass_by_power(T_stack_out_degC)
        #print(self.thermal_power_W)
        radiator_mass_kg = self.mass_by_power_kg_kW * (self.thermal_power_W / 1000)
        return radiator_mass_kg
    
    def calculate_drag(self)->float:
        """
        Calculate the drag power of the flight radiator.
        Equations adapted from Herve's model: https://docs.google.com/spreadsheets/d/17LJNZH__YQKzQ3_33APjawxiFPR8DJ__S5yiMaK66-Q/edit?usp=sharing, retrived May 2025

        :param params_mission: Mission parameters
        :return: Drag power in [W]
        """

        # %% Constants and Params (for testing, only)

        # simple params_mission struct with required attributes
        class ParamsMission:
            pass
        params_mission = ParamsMission()
        params_mission.ambient_temperature_K = 20 + 273.15 # B3
        params_mission.true_airspeed_m_s = 42.6 #B5
        params_mission.air_density_kg_m3 = 1.145 #B7
        
        # Radiator parameters
        radiator_cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK = 0.637e3 # B35, "Low dP - Large Size" Radiator Option
        radiator_cooling_air_massflow_rate_per_area_kg_m2_s = 5.950 # B36, "Low dP - Large Size" Radiator Option 
        radiator_cooling_air_pressure_drop_coefficient_ = 18.12 # B37, "Low dP - Large Size" Radiator Option
        radiator_inclination_pressure_loss_factor_ = 1.02 # B32
        radiator_inclination_angle_rad = 60*np.pi/180 # B31
        inlet_area_duct_ratio_ = 0.6 # B17
        inlet_losses_ = 0.05 # B18

        # %% Drag Power Calculation

        cooling_air_massflow_rate_kg_s = self.thermal_power_W\
            /(radiator_cooling_power_per_massflow_rate_per_temperature_delta_Ws_kgK * (self.coolant_temperature_in_K - params_mission.ambient_temperature_K)) # H27
        cooling_air_face_area_m2 = cooling_air_massflow_rate_kg_s / radiator_cooling_air_massflow_rate_per_area_kg_m2_s # H28
        cooling_air_velocity_m_s = cooling_air_massflow_rate_kg_s / (cooling_air_face_area_m2 * params_mission.air_density_kg_m3) # H32

        inlet_velocity_m_s = cooling_air_velocity_m_s / np.cos(radiator_inclination_angle_rad) / inlet_area_duct_ratio_ # M44
        duct_velocity_m_s = cooling_air_velocity_m_s / np.cos(radiator_inclination_angle_rad) # M43

        radiator_duct_area_m2 = cooling_air_face_area_m2 * np.cos(radiator_inclination_angle_rad) # H43
        radiator_inlet_area_m2 = radiator_duct_area_m2 * inlet_area_duct_ratio_ #M39

        cooling_air_pressure_drop_Pa = radiator_cooling_air_pressure_drop_coefficient_ * radiator_inclination_pressure_loss_factor_\
            * params_mission.air_density_kg_m3/2 * cooling_air_velocity_m_s**2 # H33
        cooling_air_volume_flow_rate_m3_s = cooling_air_velocity_m_s * cooling_air_face_area_m2 # H42

        cooling_air_pressure_drop_power_W = cooling_air_pressure_drop_Pa * cooling_air_volume_flow_rate_m3_s # H48

        radiator_drag_force_N = (cooling_air_pressure_drop_power_W + 0.5*(inlet_losses_/2*params_mission.air_density_kg_m3*params_mission.true_airspeed_m_s**2)\
                                 *(radiator_inlet_area_m2*inlet_velocity_m_s + radiator_duct_area_m2*duct_velocity_m_s))/params_mission.true_airspeed_m_s # H45

        self.drag_power_W = radiator_drag_force_N * params_mission.true_airspeed_m_s
        # self.drag_coefficient_delta_ = radiator_drag_force_N /(0.5*params_mission.air_density_kg_m3*params_aircraft.reference_area_m2*params_mission.true_airspeed_m_s**2)

        return self.drag_power_W
    

# %% Example Usage:
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/..")
import parameters

_params_radiator = parameters.Radiator_Parameters()

radiator = Radiator(params=_params_radiator)
radiator.thermal_power_W = 394.8e3
radiator.coolant_temperature_in_K = 100 + 273.15

radiator_drag_power_W = radiator.calculate_drag()
print(f"Radiator drag power: {radiator_drag_power_W:.2f} W")
