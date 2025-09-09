"""
cathode_model_run.py

This file contains parameter classes for various components used in the cathode model, including:
- Input: Contains pressure and temperature values for different stages of the cathode system.
- CompressorParameters: Defines parameters for the compressor, including mass flow rate, efficiency and pressure.
- IntercoolerParameters: Defines  parameters for the intercooler, such as mass flow rate, fluid type, inlet/outlet temperatures.
- HumidifierParameters: Contains dry and wet mass flow rates, temperatures, pressures, and relative humidity values for the humidifier.
- TurbineParameters: Contains turbine parameters like mass flow rate, inlet temperature and efficiency.
- PhysicalParameters: Contains physical constants the specific gas constants for air and water vapor.
"""
import numpy as np
import CoolProp.CoolProp as CP
import pandas as pd
import os
from scipy.interpolate import interp1d

class Input:
    def __init__(self):
        # Stack current levels
        self.stack_current_levels = [
            1000,
            801.437507,
            767.583613,
            736.9219868,
            700.1275142,
            675.4180753,
            644.7571467,
            614.0568394,
            552.5846828,
            491.2344285,
            429.8004697,
            368.332833,
            306.9187134,
            245.4934657,
            184.015267,
            153.305518,
            122.6763855,
            91.97986533,
            61.28584385,
            36.68185855
        ]

        # Initialize data series
        self.pressures_bara = []
        self.temperatures_degC = []
        self.stoich_actual = []
        self.humidity_rh = []

        # Predefined values for Pressure before stack PTC8 and Pressure after stack PTC9 pressures
        ptc8_values = [
            2.77,
            2.58,
            2.49,
            2.40,
            2.30,
            2.21,
            2.10,
            2.00,
            1.81,
            1.63,
            1.48,
            1.35,
            1.26,
            1.18,
            1.10,
            1.07,
            1.04,
            1.02,
            1.01,
            1.00
        ]  # FL120

        ptc9_values = [
            1.844768363,
            1.881211683,
            1.803923656,
            1.716919603,
            1.635348995,
            1.537530051,
            1.420975157,
            1.318180593,
            1.123516072,
            0.966689678,
            0.84981217,
            0.760441197,
            0.752292398,
            0.770397037,
            0.79607948,
            0.80951014,
            0.821668704,
            0.839875836,
            0.869978976,
            0.893020628
        ]  # FL120

        ptc10_values = ptc9_values

        # Populate data dynamically for each stack current level
        for idx, current in enumerate(self.stack_current_levels):
            # Calculate and store pressures (bara) for each point
            ptc8 = ptc8_values[idx]
            ptc7= ptc8
            ptc5 = ptc8 + 0.022  # Pressure after filter
            ptc4 = ptc5 + 0.00004  # Pressure after intercooler, air-liquid
            ptc3 = ptc4 + 0.033  # Pressure after intercooler, air-air
            ptc2 = ptc3 + 0.0375  # Pressure after compressor

            self.pressures_bara.append({
                # "PTC1": 0.644,  # Ambient pressure for FL120
                # "PTC1": 0.743,  # Ambient pressure for FL80
                # "PTC1": 0.865,  # Ambient pressure for FL40
                "PTC1": 1.003,  # Ambient pressure for sea level
                "PTC2": ptc2,  # Pressure after compressor
                "PTC3": ptc3,  # Pressure after intercooler, air-air
                "PTC4": ptc4,  # Pressure after intercooler, air-liquid
                "PTC5": ptc5,  # Pressure after filter
                "PTC7": ptc7,  # Pressure after humidifier, dry
                "PTC8": ptc8_values[idx],  # Pressure before stack
                "PTC9": ptc9_values[idx],  # Pressure after stack
                "PTC10": ptc10_values[idx],  # Pressure after stack

                # "PTC14": 0.644, # Pressure after turbine exhaust FL120
                # "PTC14": 0.753,  # Pressure after turbine exhaust,FL80
                # "PTC14": 0.875,  # Pressure after turbine exhaust,FL40
                "PTC14": 1.013 # Pressure after turbine exhaust,sea level
            })

            ttc8_values = [
                92.38,
                94.11,
                91.28,
                90.62,
                90.58,
                89.74,
                89.87,
                89.30,
                89.07,
                88.95,
                88.39,
                88.21,
                87.66,
                87.19,
                86.83,
                86.42,
                85.96,
                82.46,
                82.25,
                81.78
            ]  # FL120

            ttc7_values = ttc8_values
            #
            ttc4_values = [
                84.38371406,
                87.69771994,
                85.14001829,
                84.7261474,
                84.98234552,
                84.33274706,
                84.71438689,
                84.39250184,
                84.64866201,
                85.02440275,
                84.9555203,
                85.26168328,
                85.20923274,
                85.22318433,
                85.35344129,
                85.19389992,
                84.9828304,
                81.72724414,
                81.757055,
                81.48315048
            ]  # FL120

            ttc5_values = ttc4_values
            #
            ttc9_values = [
                105.00,
                105.04,
                104.03,
                103.13,
                102.40,
                101.59,
                100.98,
                99.94,
                98.53,
                97.20,
                96.46,
                95.90,
                95.10,
                93.33,
                92.77,
                92.66,
                91.18,
                89.63,
                87.01,
                84.43
            ]  # FL120

            # ttc10_values = [60, 60, 60, 61, 61, 62, 61, 61, 60, 60, 60]  # FL120



            # Initialize data series for temperatures
            self.temperatures_degC = []

            # Populate temperature data dynamically for each stack current level
            for idx, current in enumerate(self.stack_current_levels):
                self.temperatures_degC.append({
                    # "TTC1": 26.23,  # Ambient temperature for FL120
                    # "TTC1": 34.15,  # Ambient temperature for FL80
                    # "TTC1":42.08,  # Ambient temperature for FL40
                    "TTC1": 50,  # Ambient temperature for sea level

                    "TTC4": ttc4_values[idx],  # Derived value
                    "TTC5": ttc5_values[idx],  # Fixed value
                    "TTC7": ttc7_values[idx],  # Derived value
                    "TTC8": ttc8_values[idx],  # Fixed value
                    "TTC9": ttc9_values[idx],  # Derived from the table
                    "TTC10": ttc9_values[idx]  # Derived from the table
                })
            # Predefined stoichiometry values based on stack current levels

            stoich_values = [
                1.4,
                1.3988585,
                1.4,
                1.4,
                1.4,
                1.4,
                1.4,
                1.4,
                1.4,
                1.4,
                1.4,
                1.4,
                1.4,
                1.4,
                1.4,
                1.39,
                1.42,
                1.6,
                1.78,
                2.05
            ]  # FL120

            # Initialize data series for stoichiometry
            self.stoich_actual = []

            # Populate stoichiometry data dynamically for each stack current level
            for idx, current in enumerate(self.stack_current_levels):
                self.stoich_actual.append({
                    "Stoich": stoich_values[idx]  # Match the stoichiometry value to the stack current level
                })

            # Predefined values for RH_out based on the relationships in the image

            rh8_values = [
                37.02919142,
                32.7,
                24.79277854,
                33.35202241,
                45.27842866,
                52.14572806,
                60.38385043,
                66.20638308,
                76.80737573,
                82.50816492,
                87.71385985,
                90.75500979,
                91.52677585,
                92.12469701,
                86.06362832,
                85.14460119,
                82.99061016,
                80.89243931,
                82.02785487,
                85.82374497
            ]  # FL120

            rh9_values = [
                90.00,
                90.00,
                90.00,
                90.00,
                90.00,
                90.00,
                90.00,
                90.00,
                90.00,
                90.00,
                90.00,
                90.00,
                90.00,
                90.00,
                90.00,
                90.00,
                90.00,
                90.00,
                90.00,
                90.00
            ]  # FL120

            # Initialize data series for humidity
            self.humidity_rh = []

            # Populate humidity data dynamically for each stack current level
            for idx, current in enumerate(self.stack_current_levels):
                self.humidity_rh.append({
                    "RH1": 30,  # Ambient RH_out
                    "RH8": rh8_values[idx],  # Adjusted based on current
                    "RH9": rh9_values[idx] , # RH_out after stack
                    "RH10": 99,
                    "RH11": 99,
                    "RH12": 99

                })

        # Convert pressures and temperatures into standard units
        self.pressures_Pa = [
            {
                key: self.convert_pressure(value)
                for key, value in pressures.items()
                if isinstance(value, (int, float))  # Ensure value is numeric
            }
            for pressures in self.pressures_bara
        ]

        self.temperatures_K = [
            {key: self.convert_temperature(value) for key, value in temperatures.items()}
            for temperatures in self.temperatures_degC
        ]

    @staticmethod
    def convert_pressure(pressure_bara):
        """Convert pressure from bar(a) to Pascals (Pa)."""
        if not isinstance(pressure_bara, (int, float)):
            raise TypeError(f"Invalid pressure value: {pressure_bara}. Expected a numeric type.")
        return pressure_bara * 1e5

    @staticmethod
    def convert_temperature(temp_degC):
        """Convert temperature from degrees Celsius to Kelvin."""
        return temp_degC + 273.15


class PhysicalParameters:
    def __init__(self):
        # Standard normal conditions (1.013 bar, 0°C)
        self.P_std = 101325  # Standard pressure in Pa (1.01325 bar)
        self.T_std = 273.15  # Standard temperature in K (0°C)

        # Hard-coded standard densities [kg/m³]
        self.density_hydrogen = 0.0899  # density hydrogen at normal conditions
        self.density_nitrogen = 1.2506  # density nitrogen at normal conditions
        self.density_oxygen = 1.429  # density oxygen at normal conditions
        self.density_air = 1.2  # density air at normal conditions

        # Molar masses [kg/mol]
        self.M_air = 0.02897  # Molar mass of air
        self.M_H2O = 0.018015  # Molar mass of H2O
        self.M_H2  = 0.002016  # Molar mass of H2
        self.M_N2  = 0.028014  # Molar mass of N2
        
        # Gas constants
        self.R = 8.314462618  # Universal gas constant [J/(mol·K)]
        self.R_air = 287.05  # Specific gas constant of air [J/(kg·K)]
        self.R_water_vapor = 461.52  # Specific gas constant of water vapor [J/(kg·K)]

        # Constants for water evaporation
        self.h_fg = 2.257e6  # Latent heat of vaporization of water (J/kg)
        self.T_evap = 127 + 273.15  # Evaporation temperature of water at 1 atm (K)


class AnodeParameters:
    def __init__(self, phys_params=None):
        # Anode stoichiometry parameters
        self.lambda_consumed = 1.0  # Anode stoichiometric ratio (-)
        self.lambda_supply= 1.05  # Anode stoichiometric ratio (-)
        self.lambda_stack_in = 1.5  # Anode stoichiometric ratio (-)

        # Hydrogen concentration parameters
        self.hydrogen_concentration_supply = 1  # Hydrogen mole fraction in anode feed (-)
        # self.hydrogen_concentration_supply= 0.999  # Hydrogen mole fraction in anode feed (-)

        # Humidity parameters
        self.RH_an = 0.5  # Anode relative humidity (-)

class ShutOffValveParameters:
    def __init__(self):
        self.kv_sov  = 0.9


##TODO It should be omitted
class Mass_Parameters:
    def __init__(self):
        # Mass estimates for fixed mass components
        self.masses_FCM_constants = {
            'Stack': {'Stack': 0, 'CVM': 0.5, 'SMI': 1.5, 'Hose clamps': 0.18, 'Screws': 0.09, 'HV+LV Cable': 1.20},
            'Cathode': {'Filter': 0.2, 'HFM': 0.1, 'Compressor': 0, 'Compressor inverter': 6.0, 'Intercooler': 1.0,
                        'Humidifier': 1.0,
                        'Valves': 1.5, 'Drain valve': 0.05, 'Water separator': 0.2,
                        'Cathode pressure control valve': 0.0,
                        'Sensors': 0.3, 'Silicon hoses': 0.5, 'Hose clamps': 0.12, 'Connectors': 0.8,
                        'Screws': 0.18,
                        'HV+LV Cable': 0.67, 'Turbine': 0.0},
            'Anode': {'Shut-Off valve': 0.2, 'Pressure control valve': 0.2, 'Water separator': 0,
                      'Particle filter': 0.2,
                      'Recirculation pump': 4.0, 'Drain valve': 0.2, 'Purge valve': 0.1, 'Sensors': 0.2,
                      'Anode piping': 0.5,
                      'Swagelok connector': 0.28, 'Screws': 0.09, 'HV+LV Cable': 0.34},
            'Thermal': {'Coolant pump': 3.0, 'TCV': 0.5, 'Particle filter': 0.1, 'Ionic exchanger': 1.0,
                        'Sensors': 0.2 + 0.20,
                        'Silicone hoses': 0.5 + 0.5, 'Hose clamps': 0.12 + 0.12, 'Connectors': 0.80 + 0.80,
                        'Screws': 0.09 + 0.09,
                        'HV+LV Cable': 0.34, 'Expansion tank': 0.20, 'Volume flow control valve': 0.5,
                        'Stack coolant': 0,
                        'Other coolant': 5.0},
            'Other': {'FCCU': 0.5, 'Electrical connectors': 0.4, 'HDPU': 5.0, 'Frame': 2.0, 'Connectors': 1.0,
                      'Screws': 0.27,
                      'HV+LV Cable': 0.0}
        }
        # Mass estimates for dependent mass components, change the values as needed
        self.masses_FCM_power_depended = {
            'Compressor': {"mean": 0.0, "sd": 0.0},
            'Recirculation_Pump': {"mean": 0.0, "sd": 0.0},
            'Turbine': {"mean": 0.0, "sd": 0.0},
        }

# # Instantiate the Input class
# inputs = Input()
#
# # Debug output to verify
# for idx, current in enumerate(inputs.stack_current_levels):
#     print(f"\nStack Current: {current} A")
#     print("Pressures (bara):", inputs.pressures_bara[idx])
#     print("Temperatures (°C):", inputs.temperatures_degC[idx])
#     print("Stoichiometry (g/s):", inputs.stoich_actual[idx])
#     print("Humidity (% RH_out):", inputs.humidity_rh[idx])
#     print("compressor efficiency:", inputs.compressor_efficiency[idx])
#     print("turbine efficiency:", inputs.turbine_efficiency[idx])

