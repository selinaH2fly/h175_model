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
        # self.stack_current_levels = [
        #     801.27, 767.5, 736.8, 699.96, 675.4, 644.7, 614.0,
        #     552.6, 491.2, 429.8, 368.4, 307.0, 245.6, 184.2,
        #     153.5, 122.8, 92.1, 61.4, 36.84
        # ]

        self.stack_current_levels = [38.68,66.75,99.37,131.24,200.25,269.83,342.76,460.06,504.86,558.84,629.32] #FL120
        # self.stack_current_levels = [46.86, 65.36, 97.83, 129.49, 199.01, 270.33, 343.56, 419.99, 460.52, 503.70, 554.38, 619.02] #FL100
        # self.stack_current_levels = [35.02, 64.05, 95.48, 127.57, 197.24, 270.61, 344.5, 421.28, 461.79, 504.61, 522.43, 613.43]#FL80
        # self.stack_current_levels = [31.01, 60.64, 91.63, 123.5, 193.34, 268.98, 345.39, 424.23, 464.93, 507.75, 553.83, 609.88]#FL40
        # self.stack_current_levels = [28.99, 57.82, 88.15, 120.08, 189.59, 264.82, 343.84, 426.86, 467.74, 510.67, 556.87, 610.51]#FL0

        # Initialize data series
        self.pressures_bara = []
        self.temperatures_degC = []
        self.stoich_actual = []
        self.humidity_rh = []

        # Predefined values for Pressure before stack PTC8 and Pressure after stack PTC9 pressures
        ptc8_values = [
            2.8, 2.7, 2.6, 2.5, 2.4, 2.28, 2.17, 1.96, 1.77, 1.61,
            1.46, 1.35, 1.25, 1.18, 1.15, 1.12, 1.11, 1.1, 1.09
        ]

        ptc8_values = [1.11, 1.1, 1.16, 1.16, 1.28, 1.78, 2.02, 2.73, 2.73, 2.72, 2.7]  # FL120
        # ptc8_values = [2.87, 1.11, 1.16, 1.16, 1.27, 1.76, 2.03, 2.69, 2.73, 2.78, 2.77, 2.76]  # FL100
        # ptc8_values = [1.1, 1.11, 1.15, 1.16, 1.25, 1.68, 1.95, 2.69, 2.8, 2.79, 2.79, 2.78]  # FL80
        # ptc8_values = [1.08, 1.12, 1.15, 1.16, 1.23, 1.59, 1.9, 2.69, 2.72, 2.79, 2.79, 2.78]  # FL40
        # ptc8_values = [1.12, 1.12, 1.15, 1.16, 1.31, 1.53, 1.81, 2.69, 2.71, 2.8, 2.79, 2.78]  # FL0
        #
        # ptc9_values = [
        #     2.344, 2.254, 2.16, 2.037607042, 1.936599254, 1.820617468, 1.712148715,
        #     1.513979927, 1.335987498, 1.201223258, 1.077829581, 1.017183221,
        #     0.979058218, 0.97401314, 0.976624817, 0.972713382, 0.986377501,
        #     1.001386049, 1.013183435
        # ]

        ptc9_values = [1.1, 1.08, 1.13, 1.1, 1.18, 1.66, 1.9, 2.61, 2.6, 2.57, 2.53]  # FL120
        # ptc9_values = [2.84, 1.09, 1.12, 1.1, 1.18, 1.64, 1.9, 2.56, 2.61, 2.66, 2.62, 2.59]  # FL100
        # ptc9_values = [1.08, 1.1, 1.12, 1.11, 1.17, 1.57, 1.83, 2.56, 2.67, 2.66, 2.64, 2.61]  # FL80
        # ptc9_values = [1.08, 1.1, 1.12, 1.12, 1.16, 1.49, 1.78, 2.56, 2.58, 2.65, 2.64, 2.61]  # FL40
        # ptc9_values = [1.12, 1.1, 1.12, 1.12, 1.25, 1.44, 1.7, 2.56, 2.57, 2.65, 2.64, 2.61]  # FL0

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
                "PTC1": 0.634,  # Ambient pressure for FL120
                # "PTC1": 0.687,  # Ambient pressure for FL100
                # "PTC1": 0.743,  # Ambient pressure for FL80
                # "PTC1": 0.865,  # Ambient pressure for FL40
                # "PTC1": 1.003,  # Ambient pressure for sea level
                "PTC2": ptc2,  # Pressure after compressor
                "PTC3": ptc3,  # Pressure after intercooler, air-air
                "PTC4": ptc4,  # Pressure after intercooler, air-liquid
                "PTC5": ptc5,  # Pressure after filter
                "PTC7": ptc7,  # Pressure after humidifier, dry
                "PTC8": ptc8_values[idx],  # Pressure before stack
                "PTC9": ptc9_values[idx],  # Pressure after stack
                "PTC10": ptc10_values[idx],  # Pressure after stack

                "PTC14": 0.644, # Pressure after turbine exhaust FL120
                # "PTC14": 0.697,  # Pressure after turbine exhaust,FL100
                # "PTC14": 0.753,  # Pressure after turbine exhaust,FL80
                # "PTC14": 0.875,  # Pressure after turbine exhaust,FL40
                # "PTC14": 1.013 # Pressure after turbine exhaust,sea level
            })

            # ttc8_values = [
            #     105, 105, 105, 105, 105, 105, 105, 105, 105,
            #     104, 103, 102, 101, 100, 99, 98, 97, 96, 95
            # ]

            ttc8_values = [60.84,60.32,60.21,60.2,60.08,60.05,60.03,60.03,60.06,60.05,60.04]# FL120
            # ttc8_values = [61.01, 60.67, 60.25, 60.18, 60.04, 60.06, 60.07, 60.04, 60.02, 60.08, 60.04, 60.04]# FL100
            # ttc8_values = [61.21, 60.77, 60.26, 60.17, 60.08, 60.08, 60.03, 60.04, 60.03, 60.05, 60.04, 60.06]# FL80
            # ttc8_values = [62.3, 60.62, 60.2, 60.13, 60.1, 60.07, 60.07, 60.04, 60.04, 60.06, 60.06, 60.04] # FL40
            # ttc8_values = [61.1, 60.96, 60.41, 60.13, 60.08, 60.04, 60.04, 60.03, 60.03, 60.06, 60.05, 60.06]# FL0

            ttc7_values = ttc8_values
            #
            # ttc4_values = [
            #     107, 107, 107, 107, 107, 107, 107, 107, 107,
            #     106, 105, 104, 103, 102, 101, 100, 99, 98, 97
            # ]

            ttc4_values = [57, 58, 57, 57, 56, 53, 50, 48, 48, 48, 48]# FL120
            # ttc4_values = [59, 59, 58, 57, 56, 52, 50, 49, 49, 48, 48, 48]  # FL100
            # ttc4_values = [59, 57, 57, 57, 56, 53, 50, 50, 49, 49, 49, 49]  # FL80
            # ttc4_values = [60, 58, 57, 57, 56, 52, 50, 50, 49, 49, 49, 49]  # FL40
            # ttc4_values = [59, 59, 57, 57, 55, 53, 50, 50, 49, 48, 48, 48]  # FL0

            ttc5_values = ttc4_values
            #
            # ttc9_values = [
            #     115, 115, 115, 115, 115, 115, 115, 115, 115,
            #     114, 113, 112, 111, 110, 109, 108, 107, 106, 105
            # ]

            ttc9_values = [64.38,63.41,64,64.89,65.98,69.35,72.81,74.02,74.07,73.88,73.9]# FL120
            # ttc9_values = [63.8, 63.73, 63.83, 64.43, 65.73, 69.25, 72.99, 73.36, 73.6, 74.11, 73.9, 73.94]  # FL100
            # ttc9_values = [64.26, 64.07, 64.04, 64.35, 65.78, 69.41, 72.51, 72.2, 73.81, 74.22, 73.99, 73.93]  # FL80
            # ttc9_values = [65.02, 63.79, 63.79, 64.56, 65.71, 69.03, 72.71, 73.38, 73.62, 74.09, 73.96, 73.96]  # FL40
            # ttc9_values =  [63.97, 64.39, 64.49, 64.85, 66.11, 68.84, 72.56, 72.52, 73.74, 74.2, 73.9, 74.16]  # FL0

            # ttc10_values = [
            #     107, 107, 107, 107, 107, 107, 107, 107, 107,
            #     106, 105, 104, 103, 102, 101, 100, 99, 98, 97
            # ]

            ttc10_values = [60, 60, 60, 61, 61, 62, 61, 61, 60, 60, 60]  # FL120
            # ttc10_values = [61, 61, 61, 60, 60, 60, 61, 61, 60, 61, 60, 61]  # FL100
            # ttc10_values = [61, 60, 60, 60, 60, 61, 61, 60, 61, 61, 61, 61]  # FL80
            # ttc10_values = [62, 60, 60, 60, 60, 60, 61, 61, 61, 62, 61, 61]  # FL40
            # ttc10_values = [62, 62, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61]  # FL0


            # Initialize data series for temperatures
            self.temperatures_degC = []

            # Populate temperature data dynamically for each stack current level
            for idx, current in enumerate(self.stack_current_levels):
                self.temperatures_degC.append({
                    "TTC1": 16.23,  # Ambient temperature for FL120
                    # "TTC1": -4.81+25,  # Ambient temperature for FL100
                    # "TTC1": -0.85+25,  # Ambient temperature for FL80
                    # "TTC1":7.08+25,  # Ambient temperature for FL40
                    # "TTC1": 15+25,  # Ambient temperature for sea level

                    "TTC4": ttc4_values[idx],  # Derived value
                    "TTC5": ttc5_values[idx],  # Fixed value
                    "TTC7": ttc7_values[idx],  # Derived value
                    "TTC8": ttc8_values[idx],  # Fixed value
                    "TTC9": ttc9_values[idx],  # Derived from the table
                    "TTC10": ttc10_values[idx]  # Derived from the table
                })
            # Predefined stoichiometry values based on stack current levels
            # stoich_values = [
            #     1.55, 1.55, 1.55, 1.55, 1.55, 1.55, 1.55, 1.55, 1.55, 1.55,
            #     1.55, 1.55, 1.55, 1.55, 1.55, 1.6, 1.75, 2, 2.3
            # ]

            stoich_values = [3.42,1.97,1.66,1.93,1.89,2.04,1.85,1.66,1.6,1.6,1.6]  # FL120
            # stoich_values = [1.6, 1.85, 1.94, 1.99, 1.7, 2.08, 1.86, 1.87, 1.72, 1.6, 1.6, 1.6]  # FL100
            # stoich_values = [3.06, 1.75, 1.8, 1.8, 1.64, 1.94, 1.79, 1.9, 1.76, 1.64, 1.6, 1.6]  # FL80
            # stoich_values = [2.64, 1.96, 1.89, 1.68, 1.63, 1.67, 1.79, 1.91, 1.83, 1.73, 1.6, 1.6]  # FL40
            # stoich_values = [2.5, 2.12, 1.89, 1.7, 1.62, 1.61, 1.61, 1.94, 1.78, 1.74, 1.6, 1.6]  # FL0

            # Initialize data series for stoichiometry
            self.stoich_actual = []

            # Populate stoichiometry data dynamically for each stack current level
            for idx, current in enumerate(self.stack_current_levels):
                self.stoich_actual.append({
                    "Stoich": stoich_values[idx]  # Match the stoichiometry value to the stack current level
                })

            # Predefined values for RH_out based on the relationships in the image
            # rh8_values = [
            #     4.511136085, 5.922196766, 8.10814025, 9.926044581, 11.51090369,
            #     13.30919612, 14.63801012, 16.84448916, 18.05081101, 19.57769255,
            #     20.75560961, 21.51376883, 22.00200594, 21.10695199, 20.90363921,
            #     20.22242627, 19.55402213, 18.89847299, 18.25581824
            # ]

            rh8_values = [65, 65, 65, 65, 65, 65, 65, 60, 55, 55, 55]  # FL120
            # rh8_values = [65, 65, 65, 65, 65, 65, 65, 60, 60, 55, 55, 55]  # FL100
            # rh8_values = [65, 65, 65, 65, 65, 65, 65, 60, 60, 55, 55, 55]  # FL80
            # rh8_values = [65, 65, 65, 65, 65, 65, 65, 60, 60, 55, 55, 55]  # FL40
            # rh8_values = [65, 65, 65, 65, 65, 65, 65, 60, 60, 55, 55, 55]  # FL0

            # Initialize data series for humidity
            self.humidity_rh = []

            # Populate humidity data dynamically for each stack current level
            for idx, current in enumerate(self.stack_current_levels):
                self.humidity_rh.append({
                    "RH1": 30,  # Ambient RH_out
                    "RH8": rh8_values[idx],  # Adjusted based on current
                    "RH9": 99, # RH_out after stack
                    "RH10": 99,
                    "RH11": 99,
                    "RH12": 99

                })

            # # Predefined compressor isentropic efficiency values for different conditions
            # compressor_eta_values = [30, 40, 50, 60, 65, 70, 75, 75]  # Efficiency in percentage
            #
            # # Initialize data series for compressor efficiency
            # self.compressor_efficiency = []
            #
            # # Populate efficiency data dynamically for each stack current level
            # for idx, current in enumerate(self.stack_current_levels):
            #     self.compressor_efficiency.append({
            #         "Compressor Efficiency (%)": compressor_eta_values[idx]
            #     })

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
        # Retrieve standard pressure using CoolProp (Pa)
        self.P_std = CP.PropsSI("P", "T", 273.15, "Q", 0, "Water")  # Standard pressure in Pa

        # Standard temperature in Kelvin (273.15 K)
        self.T_std = 273.15

        # Retrieve molar mass of air (kg/mol) from CoolProp
        self.M_air = CP.PropsSI("M", "Air")  # Molar mass of air in kg/mol

        # Retrieve molar mass of air (kg/mol) from CoolProp
        self.M_H2O = CP.PropsSI("M", "Water")    # Molar mass of H2O in kg/mol

        # Universal gas constant R (J/(mol·K)) from CoolProp
        self.R = CP.PropsSI("gas_constant","T",300,"P", 101325,"Air");

        # Retrieve the specific gas constant for dry air (J/(kg·K))
        self.R_air = CP.PropsSI('GAS_CONSTANT', 'Air') / self.M_air  # Specific gas constant of air

        # Retrieve the specific gas constant for water vapor (J/(kg·K))
        self.R_water_vapor = CP.PropsSI('GAS_CONSTANT', 'Water') / CP.PropsSI('M',
                                                                      'Water')  # Specific gas constant of water vapor

        # Constants for water evaporation
        self.h_fg = 2.257e6  # Latent heat of vaporization of water (J/kg)
        self.T_evap = 127 + 273.15  # Evaporation temperature of water at 1 atm (K)


class Compressor_Parameters:

    def __init__(self):
        path = os.getcwd()
        compressor_map_Iris = pd.read_csv('../Components/20211113_Verdichterkennfeld_Iris.csv')
        compressor_map_VSEC15 = pd.read_csv('../Components/20211115_Verdichterkennfeld_VSEC15.csv')
        compressor_map_Scalable = pd.read_csv('../Components/20211121_Verdichterkennfeld_Scalable.csv')
        compressor_map_MPC = pd.read_csv('../Components/20250122_Verdichterkennfeld_MPC.csv')
        compressor_map_Xeca = pd.read_csv('../Components/20211115_Verdichterkennfeld_Xeca.csv')
        self.isentropic_efficiency = 0.75
        self.electric_efficiency = 0.92
        self.mass_by_power_kg_kW = {"mean": 1.0, "sd": 0.1}

        # Reference variables for airflow correction
        self.reference_pressure_Pa = 1.01325 * 1e5
        self.reference_temperature_K = 15 + 273.15

        # Specify how many compressors in parallel are considered:
        self.factor_parallel_compressor = 2

        # Compressor map parameters
        self.compressor_map_VSEC15 = {
            "corrected_massflow_g_s": np.array(compressor_map_VSEC15["corrected_massflow_g_s"]),
            "pressure_ratio": np.array(compressor_map_VSEC15["pressure_ratio"]),
            "efficiency": np.array(compressor_map_VSEC15["efficiency"]),
            "rpm": np.array(compressor_map_VSEC15["rpm"]),
            "reference_pressure_Pa": 1.01325 * 1e5,
            "reference_temperature_K": 25 + 273.15

        }

        self.compressor_map_Xeca = {
            "corrected_massflow_g_s": np.array(compressor_map_Xeca["corrected_massflow_g_s"]),
            "pressure_ratio": np.array(compressor_map_Xeca["pressure_ratio"]),
            "efficiency": np.array(compressor_map_Xeca["efficiency"]),
            "rpm": np.array(compressor_map_Xeca["rpm"]),
            "reference_pressure_Pa": 1.01325 * 1e5,
            "reference_temperature_K": 25 + 273.15

        }

        self.compressor_map_Iris = {
            "corrected_massflow_g_s": np.array(compressor_map_Iris["corrected_massflow_g_s"]),
            "pressure_ratio": np.array(compressor_map_Iris["pressure_ratio"]),
            "efficiency": np.array(compressor_map_Iris["efficiency"]),
            "rpm": np.array(compressor_map_Iris["rpm"]),
            "reference_pressure_Pa": 101325,
            "reference_temperature_K": 15 + 273.15
        }
        self.compressor_map_Scalable = {
            "corrected_massflow_g_s": np.array(compressor_map_Scalable["corrected_massflow_g_s"]),
            "pressure_ratio": np.array(compressor_map_Scalable["pressure_ratio"]),
            "efficiency": np.array(compressor_map_Scalable["efficiency"]),
            "rpm": np.array(compressor_map_Scalable["rpm"]),
            "reference_pressure_Pa": 1.01325 * 1e5,
            "reference_temperature_K": 25 + 273.15
        }
        self.compressor_map_MPC = {
            "corrected_massflow_g_s": np.array(compressor_map_MPC["corrected_massflow_g_s"]),
            "pressure_ratio": np.array(compressor_map_MPC["pressure_ratio"]),
            "efficiency": np.array(compressor_map_MPC["efficiency"]),
            "rpm": np.array(compressor_map_MPC["rpm"]),
            "reference_pressure_Pa": 1.0 * 1e5,
            "reference_temperature_K": 25 + 273.15
        }


class Turbine_Parameters:

    def __init__(self):
        self.isentropic_efficiency = 0.75
        self.mass_by_power_kg_kW = {"mean": 1.0, "sd": 0.1}

        # Assumption: ~0.15 bar BoP pressure drop upstream the turbine at 130 g/s air flow rate
        self.nominal_BoP_pressure_drop_Pa = 0.15 * 1e5
        self.nominal_air_flow_kg_s = 0.130
        self.turbine_max_corrected_air_mass_flow_kg_s = 0.02810  # almost highest point in turbine map atm

        path = os.getcwd()
        turbine_map_Iris = pd.read_csv('../Components/20211113_Turbine_Iris.csv')
        # Reference variables for airflow correction
        self.reference_pressure_Pa = 1.01325 * 1e5
        self.reference_temperature_K = 15 + 273.15
        self.turbine_map_Iris = {
            "corrected_rpm": np.array(turbine_map_Iris["corrected_rpm"]),
            "corrected_massflow_g_s": np.array(turbine_map_Iris["corrected_massflow_g_s"]),
            "pressure_ratio": np.array(turbine_map_Iris["pressure_ratio"]),
            "efficiency": np.array(turbine_map_Iris["efficiency"]),
            "reference_pressure_Pa": 101325,
            "reference_temperature_K": 15 + 273.15
        }
class IntercoolerParameters:
    def __init__(self):
        self.efficiency = 0.75
        self.effectiveness_air_air = 0.789
        self.effectiveness_air_liquid = 0.789
        self.primary_fluid = "Air"
        self.coolant_fluid = "INCOMP::MEG-50%"  # 50% Ethylene Glycol (MEG) and 50% Water, i.e., Glysantin
        self.ALLOWED_FLUIDS = ['Water', 'Air', 'MEG', 'H2','INCOMP::MEG-50%']
        self.coolant_mdot_in_kg_s = 0.2
        # Updated Pressure drop map (in bar) with corresponding volume flow (kg/m³)
        self.pressure_drop_map_air_liquid = {
            0.03551969: 0.00279,
            0.066769915: 0.04119,
            0.089799932: 0.08791,
            0.095543296: 0.083,
            0.10305117: 0.12608
        }
        self.pressure_drop_map_air_air_hot = {
            0.041659325: 0.00991,
            0.053012013: 0.01465,
            0.064215778: 0.02009,
            0.074101916: 0.02917,
            0.083939194: 0.04208,
            0.091159748: 0.05924,
            0.028641837: 0.00696,
            0.032777021: 0.00871,
            0.035163921: 0.00885,
            0.036896176: 0.01161,
            0.03787678: 0.01859,
            0.059927627: 0.02945,
            0.064054288: 0.03431
        }

        self.pressure_drop_map_air_air_cold = {
            0.04181253: 0.05427,
            0.054286785: 0.09876,
            0.066875828: 0.15962,
            0.077856365: 0.23959,
            0.088644407: 0.3367,
            0.096341349: 0.45465,
            0.033690483: 0.03779,
            0.042462683: 0.05615,
            0.050636896: 0.0817,
            0.058757795: 0.11423,
            0.066798742: 0.16267,
            0.078638507: 0.24336,
            0.089420784: 0.34208
        }


# class AirFilterParameters:
#     def __init__(self):
#
#         # Pressure loss to mass flow map, thousand lpm
#         self.pressure_loss_map_pa = [84.5,99.46,115.57,128.34,148.66,169,176.47,191.44]
#         self.mass_flow_map_lpm = [0.54,0.71,0.89,1,1.22,1.39,1.5,1.64]
#         self.dry_air_rh_in = 0.3


class AirFilterParameters:
    def __init__(self, filter_type="FCF_0530N"):
        # Common parameters
        self.dry_air_rh_in = 0.3

        # Filter configurations (directly defined)
        self.FCF_0530N = {
            "pressure_loss_pa": np.array([84.5, 99.46, 115.57, 128.34, 148.66, 169, 176.47, 191.44]),
            "mass_flow_lpm": np.array([0.54, 0.71, 0.89, 1.0, 1.22, 1.39, 1.5, 1.64]),
        }

        self.FCF_0630N = {
            "pressure_loss_pa": np.array(
                [133.57, 171.7, 203.5, 222.6, 245.9, 269.26, 290.5, 313.78, 343.46, 364.66, 385.66, 411.307, 426.148,
                 451.6, 479.15, 504.59, 519.435]),
            "mass_flow_lpm": np.array(
                [4.256, 5.05, 5.5, 6.06, 6.58, 7.04, 7.55, 8.003, 8.5, 8.94, 9.36, 9.93, 10.41, 10.9, 11.41, 11.89,
                 12.489]),
        }

        self.Hengst = {
            "pressure_loss_pa": np.array([0, 56, 114, 180, 252, 332, 422]),
            "mass_flow_lpm": np.array([0, 1.57, 3.139, 4.709, 6.278, 7.848, 9.418]),
        }

        # Set initial configuration
        self.set_filter_type(filter_type)

    def set_filter_type(self, filter_type):
        """Select between available filter configurations"""
        if filter_type == "FCF_0530N":
            self.current_config = self.FCF_0530N
        elif filter_type == "FCF_0630N":
            self.current_config = self.FCF_0630N
        elif filter_type == "Hengst":
            self.current_config = self.Hengst
        else:
            available_filters = ["FCF_0530N", "FCF_0630N", "Hengst"]
            raise ValueError(f"Unknown filter type: {filter_type}. Available: {available_filters}")

        # Set direct access attributes
        self.pressure_loss_map_pa = self.current_config["pressure_loss_pa"]
        self.mass_flow_map_lpm = self.current_config["mass_flow_lpm"]


class HumidifierParameters:

    def __init__(self):
        self.dry_air_mass_flow_kg_s = 0.167
        self.wet_air_mass_flow_kg_s = 0.155
        self.dry_air_temperature_in_K = 399
        self.dry_air_pressure_in_Pa = 246000
        self.dry_air_rh_in = 0.3
        self.dry_air_temperature_out_K = 346.9
        self.dry_air_pressure_out_Pa = 230000
        self.dry_air_rh_out = 0.50
        self.wet_air_temperature_in_K = 353.2
        self.wet_air_pressure_in_Pa = 210000
        self.wet_air_rh_in = 0.99
        self.wet_air_pressure_out_Pa = 196000

        # Updated folded membrane voirtech flow rate to efficiency map in standard liters per minute (sLPM)
        self.humidifier_efficiency_map = {
            1750: 45.69,
            3177: 43.35,
            5185: 41.64,
            6865: 39,
            8292: 34.35
        }

        # folded membrane voirtech: Pressure drop map (in kPa) for dry and wet sides based on dry air flow rate (sLPM)

        self.pressure_drop_map = {
            1715: {"dry_side": 3.79, "wet_side": 3.16},
            3185: {"dry_side": 4.255, "wet_side": 3.951},
            5172: {"dry_side": 4.924, "wet_side": 5.653},
            6907: {"dry_side": 6.444, "wet_side": 8.207},
            8324: {"dry_side": 8.693, "wet_side": 9.605}
        }
        # Pressure drop map (in kPa) for dry and wet sides based on dry air flow rate (sLPM)
        # self.pressure_drop_map = {
        #     2000: {"dry_side": 2.2, "wet_side": 1.8},
        #     3000: {"dry_side": 3.6, "wet_side": 3.0},
        #     4000: {"dry_side": 5.6, "wet_side": 5.1},
        #     5000: {"dry_side": 7.7, "wet_side": 7.5}
        # }

        # Approach dew temperature (°C) for highest dry air flow rate
        self.approach_dew_temperature = 15.6


class WaterSeparatorParameters:
    def __init__(self):
        self.dry_air_mass_flow_kg_s = 0.167
        self.dry_air_pressure_in_Pa = 314878
        self.dry_air_pressure_out_Pa = 300000

        # Pressure loss to mass flow map (in kg/s)
        self.pressure_loss_map_hpa = [0.0, 0.0, 2.04, 5.0, 9.6, 15, 22.6, 31.078, 40, 51, 64.8]
        self.mass_flow_map_m3_min = [0,1,2,3,4,5,6,7,8,9,10]

class ValveParameters:
    def __init__(self):
        self.pwm = [6, 20, 30, 40, 50, 60, 70, 80, 90, 94]
        self.mechanical_angle = [0.8, 14, 23.4, 32.8, 42.2, 51.5, 60.9, 70.3, 79.7, 83.5]
        self.can_control = [10, 166, 278, 389, 501, 611, 722, 834, 945, 990]

        # flow g/s vs pressure kPa for T50 mapping
        self. flow_to_t50 = {
            314: 2.6, 310: 2.58, 307: 2.58, 300: 2.55,
            290: 2.54, 280: 2.54, 270: 2.54, 260: 2.54,
            250: 2.52, 240: 2.51, 230: 2.49, 220: 2.48,
            210: 2.48, 200: 2.48, 190: 2.48, 180: 2.44,
            170: 2.44, 160: 2.35, 150: 2.35, 140: 2.3,
            130: 2.24, 120: 2.24, 110: 1.89, 100: 1.68,
            90: 1.44, 80: 0.99, 70: 0.76, 60: 0.55,
            50: 0.38, 40: 0.22, 30: 0.11, 20: 0.09,
            10: 0.01
        }

        # Massflow g/s for Pressure drop data (kPa) for different conditions
        self.pressure_1kpa = [0.00, 8.70, 16.21, 23.40, 32.90, 43.60, 56.80, 70.70, 78.60, 78.70]
        self.pressure_2kpa = [0.00, 11.80, 22.30, 33.18, 46.00, 61.50, 79.60, 98.18, 110.00, 112.00]
        self.pressure_5kpa = fill_nan_with_interpolation([0.00, 19.06, 36.70, 51.50, 73.20, 124.80, np.nan, np.nan, np.nan, np.nan])
        self.pressure_10kpa = fill_nan_with_interpolation([0.00, 26.28, 52.50, 74.00, 169.70, 186.70, np.nan, np.nan, np.nan, np.nan])
        self.pressure_20kpa = fill_nan_with_interpolation([0.00, 35.28, 69.60, np.nan, 252.20, np.nan, np.nan, np.nan, np.nan, np.nan])
        self.pressure_30kpa = [0.00, 40.19, 227.50, 261.00, 282.60, 295.20, 303.30, 305.00, 311.00, 311.80]

        # Validate processed arrays
        arrays_to_validate = [
            self.pressure_1kpa,
            self.pressure_2kpa,
            self.pressure_5kpa,
            self.pressure_10kpa,
            self.pressure_20kpa,
            self.pressure_30kpa
        ]

        for array_name, array in zip(["1kpa", "2kpa", "5kpa", "10kpa", "20kpa", "30kpa"], arrays_to_validate):
            if np.any(np.isnan(array)):
                raise ValueError(f"{array_name} pressure array contains NaN values after processing: {array}")

def fill_nan_with_interpolation(array):
    """Interpolate NaN values in the given array."""
    array = np.array(array)
    if np.any(np.isnan(array)):
        nan_indices = np.isnan(array)
        valid_indices = ~nan_indices
        if np.any(valid_indices):  # Ensure there are valid values to interpolate
            array[nan_indices] = np.interp(
                np.flatnonzero(nan_indices),
                np.flatnonzero(valid_indices),
                array[valid_indices]
            )
    return array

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