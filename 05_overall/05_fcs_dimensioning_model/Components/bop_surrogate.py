import numpy as np


class BoP_Surrogate:

    def __init__(self, nominal_cathode_bop_pressure_drop_in_Pa=0.3*1e5, nominal_cathode_bop_airflow_in_kg_s=0.130,nominal_cathode_bop_pressure_drop_out_Pa=0.3*1e5, nominal_cathode_bop_airflow_out_kg_s=0.130 ):
        self.nominal_cathode_bop_pressure_drop_in_Pa = nominal_cathode_bop_pressure_drop_in_Pa
        self.nominal_cathode_bop_airflow_in_kg_s = nominal_cathode_bop_airflow_in_kg_s
        self.nominal_cathode_bop_pressure_drop_out_Pa = nominal_cathode_bop_pressure_drop_out_Pa
        self.nominal_cathode_bop_airflow_out_kg_s = nominal_cathode_bop_airflow_out_kg_s

    def calculate_cathode_bop_pressure_drop_in(self, cathode_airflow_in_kg_s)->float:
        """
        Calculate the pressure drop across the unmodeled BoP components downstream the compressor for a given air mass flow rate.
        The "model" is a simple quadratic relationship between pressure drop and air mass flow rate.

        :param cathode_airflow_kg_s: Air mass flow rate in [kg/s]
        :return: Pressure drop across the unmodeled BoP components (compressor out -> cathode in) in [Pa]
        """

        pressure_drop_coefficient = self.nominal_cathode_bop_pressure_drop_in_Pa / (self.nominal_cathode_bop_airflow_in_kg_s**2)
        pressure_drop_Pa_in = pressure_drop_coefficient * cathode_airflow_in_kg_s**2

        return pressure_drop_Pa_in
    
    def calculate_cathode_bop_pressure_drop_out(self,cathode_airflow_out_kg_s)->float:
        """
        Calculate the pressure drop across the BoP components upstream the turbine for a given air mass flow rate.
        The "model" is a simple quadratic relationship between pressure drop and air mass flow rate.

        :param air_flow_kg_s: Air mass flow rate in [kg/s]
        :return: Pressure drop across the BoP components (cathode out -> turbine in) in [Pa]
        """

        pressure_drop_coefficient = self.nominal_cathode_bop_pressure_drop_out_Pa / (self.nominal_cathode_bop_airflow_out_kg_s**2)
        pressure_drop_Pa_out = pressure_drop_coefficient * cathode_airflow_out_kg_s**2
        #pressure_drop_Pa = 0

        return pressure_drop_Pa_out
