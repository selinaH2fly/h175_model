import numpy as np


class BoP_Surrogate:

    def __init__(self, nominal_cathode_bop_pressure_drop_Pa=0.3*1e5, nominal_cathode_bop_airflow_kg_s=0.130):
        self.nominal_cathode_bop_pressure_drop_Pa = nominal_cathode_bop_pressure_drop_Pa
        self.nominal_cathode_bop_airflow_kg_s = nominal_cathode_bop_airflow_kg_s

    def calculate_cathode_bop_pressure_drop(self, cathode_airflow_kg_s=130)->float:
        """
        Calculate the pressure drop across the unmodeled BoP components downstream the compressor for a given air mass flow rate.
        The "model" is a simple quadratic relationship between pressure drop and air mass flow rate.

        :param cathode_airflow_kg_s: Air mass flow rate in [kg/s]
        :return: Pressure drop across the unmodeled BoP components (compressor out -> cathode in) in [Pa]
        """

        pressure_drop_coefficient = self.nominal_cathode_bop_pressure_drop_Pa / (self.nominal_cathode_bop_airflow_kg_s**2)
        pressure_drop_Pa = pressure_drop_coefficient * cathode_airflow_kg_s**2

        return pressure_drop_Pa