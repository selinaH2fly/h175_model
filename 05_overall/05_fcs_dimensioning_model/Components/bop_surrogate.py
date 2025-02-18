import numpy as np

def calculate_quadratic_pressure_drop(flow_rate_kg_s, reference_flow_rate_kg_s = 0.130, reference_pressure_drop_Pa=0.3*1e5)->float:
    """
    Calculate the pressure drop across the unmodeled BoP components (e.g., downstream the compressor) for a given fluid mass flow rate.
    The "model" is a simple quadratic relationship between pressure drop and mass flow rate.
    """

    pressure_drop_coefficient = reference_pressure_drop_Pa / (reference_flow_rate_kg_s**2)
    pressure_drop_Pa = pressure_drop_coefficient * flow_rate_kg_s**2

    return pressure_drop_Pa