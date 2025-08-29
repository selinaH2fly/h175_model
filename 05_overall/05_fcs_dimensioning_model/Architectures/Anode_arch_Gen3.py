"""
Simulates the behavior of an anode hydrogen supply system for a fuel cell at a given flight level.
The function models the performance of components like recirculation pumps,
water separators and purge valves, calculating key outputs such as temperature, pressure, humidity, and power.
"""
# This is the anode subsystem model for Gen3 Hydrogen Supply System
# Last updated:
#
# System Architecture

# Import custom classes and functions
import anode_model_run
import numpy as np
import basic_physics
import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from Components.recirculation_pump import RecirculationPump

import CoolProp.HumidAirProp as HAP  # Ensure this library is installed or replace with an alternative


# Function to simulate the anode architecture
def simulate_anode_architecture(flight_level, inputs, current_A, cellcount=450):
    """
    Simulates the anode hydrogen supply system for a given stack current.

    Arguments:
    - flight_level (int): Altitude in flight levels. Used to compute ambient conditions.
    - inputs: Input class instance containing pressures and temperatures for the system.
    - current_A: The electrical current in amperes drawn by the fuel cell stack.
    - cellcount: Number of individual cells in the fuel cell stack.
    """
    # Instantiate parameters for each component in the model
    _params_physics = anode_model_run.PhysicalParameters()
    _params_recirculation_pump = anode_model_run.RecirculationPumpParameters()
    _mass_estimator = anode_model_run.Mass_Parameters()
    _params_anode = anode_model_run.AnodeParameters()



    # Calculate hydrogen mass flow based on stoich_anode and stack current
    hydrogen_mass_flow_kg_s_consumed = basic_physics.compute_h2_mass_flow(stoichiometry=_params_anode.lambda_consumed, current_A=current_A,
                                                                       cellcount=cellcount)

    hydrogen_mass_flow_kg_s_supply = basic_physics.compute_h2_mass_flow_from_volumetric_flow(current_A,_params_anode.lambda_supply, cellcount, _params_anode.hydrogen_concentration_supply)


    hydrogen_mass_flow_kg_s_stack_inlet = basic_physics.compute_h2_mass_flow_from_volumetric_flow(current_A,_params_anode.lambda_stackin, cellcount, _params_anode.hydrogen_concentration_supply)

    hydrogen_mass_flow_kg_s_stack_outlet = hydrogen_mass_flow_kg_s_stack_inlet - hydrogen_mass_flow_kg_s_consumed


    # Get the index of the current level
    current_idx = inputs.stack_current_levels.index(current_A)
